"""Audit fixes: recovery, durable failure, cleanup, and honest completion times.

Kubernetes responses here are injected. Real subprocess tests are named explicitly.
The separate kind workflow remains the real Kubernetes acceptance gate.
"""
import contextlib
import copy
from datetime import datetime, timezone
import errno
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from unittest.mock import patch

from m1 import checkpoint
from m1 import controller as controller_module
from m1.backend import CleanupObservation, KubernetesBackend, Observation, ProcessBackend
from m1.controller import Controller, completion_evidence
from m1.errors import EvidenceInvalid, ResourceLostError, RetryableBackendError
from m1.proof import compare
from m1.protocol import fail, initial
from m1.storage import Store, lock
from m1.training import Config, Trainer


class Backend:
    def __init__(self, observation):
        self.observation = observation
        self.calls = []

    def observe(self, _):
        return self.observation

    def run(self, _):
        self.calls.append("run")

    def suspend(self, _):
        self.calls.append("suspend")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = Store(self.root)
        self.config = Config(steps=1)
        self.state = initial(self.config, pause_at=None, pause_seconds=0, deadline=time.time() + 120)
        self.state.update(phase="RUNNING", grant="pod", epoch=1, job_uid="job")
        self.store.create(self.state)
        self.backend = Backend(Observation("job", ["pod"]))
        self.controller = Controller(self.store, self.backend)

    def finished(self):
        trainer = Trainer(self.config)
        trainer.update()
        ref = checkpoint.save(self.root, "final", self.state["run_id"], trainer.snapshot())
        self.store.change(lambda s: s.update(final=ref))
        self.backend.observation = Observation("job", [], False, True, self.state["deadline"] - 1)
        return ref

    def k8s(self):
        return KubernetesBackend(namespace="audit", job_name="one", image="unused", claim="state",
                                 node="single", worker_root="/data/run")

    def api(self, *, missing=False, pods=None, replacement=False):
        job = {"metadata": {"uid": "other-job" if replacement else "job", "resourceVersion": "42",
                            "labels": {"ba-run": self.state["run_id"]}},
               "spec": {"suspend": False}, "status": {}}
        def run(command, **_):
            if "get" in command and "job" in command:
                data = "" if missing else json.dumps(job)
            elif "get" in command and "pods" in command:
                data = json.dumps({"items": [] if pods is None else pods})
            else:
                raise AssertionError("unexpected mutation: " + str(command))
            return subprocess.CompletedProcess(command, 0, stdout=data, stderr="")
        return run

    def pod(self, *, uid="pod", owner="job", label=True):
        metadata = {"uid": uid, "name": uid, "ownerReferences": [{"uid": owner}] if owner else []}
        if label:
            metadata["labels"] = {"ba-run": self.state["run_id"]}
        return {"metadata": metadata, "status": {"phase": "Running"}}

    def test_actual_timeout_path_recovers_without_changing_attempt(self):
        backend = self.k8s()
        controller = Controller(self.store, backend)
        with patch("m1.backend.subprocess.run", side_effect=subprocess.TimeoutExpired("kubectl", 20)):
            self.assertEqual(controller.tick(), "RUNNING")
        first = self.store.read()
        self.assertIsNone(first["failure"])
        self.assertEqual(first["retries"]["backend"]["attempts"], 1)
        with patch("m1.backend.subprocess.run", side_effect=self.api(pods=[self.pod()])):
            self.assertEqual(Controller(Store(self.root), backend).tick(), "RUNNING")
        current = self.store.read()
        self.assertEqual(current["retries"], {})
        self.assertEqual((current["grant"], current["epoch"]), ("pod", 1))
        self.assertFalse(current["pause_aborted"])

    def test_retry_budget_survives_controller_reconstruction(self):
        started = time.time()
        with patch.object(self.backend, "observe", side_effect=RetryableBackendError("offline")):
            with patch("m1.controller.time.time", return_value=started):
                self.controller.tick()
            first = self.store.read()["retries"]["backend"]
            with patch("m1.controller.time.time", return_value=started + 31):
                Controller(Store(self.root), self.backend).tick()
        current = self.store.read()
        self.assertEqual(current["failure_code"], "backend_unavailable")
        self.assertEqual(current["retries"]["backend"]["first_seen_at"], first["first_seen_at"])
        self.assertEqual(current["phase"], "FAILING")

    def test_retry_count_bounds_repeated_errors_even_with_frozen_clock(self):
        with patch.object(self.backend, "observe", side_effect=RetryableBackendError("offline")), \
             patch("m1.controller.time.time", return_value=time.time()):
            for _ in range(150):
                self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "FAILING")

    def test_deadline_bounds_api_retry_without_claiming_physical_lateness(self):
        with patch.object(self.backend, "observe", side_effect=RetryableBackendError("offline")), \
             patch("m1.controller.time.time", return_value=self.state["deadline"]):
            self.controller.tick()
        current = self.store.read()
        self.assertEqual(current["outcome"], "failed")
        self.assertEqual(current["failure_code"], "backend_unavailable")
        self.assertNotIn("completion", current)

    def test_temporary_final_read_error_recovers_and_completes(self):
        self.finished()
        original = checkpoint.load
        with patch("m1.controller.checkpoint.load", side_effect=OSError(errno.EIO, "temporary I/O")):
            self.controller.tick()
        self.assertIsNone(self.store.read()["failure"])
        self.assertEqual(self.store.read()["retries"]["evidence"]["attempts"], 1)
        with patch("m1.controller.checkpoint.load", side_effect=original):
            self.assertEqual(Controller(Store(self.root), self.backend).tick(), "COMPLETED")
        self.assertEqual(self.store.read()["retries"], {})

    def test_permanent_io_error_cannot_hide_behind_success_forever(self):
        self.finished()
        started = time.time()
        with patch("m1.controller.checkpoint.load", side_effect=OSError(errno.EIO, "I/O")):
            with patch("m1.controller.time.time", return_value=started):
                self.controller.tick()
            with patch("m1.controller.time.time", return_value=started + 31):
                Controller(Store(self.root), self.backend).tick()
        self.assertEqual(self.store.read()["failure_code"], "evidence_unavailable")
        self.assertEqual(self.controller.tick(), "FAILED")

    def test_missing_committed_final_fails_before_deadline_and_never_restarts(self):
        self.finished()
        (self.root / "checkpoints/final/state.pt").unlink()
        self.assertEqual(self.controller.tick(), "FAILING")
        self.assertEqual(self.store.read()["failure_code"], "evidence_invalid")
        self.assertEqual(self.controller.tick(), "FAILED")
        self.assertEqual(self.store.read()["cleanup"]["status"], "confirmed")
        frozen = self.store.read()
        self.controller.tick()
        self.assertEqual(self.store.read(), frozen)
        self.assertNotIn("run", self.backend.calls)

    def test_corrupted_final_fails_with_preserved_checkpoint(self):
        self.finished()
        path = self.root / "checkpoints/final/state.pt"
        data = bytearray(path.read_bytes())
        data[0] ^= 1
        path.write_bytes(data)
        self.assertEqual(self.controller.tick(), "FAILING")
        self.assertEqual(self.store.read()["failure_code"], "evidence_invalid")
        self.assertTrue(path.exists())

    def test_missing_final_reference_and_incomplete_final_are_invalid(self):
        self.backend.observation = Observation("job", [], False, True, time.time())
        self.assertEqual(self.controller.tick(), "FAILING")
        self.assertEqual(self.store.read()["failure_code"], "evidence_invalid")

    def test_incomplete_final_is_not_success(self):
        self.finished()
        with patch("m1.controller.checkpoint.load", return_value={"step": 0}):
            self.assertEqual(self.controller.tick(), "FAILING")
        self.assertEqual(self.store.read()["failure_code"], "evidence_invalid")

    def test_owned_job_loss_is_durable_before_cleanup_and_no_recreation(self):
        controller = Controller(self.store, self.k8s())
        with patch("m1.backend.subprocess.run", side_effect=self.api(missing=True, pods=[self.pod()])) as api:
            self.assertEqual(controller.tick(), "FAILING")
            current = self.store.read()
            self.assertEqual(current["failure_code"], "owned_job_lost")
            self.assertEqual(current["outcome"], "failed")
            self.assertEqual(controller.tick(), "FAILING")
            self.assertEqual(self.store.read()["cleanup"]["active"], ["pod"])
            self.assertTrue(all("create" not in c.args[0] and "patch" not in c.args[0]
                                for c in api.call_args_list))
        with patch("m1.backend.subprocess.run", side_effect=self.api(missing=True)):
            self.assertEqual(controller.tick(), "FAILED")
        self.assertEqual(self.store.read()["cleanup"]["status"], "confirmed")

    def test_orphan_known_uid_is_found_without_label_or_owner(self):
        backend = self.k8s()
        with patch("m1.backend.subprocess.run", side_effect=self.api(
                missing=True, pods=[self.pod(owner=None, label=False)])):
            observation = backend.cleanup(self.store.read())
        self.assertEqual(observation.active, ["pod"])

    def test_unknown_labelled_pod_blocks_cleanup_without_being_deleted(self):
        self.store.change(lambda s: fail(s, "lost job", time.time()))
        controller = Controller(self.store, self.k8s())
        with patch("m1.backend.subprocess.run", side_effect=self.api(
                missing=True, pods=[self.pod(uid="stranger", owner="other")])):
            controller.tick()
        self.assertEqual(self.store.read()["phase"], "FAILING")
        self.assertIn("unowned", self.store.read()["cleanup"]["detail"])

    def test_replacement_job_is_not_mutated_during_cleanup(self):
        backend = self.k8s()
        controller = Controller(self.store, backend)
        with patch("m1.backend.subprocess.run", side_effect=self.api(replacement=True, pods=[self.pod()])):
            self.assertEqual(controller.tick(), "FAILING")
            self.assertEqual(self.store.read()["failure_code"], "backend_contract_broken")
            self.assertEqual(controller.tick(), "FAILING")
            self.assertEqual(self.store.read()["cleanup"]["active"], ["pod"])

    def test_cleanup_timeout_finishes_failed_but_explicitly_unconfirmed(self):
        self.store.change(lambda s: fail(s, "lost", time.time()))
        expires = self.store.read()["cleanup"]["expires_at"]
        self.controller.tick()  # still-active process is not presumed gone
        with patch("m1.controller.time.time", return_value=expires):
            self.assertEqual(Controller(Store(self.root), self.backend).tick(), "FAILED")
        current = self.store.read()
        self.assertEqual(current["cleanup"]["status"], "unconfirmed")
        self.assertEqual(current["cleanup"]["active"], ["pod"])
        self.assertEqual(current["outcome"], "failed")

    def test_cleanup_unreadable_pod_list_is_not_empty_list(self):
        self.store.change(lambda s: fail(s, "lost", time.time()))
        backend = self.k8s()
        with patch.object(backend, "kubectl", return_value=""):
            Controller(self.store, backend).tick()
        self.assertIsNone(self.store.read()["cleanup"]["active"])
        self.assertEqual(self.store.read()["phase"], "FAILING")

    def test_cleanup_api_timeout_is_bounded_without_overwriting_failure(self):
        self.store.change(lambda s: fail(s, "original failure", time.time()))
        first = self.store.read()
        with patch.object(self.backend, "observe", side_effect=RetryableBackendError("offline")):
            self.controller.tick()
            with patch("m1.controller.time.time", return_value=first["cleanup"]["expires_at"]):
                self.controller.tick()
        self.assertEqual(self.store.read()["failure"], first["failure"])
        self.assertEqual(self.store.read()["cleanup"]["status"], "unconfirmed")

    def test_cleanup_requires_writer_lock_to_be_released(self):
        self.store.change(lambda s: fail(s, "stop", time.time()))
        self.backend.observation.active = []
        with lock(self.root / "trainer.lock"):
            self.assertEqual(self.controller.tick(), "FAILING")
        self.assertEqual(self.controller.tick(), "FAILED")
        self.assertEqual(self.store.read()["cleanup"]["status"], "confirmed")

    def test_held_writer_lock_while_suspending_is_a_live_writer_not_contention(self):
        # A force-deleted Pod can leave its container running: the API reports
        # no attempt, but the writer still holds the shared lock.
        self.store.change(lambda s: s.update(phase="SUSPENDING"))
        self.backend.observation = Observation("job", [], suspended=True)
        started = time.time()
        with lock(self.root / "trainer.lock"):
            with patch("m1.controller.time.time", return_value=started):
                self.assertEqual(self.controller.tick(), "SUSPENDING")
            waiting = self.store.read()
            self.assertIsNone(waiting["failure"])
            self.assertEqual(waiting["retries"]["writer_exit"]["attempts"], 1)
            self.assertIn("trainer.lock", waiting["retries"]["writer_exit"]["last_error"])
            with patch("m1.controller.time.time", return_value=started + 31):
                self.assertEqual(Controller(Store(self.root), self.backend).tick(), "FAILING")
        current = self.store.read()
        self.assertEqual(current["failure_code"], "writer_still_active")
        self.assertNotIn("SUSPENDED", [event["to"] for event in current["history"]])

    def test_controller_cli_records_durable_failure_for_held_writer_lock(self):
        # Before the fix the CLI mistook this for controller-lock contention and
        # exited with "no state was changed" on every restart.
        self.store.change(lambda s: s.update(phase="SUSPENDING"))
        self.backend.observation = Observation("job", [], suspended=True)
        argv = ["m1.controller", "--root", str(self.root), "--namespace", "audit", "--job", "job",
                "--image", "unused", "--claim", "state", "--node", "single", "--worker-root", "/data/run"]
        with lock(self.root / "trainer.lock"), patch.object(sys, "argv", argv), \
             patch.object(controller_module, "KubernetesBackend", return_value=self.backend), \
             patch("m1.controller.time.sleep"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                controller_module.main()
        self.assertEqual(caught.exception.code, 1)
        current = self.store.read()
        self.assertEqual(current["phase"], "FAILED")
        self.assertEqual(current["failure_code"], "writer_still_active")
        self.assertEqual(current["cleanup"]["status"], "unconfirmed")
        self.assertIn("trainer.lock still held", current["cleanup"]["detail"])

    def test_repeated_failure_and_restart_do_not_extend_cleanup_budget(self):
        self.store.change(lambda s: fail(s, "first", time.time()))
        first = self.store.read()
        self.store.change(lambda s: fail(s, "later", time.time() + 10))
        self.assertEqual(self.store.read()["cleanup"], first["cleanup"])
        self.assertEqual(self.store.read()["failure"], first["failure"])
        with self.assertRaises(ValueError):
            self.store.change(lambda s: s["recovery_policy"].update(retry_seconds=9999))

    def test_backend_timeout_does_not_release_accepted_barrier(self):
        self.store.change(lambda s: s.update(phase="ACCEPTED"))
        with patch.object(self.backend, "observe", side_effect=RetryableBackendError("offline")):
            self.assertEqual(self.controller.tick(), "ACCEPTED")
        self.assertFalse(self.store.read()["pause_aborted"])
        self.assertEqual(self.controller.tick(), "SUSPENDING")
        self.assertEqual(self.backend.calls, [])

    def test_ambiguous_exit_is_unknown_not_falsely_late(self):
        self.finished()
        deadline = self.state["deadline"]
        self.backend.observation = Observation("job", [], False, True, None, False,
                                               deadline - 1, deadline + 1, deadline + 10,
                                               "process_wait_bounds")
        self.assertEqual(self.controller.tick(), "FAILING")
        current = self.store.read()
        self.assertEqual(current["failure_code"], "completion_time_unknown")
        self.assertEqual(current["completion"]["deadline_status"], "unknown")

    def completed_job_api(self, second):
        stamp = datetime.fromtimestamp(second, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        job = {"metadata": {"uid": "job", "resourceVersion": "42", "labels": {"ba-run": self.state["run_id"]}},
               "spec": {"suspend": False},
               "status": {"completionTime": stamp, "conditions": [{"type": "Complete", "status": "True"}]}}
        def run(command, **_):
            data = json.dumps(job) if "job" in command else json.dumps({"items": []})
            return subprocess.CompletedProcess(command, 0, stdout=data, stderr="")
        return run

    def test_whole_second_completion_time_is_an_interval_not_exact(self):
        # Kubernetes truncates completionTime to whole seconds: the real
        # completion lies somewhere in [t, t + 1).
        second = 1_800_000_000
        with patch("m1.backend.subprocess.run", side_effect=self.completed_job_api(second)):
            observation = self.k8s().observe(self.state)
        self.assertTrue(observation.succeeded)
        self.assertIsNone(observation.completed_at)
        self.assertEqual((observation.completion_earliest_at, observation.completion_latest_at),
                         (second, second + 1))
        for deadline, verdict in [(second + 0.6, "unknown"), (second - 0.4, "late"), (second + 1, "met")]:
            with self.subTest(deadline=deadline):
                self.assertEqual(completion_evidence(observation, deadline)["deadline_status"], verdict)

    def test_completion_in_the_deadline_second_is_not_counted_as_on_time(self):
        second = math.floor(self.state["deadline"])  # second <= deadline < second + 1
        with patch("m1.backend.subprocess.run", side_effect=self.completed_job_api(second)):
            self.assertEqual(Controller(self.store, self.k8s()).tick(), "FAILING")
        current = self.store.read()
        self.assertEqual(current["failure_code"], "completion_time_unknown")
        self.assertEqual((current["completion"]["earliest_at"], current["completion"]["latest_at"]),
                         (second, second + 1))
        self.assertIsNone(current["completion"]["completed_at"])

    def test_controller_cli_pins_startup_context_for_every_kubectl_call(self):
        calls, contexts = [], iter(["kind-a\n", "kind-b\n", "kind-b\n"])
        api = self.api(pods=[self.pod()])
        def run(command, **kwargs):
            calls.append(command)
            if command[1:] == ["config", "current-context"]:
                # A later switch of the kubeconfig default must not be followed.
                return subprocess.CompletedProcess(command, 0, stdout=next(contexts), stderr="")
            return api(command, **kwargs)
        ticks = 0
        def sleep(_):
            nonlocal ticks
            ticks += 1
            if ticks >= 3:
                raise StopLoop()
        argv = ["m1.controller", "--root", str(self.root), "--namespace", "audit", "--job", "one",
                "--image", "unused", "--claim", "state", "--node", "single", "--worker-root", "/data/run"]
        with patch("m1.backend.subprocess.run", side_effect=run), patch.object(sys, "argv", argv), \
             patch("m1.controller.time.sleep", side_effect=sleep), contextlib.redirect_stdout(io.StringIO()), \
             patch("m1.controller.os.getuid", return_value=1000), patch("m1.controller.os.getgid", return_value=1000):
            with self.assertRaises(StopLoop):
                controller_module.main()
        resolved = [c for c in calls if c[1:] == ["config", "current-context"]]
        api_calls = [c for c in calls if c[1:] != ["config", "current-context"]]
        self.assertEqual(len(resolved), 1)
        self.assertGreaterEqual(len(api_calls), 3)
        for command in api_calls:
            self.assertEqual(command[:3], ["kubectl", "--context", "kind-a"], command)
        self.assertEqual(self.store.read()["phase"], "RUNNING")


class StopLoop(BaseException):
    """Test-only stop for the endless controller CLI loop."""


class ProcessTimeTests(unittest.TestCase):
    def test_contended_poll_does_not_move_exit_lower_bound_past_real_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = ProcessBackend(Path(tmp))
            exited, release = threading.Event(), threading.Event()
            original_wait = subprocess.Popen.wait
            def delayed_wait(process, *args, **kwargs):
                code = original_wait(process, *args, **kwargs)
                exited.set()
                release.wait(timeout=5)
                return code
            try:
                with patch("m1.backend.subprocess.Popen.wait", delayed_wait):
                    backend._start("child", [sys.executable, "-c", "pass"])
                    self.assertTrue(exited.wait(timeout=5))
                    definitely_exited_by = time.time()
                    time.sleep(0.02)
                    with patch.object(backend.processes["child"], "poll", return_value=None):
                        backend.observe({})
                    release.set()
                    backend._monitors["child"].join(timeout=5)
                record = backend.exit_records["child"]
                self.assertLessEqual(record["earliest_at"], definitely_exited_by)
                self.assertIsNone(backend.observe({}).completed_at)
            finally:
                release.set()
                backend.close()

    def test_completion_interval_classification_and_validation(self):
        for earliest, latest, verdict in [(5, 9, "met"), (11, 12, "late"), (9, 11, "unknown"),
                                          (None, None, "unknown"), (None, 10, "met")]:
            with self.subTest(earliest=earliest, latest=latest):
                obs = Observation("job", succeeded=True, completion_earliest_at=earliest,
                                  completion_latest_at=latest)
                self.assertEqual(completion_evidence(obs, 10)["deadline_status"], verdict)
        for earliest, latest in [(12, 10), (float("nan"), 10), (9, float("inf"))]:
            with self.assertRaises(EvidenceInvalid):
                completion_evidence(Observation("job", completion_earliest_at=earliest,
                                                completion_latest_at=latest), 10)

    def test_real_watcher_records_upper_bound_before_delayed_controller_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend = ProcessBackend(Path(tmp))
            self.addCleanup(backend.close)
            backend._start("child", [sys.executable, "-c", "pass"])
            backend._monitors["child"].join(timeout=5)
            self.assertFalse(backend._monitors["child"].is_alive())
            exit_record = json.loads((Path(tmp) / "exit-child.json").read_text())
            time.sleep(0.08)
            observation = backend.observe({})
            self.assertTrue(observation.succeeded)
            self.assertIsNone(observation.completed_at)
            self.assertEqual(observation.completion_latest_at, exit_record["latest_at"])
            self.assertLess(observation.completion_latest_at, observation.observed_at)
            self.assertEqual(backend.observe({}).completion_latest_at, observation.completion_latest_at)

    def test_real_timely_training_survives_controller_observation_after_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root)
            state = initial(Config(steps=1), pause_at=None, pause_seconds=0, deadline=time.time() + 60)
            store.create(state)
            backend = ProcessBackend(root)
            self.addCleanup(backend.close)
            controller = Controller(store, backend)
            self.assertEqual(controller.tick(), "STARTING")
            controller.tick()  # spawn and grant; no controller polling of completion follows
            uid = store.read()["grant"]
            self.assertIsNotNone(uid)
            backend._monitors[uid].join(timeout=30)
            self.assertFalse(backend._monitors[uid].is_alive())
            self.assertEqual(backend.processes[uid].returncode, 0)
            with patch("m1.controller.time.time", return_value=state["deadline"] + 10):
                self.assertEqual(controller.tick(), "COMPLETED")
            result = store.read()
            self.assertIsNone(result["platform_completed_at"])
            self.assertEqual(result["completion"]["deadline_status"], "met")
            self.assertEqual(result["completion"]["source"], "process_wait_bounds")
            self.assertLessEqual(result["completion"]["latest_at"], state["deadline"])


class Plan(list):
    """Stands in for the checkpointed plan tensor; only tolist() is used."""
    def tolist(self):
        return list(self)


class ComparatorTests(unittest.TestCase):
    """proof.compare on synthetic run evidence; checkpoint loading is injected."""
    def run_dir(self, root, consumed):
        Store(root).create({"phase": "COMPLETED", "final": {"name": "final"}, "run_id": root.name,
                            "config": {"steps": 2, "batch_size": 2}, "attempts": [], "pause_at": None})
        with (root / "worker-a.jsonl").open("w") as stream:
            for step in (1, 2):
                positions = [2 * step - 2, 2 * step - 1]
                stream.write(json.dumps({"event": "update", "step": step, "positions": positions,
                                         "sample_ids": [consumed[p] for p in positions],
                                         "loss": 0.5, "lr": 0.01}) + "\n")

    def test_consumed_sample_ids_must_match_the_checkpointed_plan(self):
        # Positions follow from the step counter, so they cannot catch this:
        # both runs consumed the same samples, but not the ones the plan names.
        payload = {"plan": Plan([7, 3, 5, 1])}
        for consumed, matches in (([7, 3, 5, 1], True), ([7, 3, 5, 2], False)):
            with self.subTest(consumed=consumed), tempfile.TemporaryDirectory() as tmp:
                reference, resumed = Path(tmp) / "reference", Path(tmp) / "resumed"
                self.run_dir(reference, consumed)
                self.run_dir(resumed, consumed)
                with patch("m1.proof.checkpoint.load", return_value=payload):
                    if matches:
                        self.assertTrue(compare(reference, resumed)["updates_exact"])
                    else:
                        with self.assertRaisesRegex(AssertionError, "checkpointed data plan"):
                            compare(reference, resumed)


if __name__ == "__main__":
    unittest.main()
