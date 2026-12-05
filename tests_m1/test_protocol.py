import copy
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from m1.backend import Observation, KubernetesBackend
from m1.controller import Controller
from m1.protocol import initial, ready, accept, expire_ready, fail, transition
from m1.storage import Store, lock
from m1.training import Config, Trainer


class FakeBackend:
    def __init__(self):
        self.observation = Observation("job", ["pod"])
        self.calls = []
    def observe(self, _):
        return self.observation
    def run(self, _):
        self.calls.append("run")
    def suspend(self, _):
        self.calls.append("suspend")


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(self.tmp.name)
        self.state = initial(Config(), pause_at=8, pause_seconds=0.1, deadline=time.time() + 60)
        self.state.update(phase="REQUESTED", grant="pod", epoch=1, job_uid="job")
        self.store.create(self.state)
        self.backend = FakeBackend()
        self.controller = Controller(self.store, self.backend)

    def publish_ready(self, state):
        ready(state, uid="pod", epoch=1, request_id=state["request_id"],
              reference={"name": "cp", "manifest_sha256": "x"}, step=8, now=time.time(), timeout=2)

    def test_wrong_ack_identity_never_changes_state(self):
        for fields in ({"uid": "old"}, {"epoch": 0}, {"request_id": "old"}, {"step": 9}):
            state = copy.deepcopy(self.state)
            args = dict(uid="pod", epoch=1, request_id=state["request_id"],
                        reference={}, step=8, now=time.time())
            args.update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ready(state, **args)
            self.assertEqual(state, self.state)

    def test_ready_expiry_aborts_only_before_acceptance(self):
        self.publish_ready(self.state)
        self.assertTrue(expire_ready(self.state, now=self.state["ready_expires"]))
        self.assertEqual(self.state["phase"], "RUNNING")
        self.assertTrue(self.state["pause_aborted"])

    def test_accepted_barrier_has_no_local_timeout(self):
        self.publish_ready(self.state)
        self.assertTrue(accept(self.state, now=time.time()))
        self.assertFalse(expire_ready(self.state, now=time.time() + 9999))
        self.assertEqual(self.state["phase"], "ACCEPTED")
        self.assertFalse(accept(self.state, now=time.time()))

    def test_expired_ready_cannot_be_accepted(self):
        self.publish_ready(self.state)
        self.assertFalse(accept(self.state, now=self.state["ready_expires"]))

    def test_no_suspend_before_ready_and_acceptance(self):
        self.controller.tick()
        self.assertEqual(self.backend.calls, [])

    def test_intent_is_persisted_before_suspend_side_effect(self):
        self.store.change(lambda s: transition(s, "ACCEPTED", time.time()))
        self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "SUSPENDING")
        self.assertEqual(self.backend.calls, [])
        Controller(Store(self.tmp.name), self.backend).tick()
        self.assertEqual(self.backend.calls, ["suspend"])

    def test_no_resume_until_previous_attempt_is_gone(self):
        self.store.change(lambda s: transition(s, "SUSPENDING", time.time()))
        self.backend.observation.suspended = True
        self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "SUSPENDING")
        self.backend.observation.active = []
        self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "SUSPENDED")
        self.assertNotIn("run", self.backend.calls)

    def test_duplicate_or_replaced_pod_fails_closed(self):
        for active in (["pod", "extra"], ["replacement"], []):
            with self.subTest(active=active):
                with tempfile.TemporaryDirectory() as tmp:
                    store = Store(tmp)
                    store.create(self.state)
                    self.backend.observation.active = active
                    Controller(store, self.backend).tick()
                    self.assertEqual(store.read()["phase"], "FAILING")

    def test_failure_intent_wins_over_late_success(self):
        self.store.change(lambda s: fail(s, "deadline stop", time.time()))
        self.backend.observation.succeeded = True
        self.backend.observation.completed_at = time.time() - 1
        self.backend.observation.active = []
        self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "FAILED")
        before = self.store.read()
        self.controller.tick()
        self.assertEqual(self.store.read(), before)
        self.assertNotIn("run", self.backend.calls)

    def test_delayed_observation_of_timely_completion(self):
        trainer = Trainer(Config())
        for _ in range(32):
            trainer.update()
        valid_final = trainer.snapshot()
        self.store.change(lambda s: s.update(final={"name": "final"}))
        self.backend.observation.succeeded = True
        self.backend.observation.completed_at = self.state["deadline"] - 1
        with patch("m1.controller.time.time", return_value=self.state["deadline"] + 1), \
             patch("m1.controller.checkpoint.load", return_value=valid_final):
            self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "COMPLETED")

    def test_completion_after_aborted_pause_is_not_plain_completed(self):
        # Expired Ready: training finished and validated, but the pause never
        # happened. Only the outcome logic is under test here.
        for aborted, outcome in ((True, "completed_pause_aborted"), (False, "completed")):
            with self.subTest(aborted=aborted), tempfile.TemporaryDirectory() as tmp:
                store = Store(tmp)
                store.create(self.state)
                store.change(lambda s: s.update(phase="RUNNING", final={"name": "final"},
                                                pause_aborted=aborted, pause_count=int(not aborted)))
                self.backend.observation = Observation("job", [], succeeded=True,
                                                       completed_at=self.state["deadline"] - 1)
                with patch("m1.controller.checkpoint.load", return_value={}), \
                     patch("m1.controller.validate_state"):
                    self.assertEqual(Controller(store, self.backend).tick(), "COMPLETED")
                self.assertEqual(store.read()["outcome"], outcome)
                self.assertEqual(store.read()["pause_aborted"], aborted)

    def test_deadline_is_not_reset_by_resume(self):
        self.store.change(lambda s: transition(s, "RESUMING", time.time()))
        with patch("m1.controller.time.time", return_value=self.state["deadline"] + 1):
            self.controller.tick()
        self.assertEqual(self.store.read()["phase"], "FAILING")
        self.assertEqual(self.store.read()["deadline"], self.state["deadline"])
        self.assertNotIn("run", self.backend.calls)

    def test_api_failure_never_means_pod_disappeared(self):
        with patch.object(self.backend, "observe", side_effect=RuntimeError("API unavailable")):
            with self.assertRaises(RuntimeError):
                self.controller.tick()
        self.assertEqual(self.store.read(), self.state)
        self.assertEqual(self.backend.calls, [])

    def test_second_controller_cannot_enter_reconciliation(self):
        with lock(Path(self.tmp.name) / "controller.lock"):
            with self.assertRaises(BlockingIOError):
                self.controller.tick()

    def test_contract_epoch_failure_and_terminal_record_are_immutable(self):
        for edit in (lambda s: s.update(deadline=s["deadline"]+1),
                     lambda s: s.update(epoch=0), lambda s: s["config"].update(steps=99)):
            with self.assertRaises(ValueError):
                self.store.change(edit)
            self.assertEqual(self.store.read(), self.state)
        self.store.change(lambda s: fail(s, "failure", time.time()))
        with self.assertRaises(ValueError):
            self.store.change(lambda s: s.update(failure=None))
        self.store.change(lambda s: transition(s, "FAILED", time.time()))
        with self.assertRaises(ValueError):
            self.store.change(lambda s: s.update(grant="new"))


class ManifestTests(unittest.TestCase):
    def test_job_template_safety_contract(self):
        state = initial(Config(), pause_at=8, pause_seconds=1, deadline=time.time()+60)
        backend = KubernetesBackend(namespace="pilot", job_name="one", image="test:one",
                                    claim="state", node="single", worker_root="/data/run")
        manifest = backend.manifest(state)
        spec = manifest["spec"]
        pod = spec["template"]["spec"]
        self.assertEqual(spec["parallelism"], 1)
        self.assertEqual(spec["backoffLimit"], 0)
        self.assertEqual(pod["restartPolicy"], "Never")
        self.assertFalse(pod["automountServiceAccountToken"])
        self.assertEqual(pod["nodeSelector"]["kubernetes.io/hostname"], "single")
        self.assertEqual(pod["volumes"][0]["persistentVolumeClaim"]["claimName"], "state")
        self.assertNotIn("activeDeadlineSeconds", spec)
        self.assertNotIn("ttlSecondsAfterFinished", spec)

    def test_suspend_patch_has_uid_and_version_preconditions(self):
        state = initial(Config(), pause_at=8, pause_seconds=1, deadline=time.time()+60)
        backend = KubernetesBackend(namespace="pilot", job_name="one", image="test:one",
                                    claim="state", node="single", worker_root="/data/run")
        job = {"metadata": {"uid": "job", "resourceVersion": "42"}, "spec": {"suspend": False}}
        with patch.object(backend, "job", return_value=job), patch.object(backend, "kubectl") as call:
            backend.suspend(state)
            import json
            patch_data = json.loads(call.call_args.args[-1])
            self.assertEqual([p["path"] for p in patch_data[:2]], ["/metadata/uid", "/metadata/resourceVersion"])
            self.assertTrue(patch_data[2]["value"])

    def test_pinned_context_is_passed_to_every_kubectl_call(self):
        backend = KubernetesBackend(namespace="pilot", job_name="one", image="test:one", claim="state",
                                    node="single", worker_root="/data/run", context="kind-ba-m1")
        result = subprocess.CompletedProcess([], 0, "{}", "")
        with patch("m1.backend.subprocess.run", return_value=result) as run:
            backend.kubectl("get", "pods")
            backend.kubectl("patch", "job", "one", "--type=json", "-p", "[]")
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:3], ["kubectl", "--context", "kind-ba-m1"])
            self.assertFalse(call.kwargs.get("shell", False))
        for invalid in ("", "-n", "two words", 4):
            with self.subTest(context=invalid), self.assertRaises(ValueError):
                KubernetesBackend(namespace="pilot", job_name="one", image="test:one", claim="state",
                                  node="single", worker_root="/data/run", context=invalid)
