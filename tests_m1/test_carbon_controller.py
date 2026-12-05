"""Forecast pause intent, checkpoint barrier, fixed resume and real CPU processes."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from m1.backend import Observation, ProcessBackend
from m1.controller import Controller
from m1.proof import compare
from m1.protocol import initial, ready, transition
from m1.storage import Store
from m1.training import Config, Trainer
from m1.worker import work
from tests_prognose.test_carbon import policy


class Backend:
    def __init__(self):
        self.observation = Observation("job", ["pod"])
        self.calls = []

    def observe(self, _):
        return self.observation

    def suspend(self, _):
        self.calls.append("suspend")


class CarbonControllerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(tmp.name)
        self.now = time.time()
        state = initial(Config(), pause_at=None, pause_seconds=0, deadline=self.now + 1000,
                        carbon_policy=asdict(policy(tmp.name, slot_seconds=60, step_seconds=1)))
        state.update(phase="RUNNING", grant="pod", epoch=1, job_uid="job",
                     progress={"step": 7, "at": self.now})
        self.store.create(state)
        self.backend = Backend()

    def request(self):
        decision = {"action": "pause", "resume_at": self.now + 120, "at": self.now}
        with patch("m1.controller.plan", return_value=decision):
            self.assertEqual(Controller(self.store, self.backend).tick(), "REQUESTED")
        return decision

    def publish(self):
        state = self.store.read()
        self.store.change(lambda s: ready(s, uid="pod", epoch=1, request_id=state["request_id"],
                                         reference={"name": "checkpoint"}, step=7, now=time.time()))

    def test_pause_intent_precedes_every_platform_side_effect(self):
        decision = self.request()
        self.assertEqual(self.store.read()["carbon_pause"], decision)
        self.assertEqual(self.backend.calls, [])
        self.publish()
        with patch.object(Controller, "_load", return_value={"step": 7}), patch.object(Controller, "_validate"):
            self.assertEqual(Controller(self.store, self.backend).tick(), "ACCEPTED")
        self.assertEqual(self.backend.calls, [])
        self.assertEqual(Controller(self.store, self.backend).tick(), "SUSPENDING")
        self.assertEqual(self.backend.calls, [])
        self.backend.observation.active = []
        self.backend.observation.suspended = True
        with patch("m1.controller.time.time", return_value=self.now + 20):
            self.assertEqual(Controller(self.store, self.backend).tick(), "SUSPENDED")
        self.assertEqual(self.backend.calls, ["suspend"])
        self.assertEqual(self.store.read()["resume_at"], self.now + 120)
        with patch("m1.controller.time.time", return_value=self.now + 119):
            self.assertEqual(Controller(self.store, self.backend).tick(), "SUSPENDED")
        with patch("m1.controller.time.time", return_value=self.now + 120):
            self.assertEqual(Controller(self.store, self.backend).tick(), "RESUMING")

    def test_expired_plan_is_aborted_before_acceptance(self):
        self.request()
        self.publish()
        with patch("m1.controller.time.time", return_value=self.now + 120), \
             patch.object(Controller, "_load", return_value={"step": 7}), patch.object(Controller, "_validate"):
            self.assertEqual(Controller(self.store, self.backend).tick(), "RUNNING")
        self.assertTrue(self.store.read()["pause_aborted"])
        self.assertEqual(self.backend.calls, [])

    def test_acknowledged_checkpoint_step_is_checked(self):
        self.request()
        self.publish()
        with patch.object(Controller, "_load", return_value={"step": 8}), patch.object(Controller, "_validate"):
            self.assertEqual(Controller(self.store, self.backend).tick(), "FAILING")
        self.assertEqual(self.store.read()["failure_code"], "evidence_invalid")

    def test_unavailable_forecast_is_logged_and_does_not_fail_training(self):
        self.assertEqual(Controller(self.store, self.backend).tick(), "RUNNING")
        state = self.store.read()
        self.assertIsNone(state["failure"])
        self.assertEqual(state["carbon_decisions"][0]["reason"], "forecast_unavailable")
        with patch("m1.controller.plan", side_effect=AssertionError("must wait until next slot")):
            Controller(self.store, self.backend).tick()

    def test_used_or_aborted_pause_is_not_planned_again(self):
        for field in ("pause_count", "pause_aborted"):
            self.store.change(lambda s: s.update({field: 1}))
            with patch("m1.controller.plan", side_effect=AssertionError("pause budget exhausted")):
                self.assertEqual(Controller(self.store, self.backend).tick(), "RUNNING")

    def test_initial_start_is_fixed_across_controller_restart(self):
        self.store.change(lambda s: s.update(phase="NEW"))
        with patch("m1.controller.plan", return_value={"action": "wait", "resume_at": self.now + 120}):
            self.assertEqual(Controller(self.store, self.backend).tick(), "NEW")
        self.assertEqual(self.store.read()["carbon_next_check"], self.now + 180)
        with patch("m1.controller.plan", side_effect=AssertionError("start must remain committed")), \
             patch("m1.controller.time.time", return_value=self.now + 120):
            self.assertEqual(Controller(self.store, self.backend).tick(), "STARTING")

    def test_policy_and_committed_plan_cannot_change(self):
        self.request()
        for edit in (lambda s: s["carbon_policy"].update(work_kwh=100),
                     lambda s: s["carbon_pause"].update(resume_at=self.now + 900)):
            with self.assertRaises(ValueError):
                self.store.change(edit)

    def test_request_during_final_update_completes_without_spurious_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            state = initial(Config(steps=3), pause_at=None, pause_seconds=0, deadline=time.time() + 30,
                            carbon_policy=asdict(policy(tmp)))
            state.update(phase="STARTING", grant="pod", epoch=1)
            store.create(state)
            update = Trainer.update
            def request_on_last(trainer):
                result = update(trainer)
                if trainer.step == trainer.config.steps:
                    store.change(lambda s: transition(s, "REQUESTED", time.time()))
                return result
            with patch.object(Trainer, "update", request_on_last):
                work(Path(tmp), "pod")
            self.assertIsNotNone(store.read()["final"])
            self.assertTrue(store.read()["pause_aborted"])
            self.assertEqual(store.read()["phase"], "RUNNING")

    def test_real_worker_processes_resume_bit_identically_after_dynamic_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "reference", Path(tmp) / "forecast"]
            for index, root in enumerate(roots):
                store = Store(root)
                store.create(initial(Config(steps=128), pause_at=None, pause_seconds=0,
                                     deadline=time.time() + 40,
                                     carbon_policy=asdict(policy(str(root), step_seconds=.001)) if index else None))
                backend = ProcessBackend(root)
                forced = False
                def decision(*_, starting=False, **kwargs):
                    return {"action": "run" if starting else "pause", "resume_at": time.time() + (0 if starting else .5)}
                try:
                    with patch("m1.controller.plan", side_effect=decision):
                        until = time.monotonic() + 45
                        while time.monotonic() < until:
                            phase = Controller(store, backend).tick()
                            if index and phase == "RUNNING" and not forced:
                                store.change(lambda s: s.update(carbon_next_check=0))
                                forced = True
                            if phase in ("COMPLETED", "FAILED"):
                                break
                            time.sleep(.005)
                        self.assertEqual(store.read()["phase"], "COMPLETED", store.read().get("failure"))
                finally:
                    backend.close()
            result = compare(*roots)
            self.assertTrue(result["state_exact"])
            self.assertTrue(result["updates_exact"])
            self.assertIsNotNone(result["pause_at"])
            self.assertEqual(len(result["attempts"]), 2)
