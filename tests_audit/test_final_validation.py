"""Independent acceptance tests: real checkpoint files, injected platform success.

The four rejecting assertions deliberately fail on the submitted unmodified code.
No Kubernetes or GPU execution is claimed. The valid control case should pass.
"""
from pathlib import Path
import copy
import tempfile
import time
import unittest
from m1 import checkpoint
from m1.backend import Observation
from m1.controller import Controller
from m1.protocol import initial
from m1.storage import Store
from m1.training import Config, Trainer


class SuccessfulPlatform:
    def __init__(self, completed_at):
        self.completed_at = completed_at

    def observe(self, _state):
        return Observation("job", [], False, True, self.completed_at)

    def run(self, _state):
        raise AssertionError("Unexpected new run")

    def suspend(self, _state):
        pass


class FinalValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = Config(steps=1)
        self.state = initial(self.config, pause_at=None, pause_seconds=0,
                             deadline=time.time() + 60)
        self.state.update(phase="RUNNING", grant="pod", epoch=1, job_uid="job")
        self.store = Store(self.root)
        self.store.create(self.state)
        self.expected_trainer = Trainer(self.config)
        self.expected_trainer.update()
        self.controller = Controller(self.store, SuccessfulPlatform(time.time()))

    def publish(self, payload):
        reference = checkpoint.save(self.root, "final", self.state["run_id"], payload)
        # Check that this is NOT a corrupt-file/hash experiment.
        loaded = checkpoint.load(self.root, reference, self.state["run_id"])
        self.assertEqual(loaded["step"], self.config.steps)
        self.store.change(lambda s: s.update(final=reference))
        return self.controller.tick()

    def assert_rejected(self, payload):
        with self.assertRaises(ValueError):
            self.expected_trainer.validate(payload)
        phase = self.publish(payload)
        self.assertNotEqual(phase, "COMPLETED",
                            "invalid final checkpoint was accepted as COMPLETED")
        self.assertEqual(self.store.read().get("failure_code"), "evidence_invalid")

    def test_valid_final_remains_accepted(self):
        self.assertEqual(self.publish(self.expected_trainer.snapshot()), "COMPLETED")

    def test_different_seed_contract_is_rejected(self):
        other = Trainer(Config(steps=1, seed=self.config.seed + 1))
        other.update()
        self.assert_rejected(other.snapshot())

    def test_missing_optimizer_is_rejected(self):
        payload = self.expected_trainer.snapshot()
        del payload["optimizer"]
        self.assert_rejected(payload)

    def test_different_code_identity_is_rejected(self):
        payload = self.expected_trainer.snapshot()
        payload["contract"]["code"] = "0" * 64
        self.assert_rejected(payload)

    def test_nonfinite_model_is_rejected(self):
        payload = self.expected_trainer.snapshot()
        payload["model"]["0.weight"][0, 0] = float("nan")
        self.assert_rejected(payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
