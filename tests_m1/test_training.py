import copy
from pathlib import Path
import tempfile
import unittest
import torch
from m1 import checkpoint
from m1.training import Config, Trainer, equal


class TrainingTests(unittest.TestCase):
    def test_every_safe_boundary_0_through_32_resumes_exactly(self):
        ref = Trainer(Config())
        expected_updates = [ref.update() for _ in range(32)]
        expected = ref.snapshot()
        for boundary in range(33):
            with self.subTest(boundary=boundary):
                prefix = Trainer(Config())
                prefix_updates = [prefix.update() for _ in range(boundary)]
                state = prefix.snapshot()
                resumed = Trainer(Config())
                resumed.restore(state)
                suffix = [resumed.update() for _ in range(32 - boundary)]
                self.assertEqual(prefix_updates + suffix, expected_updates)
                self.assertTrue(equal(expected, resumed.snapshot()))

    def test_restore_does_not_alias_checkpoint(self):
        trainer = Trainer(Config())
        trainer.update()
        saved = trainer.snapshot()
        backup = copy.deepcopy(saved)
        trainer.restore(saved)
        trainer.update()
        self.assertTrue(equal(saved, backup))

    def test_invalid_states_rejected_before_update_or_state_mutation(self):
        trainer = Trainer(Config())
        for _ in range(8):
            trainer.update()
        valid = trainer.snapshot()
        cases = {
            "adam_negative_second_moment": lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1),
            "batchnorm_negative_variance": lambda s: s["model"]["1.running_var"].fill_(-1),
            "optimizer_beta_changed": lambda s: s["optimizer"]["param_groups"][0].update(betas=(0.1, 0.2)),
            "scheduler_step_size_changed": lambda s: s["scheduler"].update(step_size=9),
            "lr_history_changed": lambda s: s["optimizer"]["param_groups"][0].update(lr=0.01),
            "scheduler_counter_changed": lambda s: s["scheduler"].update(_step_count=999),
            "wrong_cursor": lambda s: s.update(cursor=0),
            "wrong_step": lambda s: s.update(step=-1),
            "bool_step": lambda s: s.update(step=True),
            "model_nan": lambda s: s["model"]["0.weight"].fill_(float("nan")),
            "wrong_rng": lambda s: s.update(torch_rng=torch.tensor([1])),
            "different_data_order": lambda s: s["plan"].fill_(0),
            "wrong_code": lambda s: s["contract"].update(code="different"),
            "wrong_environment": lambda s: s["contract"]["environment"].update(torch="different"),
            "wrong_config": lambda s: s["contract"]["config"].update(seed=42),
            "missing_optimizer": lambda s: s["optimizer"]["state"].clear(),
            "adam_counter": lambda s: s["optimizer"]["state"][0]["step"].fill_(1),
            "bn_counter": lambda s: s["model"]["1.num_batches_tracked"].fill_(1),
            "amsgrad_maximum": lambda s: s["optimizer"]["state"][0]["max_exp_avg_sq"].zero_(),
            "extra_key": lambda s: s.update(unknown=1),
            "cuda_rng_on_cpu": lambda s: s.update(cuda_rng=[torch.tensor([1])]),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                bad = copy.deepcopy(valid)
                mutate(bad)
                target = Trainer(Config())
                before = target.snapshot()
                with self.assertRaises((ValueError, RuntimeError, TypeError)):
                    target.restore(bad)
                self.assertTrue(equal(before, target.snapshot()))

    def test_configuration_validation(self):
        for values in ({"steps": 0}, {"steps": True}, {"seed": -1}, {"batch_size": 1}, {"device": "auto"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config(**values)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trainer = Trainer(Config())
        self.trainer.update()
        self.state = self.trainer.snapshot()
        self.ref = checkpoint.save(self.root, "one", "run", self.state)

    def test_manifest_round_trip(self):
        restored = checkpoint.load(self.root, self.ref, "run")
        self.assertTrue(equal(self.state, restored))
        self.trainer.validate(restored)

    def test_payload_corruption(self):
        file = self.root / "checkpoints/one/state.pt"
        data = bytearray(file.read_bytes())
        data[len(data) // 2] ^= 1
        file.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "digest"):
            checkpoint.load(self.root, self.ref, "run")

    def test_payload_truncation(self):
        (self.root / "checkpoints/one/state.pt").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "length"):
            checkpoint.load(self.root, self.ref, "run")

    def test_manifest_corruption(self):
        (self.root / "checkpoints/one/manifest.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            checkpoint.load(self.root, self.ref, "run")

    def test_payload_without_manifest_is_not_checkpoint(self):
        (self.root / "checkpoints/one/manifest.json").unlink()
        with self.assertRaises(FileNotFoundError):
            checkpoint.load(self.root, self.ref, "run")

    def test_wrong_run_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity"):
            checkpoint.load(self.root, self.ref, "other-run")

    def test_checkpoint_cannot_be_overwritten(self):
        with self.assertRaises(FileExistsError):
            checkpoint.save(self.root, "one", "run", self.state)

    def test_path_traversal_rejected(self):
        for name in ("../one", "/tmp/one", "one/state.pt", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                checkpoint.load(self.root, {**self.ref, "name": name}, "run")

    def test_payload_symlink_rejected(self):
        file = self.root / "checkpoints/one/state.pt"
        file.rename(file.with_name("old.pt"))
        file.symlink_to("old.pt")
        with self.assertRaisesRegex(ValueError, "symlink"):
            checkpoint.load(self.root, self.ref, "run")
