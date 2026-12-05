"""F5 boundary tests, including no-GPU validation and producer-side rejection."""
import contextlib
import copy
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from m1 import checkpoint
from m1.backend import Observation
from m1.controller import Controller
from m1.protocol import initial
from m1.storage import Store, atomic_json, canonical
from m1.training import Config, Trainer, equal, environment
from m1.validation import make_contract, require_run_contract, validate_state
from m1.worker import work, publish_validated


class Success:
    def __init__(self):
        self.calls = []
    def observe(self, state):
        return Observation("job", [], succeeded=True, completed_at=state["deadline"] - 1)
    def run(self, state):
        self.calls.append("run")
        raise AssertionError("invalid evidence must never trigger another run")
    def suspend(self, state):
        self.calls.append("suspend")


class FinalSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = Config(steps=8)
        self.run = initial(self.config, pause_at=None, pause_seconds=0, deadline=time.time() + 90)
        self.run.update(phase="RUNNING", job_uid="job", grant="pod", epoch=1)
        self.trainer = Trainer(self.config)
        for _ in range(self.config.steps):
            self.trainer.update()
        self.valid = self.trainer.snapshot()
        self.backend = Success()

    def evaluate(self, payload, *, run=None, folder="case"):
        store = Store(self.root / folder)
        store.create(self.run if run is None else run)
        ref = checkpoint.save(store.root, "final", store.read()["run_id"], payload)
        # Every negative test uses intact, correctly hashed published data.
        checkpoint.load(store.root, ref, store.read()["run_id"])
        store.change(lambda value: value.update(final=ref))
        ctl = Controller(store, self.backend)
        ctl.tick()
        return store, ctl

    def rejected_mutations(self, mutations):
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                payload = copy.deepcopy(self.valid)
                mutation(payload)
                store, ctl = self.evaluate(payload, folder=name)
                self.assertEqual(store.read()["failure_code"], "evidence_invalid")
                self.assertNotEqual(store.read()["phase"], "COMPLETED")
                self.assertNotIn("run", self.backend.calls)
                failure = store.read()["failure"]
                ctl.tick()
                self.assertEqual(store.read()["phase"], "FAILED")
                self.assertEqual(store.read()["failure"], failure)
                before = store.read()
                ctl.tick()
                self.assertEqual(before, store.read())

    def test_rejects_all_missing_top_level_state_components(self):
        names = set(self.valid) - {"contract", "step"}  # save() requires these two
        self.rejected_mutations({name: lambda s, key=name: s.pop(key) for name in names})

    def test_rejects_step_cursor_and_plan_mismatch(self):
        self.rejected_mutations({
            "cursor": lambda s: s.update(cursor=0),
            "step": lambda s: s.update(step=7),
            "bool_step": lambda s: s.update(step=True),
            "data_plan": lambda s: s["plan"].zero_(),
            "plan_dtype": lambda s: s.update(plan=s["plan"].to(torch.float32)),
        })

    def test_rejects_optimizer_invariants_at_completion(self):
        self.rejected_mutations({
            "negative_second_moment": lambda s: s["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1),
            "nan_moment": lambda s: s["optimizer"]["state"][0]["exp_avg"].fill_(float("nan")),
            "wrong_lr": lambda s: s["optimizer"]["param_groups"][0].update(lr=0.01),
            "wrong_betas": lambda s: s["optimizer"]["param_groups"][0].update(betas=(0.1, 0.2)),
            "wrong_counter": lambda s: s["optimizer"]["state"][0]["step"].fill_(1),
            "missing_slot": lambda s: s["optimizer"]["state"].pop(0),
            "bad_slot_type": lambda s: s["optimizer"]["state"].update({0: None}),
            "amsgrad": lambda s: s["optimizer"]["state"][0]["max_exp_avg_sq"].zero_(),
        })

    def test_rejects_model_and_batchnorm_invariants_at_completion(self):
        self.rejected_mutations({
            "negative_variance": lambda s: s["model"]["1.running_var"].fill_(-1),
            "infinite_weight": lambda s: s["model"]["0.weight"].fill_(float("inf")),
            "model_shape": lambda s: s["model"].update({"0.weight": torch.ones(1)}),
            "model_dtype": lambda s: s["model"].update({"0.weight": s["model"]["0.weight"].double()}),
            "bn_counter": lambda s: s["model"]["1.num_batches_tracked"].fill_(0),
            "model_key": lambda s: s["model"].pop("0.bias"),
        })

    def test_rejects_scheduler_and_runtime_mismatches(self):
        self.rejected_mutations({
            "scheduler_count": lambda s: s["scheduler"].update(_step_count=1),
            "scheduler_config": lambda s: s["scheduler"].update(gamma=0.9),
            "runtime_torch": lambda s: s["contract"]["environment"].update(torch="0.0"),
            "runtime_python": lambda s: s["contract"]["environment"].update(python="0.0"),
            "runtime_threads": lambda s: s["contract"]["environment"].update(threads=2),
            "runtime_extra": lambda s: s["contract"]["environment"].update(unknown=True),
            "unknown_top_key": lambda s: s.update(unknown=True),
        })

    def test_rejects_malformed_rng_at_completion(self):
        self.rejected_mutations({
            "torch_rng": lambda s: s.update(torch_rng=torch.tensor([1], dtype=torch.uint8)),
            "rng_seed": lambda s: s.update(torch_rng=torch.Generator().manual_seed(123).get_state()),
            "python_rng": lambda s: s.update(python_rng=None),
            "python_gauss": lambda s: s.update(python_rng=(*s["python_rng"][:2], float("nan"))),
            "cuda_on_cpu": lambda s: s.update(cuda_rng=[torch.zeros(16, dtype=torch.uint8)]),
        })

    def test_exact_valid_final_and_validation_receipt(self):
        store, _ = self.evaluate(self.valid)
        self.assertEqual(store.read()["phase"], "COMPLETED")
        self.assertEqual(store.read()["validation"]["checkpoint"], store.read()["final"])
        self.assertEqual(store.read()["validation"]["validator"], "m1-state-v2")

    def test_expected_contract_is_immutable_deeply_and_cannot_be_removed(self):
        for key in ("config", "code", "environment", "remove"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                store = Store(tmp)
                store.create(self.run)
                def change(current):
                    if key == "remove":
                        del current["expected_contract"]
                    elif key == "config":
                        current["expected_contract"][key]["seed"] += 1
                    elif key == "code":
                        current["expected_contract"][key] = "0" * 64
                    else:
                        current["expected_contract"][key]["threads"] = 2
                with self.assertRaises(ValueError):
                    store.change(change)
                self.assertEqual(store.read(), self.run)

    def test_predeclared_runtime_profile_is_copied(self):
        profile = environment(self.config)
        contract = make_contract(self.config, expected_environment=profile)
        profile["threads"] = 999
        self.assertEqual(contract["environment"]["threads"], 1)

    def test_legacy_run_without_expected_contract_is_rejected_not_inferred(self):
        run = copy.deepcopy(self.run)
        del run["expected_contract"]
        store, _ = self.evaluate(self.valid, run=run)
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")
        self.assertNotIn("expected_contract", store.read())
        self.assertNotIn("run", self.backend.calls)

    def test_legacy_run_is_not_dispatched(self):
        run = copy.deepcopy(self.run)
        del run["expected_contract"]
        run["phase"] = "STARTING"
        store = Store(self.root)
        store.create(run)
        Controller(store, self.backend).tick()
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")
        self.assertEqual(self.backend.calls, [])

    def test_changed_deployed_code_is_not_inferred_from_checkpoint(self):
        run = copy.deepcopy(self.run)
        run["expected_contract"]["code"] = "1" * 64
        store, _ = self.evaluate(self.valid, run=run)
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")
        self.assertEqual(store.read()["expected_contract"]["code"], "1" * 64)

    def test_validation_does_not_change_rng_settings_or_input(self):
        before_py, before_torch = random.getstate(), torch.get_rng_state().clone()
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        saved = copy.deepcopy(self.valid)
        validate_state(self.valid, self.config, self.run["expected_contract"], require_final=True)
        self.assertEqual(random.getstate(), before_py)
        self.assertTrue(torch.equal(before_torch, torch.get_rng_state()))
        self.assertEqual(threads, torch.get_num_threads())
        self.assertEqual(deterministic, torch.are_deterministic_algorithms_enabled())
        self.assertTrue(equal(saved, self.valid))

    def test_controller_does_not_accept_reference_changed_during_validation(self):
        store = Store(self.root)
        store.create(self.run)
        good = checkpoint.save(self.root, "good", self.run["run_id"], self.valid)
        bad = copy.deepcopy(self.valid)
        bad["cursor"] = 0
        invalid = checkpoint.save(self.root, "bad", self.run["run_id"], bad)
        store.change(lambda s: s.update(final=good))
        ctl = Controller(store, self.backend)
        def concurrent_change(*args, **kwargs):
            validate_state(*args, **kwargs)
            store.change(lambda s: s.update(final=invalid))
        with patch("m1.controller.validate_state", side_effect=concurrent_change):
            ctl.tick()
        self.assertNotEqual(store.read()["phase"], "COMPLETED")
        ctl.tick()
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")

    def test_worker_rejects_invalid_final_before_save(self):
        store = Store(self.root)
        store.create(self.run)
        self.trainer.model[0].weight.data[0, 0] = float("nan")
        with patch("m1.worker.checkpoint.save") as save, self.assertRaises(ValueError):
            publish_validated(store, self.trainer, "pod", 1, "final-pod", self.run["run_id"],
                              self.run["expected_contract"], final=True)
        save.assert_not_called()
        self.assertIsNone(store.read()["final"])
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")
        self.assertFalse((self.root / "checkpoints").exists())

    def test_actual_worker_entrypoint_rejects_final_nan_before_publication(self):
        config = Config(steps=1)
        run = initial(config, pause_at=None, pause_seconds=0, deadline=time.time() + 90)
        run.update(phase="STARTING", grant="pod", epoch=1)
        store = Store(self.root)
        store.create(run)
        original = Trainer.update
        def invalid_end(trainer):
            event = original(trainer)
            trainer.model[0].weight.data[0, 0] = float("nan")
            return event
        with patch.object(Trainer, "update", invalid_end), self.assertRaises(ValueError):
            work(self.root, "pod")
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")
        self.assertIsNone(store.read()["final"])
        self.assertFalse((self.root / "checkpoints").exists())

    def test_worker_publishes_valid_final_then_controller_accepts(self):
        config = Config(steps=1)
        run = initial(config, pause_at=None, pause_seconds=0, deadline=time.time() + 90)
        run.update(phase="STARTING", grant="pod", epoch=1, job_uid="job")
        store = Store(self.root)
        store.create(run)
        work(self.root, "pod")
        self.assertIsNotNone(store.read()["final"])
        self.assertEqual(Controller(store, self.backend).tick(), "COMPLETED")

    def test_pause_checkpoint_uses_same_semantic_validation(self):
        run = copy.deepcopy(self.run)
        run.update(phase="READY", pause_at=8, request_id="request", ready_expires=time.time()+30,
                   ack={"uid":"pod", "epoch":1, "step":8, "request_id":"request"})
        store = Store(self.root)
        store.create(run)
        invalid = copy.deepcopy(self.valid)
        invalid["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1)
        ref = checkpoint.save(self.root, "pause", run["run_id"], invalid)
        store.change(lambda s: s.update(checkpoint=ref))
        self.backend.observe = lambda s: Observation("job", ["pod"])
        Controller(store, self.backend).tick()
        self.assertEqual(store.read()["failure_code"], "evidence_invalid")
        self.assertNotEqual(store.read()["phase"], "ACCEPTED")

    def test_cpu_controller_validates_cuda_profile_without_cuda_or_trainer(self):
        # Synthetic contract/RNG fixture only. NOT an executed GPU training state.
        config, run, payload = self.cuda_fixture()
        with self.no_cuda():
            validate_state(payload, config, run["expected_contract"], require_final=True)
            store, _ = self.evaluate(payload, run=run)
            self.assertEqual(store.read()["phase"], "COMPLETED")

    def test_cuda_rng_layout_checks_are_gpu_independent(self):
        config, run, valid = self.cuda_fixture()
        mutations = {
            "missing": lambda s: s.update(cuda_rng=[]),
            "legacy": lambda s: s.update(cuda_rng=[torch.zeros(8, dtype=torch.uint8)]),
            "wrongdtype": lambda s: s.update(cuda_rng=[torch.zeros(16, dtype=torch.int64)]),
            "offset": lambda s: s["cuda_rng"][0].__setitem__(8, 1),
            "seed": lambda s: s["cuda_rng"][0].__setitem__(0, 0),
        }
        with self.no_cuda():
            for name, mutate in mutations.items():
                with self.subTest(name=name):
                    bad = copy.deepcopy(valid)
                    mutate(bad)
                    store, _ = self.evaluate(bad, run=run, folder=name)
                    self.assertEqual(store.read()["failure_code"], "evidence_invalid")

    def test_gpu_contract_requires_explicit_predeclared_runtime(self):
        with self.no_cuda(), self.assertRaises(ValueError):
            initial(Config(device="cuda"), pause_at=None, pause_seconds=0, deadline=time.time()+90)

    def test_unsupported_cuda_rng_version_fails_closed(self):
        config, run, _ = self.cuda_fixture()
        run["expected_contract"]["environment"]["torch"] = "2.11.0+cu128"
        with self.no_cuda(), self.assertRaises(ValueError):
            require_run_contract(run)

    def test_fresh_cpu_interpreter_validates_cuda_fixture_without_gpu_probe(self):
        config, run, payload = self.cuda_fixture()
        ref = checkpoint.save(self.root, "cuda-fixture", run["run_id"], payload)
        atomic_json(self.root / "fixture.json", {"run": run, "ref": ref})
        script = '''
import json, sys, torch
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
from m1.checkpoint import load
from m1.training import Config, Trainer
from m1.validation import validate_state
root = Path(sys.argv[1]); f = json.loads((root / "fixture.json").read_text())
with ExitStack() as stack:
    for name in ["is_available", "device_count", "_lazy_init", "get_rng_state_all", "set_rng_state_all"]:
        stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError("CUDA call: " + name)))
    stack.enter_context(patch.object(Trainer, "__init__", side_effect=AssertionError("Trainer constructed")))
    payload = load(root, f["ref"], f["run"]["run_id"])
    validate_state(payload, Config(**f["run"]["config"]), f["run"]["expected_contract"], require_final=True)
print("CPU-only semantic CUDA-fixture validation passed; no GPU execution")
'''
        result = subprocess.run([sys.executable, "-c", script, str(self.root)],
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def cuda_fixture(self):
        config = Config(steps=8, device="cuda")
        profile = environment(self.config)
        profile.update(device="cuda", torch="2.10.0+cu128", cuda="12.8", cuda_rng_devices=1)
        with self.no_cuda():
            run = initial(config, pause_at=None, pause_seconds=0, deadline=time.time()+90,
                          expected_environment=profile)
        run.update(phase="RUNNING", grant="pod", epoch=1, job_uid="job")
        payload = copy.deepcopy(self.valid)
        payload["contract"] = copy.deepcopy(run["expected_contract"])
        raw = config.seed.to_bytes(8, sys.byteorder) + (16).to_bytes(8, sys.byteorder)
        payload["cuda_rng"] = [torch.tensor(list(raw), dtype=torch.uint8)]
        return config, run, payload

    @contextlib.contextmanager
    def no_cuda(self):
        with contextlib.ExitStack() as stack:
            for name in ("is_available", "device_count", "_lazy_init", "get_rng_state_all", "set_rng_state_all"):
                stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError("CUDA called: " + name)))
            stack.enter_context(patch.object(Trainer, "__init__", side_effect=AssertionError("Trainer constructed")))
            yield
