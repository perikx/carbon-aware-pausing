"""Echter Trainingsjob (workload/resnet_cifar.py) auf der CPU mit kleinen Fake-Daten:
Pause und Fortsetzen bitgleich, Datenprüfung, Konfigurationsprüfung, Vergleich.

    python -m unittest discover -s tests_workload -v
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import asdict
import time

import torch

WORKLOAD = Path(__file__).resolve().parents[1] / "workload"
sys.path.insert(0, str(WORKLOAD))
import resnet_cifar as R  # noqa: E402
import carbon_control as C  # noqa: E402
from tests_prognose.test_carbon import policy  # noqa: E402

SMALL = ["--steps", "9", "--batch", "8", "--width", "4", "--precision", "fp32",
         "--device", "cpu", "--log-every", "4"]


def fake_cifar(path: Path, per_batch: int = 16, label_max: int = 9) -> None:
    gen = torch.Generator().manual_seed(0)
    with tarfile.open(path, "w:gz") as tar:
        for member in R.TRAIN_MEMBERS + [R.TEST_MEMBER]:
            labels = torch.randint(0, label_max + 1, (per_batch, 1), generator=gen, dtype=torch.uint8)
            pixels = torch.randint(0, 256, (per_batch, 3 * 32 * 32), generator=gen, dtype=torch.uint8)
            raw = bytes(torch.cat([labels, pixels], 1).flatten().tolist())
            info = tarfile.TarInfo(member)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))


def events(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.data = self.dir / "cifar-10-binary.tar.gz"
        fake_cifar(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def train(self, out: Path, *extra: str) -> int:
        return R.main(["train", "--data", str(self.data), "--out", str(out), *SMALL, *extra])

    def test_load_cifar_shapes(self):
        data = R.load_cifar(self.data)
        self.assertEqual(tuple(data["train_x"].shape), (80, 3, 32, 32))
        self.assertEqual(data["train_x"].dtype, torch.uint8)
        self.assertEqual(tuple(data["test_y"].shape), (16,))

    def test_rejects_non_cifar_labels(self):
        bad = self.dir / "bad.tar.gz"
        fake_cifar(bad, label_max=200)
        with self.assertRaisesRegex(ValueError, "Label"):
            R.load_cifar(bad)

    def test_pause_and_resume_is_bit_identical(self):
        ref, paused = self.dir / "ref", self.dir / "paused"
        self.assertEqual(self.train(ref), 0)
        self.assertEqual(self.train(paused, "--stop-at", "4"), 0)
        self.assertTrue((paused / "ckpt.pt").exists())
        self.assertFalse((paused / "final.pt").exists())
        self.assertEqual(self.train(paused, "--stop-at", "7", "--resume"), 0)
        self.assertEqual(self.train(paused, "--resume"), 0)
        result = R.compare(ref, paused)
        self.assertTrue(result["identisch"], result)
        self.assertEqual(result["loss_schritte"], 9)
        self.assertEqual(result["sha256"]["referenz"], result["sha256"]["pausiert"])
        self.assertEqual(result["inhalt_sha256"]["referenz"], result["inhalt_sha256"]["pausiert"])
        names = [e["event"] for e in events(paused)]
        for name in ("checkpoint_begin", "checkpoint_committed", "restore_begin", "restored",
                     "first_update_done", "finished"):
            self.assertIn(name, names)
        self.assertEqual(names.count("exit"), 3)

    def test_content_checksum_ignores_file_layout_but_not_content(self):
        import torch
        key = "".join(["st", "ep"])                     # gleicher Text, anderes Objekt als das Literal
        def zustand(k, lr=0.1):
            return {"step": 3, "model": {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
                    "optimizer": {"state": {0: {k: torch.tensor(3.0)}}, "param_groups": [{"lr": lr}]}}
        a, b = self.dir / "a.pt", self.dir / "b.pt"
        torch.save(zustand("step"), a)
        torch.save(zustand(key), b)
        self.assertNotEqual(R.sha256_file(a), R.sha256_file(b))      # Verweis gegen Kopie des Schlüssels
        la, lb = (torch.load(p, weights_only=True) for p in (a, b))
        self.assertEqual(R.inhalt_sha256(la), R.inhalt_sha256(lb))
        self.assertNotEqual(R.inhalt_sha256(la), R.inhalt_sha256(zustand("step", lr=0.2)))
        anders = zustand("step")
        anders["model"]["w"][1, 2] += 1e-6
        self.assertNotEqual(R.inhalt_sha256(la), R.inhalt_sha256(anders))
        self.assertNotEqual(R.inhalt_sha256(la["model"]["w"]), R.inhalt_sha256(la["model"]["w"].reshape(3, 2)))

    def test_forecast_pause_and_resume_is_bit_identical(self):
        ref, paused = self.dir / "ref", self.dir / "carbon"
        self.train(ref)
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001))))
        deadline = time.time() + 120
        extra = ["--carbon-policy", str(config), "--carbon-deadline", str(deadline)]
        original = C.start
        def due(args, log):
            control = original(args, log)
            control[2]["next_check"] = 0
            return control
        def decision(*_, starting=False, **kwargs):
            return {"action": "run" if starting else "pause", "resume_at": time.time() + 2}
        with patch.object(C, "start", side_effect=due), patch.object(C, "plan", side_effect=decision):
            self.assertEqual(self.train(paused, *extra), 0)
        state = json.loads((paused / "carbon-state.json").read_text())
        self.assertEqual(state["pause"]["step"], 1)
        self.assertEqual(state["pause"]["checkpoint_sha256"], R.sha256_file(paused / "ckpt.pt"))
        with patch.object(C, "plan", side_effect=AssertionError("accepted resume must not re-plan")):
            self.assertEqual(self.train(paused, *extra, "--resume"), 0)
        self.assertTrue(R.compare(ref, paused)["identisch"])
        self.assertEqual(json.loads((paused / "carbon-state.json").read_text())["pause"], state["pause"])
        (paused / "ckpt.pt").write_bytes(b"corrupt checkpoint")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.train(paused, *extra, "--resume")
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001, work_kwh=2))))
        with self.assertRaisesRegex(ValueError, "contract changed"):
            self.train(paused, *extra, "--resume")

    def test_infeasible_resume_aborts_the_pause_and_keeps_training(self):
        ref, out = self.dir / "ref", self.dir / "carbon"
        self.train(ref)
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001,
                                                   transition_seconds=30))))
        extra = ["--carbon-policy", str(config), "--carbon-deadline", str(time.time() + 120)]
        original = C.start
        def due(args, log):
            control = original(args, log)
            control[2]["next_check"] = 0
            return control
        def decision(*_, starting=False, **kwargs):  # resume would fall inside the transition reserve
            return {"action": "run" if starting else "pause", "resume_at": time.time() + 5}
        with patch.object(C, "start", side_effect=due), patch.object(C, "plan", side_effect=decision):
            self.assertEqual(self.train(out, *extra), 0)
        state = json.loads((out / "carbon-state.json").read_text())
        self.assertTrue(state["pause"]["aborted"])
        self.assertTrue((out / "final.pt").exists())
        self.assertTrue(R.compare(ref, out)["identisch"])
        names = [e["event"] for e in events(out)]
        self.assertEqual(names.count("carbon_pause_aborted"), 1)
        self.assertEqual(names.count("exit"), 1)
        with self.assertRaisesRegex(ValueError, "committed"):
            self.train(out, *extra, "--resume")

    def test_forecast_error_keeps_training_and_expired_deadline_stops_it(self):
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), slot_seconds=60, step_seconds=.001))))
        extra = ["--carbon-policy", str(config), "--carbon-deadline", str(time.time() + 120)]
        out = self.dir / "carbon"
        self.assertEqual(self.train(out, *extra), 0)
        self.assertTrue((out / "final.pt").exists())
        state = json.loads((out / "carbon-state.json").read_text())
        self.assertEqual(state["decisions"][0]["reason"], "forecast_unavailable")
        with self.assertRaisesRegex(ValueError, "deadline"):
            self.train(self.dir / "expired", "--carbon-policy", str(config),
                       "--carbon-deadline", str(time.time() - 1))
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.train(self.dir / "mixed", *extra, "--stop-at", "4")

    def test_compare_detects_different_run(self):
        ref, other = self.dir / "ref", self.dir / "other"
        self.train(ref)
        self.train(other, "--seed", "2")
        result = R.compare(ref, other)
        self.assertFalse(result["identisch"])
        self.assertGreater(result["anzahl_tensoren_verschieden"], 0)
        self.assertGreater(result["anzahl_loss_verschieden"], 0)

    def test_compare_rejects_duplicate_or_missing_updates_even_with_same_final_model(self):
        ref, other = self.dir / "ref", self.dir / "other"
        self.train(ref)
        self.train(other)
        trace = other / "events.jsonl"
        original = trace.read_text()
        duplicate = next(e for e in events(other) if e["event"] == "losses")
        for path in (trace, ref / "events.jsonl"):
            with self.subTest(path=path):
                saved = path.read_text()
                path.write_text(saved + json.dumps(duplicate) + "\n")
                self.assertFalse(R.compare(ref, other)["identisch"])
                path.write_text(saved)
        # Both logs can lose the same update; comparing only their intersection is insufficient.
        for path in (trace, ref / "events.jsonl"):
            rows = [json.loads(line) for line in original.splitlines()]
            row = next(e for e in rows if e["event"] == "losses")
            row["first"] += 1
            row["values"] = row["values"][1:]
            path.write_text("".join(json.dumps(e) + "\n" for e in rows))
        self.assertFalse(R.compare(ref, other)["identisch"])

    def test_start_only_waits_once_then_trains_without_pause(self):
        ref, out = self.dir / "ref", self.dir / "start-only"
        self.train(ref)
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001))))
        extra = ["--carbon-policy", str(config), "--carbon-deadline", str(time.time() + 120),
                 "--carbon-mode", "start-only"]
        original = C.start
        def due(args, log):
            control = original(args, log)
            control[2]["next_check"] = 0
            return control
        target = time.time() + .05
        with patch.object(C, "start", side_effect=due), patch.object(C, "plan", return_value={
                "action": "wait", "resume_at": target}) as planner:
            self.assertEqual(self.train(out, *extra), 0)
        planner.assert_called_once()
        self.assertTrue(planner.call_args.kwargs["starting"])
        state = json.loads((out / "carbon-state.json").read_text())
        self.assertEqual(state["contract"]["mode"], "start-only")
        self.assertNotIn("pause", state)
        self.assertGreaterEqual(next(e for e in events(out) if e["event"] == "start")["utc"], target)
        self.assertTrue(R.compare(ref, out)["identisch"])
        with self.assertRaisesRegex(ValueError, "start-only.*resume"):
            self.train(out, *extra, "--resume")
        with self.assertRaisesRegex(ValueError, "contract changed"):
            self.train(out, *extra, "--carbon-mode", "d-vorsichtig")

    def test_start_only_requires_policy_and_respects_deadline(self):
        with self.assertRaisesRegex(ValueError, "requires --carbon-policy"):
            self.train(self.dir / "missing", "--carbon-mode", "start-only")
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), slot_seconds=60, step_seconds=.001))))
        out = self.dir / "no-forecast"
        self.train(out, "--carbon-policy", str(config), "--carbon-deadline", str(time.time() + 120),
                   "--carbon-mode", "start-only")
        state = json.loads((out / "carbon-state.json").read_text())
        self.assertEqual(state["decisions"][0]["reason"], "forecast_unavailable")
        self.assertNotIn("pause", state)
        with patch.object(C.time, "time", return_value=state["contract"]["deadline"]):
            with self.assertRaisesRegex(RuntimeError, "deadline expired"):
                C.check((None, out / "carbon-state.json", state), 4, lambda *a, **kw: None)

    def test_resume_refuses_other_config(self):
        out = self.dir / "run"
        self.train(out, "--stop-at", "4")
        with self.assertRaisesRegex(ValueError, "Konfiguration"):
            self.train(out, "--resume", "--seed", "5")
        self.assertEqual(events(out)[-1]["event"], "error")

    def test_stop_must_be_after_current_step(self):
        out = self.dir / "run"
        self.train(out, "--stop-at", "4")
        with self.assertRaisesRegex(ValueError, "Halt"):
            self.train(out, "--resume", "--stop-at", "4")

    def test_augment_depends_only_on_seed_and_step(self):
        x = torch.rand(5, 3, 32, 32)
        self.assertTrue(torch.equal(R.augment(x, 3, 1), R.augment(x, 3, 1)))
        self.assertFalse(torch.equal(R.augment(x, 3, 1), R.augment(x, 4, 1)))
        self.assertEqual(tuple(R.augment(x, 3, 1).shape), (5, 3, 32, 32))

    def test_batches_cover_epoch_without_repeats(self):
        idx = torch.cat([R.batch_indices(s, 80, 8, 1) for s in range(10)])
        self.assertEqual(sorted(idx.tolist()), list(range(80)))
        self.assertFalse(torch.equal(R.batch_indices(0, 80, 8, 1), R.batch_indices(10, 80, 8, 1)))

    def test_full_width_model_has_resnet18_size(self):
        params = sum(p.numel() for p in R.ResNet18(64).parameters())
        self.assertEqual(params, 11_173_962)


if __name__ == "__main__":
    unittest.main()
