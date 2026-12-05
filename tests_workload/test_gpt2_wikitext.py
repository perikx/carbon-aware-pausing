"""GPT-2-Job (workload/gpt2_wikitext.py) auf der CPU mit einem winzigen Netz und Fake-Daten:
Pause und Fortsetzen bitgleich trotz Dropout, Gewichtsdatei, Tokendateien, Vergleich.

    python -m unittest discover -s tests_workload -v
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

WORKLOAD = Path(__file__).resolve().parents[1] / "workload"
sys.path.insert(0, str(WORKLOAD))
import gpt2_wikitext as G  # noqa: E402
import carbon_control as C  # noqa: E402
from tests_prognose.test_carbon import policy  # noqa: E402

SMALL = ["--steps", "9", "--batch", "2", "--block", "8", "--precision", "fp32", "--device", "cpu", "--log-every", "4"]
ARCH = {"vocab": 80, "n_ctx": 16, "n_embd": 128, "n_layer": 2, "n_head": 2}


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor], dtype: str = "F32") -> None:
    header, blobs, pos = {"__metadata__": {"format": "pt"}}, [], 0
    for name, t in tensors.items():
        raw = bytes(t.contiguous().view(-1).view(torch.uint8).tolist())
        header[name] = {"dtype": dtype, "shape": list(t.shape), "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(len(head).to_bytes(8, "little") + head + b"".join(blobs))


def fake_weights(arch: dict = ARCH, prefix: str = "") -> dict[str, torch.Tensor]:
    """Zufällige Gewichte mit den Namen der Originaldatei, dazu deren gespeicherte Maskenpuffer."""
    gen = torch.Generator().manual_seed(0)
    out = {}
    for name, p in G.GPT2(arch, 0.0).state_dict().items():
        if name.endswith("weight") and p.dim() == 1:
            out[prefix + name] = torch.ones_like(p)
        elif p.dim() == 1:
            out[prefix + name] = torch.zeros_like(p)
        else:
            out[prefix + name] = torch.randn(p.shape, generator=gen) * 0.02
    for i in range(arch["n_layer"]):
        out[f"{prefix}h.{i}.attn.bias"] = torch.ones(1, 1, arch["n_ctx"], arch["n_ctx"]).tril()
    return out


def write_tokens(path: Path, tokens: torch.Tensor) -> None:
    path.write_bytes(b"".join(int(t).to_bytes(2, "little") for t in tokens))


def fake_data(folder: Path, arch: dict = ARCH, train: int = 8 * 24 + 1, test: int = 8 * 5 + 1) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_safetensors(folder / G.WEIGHTS, fake_weights(arch))
    gen = torch.Generator().manual_seed(1)
    write_tokens(folder / G.TRAIN, torch.randint(0, arch["vocab"], (train,), generator=gen))
    write_tokens(folder / G.TEST, torch.randint(0, arch["vocab"], (test,), generator=gen))


def events(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]


class Gpt2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.data = self.dir / "gpt2"
        fake_data(self.data)

    def tearDown(self):
        self.tmp.cleanup()

    def train(self, out: Path, *extra: str) -> int:
        return G.main(["train", "--data", str(self.data), "--out", str(out), *SMALL, *extra])

    def paused_run(self, out: Path) -> None:
        self.assertEqual(self.train(out, "--stop-at", "4"), 0)
        self.assertTrue((out / "ckpt.pt").exists())
        self.assertFalse((out / "final.pt").exists())
        self.assertEqual(self.train(out, "--stop-at", "7", "--resume"), 0)
        self.assertEqual(self.train(out, "--resume"), 0)

    def forecast_run(self, out: Path, resume_in: float, **policy_args):
        """Erster Prozess eines Forecast-Laufs: Die Regel entscheidet bei Schritt 1 auf Pause."""
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001, **policy_args))))
        extra = ["--carbon-policy", str(config), "--carbon-deadline", str(time.time() + 120)]
        original = C.start
        def due(args, log):
            control = original(args, log)
            control[2]["next_check"] = 0
            return control
        def decision(*_, starting=False, **kwargs):
            return {"action": "run" if starting else "pause", "resume_at": time.time() + resume_in}
        with patch.object(C, "start", side_effect=due), patch.object(C, "plan", side_effect=decision):
            self.assertEqual(self.train(out, *extra), 0)
        return config, extra

    def test_forecast_pause_and_resume_is_bit_identical_with_dropout(self):
        ref, paused = self.dir / "ref", self.dir / "carbon"
        self.assertEqual(self.train(ref), 0)
        config, extra = self.forecast_run(paused, 2)
        state = json.loads((paused / "carbon-state.json").read_text())
        self.assertEqual(state["pause"]["step"], 1)
        self.assertEqual(state["pause"]["checkpoint_sha256"], G.R.sha256_file(paused / "ckpt.pt"))
        self.assertFalse((paused / "final.pt").exists())
        with patch.object(C, "plan", side_effect=AssertionError("accepted resume must not re-plan")):
            self.assertEqual(self.train(paused, *extra, "--resume"), 0)
        result = G.compare(ref, paused)
        self.assertTrue(result["identisch"], result)
        self.assertEqual(result["inhalt_sha256"]["referenz"], result["inhalt_sha256"]["pausiert"])
        names = [e["event"] for e in events(paused)]
        self.assertEqual(names.count("checkpoint_committed"), 1)     # kein zweiter Checkpoint beim Beenden
        self.assertEqual(names.count("carbon_wait"), 2)
        (paused / "ckpt.pt").write_bytes(b"corrupt checkpoint")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.train(paused, *extra, "--resume")
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001, work_kwh=2))))
        with self.assertRaisesRegex(ValueError, "contract changed"):
            self.train(paused, *extra, "--resume")

    def test_forecast_pause_that_no_longer_fits_is_aborted_and_training_continues(self):
        ref, out = self.dir / "ref", self.dir / "carbon"
        self.assertEqual(self.train(ref), 0)
        _, extra = self.forecast_run(out, 5, transition_seconds=30)  # Fortsetzen läge in der Reserve
        self.assertTrue(json.loads((out / "carbon-state.json").read_text())["pause"]["aborted"])
        self.assertTrue(G.compare(ref, out)["identisch"])
        names = [e["event"] for e in events(out)]
        self.assertEqual(names.count("carbon_pause_aborted"), 1)
        self.assertEqual(names.count("exit"), 1)
        with self.assertRaisesRegex(ValueError, "committed"):
            self.train(out, *extra, "--resume")

    def test_forecast_start_only_never_pauses_and_expired_deadline_stops(self):
        ref, out = self.dir / "ref", self.dir / "start"
        self.assertEqual(self.train(ref), 0)
        config = self.dir / "policy.json"
        config.write_text(json.dumps(asdict(policy(str(self.dir), step_seconds=.001))))
        extra = ["--carbon-policy", str(config), "--carbon-mode", "start-only"]
        self.assertEqual(self.train(out, *extra, "--carbon-deadline", str(time.time() + 120)), 0)
        state = json.loads((out / "carbon-state.json").read_text())
        self.assertEqual(state["decisions"][0]["action"], "run")                    # kein Spielraum: sofort starten
        self.assertNotIn("pause", state)
        self.assertTrue(G.compare(ref, out)["identisch"])
        with self.assertRaisesRegex(ValueError, "deadline"):
            self.train(self.dir / "abgelaufen", *extra, "--carbon-deadline", str(time.time() - 1))
        with self.assertRaisesRegex(ValueError, "requires --carbon-policy"):
            self.train(self.dir / "ohne", "--carbon-mode", "start-only")
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.train(self.dir / "beides", *extra, "--carbon-deadline", str(time.time() + 120), "--stop-at", "4")

    def test_pause_and_resume_is_bit_identical_with_dropout(self):
        ref, paused = self.dir / "ref", self.dir / "paused"
        self.assertEqual(self.train(ref), 0)
        self.paused_run(paused)
        result = G.compare(ref, paused)
        self.assertTrue(result["identisch"], result)
        self.assertEqual(result["loss_schritte"], 9)
        self.assertEqual(result["zufallsgenerator_verschieden"], [])
        self.assertEqual(result["sha256"]["referenz"], result["sha256"]["pausiert"])
        self.assertEqual(result["inhalt_sha256"]["referenz"], result["inhalt_sha256"]["pausiert"])
        names = [e["event"] for e in events(paused)]
        for name in ("checkpoint_begin", "checkpoint_committed", "restore_begin", "restored",
                     "first_update_done", "finished"):
            self.assertIn(name, names)
        self.assertEqual(names.count("exit"), 3)
        # AdamW: zwei Puffer je Gewicht und der Schrittzähler stehen im Checkpoint.
        final = torch.load(paused / "final.pt", weights_only=True)
        self.assertEqual(set(final["optimizer"]["state"][0]), {"step", "exp_avg", "exp_avg_sq"})
        self.assertEqual(int(final["optimizer"]["state"][0]["step"]), 9)

    def test_resume_without_generator_state_is_not_bit_identical(self):
        # Gegenprobe: Fehlt der Zustand des Zufallsgenerators, sind die Dropout-Masken andere.
        ref, paused = self.dir / "ref", self.dir / "paused"
        self.assertEqual(self.train(ref), 0)
        with patch.object(G, "restore_rng", lambda saved, device: None):
            self.paused_run(paused)
        result = G.compare(ref, paused)
        self.assertFalse(result["identisch"])
        self.assertGreater(result["anzahl_tensoren_verschieden"], 0)
        self.assertEqual(result["loss_verschieden"][0], 4)  # bis zum ersten Halt noch gleich

    def test_without_dropout_resume_needs_no_generator_state(self):
        ref, paused = self.dir / "ref", self.dir / "paused"
        self.assertEqual(self.train(ref, "--dropout", "0"), 0)
        with patch.object(G, "restore_rng", lambda saved, device: None):
            self.assertEqual(self.train(paused, "--dropout", "0", "--stop-at", "5"), 0)
            self.assertEqual(self.train(paused, "--dropout", "0", "--resume"), 0)
        result = G.compare(ref, paused)
        self.assertTrue(result["identisch"], result)

    def test_initial_and_final_perplexity_are_logged(self):
        out = self.dir / "ref"
        self.assertEqual(self.train(out), 0)
        rows = {e["event"]: e for e in events(out)}
        # Zufällige Gewichte: Perplexity nahe der Vokabulargröße.
        self.assertAlmostEqual(rows["initialized"]["test_perplexity_start"], ARCH["vocab"], delta=10)
        self.assertGreater(rows["finished"]["test_perplexity"], 1)
        cfg = rows["initialized"]["config"]
        self.assertEqual((cfg["block"], cfg["steps_per_epoch"], cfg["warmup"]), (8, 12, 1))
        self.assertEqual(cfg["arch"], ARCH)
        self.assertEqual(rows["initialized"]["parameters"], sum(p.numel() for p in G.GPT2(ARCH, 0).parameters()))

    def test_weights_file_ignores_mask_buffers_and_prefix(self):
        path = self.dir / "w.safetensors"
        write_safetensors(path, fake_weights(prefix="transformer."))
        weights = G.read_safetensors(path)
        self.assertEqual(set(weights), set(G.GPT2(ARCH, 0).state_dict()))
        self.assertEqual(G.architecture(weights), ARCH)
        plain = G.read_safetensors(self.data / G.WEIGHTS)
        self.assertTrue(all(torch.equal(weights[k], plain[k]) for k in plain))

    def test_weights_file_rejects_other_dtype_and_missing_tensor(self):
        path = self.dir / "w.safetensors"
        write_safetensors(path, fake_weights(), dtype="F16")
        with self.assertRaisesRegex(ValueError, "float32"):
            G.read_safetensors(path)
        (self.dir / "keine").write_bytes(b"\xff" * 32)
        with self.assertRaisesRegex(ValueError, "safetensors"):
            G.read_safetensors(self.dir / "keine")
        weights = fake_weights()
        del weights["h.1.mlp.c_proj.bias"]
        write_safetensors(self.data / G.WEIGHTS, weights)
        with self.assertRaisesRegex(RuntimeError, "h.1.mlp.c_proj.bias"):
            self.train(self.dir / "x")

    def test_token_files_are_checked(self):
        (self.dir / "odd.u16").write_bytes(b"\x01\x02\x03")
        with self.assertRaisesRegex(ValueError, "uint16"):
            G.load_tokens(self.dir / "odd.u16")
        write_tokens(self.dir / "big.u16", torch.tensor([1, 50256, 65535]))
        self.assertEqual(G.load_tokens(self.dir / "big.u16").tolist(), [1, 50256, 65535])
        with self.assertRaisesRegex(ValueError, "Vokabular"):
            G.load_tokens(self.dir / "big.u16", 50257)
        write_tokens(self.data / G.TEST, torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 99]))
        with self.assertRaisesRegex(ValueError, "Vokabular"):
            self.train(self.dir / "x")

    def test_batches_cover_epoch_without_repeats_and_depend_only_on_seed_and_step(self):
        tokens = torch.arange(8 * 24 + 1, dtype=torch.int32)
        b = G.Batches(tokens, 8, 2, 1)
        self.assertEqual(b.per_epoch, 12)
        starts = torch.cat([b.starts(s) for s in range(12)])
        self.assertEqual(sorted(starts.tolist()), list(range(0, 8 * 24, 8)))
        x, y = b(5)
        self.assertEqual(x.shape, (2, 8))
        self.assertTrue(torch.equal(y, x + 1))  # Ziel ist das jeweils nächste Token
        fresh = G.Batches(tokens, 8, 2, 1)
        self.assertTrue(torch.equal(fresh(17)[0], b(17)[0]))  # auch ohne die Schritte davor
        self.assertFalse(torch.equal(b.starts(0), b.starts(12)))  # neue Epoche, neue Reihenfolge
        self.assertFalse(torch.equal(G.Batches(tokens, 8, 2, 2).starts(0), b.starts(0)))

    def test_learning_rate_warms_up_then_decays(self):
        cfg = {"lr": 1.0, "warmup": 4, "steps": 104}
        self.assertEqual([G.lr_at(s, cfg) for s in range(4)], [0.25, 0.5, 0.75, 1.0])
        self.assertEqual(G.lr_at(4, cfg), 1.0)
        self.assertAlmostEqual(G.lr_at(54, cfg), 0.5)
        self.assertLess(G.lr_at(103, cfg), 0.001)

    def test_compare_detects_different_run(self):
        ref, other = self.dir / "ref", self.dir / "other"
        self.assertEqual(self.train(ref), 0)
        self.assertEqual(self.train(other, "--seed", "2"), 0)
        result = G.compare(ref, other)
        self.assertFalse(result["identisch"])
        self.assertGreater(result["anzahl_loss_verschieden"], 0)

    def test_resume_refuses_other_config(self):
        out = self.dir / "paused"
        self.assertEqual(self.train(out, "--stop-at", "4"), 0)
        with self.assertRaisesRegex(ValueError, "passt nicht"):
            self.train(out, "--resume", "--dropout", "0.2")
        self.assertEqual(events(out)[-1]["event"], "error")

    def test_resume_does_not_need_the_pretrained_weights(self):
        out = self.dir / "paused"
        self.assertEqual(self.train(out, "--stop-at", "4"), 0)
        (self.data / G.WEIGHTS).unlink()
        self.assertEqual(self.train(out, "--resume"), 0)

    def test_pruefe_reports_perplexity_and_applies_the_limit(self):
        args = ["pruefe", "--data", str(self.data), "--device", "cpu", "--block", "8", "--blocks", "3"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(G.main(args), 0)
            self.assertEqual(G.main(args + ["--max-perplexity", "1000"]), 0)
            self.assertEqual(G.main(args + ["--max-perplexity", "5"]), 1)
        report = json.loads(out.getvalue().split("\n}\n")[0] + "\n}")
        self.assertAlmostEqual(report["test_perplexity"], ARCH["vocab"], delta=10)
        self.assertEqual((report["train_token"], report["test_token"], report["test_bloecke"]), (8 * 24 + 1, 8 * 5 + 1, 3))

    def test_full_size_model_has_gpt2_small_size(self):
        arch = {"vocab": 50257, "n_ctx": 1024, "n_embd": 768, "n_layer": 12, "n_head": 12}
        model = G.GPT2(arch, 0.1)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 124_439_808)
        shapes = {k: v.shape for k, v in model.state_dict().items()}
        self.assertEqual(G.architecture({k: _Shape(v) for k, v in shapes.items()}), arch)
        self.assertEqual(shapes["h.0.attn.c_attn.weight"], (768, 2304))  # [ein, aus] wie in der Originaldatei


class _Shape:
    def __init__(self, shape):
        self.shape = tuple(shape)


if __name__ == "__main__":
    unittest.main()
