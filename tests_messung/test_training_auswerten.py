"""Auswertung des echten Trainings mit einem erfundenen Lauf bekannter Leistung.

    python3 -m unittest discover -s tests_messung -v
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

MESSUNG = Path(__file__).resolve().parents[1] / "uebung" / "messung"
sys.path.insert(0, str(MESSUNG))
import training_auswerten as TA  # noqa: E402

# Leistung je Sekunde (Beginn inklusiv): Leerlauf 30 W, Training 300 W,
# Checkpoint 100 W, Nachlauf nach dem Pod-Ende 80 W für 10 s, Neustart 50 W.
PROFILE = [(0, 30), (205, 60), (210, 300), (500, 30),
           (605, 60), (610, 300), (750, 100), (752, 80), (762, 30),
           (1052, 50), (1061, 300), (1300, 30)]


def power(t: float) -> float:
    return [p for start, p in PROFILE if start <= t][-1]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def ev(label, event, utc, **fields):
    return {"label": label, "event": event, "utc": utc, **fields}


class TrainingAuswertungTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        run = self.run = Path(self.tmp.name)
        rows, energy = [{"type": "header", "interval_s": 0.5, "gpus": ["GPU-1"]}], 0.0
        # Alle 0,5 s, dazu ein Punkt kurz vor jedem Sprung: Dann ist das Trapez über die
        # Leistungswerte exakt die Energie des Treppenprofils.
        times = sorted({i / 2 for i in range(2 * 1400 + 1)} | {start - 1e-11 for start, _ in PROFILE if start})
        for t, t_next in zip(times, times[1:] + [times[-1] + 0.5]):
            rows.append({"type": "sample", "utc": t, "gpu": [{"uuid": "GPU-1", "power_w": power(t),
                                                               "energy_mj": energy * 1000}]})
            energy += power(t) * (t_next - t)
        write_jsonl(run / "samples.jsonl", rows)
        write_jsonl(run / "marks.jsonl", [{"mark": "idle_start", "utc": 0}, {"mark": "idle_end", "utc": 100},
                                          {"mark": "train_ref_create", "utc": 200},
                                          {"mark": "train_p0_create", "utc": 600},
                                          {"mark": "train_p1_create", "utc": 1052}])
        cfg = {"steps": 1000, "batch": 128, "precision": "bf16"}
        write_jsonl(run / "training/referenz/events.jsonl", [
            ev("ref", "start", 207, process_start=205), ev("ref", "data_loaded", 208),
            ev("ref", "initialized", 209, config=cfg), ev("ref", "first_update_done", 210, step=1),
            ev("ref", "finished", 501, step=1000, test_accuracy=0.9, train_seconds=290),
            ev("ref", "exit", 501, step=1000)])
        write_jsonl(run / "training/pausiert/events.jsonl", [
            ev("p0", "start", 607, process_start=605), ev("p0", "data_loaded", 608),
            ev("p0", "initialized", 609, config=cfg), ev("p0", "first_update_done", 610, step=1),
            ev("p0", "checkpoint_begin", 750, step=500), ev("p0", "checkpoint_committed", 752, step=500, bytes=9e7),
            ev("p0", "exit", 752, step=500),
            ev("p1", "start", 1058, process_start=1055), ev("p1", "data_loaded", 1059),
            ev("p1", "restore_begin", 1059), ev("p1", "restored", 1060, step=500),
            ev("p1", "first_update_done", 1061, step=501),
            ev("p1", "finished", 1301, step=1000, test_accuracy=0.9, train_seconds=239),
            ev("p1", "exit", 1301, step=1000)])
        (run / "training/vergleich.json").write_text(json.dumps({"identisch": True}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_phases_power_and_breakeven(self):
        r = TA.analyse(self.run)
        self.assertAlmostEqual(r["p_leerlauf_w"], 30)
        self.assertAlmostEqual(r["p_training_w"], 300)
        self.assertAlmostEqual(r["referenz"]["schritt_s"], 290 / 999)
        p = r["pausen"][0]
        self.assertTrue(p["vollstaendig"])
        ph = p["phasen"]
        self.assertAlmostEqual(ph["checkpoint"]["gpu_energie_ueber_leerlauf_j"], 2 * 70)
        self.assertAlmostEqual(ph["pause"]["gpu_energie_ueber_leerlauf_j"], 10 * 50)
        self.assertAlmostEqual(ph["pause"]["dauer_s"], 300)
        self.assertAlmostEqual(ph["kubernetes"]["dauer_s"], 3)
        self.assertAlmostEqual(ph["laden"]["dauer_s"], 4)
        self.assertAlmostEqual(ph["anlauf"]["gpu_energie_ueber_leerlauf_j"], 20)
        # checkpoint 140 + kubernetes 60 + laden 80 + restore 20 + anlauf 20, plus Nachlauf 500
        self.assertAlmostEqual(p["uebergang_mit_nachlauf_ueber_leerlauf_j"], 140 + 60 + 80 + 20 + 20 + 500)
        self.assertAlmostEqual(p["uebergang_dauer_s"], 2 + 3 + 4 + 1 + 1)
        be = {b["pause_h"]: b for b in r["breakeven"]}
        self.assertAlmostEqual(be[1]["leerlauf_zaehlt_nicht_je_rechenstunde"], 820 / (270 * 3600))
        self.assertAlmostEqual(be[4]["nur_dieser_job_r_gleich_t"], (820 + 30 * (11 + 4 * 3600)) / (300 * 4 * 3600))

    def test_markdown_is_appended(self):
        (self.run / "zusammenfassung.md").write_text("# Messpilot: Ergebnis\n")
        sys.argv = ["training_auswerten.py", str(self.run)]
        TA.main()
        text = (self.run / "zusammenfassung.md").read_text()
        self.assertIn("# Messpilot: Ergebnis", text)
        self.assertIn("## Echtes Training", text)
        self.assertIn("bitgleich zum durchgehenden: **ja**", text)
        self.assertTrue((self.run / "training.json").exists())

    def test_gpt2_job_reports_perplexity_and_its_own_epochs(self):
        # Der GPT-2-Job nennt sich selbst, liefert Schritte je Epoche und Perplexity statt Genauigkeit.
        for arm in ("referenz", "pausiert"):
            path = self.run / "training" / arm / "events.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                if row["event"] == "initialized":
                    row["config"].update(workload="GPT-2 small, WikiText-103", steps_per_epoch=4000, batch=4)
                    row["test_perplexity_start"] = 37.5
                if row["event"] == "finished":
                    del row["test_accuracy"]
                    row["test_perplexity"] = 21.25
            write_jsonl(path, rows)
        r = TA.analyse(self.run)
        self.assertAlmostEqual(r["referenz"]["epochen"], 0.25)
        self.assertEqual((r["referenz"]["test_perplexity"], r["referenz"]["test_perplexity_start"]), (21.25, 37.5))
        text = "\n".join(TA.markdown(r))
        self.assertIn("## Echtes Training (GPT-2 small, WikiText-103)", text)
        self.assertIn("0,25 Epochen, Test-Perplexity 21,2 (vor dem Training 37,5)", text)
        self.assertEqual(len(r["pausen"]), 1)  # Phasen und Break-even wie beim ResNet-Job
        self.assertTrue(r["breakeven"])

    def test_three_arms_include_waiting_and_report_missing_or_failed_comparisons(self):
        train = self.run / "training"
        write_jsonl(train / "start-only/events.jsonl", [
            ev("start", "start", 850, process_start=800), ev("start", "finished", 900, step=1000),
            ev("start", "exit", 900)])
        (train / "plan.json").write_text(json.dumps({"arme": {
            "start-only": {"freigabe": 800, "deadline": 1000},
            "d-vorsichtig": {"freigabe": 600, "deadline": 1200}}}))
        (train / "start-only/carbon-state.json").write_text(json.dumps({
            "decisions": [{"reason": "forecast_unavailable"}]}))
        (train / "vergleich-start-only.json").write_text(json.dumps({"identisch": False}))
        r = TA.analyse(self.run)
        start = r["vergleichsarme"]["start-only"]
        self.assertEqual(start["gesamt_ab_freigabe"]["dauer_s"], 100)  # includes 50 s before start
        self.assertTrue(start["deadline_eingehalten"])
        self.assertFalse(start["bitgleich_zur_referenz"])
        self.assertEqual(start["forecast_nicht_verfuegbar"], 1)
        self.assertFalse(r["vergleichsarme"]["d-vorsichtig"]["deadline_eingehalten"])
        self.assertIn("Drei Vergleichsarme", "\n".join(TA.markdown(r)))
        (train / "vergleich-start-only.json").unlink()
        write_jsonl(train / "start-only/events.jsonl", [])
        start = TA.analyse(self.run)["vergleichsarme"]["start-only"]
        self.assertFalse(start["fertig"])
        self.assertIsNone(start["bitgleich_zur_referenz"])
        self.assertIsNone(start["gesamt_ab_freigabe"])

    def test_disturbed_idle_window_is_ignored(self):
        marks = (self.run / "marks.jsonl").read_text()
        (self.run / "marks.jsonl").write_text(marks + json.dumps({"mark": "idle_gestoert", "utc": 50}) + "\n")
        self.assertIsNone(TA.analyse(self.run)["p_leerlauf_w"])

    def test_without_training_does_nothing(self):
        empty = Path(self.tmp.name) / "leer"
        empty.mkdir()
        self.assertIsNone(TA.analyse(empty))


if __name__ == "__main__":
    unittest.main()
