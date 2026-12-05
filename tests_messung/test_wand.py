"""Wandmessung: Auswertung von wand.jsonl und Start/Ende im Uni-Lauf.

    python3 -m unittest tests_messung.test_wand -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MESSUNG = Path(__file__).resolve().parents[1] / "uebung" / "messung"
sys.path.insert(0, str(MESSUNG))
import wand_auswerten as W  # noqa: E402


def jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class WandAuswertungTests(unittest.TestCase):
    def test_energy_mean_and_coverage_with_gap(self):
        # 100 W von 0 bis 100 s, Lücke 100..120 s, dann 300 W bis 200 s.
        pts = [(float(t), 100.0) for t in range(0, 101)] + [(float(t), 300.0) for t in range(120, 201)]
        a = W.abschnitt(pts, 0, 200)
        self.assertAlmostEqual(a["energie_kwh"], (100 * 100 + 300 * 80) / 3.6e6, places=5)
        self.assertAlmostEqual(a["abdeckung"], 0.9)
        self.assertAlmostEqual(a["mittel_w"], (100 * 100 + 300 * 80) / 180, places=1)

    def test_windows_split_waiting_from_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            rows = [{"type": "header", "circle": {"mac": "000D6F0004467804"}}]
            for t in range(0, 1001):
                rows.append({"type": "sample", "utc": float(t), "w_1s": 90.0 if t <= 600 else 500.0})
            rows.insert(5, {"type": "sample", "utc": 3.5, "w_1s": None, "error": "keine Antwort"})
            rows.append({"type": "event", "utc": 1000.5, "event": "neu_verbunden"})
            jsonl(run / "wand.jsonl", rows)
            jsonl(run / "marks.jsonl", [{"mark": "idle_start", "utc": 0}, {"mark": "idle_end", "utc": 300},
                                        {"mark": "train_p0_create", "utc": 400}])
            jsonl(run / "training" / "pausiert" / "events.jsonl",
                  [{"event": "carbon_wait", "utc": 401}, {"event": "start", "utc": 600},
                   {"event": "exit", "utc": 1000}])
            e = W.auswerten(run)
            self.assertEqual(e["ohne_antwort"], 1)
            self.assertEqual(e["neu_verbunden"], 1)
            ab = e["abschnitte"]
            self.assertAlmostEqual(ab["Leerlauf am Anfang"]["mittel_w"], 90.0)
            self.assertAlmostEqual(ab["Pausiert bzw. D-vorsichtig: Warten auf den Start"]["mittel_w"], 90.0)
            self.assertAlmostEqual(ab["Pausiert bzw. D-vorsichtig: ab Trainingsstart"]["mittel_w"], 500.0, places=0)
            gesamt = ab["Pausiert bzw. D-vorsichtig: gesamt"]
            self.assertAlmostEqual(gesamt["energie_kwh"], (90 * 200 + 295 + 500 * 399) / 3.6e6, places=5)
            self.assertEqual(gesamt["abdeckung"], 1.0)
            self.assertIn("| Leerlauf am Anfang |", W.markdown(e))
            self.assertIsNone(e["pausen"])  # ein Pod, keine feste Pause

    def test_fixed_pauses_give_transition_idle_and_breakeven_for_the_whole_pc(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)

            def watt(t):  # Training 600 W, Pause-Leerlauf 100 W, Nachlauf 10 s mit 200 W, Neustart 20 s mit 150 W
                if 100 <= t < 400 or 1100 <= t < 1400 or t >= 2120:
                    return 600.0
                if 1400 <= t < 1410:
                    return 200.0
                if 2100 <= t < 2120:
                    return 150.0
                return 100.0

            jsonl(run / "wand.jsonl", [{"type": "header", "circle": {"mac": "x"}}]
                  + [{"type": "sample", "utc": t / 2, "w_1s": watt(t / 2)} for t in range(0, 5001)])
            jsonl(run / "marks.jsonl", [{"mark": "train_ref_create", "utc": 90}, {"mark": "train_p0_create", "utc": 1090},
                                        {"mark": "train_p1_create", "utc": 2100}])
            jsonl(run / "training" / "referenz" / "events.jsonl",
                  [{"label": "ref", "event": "first_update_done", "utc": 100},
                   {"label": "ref", "event": "finished", "utc": 400}, {"label": "ref", "event": "exit", "utc": 400}])
            jsonl(run / "training" / "pausiert" / "events.jsonl",
                  [{"label": "p0", "event": "first_update_done", "utc": 1100},
                   {"label": "p0", "event": "checkpoint_begin", "utc": 1398},
                   {"label": "p0", "event": "exit", "utc": 1400},
                   {"label": "p1", "event": "start", "utc": 2105},
                   {"label": "p1", "event": "first_update_done", "utc": 2120},
                   {"label": "p1", "event": "exit", "utc": 2500}])
            p = W.auswerten(run)["pausen"]
            self.assertAlmostEqual(p["training_w"], 600.0, delta=1)
            self.assertAlmostEqual(p["leerlauf_in_pause_w"], 100.0, delta=0.1)
            self.assertEqual(len(p["pausen"]), 1)
            self.assertAlmostEqual(p["uebergang_s"], 2 + 30 + 20, places=1)
            # über Leerlauf: 2 s Checkpoint mit 500 W mehr, 10 s Nachlauf mit 100 W mehr, 20 s Neustart mit 50 W mehr
            self.assertAlmostEqual(p["uebergang_ueber_leerlauf_j"], 2 * 500 + 10 * 100 + 20 * 50, delta=300)
            b = p["breakeven"][0]
            self.assertAlmostEqual(b["nur_dieser_job_r_gleich_t"], (3000 + 100 * (52 + 3600)) / (600 * 3600), delta=0.001)
            self.assertAlmostEqual(b["leerlauf_zaehlt_nicht_je_rechenstunde"], 3000 / (500 * 3600), delta=0.0003)
            self.assertIn("### Pausen an der Steckdose", W.markdown(W.auswerten(run)))


class RunnerTests(unittest.TestCase):
    """wandmessung_starten und ende() aus uni_alles.sh mit nachgebautem Logger."""

    def run_bash(self, tmp: Path, logger_body: str, wand="auto", geraet=True, dialout=True) -> subprocess.CompletedProcess:
        venv = tmp / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").write_text(f"#!/bin/sh\n{logger_body}\n")
        (venv / "python").chmod(0o755)
        bindir = tmp / "bin"
        bindir.mkdir()
        (bindir / "id").write_text("#!/bin/sh\n[ \"$1\" = -nG ] && { echo " + ("ich dialout" if dialout else "ich")
                                   + "; exit 0; }\nexec /usr/bin/id \"$@\"\n")
        (bindir / "id").chmod(0o755)
        (tmp / "geraet").touch()
        run = tmp / "lauf"
        run.mkdir()
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", BA_NUR_FUNKTIONEN="1",
                   PLUGWISE_VENV=str(tmp / "venv"), WANDMESSUNG=wand,
                   PLUGWISE_GERAETE=str(tmp / ("geraet" if geraet else "fehlt*")))
        script = (f'source "{MESSUNG.parent / "uni_alles.sh"}"; RUN="{run}"; STEP=test; '
                  'wandmessung_starten; echo "PID=${WAND_PID:+da}"; echo "WARNUNG=$WAND_WARNUNG"; '
                  'if [ -n "$WAND_PID" ]; then touch "$RUN/sampler.stop"; wait "$WAND_PID"; fi')
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)

    def test_logger_starts_and_stops_with_the_stop_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            body = ('out=""; stop=""; while [ $# -gt 0 ]; do case "$1" in --output) out="$2";; '
                    '--stop-file) stop="$2";; esac; shift; done\n'
                    'echo \'{"type": "header", "circle": {"mac": "000D6F0004467804"}}\' > "$out"\n'
                    'while [ ! -f "$stop" ]; do sleep 0.1; done; echo \'{"type": "sample"}\' >> "$out"')
            done = self.run_bash(tmp, body)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("Wandmessung läuft", done.stdout)
            self.assertIn("000D6F0004467804", done.stdout)
            self.assertIn("PID=da", done.stdout)
            self.assertEqual(len((tmp / "lauf" / "wand.jsonl").read_text().splitlines()), 2)

    def test_failing_logger_is_a_warning_in_auto_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = self.run_bash(Path(tmp), 'echo "Das Circle+ hat 4-mal nicht geantwortet" >&2; exit 1')
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("PID=\n", done.stdout)
            self.assertIn("WARNUNG=ohne Wandmessung", done.stdout)
            self.assertIn("4-mal nicht geantwortet", done.stdout)

    def test_failing_logger_stops_the_run_when_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = self.run_bash(Path(tmp), "exit 1", wand="ja")
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("Wandmessung verlangt", done.stderr)

    def test_missing_dialout_or_stick_skips_without_starting(self):
        for kwargs, grund in (({"dialout": False}, "dialout"), ({"geraet": False}, "kein Plugwise-Stick")):
            with tempfile.TemporaryDirectory() as tmp:
                done = self.run_bash(Path(tmp), "touch /nie/gestartet; exit 1", **kwargs)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(grund, done.stdout)
                self.assertIn("PID=\n", done.stdout)


if __name__ == "__main__":
    unittest.main()
