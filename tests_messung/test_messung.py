"""Break-even, Perzentile, RAPL-Interpolation, Lesefehler und Sampler-Stopp.

    python3 -m unittest discover -s tests_messung -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

MESSUNG = Path(__file__).resolve().parents[1] / "uebung" / "messung"
sys.path.insert(0, str(MESSUNG))
import auswerten as A  # noqa: E402
import tiefenanalyse as T  # noqa: E402


def sample(utc, gpus=None, rapl=None, error=None):
    row = {"type": "sample", "utc": utc, "gpu": gpus if gpus is not None else []}
    if rapl is not None:
        row["rapl_uj"] = rapl
    if error is not None:
        row["error"] = error
    return row


def gpu(uuid, power, energy_mj=None):
    return {"uuid": uuid, "power_w": power, "energy_mj": energy_mj, "util_pct": 0, "pstate": 8}


class BreakEvenTests(unittest.TestCase):
    # Eingaben wie im Review (A1): GPU-Board plus CPU-Paket der Uni-Messung.
    E, D, PI, PL = 1005.0, 15.83, 36.9, 590.6

    def test_dedicated_node_matches_energy_balance(self):
        """Genau an der Schwelle sind Einsparung und Mehraufwand gleich groß (c = Intensität des Mehraufwands)."""
        e, d, pi, pl, t, r = 700.0, 16.0, 40.0, 300.0, 4.0, 2.0
        x = A.breakeven_nur_dieser_job(e, d, pi, pl, t, r)
        c_hoch = 400.0
        c_tief = c_hoch * (1 - x)
        ohne_pause = pl * r * 3600 * c_hoch                      # rechnen, danach Rechner aus
        mit_pause = (e + pi * d + pi * t * 3600) * c_hoch + pl * r * 3600 * c_tief
        self.assertAlmostEqual(ohne_pause, mit_pause, places=6)

    def test_idle_not_counted_matches_energy_balance(self):
        e, pi, pl, r = 700.0, 40.0, 300.0, 1.0
        x = A.breakeven_leerlauf_zaehlt_nicht(e, pi, pl, r)
        c_hoch = 400.0
        verschoben = (pl - pi) * r * 3600
        self.assertAlmostEqual(verschoben * c_hoch * x, e * c_hoch, places=6)

    def test_review_corrected_numbers_full_load(self):
        got = [round(100 * A.breakeven_nur_dieser_job(self.E, self.D, self.PI, self.PL, t), 1) for t in (1, 4, 8)]
        self.assertEqual(got, [6.3, 25.1, 50.1])

    def test_review_corrected_numbers_low_load(self):
        pl = self.PI + 100
        got = [round(100 * A.breakeven_nur_dieser_job(self.E, self.D, self.PI, pl, t)) for t in (1, 4, 8)]
        self.assertEqual(got, [27, 108, 216])
        self.assertEqual(round(100 * A.breakeven_nur_dieser_job(self.E, self.D, self.PI, self.PI + 300, 8)), 88)

    def test_uses_whole_draw_not_increment(self):
        """Regression A1: der Nenner ist P_Last · R, nicht (P_Last − P_Leerlauf) · R."""
        alt = (self.E + self.PI * 3600) / ((self.PL - self.PI) * 3600)
        neu = A.breakeven_nur_dieser_job(self.E, self.D, self.PI, self.PL, 1)
        self.assertLess(neu, alt)
        self.assertAlmostEqual(neu, (self.E + self.PI * (self.D + 3600)) / (self.PL * 3600))

    def test_r_equals_t_tends_to_idle_over_load(self):
        for t in (1, 4, 8, 24):
            x = A.breakeven_nur_dieser_job(self.E, self.D, self.PI, self.PL, t, t)
            self.assertGreater(x, self.PI / self.PL)
            self.assertLess(x - self.PI / self.PL, 0.001)

    def test_threshold_scales_with_t_over_r(self):
        a = A.breakeven_nur_dieser_job(0, 0, self.PI, self.PL, 8, 1)
        b = A.breakeven_nur_dieser_job(0, 0, self.PI, self.PL, 16, 2)
        self.assertAlmostEqual(a, b)
        self.assertAlmostEqual(a, 8 * self.PI / self.PL)

    def test_idle_not_counted_needs_load_above_idle(self):
        self.assertIsNone(A.breakeven_leerlauf_zaehlt_nicht(100, 50, 50))
        self.assertAlmostEqual(A.breakeven_leerlauf_zaehlt_nicht(3600, 50, 150), 0.01)


class PerzentilTests(unittest.TestCase):
    def test_nearest_rank_p90_of_ten_is_not_maximum(self):
        werte = list(range(1, 11))
        self.assertEqual(A.perzentil(werte, 0.9), 9)
        self.assertEqual(A.perzentil(werte, 0.1), 1)
        self.assertEqual(A.perzentil(werte, 0.5), 5)
        self.assertEqual(A.perzentil(werte, 1.0), 10)

    def test_float_rounding_does_not_shift_rank(self):
        self.assertEqual(A.perzentil(list(range(1, 31)), 0.1), 3)  # 0,1 · 30 ist in Gleitkomma etwas über 3
        self.assertEqual(A.perzentil(list(range(1, 21)), 0.95), 19)

    def test_unsorted_and_missing_values(self):
        self.assertEqual(A.perzentil([5, None, 1, 3], 0.5), 3)
        self.assertIsNone(A.perzentil([], 0.9))
        self.assertIsNone(A.perzentil([None], 0.9))

    def test_stats_uses_same_definition(self):
        werte = [float(x) for x in range(1, 21)]
        s = A.stats(werte)
        self.assertEqual(s["p95"], A.perzentil(werte, 0.95))
        self.assertEqual(s["p50"], 10.5)  # P50 ist überall der Median

    def test_lastprofil_uses_shared_percentile(self):
        quelle = (MESSUNG / "lastprofil.py").read_text(encoding="utf-8")
        self.assertIn("A.perzentil(minuten, .9)", quelle)
        self.assertNotIn("int(q * len(values))", quelle)


class RaplInterpolationTests(unittest.TestCase):
    NAME = "intel-rapl:0:package-0"

    def rows(self, werte, max_uj=None):
        header = {"type": "header", "interval_s": 1.0, "rapl_max_uj": {self.NAME: max_uj} if max_uj else {}}
        return [header] + [sample(float(t), [gpu("GPU-a", 20.0)], {self.NAME: v}) for t, v in enumerate(werte)]

    def test_edges_are_interpolated(self):
        s = A.Samples(self.rows([10_000_000 * t for t in range(11)]), None)  # 10 W
        r = s.rapl_j(0.5, 9.5)[self.NAME]
        self.assertAlmostEqual(r["energie_j"], 90.0)   # ohne Interpolation nur 80 J (Messpunkte 1 bis 9)
        self.assertAlmostEqual(r["leistung_w"], 10.0)

    def test_counter_overflow_inside_window(self):
        max_uj = 55_000_000
        werte = [(10_000_000 * t) % max_uj for t in range(11)]
        s = A.Samples(self.rows(werte, max_uj), None)
        self.assertAlmostEqual(s.rapl_j(0.5, 9.5)[self.NAME]["energie_j"], 90.0)

    def test_window_reports_cpu_packages_without_double_counting_subdomains(self):
        core = "intel-rapl:0:0:core"
        rows = [{"type": "header", "interval_s": 1.0}] + [
            sample(float(t), [gpu("GPU-a", 20.0)], {self.NAME: 10_000_000 * t, core: 4_000_000 * t,
                                                    "intel-rapl:1:package-1": 5_000_000 * t})
            for t in range(11)]
        w = A.window(A.Samples(rows, None), 1.0, 9.0, None)
        self.assertAlmostEqual(w["cpu_paket_energie_j"], 120.0)  # 80 J + 40 J, core nicht extra
        self.assertIsNone(A.window(A.Samples(self.rows([]), None), 1.0, 9.0, None)["cpu_paket_energie_j"])

    def test_window_outside_measurement_or_with_read_error(self):
        werte = [10_000_000 * t for t in range(11)]
        s = A.Samples(self.rows(werte), None)
        self.assertIsNone(s.rapl_j(0.5, 10.5))
        werte[5] = None
        s = A.Samples(self.rows(werte), None)
        self.assertIsNone(s.rapl_j(0.5, 9.5))
        self.assertIsNotNone(s.rapl_j(6.5, 9.5))

    def test_idle_subtraction_is_zero_for_constant_power(self):
        """Regression A8: Energie und Fensterdauer passen zusammen, Abzug P · Dauer ergibt 0."""
        s = A.Samples(self.rows([16_000_000 * t for t in range(11)]), None)
        e = s.rapl_j(0.3, 9.9)[self.NAME]["energie_j"]
        self.assertAlmostEqual(e - 16.0 * (9.9 - 0.3), 0.0, places=9)


class LesefehlerTests(unittest.TestCase):
    def rows(self):
        return [{"type": "header", "interval_s": 1.0},
                sample(0.0, [gpu("GPU-a", 20.0, 0)]),
                sample(1.0, [], error="NVML_ERROR_GPU_IS_LOST"),
                sample(2.0, [gpu("GPU-a", 20.0, 40_000)]),
                sample(3.0, [], error="timeout"),
                sample(4.0, [gpu("GPU-a", 20.0, 80_000)])]

    def test_errored_samples_are_counted(self):
        self.assertEqual(A.lesefehler(self.rows()), 2)
        s = A.Samples(self.rows(), None)
        self.assertEqual(s.fehler, 2)
        self.assertEqual(len(s.t), 3)

    def test_tiefenanalyse_reports_them(self):
        """Regression A9: tiefenanalyse.py zählte erst nach dem Aussortieren der leeren GPU-Listen."""
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in self.rows()) + "\n")
            (run / "marks.jsonl").write_text("")
            lauf = T.Lauf(run)
            self.assertEqual(lauf.fehler, 2)
            self.assertTrue(any("Lesefehler: 2" in zeile for zeile in T.datenqualitaet(lauf)))


class GpuWahlTests(unittest.TestCase):
    def rows(self):
        return [{"type": "header", "interval_s": 1.0, "gpus": ["GPU-aaa", "GPU-bbb"]}] + [
            sample(float(t), [gpu("GPU-aaa", 20.0), gpu("GPU-bbb", 300.0)]) for t in range(5)]

    def test_index_uuid_and_default(self):
        rows = self.rows()
        self.assertEqual(A.gpu_waehlen(rows, None), "GPU-aaa")
        self.assertEqual(A.gpu_waehlen(rows, "1"), "GPU-bbb")
        self.assertEqual(A.gpu_waehlen(rows, "gpu-BBB"), "GPU-bbb")
        with self.assertRaises(SystemExit):
            A.gpu_waehlen(rows, "GPU-ccc")

    def test_samples_follow_selected_gpu(self):
        s = A.Samples(self.rows(), A.gpu_waehlen(self.rows(), "1"))
        self.assertAlmostEqual(s.energy_j(0.5, 3.5), 900.0)
        self.assertTrue(all(g["uuid"] == "GPU-bbb" for g in s.g))


class SerienGpuTests(unittest.TestCase):
    def serien(self, root, *uuids):
        dirs = []
        for i, uuid in enumerate(uuids):
            d = Path(root) / f"gpu-{i}"
            d.mkdir()
            (d / "report.json").write_text(json.dumps({"probe": {"profile": {"gpu": {"uuid": uuid}}}}))
            dirs.append(d)
        return dirs

    def test_one_gpu_across_series(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(A.serien_gpu(self.serien(root, "GPU-aaa", "gpu-AAA")), "GPU-aaa")
            self.assertIsNone(A.serien_gpu([]))

    def test_different_gpus_across_series_abort(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(SystemExit):
                A.serien_gpu(self.serien(root, "GPU-aaa", "GPU-bbb"))

    def test_load_window_not_attributable_with_several_gpus(self):
        self.assertEqual(A.Samples(GpuWahlTests().rows(), "GPU-aaa").alle_gpus, {"gpu-aaa", "gpu-bbb"})
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            (run / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in GpuWahlTests().rows()))
            (run / "marks.jsonl").write_text("\n".join(json.dumps({"mark": m, "utc": t}) for m, t in
                                                       (("load_start", 0.5), ("load_end", 3.5))))
            subprocess.run([sys.executable, "-I", str(MESSUNG / "auswerten.py"), str(run)], check=True,
                           capture_output=True)
            last = json.loads((run / "messung.json").read_text())["last"]
            self.assertIsNone(last["gpu_leistung_w"])
            self.assertIn("nicht zuordenbar", last["hinweis"])


FAKE_NVIDIA_SMI = """#!/bin/sh
echo "GPU-fake-0000, 100.00, 50"
"""


class SamplerStopTests(unittest.TestCase):
    """Regression A4: Strg+C darf den Sampler nicht vor der Endmarke beenden."""

    def test_sigint_ignored_with_stop_file_and_final_sample_after_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "bin").mkdir()
            smi = tmp / "bin" / "nvidia-smi"
            smi.write_text(FAKE_NVIDIA_SMI)
            smi.chmod(0o755)
            env = dict(os.environ, PATH=f"{tmp / 'bin'}:{os.environ['PATH']}")
            out, stop = tmp / "samples.jsonl", tmp / "sampler.stop"
            p = subprocess.Popen([sys.executable, "-I", str(MESSUNG / "sampler.py"), "--output", str(out),
                                  "--interval", "0.5", "--stop-file", str(stop)], env=env,
                                 preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
            try:
                time.sleep(1.5)
                p.send_signal(signal.SIGINT)
                time.sleep(1.0)
                self.assertIsNone(p.poll(), "Sampler hat sich von SIGINT beenden lassen")
                end_mark = time.time()
                stop.touch()
                self.assertEqual(p.wait(timeout=10), 0)
            finally:
                if p.poll() is None:
                    p.kill()
            rows = A.read_jsonl(out)
            self.assertGreater(rows[-1]["utc"], end_mark)



class SamplerLaufzeitTests(unittest.TestCase):
    """Regression 06.11.2026: Der Sampler stoppte nach 6 h, der Uni-Vergleich lief 22 h."""

    def test_uni_runner_lets_sampler_outlast_the_longest_run(self):
        uni = (MESSUNG.parent / "uni_alles.sh").read_text()
        call = uni[uni.index('messung/sampler.py" --output'):]
        call = call[:call.index("&\n")]
        self.assertIn("--max-seconds", call)
        seconds = float(call.split("--max-seconds", 1)[1].split()[0])
        self.assertGreaterEqual(seconds, 36 * 3600)


class GestoerterLeerlaufTests(unittest.TestCase):
    """Fremde GPU-Prozesse während des Leerlaufs: Fenster markieren und nicht als Leerlauf verwenden."""

    def test_disturbed_idle_window_is_not_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            rows, energy = [{"type": "header", "interval_s": 1.0, "gpus": ["GPU-1"]}], 0.0
            for t in range(0, 401):
                p = 100.0 if 200 <= t < 300 else 30.0
                rows.append(sample(t, [{"uuid": "GPU-1", "power_w": p, "energy_mj": energy * 1000}]))
                energy += p
            (run / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            marks = [("idle_start", 0), ("idle_end", 100), ("idle2_start", 200), ("idle2_gestoert", 210),
                     ("idle2_end", 300)]
            (run / "marks.jsonl").write_text("".join(json.dumps({"mark": m, "utc": u}) + "\n" for m, u in marks))
            sys.argv = ["auswerten.py", str(run)]
            with open(os.devnull, "w") as quiet, unittest.mock.patch("sys.stdout", quiet):
                A.main()
            out = json.loads((run / "messung.json").read_text())
            self.assertTrue(out["leerlauf_nach_serien"]["gestoert"])
            self.assertFalse(out["leerlauf_anfang"]["gestoert"])
            self.assertAlmostEqual(out["leerlauf_w_mittel"], 30.0)
            self.assertIn("nicht verwendet", (run / "zusammenfassung.md").read_text())

    def test_idle_step_marks_window_when_gpu_process_appears(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "bin").mkdir()
            smi = tmp / "bin" / "nvidia-smi"
            # Erster Aufruf: GPU frei, danach läuft ein fremder Prozess.
            smi.write_text(f"""#!/bin/sh
if [ -f {tmp}/zweiter ]; then echo "4242, python"; else touch {tmp}/zweiter; fi
""")
            smi.chmod(0o755)
            env = dict(os.environ, PATH=f"{tmp / 'bin'}:{os.environ['PATH']}", BA_NUR_FUNKTIONEN="1",
                       RUN=str(tmp))
            script = f'source "{MESSUNG.parent / "uni_alles.sh"}"; RUN="{tmp}"; leerlauf idle 7'
            done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            marks = [json.loads(line)["mark"] for line in (tmp / "marks.jsonl").read_text().splitlines()]
            self.assertEqual(marks, ["idle_start", "idle_gestoert", "idle_end"])
            self.assertIn("4242", done.stdout)


if __name__ == "__main__":
    unittest.main()
