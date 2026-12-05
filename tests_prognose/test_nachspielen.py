import datetime as dt
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from m1 import carbon
from prognose_archiv import nachspielen
from replay.trace_replay import JobShape, Perfect, run_dp_policy, issue_committed
from tests_prognose.test_auswerten import START

HOUR = dt.timedelta(hours=1)


def energy_charts(folder: Path, start: dt.datetime, hours: int, **mw) -> None:  # one file per start hour
    stamps = [int((start + dt.timedelta(minutes=15 * q)).timestamp()) for q in range(4 * hours)]
    types = [{"name": name, "data": [float(v)] * len(stamps) if not isinstance(v, list) else
              [float(x) for x in v for _ in range(4)]} for name, v in mw.items()]
    types.append({"name": "Load", "data": [50000.0] * len(stamps)})
    (folder / f"public_power_{start:%Y-%m-%dT%H}.json").write_text(
        json.dumps({"unix_seconds": stamps, "production_types": types, "deprecated": False}))


def controller_archive(root: Path, issues: dict[int, list[float]]) -> None:
    """Snapshots as the archiver writes them: issue i retrieved at hour i + 6 min."""
    iso = lambda moment: moment.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    lines = []
    for index, values in issues.items():
        hour = START + index * HOUR
        retrieved = hour + dt.timedelta(minutes=6)
        raw = json.dumps({"zone": "DE", "updatedAt": iso(retrieved - dt.timedelta(seconds=20)),
                          "temporalGranularity": "hourly",
                          "forecast": [{"datetime": iso(hour + k * HOUR), "carbonIntensity": v}
                                       for k, v in enumerate(values)]}).encode()
        name = f"2026/11/01/{retrieved:%Y%m%dT%H%M%SZ}_electricitymaps-forecast.json.gz"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(gzip.compress(raw))
        lines.append(json.dumps({"source": "electricitymaps-forecast", "status": "ok", "region": "DE",
                                 "signal_kind": "co2-forecast", "unit": "g/kWh", "file": name,
                                 "retrieved_at": iso(retrieved),
                                 "raw_payload_sha256": hashlib.sha256(raw).hexdigest()}))
    (root / "manifest").mkdir(exist_ok=True)
    (root / "manifest" / "2026-11.jsonl").write_text("\n".join(lines) + "\n")


class GenerationTest(unittest.TestCase):
    def test_hourly_proxy_uses_the_replay_factors_and_leaves_out_waste(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            energy_charts(folder, START, 2, **{"Fossil gas": [1000, 0], "Wind onshore": [1000, 2000],
                                               "Waste": 5000})
            generation = nachspielen.load_generation(folder)
        self.assertEqual(generation.start, START)
        self.assertEqual(generation.hours, 2)
        proxy = nachspielen.production_mix(generation, nachspielen.IPCC_AR5_MEDIAN)
        np.testing.assert_allclose(proxy, [(490 + 11) / 2, 11])

    def test_gaps_and_unknown_types_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            energy_charts(folder, START, 1, **{"Fossil gas": 1})
            energy_charts(folder, START + 2 * HOUR, 1, **{"Fossil gas": 1})
            with self.assertRaises(ValueError):
                nachspielen.load_generation(folder)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            energy_charts(folder, START, 1, **{"Fusion": 1})
            with self.assertRaises(ValueError):
                nachspielen.load_generation(folder)


class ArchivedForecastTest(unittest.TestCase):
    def test_decision_at_hour_t_sees_the_snapshot_of_hour_t_minus_one(self):
        issues = {START + i * HOUR: {START + (i + k) * HOUR: 100.0 * i + k for k in range(25)}
                  for i in range(5) if i != 2}
        archived = nachspielen.archived_matrix(issues, START, 6)
        self.assertTrue(np.isnan(archived.values[0]).all())  # nothing retrieved before hour 0
        self.assertEqual(archived.values[1, 0], 1.0)  # issue 0, target hour 1
        self.assertEqual(archived.values[1, 23], 24.0)
        self.assertEqual(archived.age_h[3], 2)  # issue 2 missing: issue 1 from two hours back
        self.assertEqual(archived.values[3, 0], 102.0)
        self.assertEqual(archived.held[3], 1)  # issue 1 ends at hour 25, hour 26 is held
        self.assertEqual(archived.values[3, 23], archived.values[3, 22])
        forecast = nachspielen.ArchivedForecast(archived)
        # hour 4 sees issue 3: its value for hour 4 + j is 300 + 1 + j
        np.testing.assert_allclose(forecast(np.array([4]), np.array([[4, 5, 27]])), [[301, 302, 324]])
        with self.assertRaises(ValueError):
            forecast(np.array([4]), np.array([[28]]))

    def test_archived_equals_perfect_when_the_forecast_is_the_truth(self):
        rng = np.random.default_rng(3)
        truth = rng.uniform(100, 600, 120)
        issues = {START + i * HOUR: {START + (i + k) * HOUR: float(truth[i + k])
                                     for k in range(25) if i + k < len(truth)} for i in range(len(truth))}
        archived = nachspielen.archived_matrix(issues, START, len(truth))
        shape = JobShape(4, 1.0, 1)
        releases = nachspielen.valid_releases(archived, truth, shape, 30)
        energy = nachspielen.ENERGY_MODELS["knoten-gpu"]
        mine = run_dp_policy(truth, releases, shape, energy,
                             nachspielen.ArchivedForecast(archived, band=0), issue_committed)
        best = run_dp_policy(truth, releases, shape, energy, Perfect(truth), issue_committed)
        np.testing.assert_allclose(mine.emissions_g, best.emissions_g)

    def test_latest_series_fills_single_hours_only(self):
        latest = {START: 100.0, START + 2 * HOUR: 200.0}
        series, filled = nachspielen.latest_series(latest, START, 3)
        np.testing.assert_allclose(series, [100, 150, 200])
        self.assertEqual(filled, 1)
        with self.assertRaises(ValueError):
            nachspielen.latest_series({START: 1.0, START + 3 * HOUR: 2.0}, START, 4)


class RankingTest(unittest.TestCase):
    def test_tied_forecast_values_share_their_average_rank(self):
        truth = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        archived = nachspielen.Archived(START, np.array([[1.0, 2.0, 2.0, 3.0]] + [[np.nan] * 4] * 4),
                                        np.zeros(5, dtype=int), np.zeros(5, dtype=int))
        result = nachspielen.ranking_quality(archived, truth, 4)
        self.assertEqual(result["n"], 1)
        self.assertAlmostEqual(result["median"], 4.5 / np.sqrt(4.5 * 5.0))


class RecordedRunTest(unittest.TestCase):
    def test_simulation_follows_the_controller_and_one_pause(self):
        # slots start at hh:10: [100, 233, 767, 100]; the contiguous start is now, the
        # check after one hour pauses the last hour of work into the cheap slot 3
        values = [100, 100, 900, 100, 100] + [900] * 20
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            controller_archive(root, {i: values[i:] + [900] * i for i in range(3)})
            policy = carbon.Policy(str(root), 3600, 1.0, 0.4, 0.0, 0.0, 300, 0)
            release = (START + dt.timedelta(minutes=10)).timestamp()
            sim = nachspielen.simulate(policy, release=release, deadline=release + 5 * 3600,
                                       steps=7200, mode="d-vorsichtig")
            only = nachspielen.simulate(policy, release=release, deadline=release + 5 * 3600,
                                        steps=7200, mode="start-only")
        self.assertEqual(sim["start_at"], release)
        self.assertEqual(sim["pause"]["at"], release + 3600)
        self.assertEqual(sim["pause"]["resume_at"], release + 3 * 3600)
        self.assertAlmostEqual(sim["completion"], release + 4 * 3600)
        self.assertTrue(sim["deadline_met"])
        self.assertIsNone(only["pause"])
        self.assertAlmostEqual(only["completion"], release + 2 * 3600)


if __name__ == "__main__":
    unittest.main()
