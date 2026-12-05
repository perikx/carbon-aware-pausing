import datetime as dt
import gzip
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from prognose_archiv import auswerten

START = dt.datetime(2026, 11, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
HOUR = dt.timedelta(hours=1)


def stamp(moment: dt.datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def write(root: Path, source: str, run: dt.datetime, payload: dict, *, sha: str = "") -> None:
    body = json.dumps(payload).encode()
    name = f"2026/11/01/{run:%Y%m%dT%H%M%SZ}_{source}.json.gz"
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(body)
    record = {
        "source": source, "status": "ok", "file": name, "retrieved_at": run.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_payload_sha256": sha or hashlib.sha256(body).hexdigest(),
    }
    manifest = root / "manifest" / "2026-11.jsonl"
    manifest.parent.mkdir(exist_ok=True)
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def build(root: Path, latest: list[float], forecasts: dict[int, list[float]]) -> None:
    """Hour i gets latest[i]; forecasts[i] is the forecast issued in hour i, starting with hour i."""
    for index, value in enumerate(latest):
        run = START + index * HOUR + dt.timedelta(minutes=6)
        write(root, auswerten.LATEST, run, {
            "zone": "DE", "carbonIntensity": value, "datetime": stamp(START + index * HOUR),
            "isEstimated": True, "estimationMethod": "FORECASTS_HIERARCHY",
        })
    for index, values in forecasts.items():
        run = START + index * HOUR + dt.timedelta(minutes=6)
        write(root, auswerten.FORECAST, run, {"zone": "DE", "forecast": [
            {"carbonIntensity": value, "datetime": stamp(START + (index + offset) * HOUR)}
            for offset, value in enumerate(values)
        ]})


class AuswertenTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_errors_are_grouped_by_lead_time(self):
        build(self.root, [100, 200, 400], {0: [110, 180, 400], 1: [200, 440]})
        archive = auswerten.load(self.root)
        pairs = auswerten.errors_by_lead(archive)
        self.assertEqual(sorted(pairs[0]), [(110.0, 100.0), (200.0, 200.0)])
        self.assertEqual(sorted(pairs[1]), [(180.0, 200.0), (440.0, 400.0)])
        self.assertEqual(pairs[2], [(400.0, 400.0)])
        stats = auswerten.error_stats(pairs[1])
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["bias"], 10.0)
        self.assertAlmostEqual(stats["mae"], 30.0)
        self.assertAlmostEqual(stats["mape"], 10.0)
        self.assertEqual(auswerten.share_within(pairs[1], 20), 0.5)
        self.assertEqual(auswerten.share_within(pairs[1], 40), 1.0)

    def test_revision_needs_no_reference(self):
        build(self.root, [], {0: [100, 150, 300], 1: [140, 310], 2: [305]})
        archive = auswerten.load(self.root)
        self.assertEqual(auswerten.revisions(archive, 1), [10.0, 5.0])
        self.assertEqual(auswerten.revisions(archive, 2), [-5.0])
        self.assertEqual(sorted(auswerten.hourly_revisions(archive)), [5.0, 10.0, 10.0])

    def test_payload_with_wrong_checksum_is_left_out(self):
        build(self.root, [100], {})
        write(self.root, auswerten.LATEST, START + HOUR + dt.timedelta(minutes=6),
              {"carbonIntensity": 999, "datetime": stamp(START + HOUR)}, sha="0" * 64)
        archive = auswerten.load(self.root)
        self.assertEqual(list(archive.latest.values()), [100.0])
        self.assertEqual(len(archive.bad_checksum), 1)

    def test_latest_for_another_hour_is_left_out(self):
        write(self.root, auswerten.LATEST, START + HOUR + dt.timedelta(minutes=6),
              {"carbonIntensity": 100, "datetime": stamp(START)})
        archive = auswerten.load(self.root)
        self.assertEqual(archive.latest, {})
        self.assertEqual(archive.late, 1)

    def test_interval_mean_weights_by_time(self):
        series = {START: 100.0, START + HOUR: 400.0}
        value = auswerten.interval_mean(series, START + dt.timedelta(minutes=30), START + dt.timedelta(minutes=90))
        self.assertAlmostEqual(value, 250.0)
        value = auswerten.interval_mean(series, START + dt.timedelta(minutes=45), START + 2 * HOUR)
        self.assertAlmostEqual(value, (100 * 15 + 400 * 60) / 75)
        with self.assertRaises(KeyError):
            auswerten.interval_mean(series, START, START + 3 * HOUR)
        with self.assertRaises(ValueError):
            auswerten.interval_mean(series, START + HOUR, START)

    def test_block_choice_scores_the_forecast_start_with_latest(self):
        # Forecast of hour 0 prefers the start at hour 2, latest is lowest at hour 1.
        build(self.root, [300, 100, 200, 250], {0: [300, 250, 100, 120]})
        result = auswerten.block_choice(auswerten.load(self.root), compute_h=2, window_h=4)
        self.assertEqual(result["n"], 1)
        self.assertAlmostEqual(result["level"], 200.0)
        self.assertAlmostEqual(result["gain"], 200.0 - 225.0)
        self.assertAlmostEqual(result["regret"], 225.0 - 150.0)
        self.assertEqual(result["worse"], 1.0)
        self.assertEqual(result["immediate"], 0.0)

    def test_target_hour_share_separates_repeated_from_fresh_errors(self):
        latest = [100.0] * 6
        repeated = {i: [100, 100] + [120 if (i + k) % 2 else 80 for k in range(2, 6 - i)] for i in range(4)}
        build(self.root, latest, repeated)
        self.assertAlmostEqual(auswerten.target_hour_share(auswerten.load(self.root), 2, 5), 1.0)

    def test_report_and_cli(self):
        latest = [400 + 10 * (i % 5) for i in range(40)]
        build(self.root, latest, {i: [latest[i + k] + (k % 3) - 1 for k in range(25)] for i in range(15)})
        text = auswerten.report(self.root)
        self.assertIn("Prüfsumme falsch: 0", text)
        self.assertIn("| 0 bis 23 |", text)
        out = io.StringIO()
        with redirect_stdout(out):
            code = auswerten.main(["mittel", "--ziel", str(self.root), "--von", "2026-11-01T00:30:00Z",
                                   "--bis", "2026-11-01T01:30:00Z", "--kwh", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), "405.0 g/kWh, 810.0 g bei 2.0 kWh")


if __name__ == "__main__":
    unittest.main()
