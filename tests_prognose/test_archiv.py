import datetime as dt
import gzip
import hashlib
import io
import json
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from prognose_archiv import archiv

NOW = dt.datetime(2026, 10, 22, 13, 5, 0, tzinfo=dt.timezone.utc)
ENV = {"ENTSOE_TOKEN": "geheim-123", "ELECTRICITYMAPS_TOKEN": "auch-geheim", "PLZ": "70569"}


def manifest(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "manifest" / "2026-10.jsonl").read_text().splitlines()]


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.requests: list[archiv.Request] = []

    def tearDown(self):
        self.tmp.cleanup()

    def fetch(self, request):
        self.requests.append(request)
        return 200, b"<body " + request.url.encode()[-20:] + b">"

    def test_raw_body_is_stored_unchanged_with_provenance(self):
        records = archiv.run(self.root, ENV, archiv.SOURCES, self.fetch, now=NOW, sleep=lambda s: None)
        self.assertEqual(len(records), len(archiv.SOURCES))
        for record in manifest(self.root):
            self.assertEqual(record["status"], "ok", record)
            body = gzip.decompress((self.root / record["file"]).read_bytes())
            self.assertEqual(record["raw_payload_sha256"], hashlib.sha256(body).hexdigest())
            self.assertEqual(record["bytes"], len(body))
            self.assertEqual(record["run_at"], "2026-10-22T13:05:00Z")
            for key in ("provider", "endpoint", "region", "signal_kind", "unit", "retrieved_at", "archiver_version"):
                self.assertTrue(record[key], key)
        names = sorted(p.name for p in (self.root / "2026" / "10" / "22").iterdir())
        self.assertIn("20261022T130500Z_entsoe-load-dayahead.xml.gz", names)
        self.assertIn("20261022T130500Z_energycharts-solar-current.json.gz", names)

    def test_secrets_never_reach_the_archive(self):
        archiv.run(self.root, ENV, archiv.SOURCES, self.fetch, now=NOW, sleep=lambda s: None)
        text = (self.root / "manifest" / "2026-10.jsonl").read_text()
        self.assertNotIn("geheim-123", text)
        self.assertNotIn("auch-geheim", text)
        self.assertIn("securityToken=%2A%2A%2A", text.replace("***", "%2A%2A%2A"))
        # the Electricity Maps key travels in a header, not in the URL
        maps = [r for r in self.requests if "electricitymaps" in r.url]
        self.assertTrue(maps)
        self.assertTrue(all(r.headers == {"auth-token": "auch-geheim"} for r in maps))

    def test_missing_key_skips_only_that_source(self):
        records = archiv.run(self.root, {}, archiv.SOURCES, self.fetch, now=NOW, sleep=lambda s: None)
        status = {r["source"]: r["status"] for r in records}
        self.assertEqual(status["entsoe-load-dayahead"], "skipped")
        self.assertEqual(status["corrently-gsi"], "skipped")
        self.assertEqual(status["electricitymaps-forecast"], "skipped")
        self.assertEqual(status["energycharts-solar-current"], "ok")
        self.assertFalse(any("entsoe" in r.url for r in self.requests))

    def test_errors_are_recorded_and_do_not_stop_the_run(self):
        def flaky(request):
            if "corrently" in request.url:
                raise OSError("Netz weg")
            if "signal" in request.url:
                return 429, b"slow down"
            return 200, b"{}"

        records = archiv.run(self.root, ENV, archiv.SOURCES, flaky, now=NOW, sleep=lambda s: None)
        status = {r["source"]: r for r in records}
        self.assertEqual(status["corrently-gsi"]["status"], "error")
        self.assertIn("Netz weg", status["corrently-gsi"]["error"])
        self.assertEqual(status["energycharts-signal"]["status"], "http-error")
        self.assertEqual(status["energycharts-signal"]["http_status"], 429)
        self.assertEqual(status["entsoe-load-dayahead"]["status"], "ok")

    def test_energy_charts_calls_are_spaced(self):
        waits = []
        archiv.run(self.root, ENV, archiv.SOURCES, self.fetch, now=NOW, sleep=waits.append)
        group = [s for s in archiv.SOURCES if s.group == "energycharts-public_power_forecast"]
        self.assertEqual(len(waits), len(group) - 1)
        self.assertTrue(all(w > 30 for w in waits))

    def test_requests_match_the_documented_parameters(self):
        archiv.run(self.root, ENV, archiv.SOURCES, self.fetch, now=NOW, sleep=lambda s: None)
        by_host = {}
        for request in self.requests:
            parts = urllib.parse.urlsplit(request.url)
            by_host.setdefault(parts.netloc + parts.path, []).append(dict(urllib.parse.parse_qsl(parts.query)))
        entsoe = by_host["web-api.tp.entsoe.eu/api"]
        self.assertEqual({q["documentType"] for q in entsoe}, {"A69", "A65", "A71"})
        self.assertTrue(all(q["periodStart"] == "202610220000" and q["periodEnd"] == "202610250000" for q in entsoe))
        load = [q for q in entsoe if q["documentType"] == "A65"][0]
        self.assertEqual(load["outBiddingZone_Domain"], "10Y1001A1001A82H")
        forecasts = by_host["api.energy-charts.info/v2/public_power_forecast"]
        self.assertIn({"country": "de", "production_type": "load", "forecast_type": "day-ahead"}, forecasts)
        self.assertEqual(by_host["api.corrently.io/v2.0/gsi/prediction"], [{"zip": "70569"}])

    def test_corrently_region_names_the_postcode(self):
        records = archiv.run(self.root, ENV, archiv.SOURCES, self.fetch, now=NOW, sleep=lambda s: None)
        gsi = [r for r in records if r["source"] == "corrently-gsi"][0]
        self.assertEqual(gsi["region"], "DE-PLZ-70569")


class ConfigTest(unittest.TestCase):
    def test_file_overrides_environment_and_ignores_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "zugang.env"
            path.write_text("# Kommentar\nENTSOE_TOKEN = 'aus-datei'\nPLZ=12345\n\n")
            with mock.patch.dict("os.environ", {"ENTSOE_TOKEN": "aus-umgebung", "HOME_X": "egal"}, clear=False):
                env = archiv.load_env(path)
        self.assertEqual(env["ENTSOE_TOKEN"], "aus-datei")
        self.assertEqual(env["PLZ"], "12345")
        self.assertNotIn("HOME_X", env)

    def test_redact_keeps_other_parameters(self):
        url = "https://x.example/api?securityToken=abc&documentType=A69&periodStart=202601010000"
        self.assertEqual(archiv.redact(url), "https://x.example/api?securityToken=***&documentType=A69&periodStart=202601010000")


class SummaryTest(unittest.TestCase):
    def test_counts_recent_successes_and_last_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = [s for s in archiv.SOURCES if s.name in ("energycharts-signal", "corrently-gsi")]
            archiv.run(root, ENV, sources, lambda r: (200, b"{}"), now=NOW - dt.timedelta(hours=72), sleep=lambda s: None)
            archiv.run(root, ENV, sources, lambda r: (200, b"{}"), now=NOW - dt.timedelta(hours=2), sleep=lambda s: None)
            archiv.run(root, ENV, sources, lambda r: (503, b""), now=NOW - dt.timedelta(hours=1), sleep=lambda s: None)
            text = archiv.summarize(root, hours=48, now=NOW)
        self.assertIn("corrently-gsi: 1/2 ok (gesamt 2/3), letzter Erfolg 2026-10-22T11:05:00Z", text)
        self.assertIn("letzter Fehler: 2026-10-22T12:05:00Z http-error 503", text)

    def test_empty_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(archiv.summarize(Path(tmp)), "Noch keine Einträge im Archiv.")


class CommandLineTest(unittest.TestCase):
    def test_exit_code_reflects_success(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            keyfile = Path(tmp) / "fehlt.env"
            with mock.patch.object(archiv, "http_fetch", lambda r: (200, b"{}")), \
                 mock.patch.object(archiv.time, "sleep", lambda s: None):
                self.assertEqual(archiv.main(["holen", "--ziel", tmp, "--zugang", str(keyfile)]), 0)
            with mock.patch.object(archiv, "http_fetch", lambda r: (500, b"")), \
                 mock.patch.object(archiv.time, "sleep", lambda s: None):
                self.assertEqual(archiv.main(["holen", "--ziel", tmp, "--zugang", str(keyfile)]), 1)


if __name__ == "__main__":
    unittest.main()
