"""As-of forecast validation and the live single-pause decision rule."""
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from m1.carbon import Policy, decide, feasible_resume, forecast, min_pause_slots, plan


def archive(root, now, values=(800, 50, 50, 50), **changes):
    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
    hour = now // 3600 * 3600
    payload = {"zone": "DE", "updatedAt": iso(now - 60), "temporalGranularity": "hourly",
               "forecast": [{"datetime": iso(hour + i * 3600), "carbonIntensity": c}
                            for i, c in enumerate(values)]}
    payload.update(changes)
    raw = json.dumps(payload).encode()
    name = "snapshot.json.gz"
    (root / name).write_bytes(gzip.compress(raw))
    record = {"source": "electricitymaps-forecast", "status": "ok", "region": "DE",
              "signal_kind": "co2-forecast", "unit": "g/kWh", "retrieved_at": iso(now - 30),
              "raw_payload_sha256": hashlib.sha256(raw).hexdigest(), "file": name}
    manifest = root / "manifest" / (datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m") + ".jsonl")
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(json.dumps(record) + "\n")
    return manifest, record


def policy(root="unused", **changes):
    fields = dict(archive=str(root), slot_seconds=3600, step_seconds=3600,
                  work_kwh=1, idle_kwh=0, transition_kwh=0.1, transition_seconds=0,
                  uncertainty_g_per_kwh=0)
    return Policy(**(fields | changes))


class CarbonTests(unittest.TestCase):
    def test_pause_gate_overhead_idle_deadline_and_ties(self):
        values = [800, 50, 50]
        accepted = decide(values, 2, policy())
        self.assertEqual((accepted["action"], accepted["offset"]), ("pause", 1))
        self.assertLess(accepted["gate_pause_g"], accepted["gate_continue_g"])
        for p in (policy(uncertainty_g_per_kwh=400), policy(transition_kwh=10), policy(idle_kwh=100)):
            self.assertEqual(decide(values, 2, p)["action"], "run")
        self.assertEqual(decide(values, 3, policy())["action"], "run")
        self.assertEqual(decide([50, 50, 50], 2, policy(transition_kwh=0))["action"], "run")
        self.assertEqual(decide(values, 4, policy())["reason"], "insufficient_deadline_slack")
        self.assertEqual(decide(values, 0, policy())["action"], "run")

    def test_start_is_contiguous_start_only_and_fixes_earliest_tie(self):
        result = decide([900, 800, 100, 100], 2, policy(), starting=True)
        self.assertEqual((result["action"], result["offset"]), ("wait", 2))
        self.assertEqual(decide([50, 50, 50], 2, policy(), starting=True)["offset"], 0)

    def test_joint_start_plans_a_pause_where_start_only_would_wait(self):
        # Zwei Täler mit einem Buckel dazwischen: am Stück ist Warten am besten, mit einer Pause Sofortstart.
        values = [100, 100, 300, 300, 50, 50, 400, 400]
        p = policy(transition_kwh=0.01)
        self.assertEqual(decide(values, 4, p, starting=True)["offset"], 2)
        j = policy(transition_kwh=0.01, joint_start=True)
        joint = decide(values, 4, j, starting=True)
        self.assertEqual((joint["action"], joint["offset"], joint["reason"]), ("run", 0, "start_with_pause_plan"))
        self.assertEqual(joint["start_only_offset"], 2)
        self.assertAlmostEqual(joint["start_only_g"], 700)
        self.assertAlmostEqual(joint["joint_g"], 300 + 0.01 * 300)
        # Die Stundenprüfung führt den Plan aus: erst weiterlaufen, vor dem Buckel pausieren.
        self.assertEqual(decide(values[1:], 3, j)["action"], "run")
        pause = decide(values[2:], 2, j)
        self.assertEqual((pause["action"], pause["offset"]), ("pause", 2))
        # Ein Tal: kein Unterschied zum Start am Stück, auch nicht bei Gleichstand.
        for single in ([500, 300, 100, 100, 300, 500], [50, 50, 50, 50]):
            a, b = decide(single, 2, p, starting=True), decide(single, 2, j, starting=True)
            self.assertEqual((a["action"], a["offset"], "start_only"), (b["action"], b["offset"], b["reason"]))
        # Gegenprobe: bester Plan aus Warten, Arbeiten, höchstens einer Pause, erschöpfend gesucht.
        rng = random.Random(11)
        for _ in range(300):
            n, r = rng.randint(2, 9), rng.randint(1, 5)
            if r > n:
                continue
            v = [rng.randint(50, 900) for _ in range(n)]
            q = policy(transition_kwh=rng.choice([0, 0.05, 0.5]), idle_kwh=rng.choice([0, 0.1]), joint_start=True)
            w, i = q.work_kwh + q.idle_kwh, q.idle_kwh
            plans = [i * sum(v[:s]) + w * sum(v[s:s + r]) for s in range(n - r + 1)]
            plans += [i * sum(v[:s]) + w * sum(v[s:s + a]) + q.transition_kwh * v[s + a] + i * sum(v[s + a:s + a + g])
                      + w * sum(v[s + a + g:s + g + r])
                      for s in range(n - r + 1) for a in range(1, r) for g in range(1, n - r - s + 1)]
            got = decide(v, r, q, starting=True)
            self.assertAlmostEqual(min(got["joint_g"], got["start_only_g"]), min(plans), msg=(v, r, q))
        with self.assertRaisesRegex(ValueError, "joint_start"):
            policy(joint_start=1)

    def test_invalid_calibration_is_rejected(self):
        for key, value in (("slot_seconds", 0), ("step_seconds", 0), ("work_kwh", -1),
                           ("idle_kwh", float("nan")), ("transition_kwh", True),
                           ("max_age_seconds", 86401), ("uncertainty_g_per_kwh", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Policy(**(asdict(policy()) | {key: value}))

    def test_hour_crossings_are_integrated_and_provenance_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = 1700001000 // 3600 * 3600 + 1800
            _, record = archive(root, now)
            values, evidence = forecast(policy(root), now, 2)
            self.assertEqual(values, [425, 50])
            self.assertEqual(evidence["sha256"], record["raw_payload_sha256"])
            self.assertLessEqual(evidence["provider_updated_at"], evidence["retrieved_at"])
            self.assertLessEqual(evidence["retrieved_at"], now)

    def test_future_snapshot_cannot_replace_available_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, now = Path(tmp), 1700001000
            manifest, record = archive(root, now)
            future = record | {"retrieved_at": datetime.fromtimestamp(now + 1, timezone.utc).isoformat(),
                               "file": "not-yet-available.gz"}
            with manifest.open("a") as stream:
                stream.write(json.dumps(future) + "\n")
            self.assertEqual(forecast(policy(root), now, 1)[1]["file"], record["file"])

    def test_fresh_snapshot_from_previous_month_is_available(self):
        now = datetime(2026, 1, 1, 0, 15, tzinfo=timezone.utc).timestamp()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive(root, now - 1800)
            values, evidence = forecast(policy(root), now, 1)
            self.assertEqual(len(values), 1)
            self.assertLess(evidence["retrieved_at"], now)

    def test_updated_at_within_the_truncated_retrieval_second_is_accepted(self):
        # Real archive: retrieved_at "21:07:12Z", Electricity Maps updatedAt "21:07:12.765Z".
        with tempfile.TemporaryDirectory() as tmp:
            root, now = Path(tmp), 1700001000
            iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
            archive(root, now, updatedAt=iso(now - 30 + 0.765))
            self.assertEqual(len(forecast(policy(root), now, 1)[0]), 1)
            archive(root, now, updatedAt=iso(now - 29))
            with self.assertRaisesRegex(ValueError, "stale"):
                forecast(policy(root), now, 1)

    def test_invalid_forecasts_continue_without_a_pause(self):
        now = 1700001000
        cases = [dict(zone="FR"), dict(updatedAt="2099-01-01T00:00:00Z"),
                 dict(updatedAt="2020-01-01T00:00:00Z"), dict(updatedAt="2026-01-01"),
                 dict(forecast=[]), dict(forecast=[{"datetime": "2020-01-01T00:00:00Z", "carbonIntensity": None}]),
                 dict(temporalGranularity="daily")]
        for changes in cases:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                archive(root, now, **changes)
                decision = plan(policy(root), now=now, deadline=now + 3 * 3600, remaining_steps=2)
                self.assertEqual((decision["action"], decision["reason"]), ("run", "forecast_unavailable"))

    def test_checksum_gaps_staleness_and_missing_coverage_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, now = Path(tmp), 1700001000
            manifest, record = archive(root, now)
            (root / record["file"]).write_bytes(gzip.compress(b"{}"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                forecast(policy(root), now, 1)
            archive(root, now)
            with self.assertRaisesRegex(ValueError, "fresh"):
                forecast(policy(root), now + 7201, 1)
            with self.assertRaisesRegex(ValueError, "horizon"):
                forecast(policy(root), now, 4)
            archive(root, now, forecast=[{"datetime": "2023-11-14T22:00:00Z", "carbonIntensity": 50},
                                        {"datetime": "2023-11-15T00:00:00Z", "carbonIntensity": 40}])
            with self.assertRaisesRegex(ValueError, "gaps"):
                forecast(policy(root), now, 1)
            record["file"] = "../outside.gz"
            manifest.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                forecast(policy(root), now, 1)

    def test_transition_time_is_reserved_before_planning(self):
        result = plan(policy(transition_seconds=1), now=0, deadline=7200, remaining_steps=2)
        self.assertEqual(result["reason"], "insufficient_deadline_slack")

    def test_pause_never_resumes_inside_the_transition_reserve(self):
        p = policy(transition_seconds=3600)  # one full slot: earliest resume after two slots
        self.assertEqual(min_pause_slots(p), 2)
        result = decide([800, 50, 50, 50], 2, p)
        self.assertEqual((result["action"], result["offset"]), ("pause", 2))
        self.assertEqual(decide([800, 50, 50], 2, p)["reason"], "no_pause_slot")
        decision = plan(p, now=0, deadline=1, remaining_steps=1)
        self.assertEqual(decision["reason"], "insufficient_deadline_slack")
        self.assertFalse(feasible_resume(p, now=0, resume_at=3600, deadline=10 ** 6, remaining_steps=1))
        self.assertTrue(feasible_resume(p, now=0, resume_at=7200, deadline=18000, remaining_steps=2))
        self.assertFalse(feasible_resume(p, now=0, resume_at=7200, deadline=17999, remaining_steps=2))

    def test_minimum_pause_costs_match_brute_force(self):
        rng = random.Random(5)
        for _ in range(300):
            n, remaining, least = rng.randint(2, 9), rng.randint(1, 4), rng.randint(1, 3)
            if remaining > n:
                continue
            values = [rng.uniform(0, 900) for _ in range(n)]
            p = policy(transition_seconds=(least - 1) * 3600 + rng.uniform(0, 3599),
                       work_kwh=rng.uniform(.1, 1), idle_kwh=rng.uniform(0, .5),
                       transition_kwh=rng.uniform(0, .5))
            work, idle = p.work_kwh + p.idle_kwh, p.idle_kwh
            # Run a slots, idle g >= least slots (transition in the first), run the rest.
            keep, pause = work * sum(values[:remaining]), math.inf
            for a in range(remaining):
                for g in range(least, n - remaining + 1):
                    cost = (work * sum(values[:a]) + p.transition_kwh * values[a]
                            + idle * sum(values[a:a + g]) + work * sum(values[a + g:g + remaining]))
                    if a:
                        keep = min(keep, cost)
                    else:
                        pause = min(pause, cost)
            result = decide(values, remaining, p)
            if "continue_g" in result:
                self.assertAlmostEqual(result["continue_g"], keep, places=6)
                self.assertAlmostEqual(result["pause_g"], pause, places=6)
            else:
                self.assertEqual(pause, math.inf)

    def test_forecast_starting_at_the_next_hour_holds_its_first_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = 1700001000 // 3600 * 3600 + 1800
            iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat()
            start = now // 3600 * 3600 + 3600
            archive(root, now, forecast=[{"datetime": iso(start + i * 3600), "carbonIntensity": c}
                                         for i, c in enumerate((100, 300, 500))])
            values, evidence = forecast(policy(root), now, 2)
            self.assertEqual(values, [100, 200])
            self.assertEqual(evidence["leading_gap_seconds"], 1800)
            archive(root, now - 3600, forecast=[{"datetime": iso(start + 3600), "carbonIntensity": 1}])
            with self.assertRaisesRegex(ValueError, "horizon"):
                forecast(policy(root), now, 1)

    def test_broken_manifest_line_and_invalid_newest_snapshot_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, now = Path(tmp), 1700001000
            manifest, record = archive(root, now)
            newer = record | {"retrieved_at": datetime.fromtimestamp(now - 10, timezone.utc).isoformat(),
                              "file": "missing.json.gz"}
            with manifest.open("a") as stream:
                stream.write('{"source": "electricitymaps-forecast", "sta\n')
                stream.write(json.dumps(newer) + "\n")
            values, evidence = forecast(policy(root), now, 1)
            self.assertEqual(evidence["file"], record["file"])
            self.assertEqual(evidence["skipped_manifest_lines"], 1)
            self.assertEqual(len(evidence["rejected_snapshots"]), 1)
            (root / record["file"]).unlink()
            with self.assertRaisesRegex(ValueError, "missing.json.gz"):
                forecast(policy(root), now, 1)


class VorgabePrognoseTests(unittest.TestCase):
    def test_generated_archive_is_marked_readable_and_leads_to_a_pause_for_every_release_phase(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uebung"))
        import vorgabe_prognose
        begin = 1795000000.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archiv"
            vorgabe_prognose.schreiben(root, beginn=begin, stunden=30, sauber=150, schmutzig=650,
                                       sauber_h=2, schmutzig_h=2)
            with self.assertRaises(SystemExit):
                vorgabe_prognose.schreiben(root, beginn=begin, stunden=30, sauber=150, schmutzig=650,
                                           sauber_h=2, schmutzig_h=2)
            records = [json.loads(line) for m in (root / "manifest").iterdir() for line in m.read_text().splitlines()]
            self.assertTrue(all(r["synthetisch"] for r in records))
            self.assertTrue(json.loads(gzip.decompress((root / records[0]["file"]).read_bytes()))["synthetisch"])
            rule = Policy(archive=str(root), slot_seconds=3600, step_seconds=1, work_kwh=0.433, idle_kwh=0.079,
                          transition_kwh=0.0007, transition_seconds=300, uncertainty_g_per_kwh=50,
                          joint_start=True)
            steps, budget = 230 * 60, 43200
            for phase in range(0, 4 * 3600, 600):
                release = begin + phase
                first = plan(rule, now=release, deadline=release + budget, remaining_steps=steps, starting=True)
                self.assertEqual(first["reason"], "start_with_pause_plan", phase)
                self.assertTrue(first["forecast"]["file"].startswith("synthetisch/"))
                start, paused = first["resume_at"], None
                for hour in range(1, 4):
                    now = start + hour * 3600
                    check = plan(rule, now=now, deadline=release + budget, remaining_steps=steps - hour * 3600)
                    if check["action"] == "pause":
                        paused = check
                        break
                self.assertIsNotNone(paused, phase)
                self.assertTrue(feasible_resume(rule, now=now + 30, resume_at=paused["resume_at"],
                                                deadline=release + budget, remaining_steps=steps - hour * 3600))


if __name__ == "__main__":
    unittest.main()
