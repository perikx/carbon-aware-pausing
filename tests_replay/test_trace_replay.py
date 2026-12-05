"""Trace replay against the analytical prototype (needs numpy; pandas for ci_de).

    python3 -m unittest discover -s tests_replay -v
"""

from __future__ import annotations

import io
import unittest

import numpy as np

from prototype.scheduler_model import (
    CheckpointOverhead,
    Segment,
    TrainingJob,
    schedule_checkpoint_aware,
    schedule_fixed_window_start_only,
    schedule_immediate,
    schedule_start_only,
)
from replay.trace_replay import (
    FIXED_WINDOW_SLOTS,
    EnergyModel,
    GaussianIID,
    HorizonAR1,
    HorizonAR1Revised,
    JobShape,
    Perfect,
    Persistence,
    _values_after,
    issue_at_release,
    release_slots,
    run_dp_policy,
    run_policies,
)


class Exact(Perfect):
    """Perfect forecast that run_policies does not short-cut to the oracle."""


def prototype_job(release: int, shape: JobShape, energy: EnergyModel) -> TrainingJob:
    segments = tuple(Segment(f"s{i}", (energy.work_kwh,)) for i in range(shape.length))
    return TrainingJob(segments, release, release + shape.horizon)


def random_case(rng: np.random.Generator):
    length = int(rng.integers(1, 6))
    shape = JobShape(length, float(rng.choice([0.0, 0.25, 0.5, 1.0, 1.5])), int(rng.integers(0, 4)))
    energy = EnergyModel(
        "t",
        float(rng.uniform(0.1, 2.0)),
        float(rng.choice([0.0, rng.uniform(0.01, 0.5)])),
        float(rng.choice([0.0, rng.uniform(0.0, 1.0)])),
    )
    actual = rng.uniform(0.0, 500.0, size=60).round(0)
    releases = np.sort(rng.choice(np.arange(30), size=4, replace=False)).astype(np.int64)
    return shape, energy, actual, releases


class PrototypeEquivalenceTests(unittest.TestCase):
    def test_policies_match_the_prototype_on_random_instances(self) -> None:
        rng = np.random.default_rng(7)
        for case in range(300):
            shape, energy, actual, releases = random_case(rng)
            outcomes = run_policies(
                actual, releases, shape, energy, Exact(actual), ("A", "B", "C", "D", "O-F", "O-H")
            )
            overhead = CheckpointOverhead(checkpoint_energy_kwh=(energy.transition_kwh,))
            for n, release in enumerate(releases):
                job = prototype_job(int(release), shape, energy)
                idle = energy.idle_kwh
                oracle = schedule_checkpoint_aware(
                    job, actual, overhead, max_pauses=shape.max_pauses, idle_energy_kwh_per_slot=idle
                )
                expected = {
                    "A": schedule_immediate(job, actual, idle_energy_kwh_per_slot=idle),
                    "B": schedule_fixed_window_start_only(
                        job, actual, window_slots=FIXED_WINDOW_SLOTS, idle_energy_kwh_per_slot=idle
                    ),
                    "C": schedule_start_only(job, actual, idle_energy_kwh_per_slot=idle),
                    "D": oracle,
                    "O-F": oracle,
                    "O-H": oracle,
                }
                for policy, schedule in expected.items():
                    with self.subTest(case=case, job=n, policy=policy):
                        self.assertAlmostEqual(
                            outcomes[policy].emissions_g[n], schedule.total_emissions_g, places=6
                        )
                self.assertLessEqual(outcomes["D"].pauses[n], shape.max_pauses)

    def test_value_function_equals_prototype_optimum_from_release(self) -> None:
        rng = np.random.default_rng(11)
        for case in range(100):
            shape, energy, actual, releases = random_case(rng)
            planned = actual[releases[:, None] + np.arange(shape.horizon)[None, :]]
            # one extra leading slot that is never worked: value_wait at slot 0
            padded = np.concatenate([np.zeros((len(releases), 1)), planned], axis=1)
            _, _, value_wait = _values_after(padded[:, 1:], shape, energy)
            overhead = CheckpointOverhead(checkpoint_energy_kwh=(energy.transition_kwh,))
            for n, release in enumerate(releases):
                oracle = schedule_checkpoint_aware(
                    prototype_job(int(release), shape, energy),
                    actual,
                    overhead,
                    max_pauses=shape.max_pauses,
                    idle_energy_kwh_per_slot=energy.idle_kwh,
                )
                with self.subTest(case=case, job=n):
                    self.assertAlmostEqual(value_wait[n], oracle.total_emissions_g, places=6)


class OnlinePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        hours = np.arange(24 * 30)
        self.actual = 300 + 120 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 30, hours.size)
        self.releases = np.arange(48, 24 * 25, 5, dtype=np.int64)
        self.shape = JobShape(8, 1.0, 3)
        self.energy = EnergyModel("t", 0.4, 0.02, 0.0003)

    def test_noisy_forecasts_keep_deadline_and_budget_and_never_beat_the_oracle(self) -> None:
        for forecast in (
            GaussianIID(self.actual, share=0.05, max_lead=40, seed=1),
            HorizonAR1(self.actual, sigma0=0.08, sigma_max=0.16, ramp=72, rho=0.9, max_lead=40, seed=1),
            Persistence(self.actual),
        ):
            outcomes = run_policies(self.actual, self.releases, self.shape, self.energy, forecast)
            oracle = outcomes["O-H"].emissions_g
            for policy, outcome in outcomes.items():
                with self.subTest(forecast=forecast.name, policy=policy):
                    self.assertTrue((outcome.completion <= self.shape.horizon).all())
                    self.assertTrue((outcome.pauses <= self.shape.max_pauses).all())
                    self.assertTrue((outcome.emissions_g >= oracle - 1e-9).all())

    def test_d_follows_the_oracle_under_a_perfect_forecast(self) -> None:
        outcomes = run_policies(self.actual, self.releases, self.shape, self.energy, Exact(self.actual))
        for policy in ("D", "D-gate", "D-replan", "O-F"):
            np.testing.assert_allclose(outcomes[policy].emissions_g, outcomes["O-H"].emissions_g)

    def test_gate_is_a_no_op_without_forecast_uncertainty(self) -> None:
        outcomes = run_policies(
            self.actual, self.releases, self.shape, self.energy, Exact(self.actual), ("D", "D-gate")
        )
        np.testing.assert_array_equal(outcomes["D"].emissions_g, outcomes["D-gate"].emissions_g)

    def test_gate_blocks_a_pause_inside_the_forecast_band(self) -> None:
        # The pause saves 1 kWh * (300 - 280) = 20 g nominally, but with a
        # band of 17 g the worst case is 1 kWh * (283 - 297) < 0.
        actual = np.array([300.0, 300.0, 280.0] + [300.0] * 40)

        class Band(Perfect):
            def half_width(self, issue, slots, value):
                return np.full_like(value, 17.0)

        shape = JobShape(2, 0.5, 1)
        energy = EnergyModel("t", 1.0, 0.0, 0.0)
        releases = np.array([0], dtype=np.int64)
        outcomes = run_policies(actual, releases, shape, energy, Band(actual), ("C", "D", "D-gate"))
        self.assertEqual(outcomes["D"].pauses[0], 1)
        self.assertEqual(outcomes["D"].emissions_g[0], 580.0)
        self.assertEqual(outcomes["D-gate"].pauses[0], 0)
        self.assertEqual(outcomes["D-gate"].emissions_g[0], 600.0)

    def test_conservative_d_equals_c_when_the_gate_blocks_every_pause(self) -> None:
        class Wide(GaussianIID):
            def half_width(self, issue, slots, value):
                return np.full_like(value, 1e6)

        forecast = Wide(self.actual, share=0.05, max_lead=40, seed=2)
        outcomes = run_policies(
            self.actual, self.releases, self.shape, self.energy, forecast, ("C", "D", "D-vorsichtig")
        )
        np.testing.assert_allclose(outcomes["D-vorsichtig"].emissions_g, outcomes["C"].emissions_g)
        self.assertTrue((outcomes["D-vorsichtig"].pauses == 0).all())
        self.assertTrue((outcomes["D"].pauses > 0).any())

    def test_committed_resume_keeps_the_resume_slot_of_the_pause_decision(self) -> None:
        # Forecast issued at release says slots 1-2 are dirty and 3 clean; the
        # forecast issued later says 3 is dirty.  D keeps the resume at 3,
        # D-replan follows the newer forecast.
        actual = np.array([100.0, 900.0, 900.0, 100.0, 100.0, 100.0] + [100.0] * 30)

        class Shifting(Perfect):
            def __call__(self, issue, slots):
                value = self.actual[slots].copy()
                value[(issue[:, None] >= 2) & (slots == 3)] = 2000.0
                return value

        shape = JobShape(2, 1.0, 1)
        energy = EnergyModel("t", 1.0, 0.0, 0.0)
        releases = np.array([0], dtype=np.int64)
        forecast = Shifting(actual)
        d = run_dp_policy(actual, releases, shape, energy, forecast, run_policies.__globals__["issue_committed"])
        replan = run_dp_policy(actual, releases, shape, energy, forecast, run_policies.__globals__["issue_now"])
        self.assertEqual(d.emissions_g[0], 200.0)  # work at 0 and 3
        self.assertEqual(replan.emissions_g[0], 1000.0)  # moves the resume to 2


class ForecastTests(unittest.TestCase):
    def test_persistence_uses_only_values_known_at_issue(self) -> None:
        rng = np.random.default_rng(5)
        actual = rng.uniform(0, 500, 200)
        issue = np.array([60, 100], dtype=np.int64)
        slots = issue[:, None] + np.arange(50)[None, :]
        before = Persistence(actual)(issue, slots)
        changed = actual.copy()
        changed[60:] += 1000.0
        after = Persistence(changed)(issue, slots)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(Persistence(actual)(issue, slots)[:, :24], actual[slots[:, :24] - 24])

    def test_forecasts_are_deterministic_per_issue_time(self) -> None:
        actual = np.full(100, 300.0)
        for make in (
            lambda: GaussianIID(actual, share=0.05, max_lead=20, seed=9),
            lambda: HorizonAR1(actual, sigma0=0.08, sigma_max=0.16, ramp=72, rho=0.9, max_lead=20, seed=9),
        ):
            first, second = make(), make()
            issue = np.array([10, 10, 11], dtype=np.int64)
            slots = issue[:, None] + np.arange(15)[None, :]
            a, b = first(issue, slots), second(issue, slots)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a[0], a[1])
            self.assertFalse(np.array_equal(a[0, 1:], a[2, :-1]))

    def test_revised_forecast_keeps_the_error_of_a_target_hour_across_issues(self) -> None:
        rng = np.random.default_rng(4)
        actual = rng.uniform(100, 500, 300)
        common = dict(sigma0=0.08, sigma_max=0.16, ramp=72, rho=0.9, max_lead=40, seed=9)
        issue = np.array([50, 60], dtype=np.int64)
        slots = issue[:, None] + np.arange(30)[None, :]
        np.testing.assert_allclose(
            HorizonAR1Revised(actual, persistent_share=0.0, **common)(issue, slots),
            HorizonAR1(actual, **common)(issue, slots),
        )
        sticky = HorizonAR1Revised(actual, persistent_share=1.0, **common)
        same_lead = np.array([[70], [70]], dtype=np.int64)
        values = sticky(np.array([60, 60], dtype=np.int64), same_lead)
        np.testing.assert_array_equal(values[0], values[1])
        # same target hour, issued 10 h apart: only sigma(lead) differs
        early = sticky(np.array([50], dtype=np.int64), np.array([[70]], dtype=np.int64))
        late = sticky(np.array([60], dtype=np.int64), np.array([[70]], dtype=np.int64))
        z_early = (early / actual[70] - 1) / sticky.sigma[20]
        z_late = (late / actual[70] - 1) / sticky.sigma[10]
        np.testing.assert_allclose(z_early, z_late)

    def test_release_slots_start_on_full_hours_with_history(self) -> None:
        hours = np.arange(np.datetime64("2019-01-01T00:00"), np.datetime64("2019-01-04T00:00"), np.timedelta64(1, "h"))
        slots = release_slots(hours, every=6, history=24, tail=12)
        self.assertEqual(slots.tolist(), [24, 30, 36, 42, 48, 54, 60])


class CarbonIntensityTests(unittest.TestCase):
    def test_hourly_proxy_weights_used_types_and_skips_excluded(self) -> None:
        import pandas as pd

        from replay.ci_de import IPCC_AR5_MEDIAN, hourly_utc, intensity, tranberg_factors

        index = pd.date_range("2019-03-31 00:00", periods=16, freq="15min", tz="Europe/Berlin")
        frame = pd.DataFrame(
            {
                "Fossil Hard coal": [100.0] * 16,
                "Wind Onshore": [300.0] * 16,
                "Hydro Pumped Storage": [-50.0] * 16,
                "Waste": [1000.0] * 16,
            },
            index=index,
        )
        frame.iloc[5, 0] = np.nan
        hourly, filled = hourly_utc(frame)
        self.assertEqual(filled, {"Fossil Hard coal": 1})
        self.assertEqual(str(hourly.index.tz), "UTC")
        self.assertEqual(len(hourly), 4)
        ci = intensity(hourly, IPCC_AR5_MEDIAN)
        self.assertAlmostEqual(float(ci.iloc[0]), (100 * 820 + 300 * 11) / 400)

        text = "# comment\nenergy_type,AT,DE\n" + "\n".join(
            f"{row},1,{value}"
            for row, value in (
                ("coal", 1160), ("gas", 533), ("oil", 875), ("biomass_cogeneration", 50.4),
                ("geothermal", 0.1), ("hydropower_run-of-river", 0.02), ("hydropower_reservoir", 44.8),
                ("nuclear", 9.37), ("solar", 0.004), ("wind", 0.165),
            )
        )
        factors = tranberg_factors(io.StringIO(text).read())
        self.assertEqual(factors["Fossil Brown coal/Lignite"], 1160.0)
        self.assertEqual(factors["Wind Offshore"], 0.165)


if __name__ == "__main__":
    unittest.main()
