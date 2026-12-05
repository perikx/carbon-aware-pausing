"""The dependency-free live K=1 recurrence must agree with the replay DP."""
import unittest
import numpy as np

from m1.carbon import Policy, _costs, decide
from replay.trace_replay import EnergyModel, JobShape, _values_after


class LiveReplayTests(unittest.TestCase):
    def test_scalar_costs_and_pessimistic_gate_match_replay(self):
        rng = np.random.default_rng(17)
        for _ in range(200):
            length, horizon = int(rng.integers(1, 6)), int(rng.integers(6, 12))
            values = rng.uniform(0, 900, horizon)
            p = Policy("unused", 3600, 3600, float(rng.uniform(.1, 1)), float(rng.uniform(0, .5)),
                       float(rng.uniform(0, .5)), 0, float(rng.uniform(0, 200)))
            energy = EnergyModel("live", p.work_kwh, p.idle_kwh, p.transition_kwh)
            shape = JobShape(length, 1, 1)
            replay_run, replay_paused, _ = _values_after(values[None, 1:], shape, energy)
            run, paused = _costs(values[1:].tolist(), length, p)
            np.testing.assert_allclose(run, replay_run[0, ::-1, 0])
            np.testing.assert_allclose(paused, replay_paused[0, ::-1, 1])
            work = p.work_kwh + p.idle_kwh
            nominal = work * values[0] + replay_run[0, 1, 0] > (
                (p.idle_kwh + p.transition_kwh) * values[0] + replay_paused[0, 0, 1])
            g_run, g_paused, _ = _values_after(values[None, 1:] + p.uncertainty_g_per_kwh, shape, energy)
            low, high = max(0, values[0] - p.uncertainty_g_per_kwh), values[0] + p.uncertainty_g_per_kwh
            gate = work * low + g_run[0, 1, 0] > (
                p.idle_kwh * low + p.transition_kwh * high + g_paused[0, 0, 1])
            self.assertEqual(decide(values.tolist(), length, p)["action"] == "pause", bool(nominal and gate))
