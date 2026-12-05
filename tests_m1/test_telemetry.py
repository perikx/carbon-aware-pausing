import unittest
from m1.telemetry import integrate, parse_power


class TelemetryTests(unittest.TestCase):
    def sample(self, second, power):
        return {"monotonic_ns": second * 10**9, "devices": [{"uuid": "gpu", "power_w": power}]}

    def test_unsupported_sensor_is_not_zero(self):
        result = parse_power("GPU-one, [N/A]\nGPU-two, 100.5\nGPU-three, nan")
        self.assertIsNone(result[0]["power_w"])
        self.assertEqual(result[1]["power_w"], 100.5)
        self.assertIsNone(result[2]["power_w"])

    def test_actual_intervals_are_integrated(self):
        result = integrate([self.sample(0, 100), self.sample(1, 200), self.sample(3, 100)], "gpu")
        self.assertAlmostEqual(result["covered_energy_kwh"], 450 / 3_600_000)
        self.assertEqual(result["coverage"], 1)

    def test_missing_samples_are_not_interpolated(self):
        result = integrate([self.sample(0, 100), self.sample(1, None), self.sample(2, 100)], "gpu")
        self.assertIsNone(result["covered_energy_kwh"])
        self.assertEqual(result["coverage"], 0)

    def test_long_gaps_are_not_bridged(self):
        result = integrate([self.sample(0, 100), self.sample(10, 100)], "gpu")
        self.assertEqual(result["coverage"], 0)

    def test_nonincreasing_timestamps_rejected(self):
        with self.assertRaises(ValueError):
            integrate([self.sample(1, 100), self.sample(1, 100)], "gpu")
