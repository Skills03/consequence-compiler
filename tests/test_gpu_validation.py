from __future__ import annotations

import unittest

from causal_machine.gpu_validation import run


class GroundingHardwareValidationTests(unittest.TestCase):
    def test_cpu_fallback_trains_and_reports_no_speed_claim(self) -> None:
        report = run(device="cpu", epochs=35)
        self.assertTrue(report["passed"])
        self.assertEqual(report["device"], "cpu")
        self.assertFalse(report["uses_gpu"])
        self.assertFalse(report["wall_time_is_efficiency_claim"])
        self.assertGreaterEqual(report["separation_margin"], 0.30)


if __name__ == "__main__":
    unittest.main()
