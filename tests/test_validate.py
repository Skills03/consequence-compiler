from __future__ import annotations

import sys
import unittest

from causal_machine.validate import build_steps


class ValidationPlanTests(unittest.TestCase):
    def test_full_plan_orders_status_after_all_evidence_producers(self) -> None:
        steps = build_steps()
        names = tuple(step.name for step in steps)
        self.assertEqual(names[0:2], ("compile", "unit_tests"))
        self.assertEqual(names[-1], "revolution_status")
        self.assertIn("causal_process_benchmark", names)
        self.assertTrue(all(step.arguments[0] == sys.executable for step in steps))

    def test_primary_benchmark_can_be_skipped_explicitly(self) -> None:
        names = tuple(
            step.name for step in build_steps(include_primary_benchmark=False)
        )
        self.assertNotIn("causal_process_benchmark", names)
        self.assertIn("open_world_benchmark", names)


if __name__ == "__main__":
    unittest.main()
