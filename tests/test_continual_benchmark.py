from __future__ import annotations

import unittest

from causal_machine.continual_benchmark import run


class ContinualBenchmarkTests(unittest.TestCase):
    def test_online_learning_retains_prior_domain(self) -> None:
        result = run(seed=31)
        self.assertEqual(result.domain_a_before, 1.0)
        self.assertEqual(result.domain_b_before, 0.0)
        self.assertEqual(result.domain_b_after, 1.0)
        self.assertEqual(result.retention, 1.0)
        self.assertTrue(result.survived_restart)


if __name__ == "__main__":
    unittest.main()
