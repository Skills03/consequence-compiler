from __future__ import annotations

from itertools import product
import unittest

from stochastic_quotient_discovery_test import (
    StochasticTerminalOracle,
    discover_epsilon_quotient,
)


class StochasticQuotientDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.oracle = StochasticTerminalOracle(seed=23)
        self.model = discover_epsilon_quotient(
            self.oracle, verification_horizon=7, epsilon=0.2
        )

    def test_noise_does_not_create_or_hide_states(self) -> None:
        self.assertEqual(len(self.model.transitions), 4)
        self.assertEqual(self.model.refinements[0]["states_before"], 1)
        self.assertEqual(self.model.refinements[0]["counterexample"], "11")

    def test_all_used_confidence_intervals_cover_the_truth(self) -> None:
        for sequence, evidence in self.oracle.cache.items():
            error = abs(evidence.mean - self.oracle.true_probability(sequence))
            self.assertLessEqual(error, self.oracle.radius(evidence.trials))

    def test_probability_extrapolates_beyond_all_training_experiments(self) -> None:
        for length in range(8, 13):
            for sequence in product((0, 1), repeat=length):
                self.assertAlmostEqual(
                    self.model.predict(sequence),
                    self.oracle.true_probability(sequence),
                    delta=0.05,
                )

    def test_identical_action_responses_remain_one_state(self) -> None:
        oracle = StochasticTerminalOracle(
            probabilities=(0.5, 0.5, 0.5, 0.5), seed=29
        )
        model = discover_epsilon_quotient(
            oracle, verification_horizon=5, epsilon=0.2
        )
        self.assertEqual(len(model.transitions), 1)
        self.assertEqual(model.refinements, ())


if __name__ == "__main__":
    unittest.main()
