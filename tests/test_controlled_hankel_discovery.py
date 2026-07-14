from __future__ import annotations

from itertools import product
import unittest

import torch

from controlled_hankel_discovery_test import (
    StochasticDynamicsOracle,
    discover_controlled_hankel,
)


class ControlledHankelDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.oracle = StochasticDynamicsOracle(seed=41)
        cls.discovery = discover_controlled_hankel(
            cls.oracle, verification_horizon=7
        )

    def test_counterexample_discovers_minimal_rank(self) -> None:
        self.assertEqual(self.discovery.model.rank, 2)
        self.assertEqual(self.discovery.refinements[0]["rank_before"], 1)
        self.assertEqual(self.discovery.refinements[0]["counterexample"], "1")
        self.assertGreater(
            self.discovery.model.singular_values[1],
            2.0 * self.discovery.model.noise_floor,
        )

    def test_confidence_budget_covers_every_shifted_hankel_word(self) -> None:
        self.assertEqual(self.oracle.max_sequence_length, 15)
        self.assertEqual(self.oracle.max_words, 2**16 - 1)

    def test_rank_two_is_mathematically_necessary(self) -> None:
        prefixes = ((), (1,))
        suffixes = ((), (1,))
        exact_hankel = torch.tensor(
            [
                [
                    self.oracle.true_probability(prefix + suffix)
                    for suffix in suffixes
                ]
                for prefix in prefixes
            ],
            dtype=torch.float64,
        )
        self.assertEqual(int(torch.linalg.matrix_rank(exact_hankel)), 2)

    def test_exact_history_quotient_is_not_finite(self) -> None:
        probabilities = {
            self.oracle.true_probability((1,) * length) for length in range(13)
        }
        self.assertEqual(len(probabilities), 13)

    def test_conservation_is_shared_by_every_action(self) -> None:
        invariant = self.discovery.model.invariant
        self.assertIsNotNone(invariant)
        for operator in self.discovery.model.operators:
            self.assertTrue(
                torch.allclose(operator @ invariant, invariant, atol=1e-12)
            )

    def test_extrapolates_stochastic_probabilities(self) -> None:
        for length in range(8, 13):
            for sequence in product((0, 1), repeat=length):
                self.assertAlmostEqual(
                    self.discovery.model.predict(sequence),
                    self.oracle.true_probability(sequence),
                    delta=0.03,
                )


if __name__ == "__main__":
    unittest.main()
