from __future__ import annotations

from itertools import product
import unittest

from minimal_quotient_discovery_test import (
    TerminalOracle,
    discover_quotient,
    predict,
)


class CounterexampleGuidedDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.oracle = TerminalOracle()
        (
            self.initial_state,
            self.transitions,
            self.outputs,
            self.refinements,
        ) = discover_quotient(self.oracle, verification_horizon=7)

    def test_recovers_state_only_from_terminal_counterexamples(self) -> None:
        self.assertEqual(len(self.transitions), 4)
        self.assertEqual(set(self.outputs), {0, 1})
        self.assertEqual(self.refinements[0]["states_before"], 1)
        self.assertEqual(self.refinements[0]["counterexample"], "11")
        self.assertTrue(set(self.oracle.cache.values()) <= {0, 1})

    def test_four_states_are_necessary(self) -> None:
        representatives = [(), (1,), (1, 1), (1, 1, 1)]
        suffixes = [(), (1,), (1, 1), (1, 1, 1)]
        signatures = {
            tuple(self.oracle.query(prefix + suffix) for suffix in suffixes)
            for prefix in representatives
        }
        self.assertEqual(len(signatures), 4)

    def test_extrapolates_beyond_every_training_experiment(self) -> None:
        for length in range(8, 13):
            for sequence in product((0, 1), repeat=length):
                expected = int(sum(sequence) % 4 in (0, 1))
                actual = predict(
                    sequence,
                    self.initial_state,
                    self.transitions,
                    self.outputs,
                )
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
