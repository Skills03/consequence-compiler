from __future__ import annotations

import unittest

import torch

from adaptive_hankel_discovery import (
    CandidatePoolNotCertified,
    FINITE_POOL_LIMITATION,
    OpaqueProbabilityOracle,
    ProbabilityObservation,
    benchmark_hidden_mechanisms,
    discover_adaptive_hankel,
    exhaustive_word_count,
)


def _rank_two_probability(word: tuple[int, ...]) -> float:
    hidden_probability = 1.0
    for action in word:
        hidden_probability = (
            0.7 + 0.3 * hidden_probability if action == 0 else 0.3 * hidden_probability
        )
    return 0.1 + 0.8 * hidden_probability


class _ScalarOnlyOracle:
    """Test double with no state, transition, label, or rank attributes."""

    __slots__ = ("calls",)

    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def observe(self, word: tuple[int, ...]) -> ProbabilityObservation:
        self.calls.append(word)
        return ProbabilityObservation(_rank_two_probability(word))


class AdaptiveHankelDiscoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.comparison = benchmark_hidden_mechanisms(verification_horizon=8)

    def test_information_directed_queries_beat_exhaustive_enumeration(self) -> None:
        self.assertEqual(
            tuple(result.discovered_rank for result in self.comparison),
            (1, 2, 3),
        )
        self.assertEqual(
            tuple(result.adaptive_queries for result in self.comparison),
            (7, 17, 31),
        )
        for result in self.comparison:
            self.assertEqual(result.exhaustive_queries, exhaustive_word_count(8))
            self.assertLess(result.adaptive_queries, result.exhaustive_queries)
            self.assertLess(result.query_fraction, 0.07)
            self.assertLess(result.exhaustive_pool_max_error, 1e-10)
            self.assertTrue(result.certificate_complete)
            self.assertFalse(result.state_labels_exposed)

    def test_rank_and_basis_are_updated_one_pivot_at_a_time(self) -> None:
        discovery = discover_adaptive_hankel(
            OpaqueProbabilityOracle(_rank_two_probability),
            verification_horizon=8,
        )

        self.assertEqual(discovery.model.rank, 2)
        self.assertEqual(len(discovery.prefixes), discovery.model.rank)
        self.assertEqual(len(discovery.suffixes), discovery.model.rank)
        self.assertEqual(len(discovery.refinements), 1)
        refinement = discovery.refinements[0]
        self.assertEqual((refinement.rank_before, refinement.rank_after), (1, 2))
        self.assertEqual(refinement.witness, refinement.prefix + refinement.suffix)
        self.assertGreater(refinement.confidence_adjusted_disagreement, 0.0)
        self.assertGreater(abs(refinement.schur_residual), 0.0)
        self.assertIn("leverage", {event.reason for event in discovery.query_trace})

    def test_certificate_names_every_finite_probe_and_disclaims_universality(
        self,
    ) -> None:
        discovery = discover_adaptive_hankel(
            OpaqueProbabilityOracle(_rank_two_probability),
            verification_horizon=8,
        )
        certificate = discovery.certificate

        self.assertTrue(certificate.complete)
        self.assertFalse(certificate.universal_equivalence)
        self.assertEqual(certificate.statement, FINITE_POOL_LIMITATION)
        self.assertIn("not universal equivalence", certificate.statement)
        self.assertEqual(certificate.missing_words, ())
        self.assertEqual(
            set(certificate.candidate_words), set(certificate.queried_words)
        )
        self.assertTrue(
            all(
                len(word) <= certificate.horizon for word in certificate.candidate_words
            )
        )
        self.assertLessEqual(certificate.max_confidence_error, certificate.epsilon)
        self.assertEqual(discovery.query_count, len(discovery.query_trace))

    def test_discovery_uses_only_the_scalar_oracle_surface(self) -> None:
        oracle = _ScalarOnlyOracle()
        discovery = discover_adaptive_hankel(oracle, verification_horizon=8)

        self.assertEqual(discovery.model.rank, 2)
        self.assertEqual(len(oracle.calls), discovery.query_count)
        self.assertEqual(len(set(oracle.calls)), discovery.query_count)
        self.assertFalse(hasattr(oracle, "rank"))
        self.assertFalse(hasattr(oracle, "state_labels"))
        self.assertFalse(hasattr(oracle, "transitions"))

    def test_query_trace_is_deterministic_on_cpu(self) -> None:
        first = discover_adaptive_hankel(
            OpaqueProbabilityOracle(_rank_two_probability),
            verification_horizon=8,
        )
        second = discover_adaptive_hankel(
            OpaqueProbabilityOracle(_rank_two_probability),
            verification_horizon=8,
        )

        self.assertEqual(first.query_trace, second.query_trace)
        self.assertEqual(first.refinements, second.refinements)
        self.assertTrue(torch.equal(first.model.initial, second.model.initial))
        for first_operator, second_operator in zip(
            first.model.operators, second.model.operators
        ):
            self.assertTrue(torch.equal(first_operator, second_operator))

    def test_uncertified_interval_cannot_stop_discovery(self) -> None:
        oracle = OpaqueProbabilityOracle(lambda _word: 0.4, radius=0.01)
        with self.assertRaisesRegex(CandidatePoolNotCertified, "without a certificate"):
            discover_adaptive_hankel(
                oracle,
                verification_horizon=8,
                epsilon=0.005,
            )


if __name__ == "__main__":
    unittest.main()
