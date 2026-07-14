from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from statistics import fmean

from causal_machine.grounded_encoder import GroundedEncoder


POSITIVE_PAIRS = (
    (
        "At 08:00 relay alpha opened after the command.",
        "Later, the A-17 switch was in the open position.",
    ),
    (
        "At 08:00 relay beta opened after the command.",
        "Later, the B-29 switch was in the open position.",
    ),
    (
        "At 08:00 pump cedar stopped after overload.",
        "Subsequently, compressor C-4 was no longer running.",
    ),
)

ENTITY_TEXTS = tuple(text for pair in POSITIVE_PAIRS for text in pair)
NEGATIVE_PAIRS = tuple(
    (left, right)
    for left_index, left_pair in enumerate(POSITIVE_PAIRS)
    for right_pair in POSITIVE_PAIRS[left_index + 1 :]
    for left in left_pair
    for right in right_pair
)


class GroundedEncoderTests(unittest.TestCase):
    @staticmethod
    def make_encoder() -> GroundedEncoder:
        return GroundedEncoder(
            feature_dim=128,
            hidden_dim=32,
            embedding_dim=12,
            seed=19,
            device="cpu",
            learning_rate=0.025,
        )

    def test_cpu_contrastive_training_learns_pair_invariance(self) -> None:
        encoder = self.make_encoder()
        encoder.fit(POSITIVE_PAIRS, NEGATIVE_PAIRS, epochs=35)

        positive_similarity = fmean(
            encoder.similarity(left, right) for left, right in POSITIVE_PAIRS
        )
        negative_similarity = fmean(
            encoder.similarity(left, right) for left, right in NEGATIVE_PAIRS
        )

        self.assertEqual(encoder.device, "cpu")
        self.assertGreater(positive_similarity, negative_similarity + 0.35)
        self.assertLess(encoder.training_loss or 1.0, 0.10)

    def test_clustering_proposes_supported_grounded_predicates(self) -> None:
        encoder = self.make_encoder().fit(
            POSITIVE_PAIRS, NEGATIVE_PAIRS, epochs=35
        )
        positive_floor = min(
            encoder.similarity(left, right) for left, right in POSITIVE_PAIRS
        )
        negative_ceiling = max(
            encoder.similarity(left, right) for left, right in NEGATIVE_PAIRS
        )
        threshold = (positive_floor + negative_ceiling) / 2.0

        clusters = encoder.cluster(ENTITY_TEXTS, threshold)
        proposals = encoder.propose_predicates(
            ENTITY_TEXTS, threshold, min_support=2
        )

        self.assertEqual(
            {frozenset(cluster) for cluster in clusters},
            {frozenset(pair) for pair in POSITIVE_PAIRS},
        )
        self.assertEqual(len(proposals), len(POSITIVE_PAIRS))
        self.assertTrue(all(proposal.support == 2 for proposal in proposals))
        self.assertTrue(all(proposal.name.startswith("percept:") for proposal in proposals))
        self.assertTrue(all(proposal.cohesion > negative_ceiling for proposal in proposals))

    def test_training_is_deterministic_and_persists_exact_embeddings(self) -> None:
        first = self.make_encoder().fit(POSITIVE_PAIRS, NEGATIVE_PAIRS, epochs=30)
        second = self.make_encoder().fit(POSITIVE_PAIRS, NEGATIVE_PAIRS, epochs=30)
        self.assertEqual(first.encode(ENTITY_TEXTS), second.encode(ENTITY_TEXTS))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grounded_encoder.json"
            first.save(path)
            restored = GroundedEncoder.load(path, device="cpu")

        self.assertEqual(first.encode(ENTITY_TEXTS), restored.encode(ENTITY_TEXTS))
        self.assertEqual(first.training_steps, restored.training_steps)
        self.assertEqual(first.training_loss, restored.training_loss)
        self.assertEqual(restored.device, "cpu")


if __name__ == "__main__":
    unittest.main()
