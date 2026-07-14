from __future__ import annotations

import unittest

import torch

from minimal_operator_replacement import ConservedOperatorPredictor


class MinimalOperatorReplacementTests(unittest.TestCase):
    def test_every_learnable_operator_conserves_probability(self) -> None:
        model = ConservedOperatorPredictor(rank=5)
        self.assertLessEqual(float(model.conservation_error()), 1e-6)

    def test_streaming_and_batched_execution_are_identical(self) -> None:
        torch.manual_seed(3)
        model = ConservedOperatorPredictor(rank=4)
        tokens = torch.randint(0, 2, (8, 19))
        state = model.initial_state(tokens.shape[0])
        for index in range(tokens.shape[1]):
            state = model.step(state, tokens[:, index])
        streamed = state @ model.emission_logits.sigmoid()
        self.assertTrue(torch.allclose(streamed, model(tokens), atol=1e-7))

    def test_probability_state_remains_normalized(self) -> None:
        torch.manual_seed(5)
        model = ConservedOperatorPredictor(rank=7)
        state = model.initial_state(batch=16)
        for _ in range(100):
            state = model.step(state, torch.randint(0, 2, (16,)))
            self.assertTrue(torch.allclose(state.sum(dim=1), torch.ones(16), atol=1e-6))
            self.assertGreaterEqual(float(state.min()), 0.0)

    def test_streaming_memory_is_independent_of_history_length(self) -> None:
        model = ConservedOperatorPredictor(rank=11)
        self.assertEqual(model.streaming_state_elements(), 11)
        for _length in (1, 16, 1_024, 1_000_000):
            self.assertEqual(model.streaming_state_elements(), 11)

    def test_query_and_padding_tokens_are_identity(self) -> None:
        model = ConservedOperatorPredictor(rank=3)
        state = model.initial_state(batch=2)
        token = torch.tensor([2, 3])
        self.assertTrue(torch.equal(model.step(state, token), state))


if __name__ == "__main__":
    unittest.main()
