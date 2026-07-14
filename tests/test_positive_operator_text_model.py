from __future__ import annotations

from dataclasses import replace

import torch

from positive_operator_text_model import (
    PositiveObservableOperatorModel,
    encode_example,
    pack_examples,
)
from predictive_text_benchmark import BenchmarkConfig, generate_benchmark


def test_encoding_does_not_include_the_target() -> None:
    dataset = generate_benchmark(
        BenchmarkConfig(
            train_size=8,
            validation_size=2,
            long_test_size=2,
            composition_test_size=2,
        )
    )
    example = dataset.train[0]
    altered = replace(example, target_token="obs:high" if example.target_index == 0 else "obs:low")
    original_encoding = encode_example(example)
    altered_encoding = encode_example(altered)
    assert original_encoding[:4] == altered_encoding[:4]
    assert original_encoding[4] != altered_encoding[4]


def test_positive_complete_operators_are_normalized() -> None:
    torch.manual_seed(3)
    model = PositiveObservableOperatorModel(state_size=5)
    operators = model.operators
    assert bool((operators >= 0.0).all())
    torch.testing.assert_close(
        operators.sum(dim=(1, 3)),
        torch.ones(model.action_count, model.state_size),
        atol=1e-6,
        rtol=0,
    )
    assert model.certificate()["valid"]


def test_filtering_and_predictions_remain_on_simplexes() -> None:
    torch.manual_seed(7)
    model = PositiveObservableOperatorModel(state_size=4)
    state = model.initial_state(32)
    for _ in range(100):
        actions = torch.randint(0, model.action_count, (32,))
        observations = torch.randint(0, model.observation_count, (32,))
        state, probability = model.filter_step(state, actions, observations)
        assert bool((state >= 0.0).all())
        assert bool((probability > 0.0).all())
        torch.testing.assert_close(state.sum(dim=1), torch.ones(32), atol=1e-6, rtol=0)
    predictions = model.observation_probabilities(state, torch.zeros(32, dtype=torch.long))
    torch.testing.assert_close(predictions.sum(dim=1), torch.ones(32), atol=1e-6, rtol=0)


def test_batched_forward_handles_variable_histories() -> None:
    dataset = generate_benchmark(
        BenchmarkConfig(
            train_size=16,
            validation_size=2,
            long_test_size=2,
            composition_test_size=2,
        )
    )
    batch = pack_examples(dataset.train)
    model = PositiveObservableOperatorModel(state_size=4)
    probabilities = model(batch)
    assert probabilities.shape == (16, 2)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(16), atol=1e-6, rtol=0)


def test_sequence_surprise_trains_on_visible_trajectory() -> None:
    dataset = generate_benchmark(
        BenchmarkConfig(
            train_size=16,
            validation_size=2,
            long_test_size=2,
            composition_test_size=2,
        )
    )
    model = PositiveObservableOperatorModel(state_size=4)
    loss = model.sequence_surprise(pack_examples(dataset.train))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.transition_logits.grad is not None
    assert model.emission_logits.grad is not None
    assert bool(torch.isfinite(model.transition_logits.grad).all())
    assert bool(torch.isfinite(model.emission_logits.grad).all())
