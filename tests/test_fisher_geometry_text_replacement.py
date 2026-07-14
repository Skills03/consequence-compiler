from __future__ import annotations

import torch

from fisher_geometry_text_replacement import FisherGeometryTextModel
from positive_operator_text_model import pack_examples
from predictive_text_benchmark import BenchmarkConfig, generate_benchmark


def _batch():
    dataset = generate_benchmark(
        BenchmarkConfig(
            train_size=16,
            validation_size=2,
            long_test_size=2,
            composition_test_size=2,
        )
    )
    return pack_examples(dataset.train)


def test_actions_are_isometries_and_measurements_are_complete() -> None:
    for chart in ("exponential", "cayley", "givens"):
        model = FisherGeometryTextModel(rank=5, chart=chart)
        actions = model.actions
        identity = torch.eye(5).expand_as(actions)
        torch.testing.assert_close(
            actions.transpose(-1, -2) @ actions, identity, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(model.emissions.sum(1), torch.ones(5))
        torch.testing.assert_close(model.start(3).square().sum(1), torch.ones(3))
        assert model.certificate()["valid"]


def test_observation_is_fisher_projection() -> None:
    model = FisherGeometryTextModel(rank=5)
    state = model.start(8)
    observation = torch.arange(8).remainder(2)
    updated, evidence = model.observe(state, observation)
    assert bool((evidence > 0).all())
    torch.testing.assert_close(updated.square().sum(1), torch.ones(8))


def test_direct_givens_action_equals_composed_group_element() -> None:
    model = FisherGeometryTextModel(rank=5, chart="givens")
    state = torch.randn(8, 5)
    state = state / state.norm(dim=1, keepdim=True)
    action = torch.arange(8).remainder(2)
    expected = torch.bmm(model.actions[action], state.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(model.act(state, action), expected, atol=1e-6, rtol=1e-6)


def test_predictions_are_complete_after_variable_histories() -> None:
    model = FisherGeometryTextModel(rank=5)
    probabilities = model(_batch())
    assert probabilities.shape == (16, 2)
    assert bool((probabilities >= 0).all())
    torch.testing.assert_close(probabilities.sum(1), torch.ones(16))


def test_sequence_surprise_uses_visible_action_measurement_path() -> None:
    model = FisherGeometryTextModel(rank=5)
    loss = model.sequence_surprise(_batch())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )


def test_rank_five_model_is_minimal_in_parameter_count() -> None:
    model = FisherGeometryTextModel(rank=5)
    assert sum(parameter.numel() for parameter in model.parameters()) == 35
