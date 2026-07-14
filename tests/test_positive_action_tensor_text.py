from __future__ import annotations

from dataclasses import replace

import torch

from positive_action_tensor_text import (
    PositiveActionConfig,
    PositiveActionTensorLM,
    fit_positive_action_tensor,
)


def _model() -> PositiveActionTensorLM:
    torch.manual_seed(1)
    return PositiveActionTensorLM(
        torch.rand(5, 2) + 0.1,
        torch.rand(2, 5, 3) + 0.1,
        torch.rand(3, 5) + 0.1,
    )


def test_positive_process_distributions_are_complete() -> None:
    model = _model()
    symbols = torch.arange(5)
    torch.testing.assert_close(model.first_distribution(symbols).sum(1), torch.ones(5))
    previous = symbols.repeat_interleave(5)
    current = symbols.repeat(5)
    torch.testing.assert_close(
        model.distribution(previous, current).sum(1), torch.ones(25)
    )
    assert model.certificate()["valid"]


def test_action_changes_state_and_future_cannot_change_prediction() -> None:
    model = _model()
    previous = torch.tensor([0, 0])
    actions = torch.tensor([1, 2])
    assert not torch.allclose(
        model.distribution(previous, actions)[:1],
        model.distribution(previous, actions)[1:],
    )
    prefix = torch.tensor([[0, 1, 2], [3, 2, 1]])
    first = torch.cat((prefix, torch.zeros(2, 2, dtype=torch.long)), 1)
    second = torch.cat((prefix, torch.ones(2, 2, dtype=torch.long)), 1)
    torch.testing.assert_close(
        model.distribution(first[:, 0], first[:, 1]),
        model.distribution(second[:, 0], second[:, 1]),
    )


def test_loss_is_finite_and_storage_is_exact() -> None:
    model = _model()
    assert torch.isfinite(model.sequence_nll(torch.tensor([[0, 1, 2, 3]])))
    assert model.stored_scalars == 5 * 2 + 2 * 5 * 3 + 3 * 5
    assert sum(parameter.numel() for parameter in model.parameters()) == 0


def test_small_fit_is_positive_deterministic_and_finite() -> None:
    windows = torch.tensor(
        [
            [0, 1, 2, 0, 1],
            [1, 2, 0, 1, 2],
            [2, 0, 1, 2, 0],
            [0, 1, 2, 1, 0],
        ],
        dtype=torch.long,
    )
    config = replace(
        PositiveActionConfig(),
        first_rank=2,
        second_rank=2,
        first_nmf_iterations=20,
        second_nmf_iterations=20,
        refinement_steps=3,
        gauge_interval=1,
    )
    first, _ = fit_positive_action_tensor(
        windows,
        vocabulary=3,
        config=config,
        device=torch.device("cpu"),
    )
    second, _ = fit_positive_action_tensor(
        windows,
        vocabulary=3,
        config=config,
        device=torch.device("cpu"),
    )
    for name in ("initial", "action", "measurement"):
        torch.testing.assert_close(getattr(first, name), getattr(second, name))
        assert float(getattr(first, name).min()) > 0.0
    assert torch.isfinite(first.sequence_nll(windows))
    assert first.certificate()["valid"]
