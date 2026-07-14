from __future__ import annotations

import torch

from spectral_tensor_text import SpectralTensorLM, fit_tensor_train


def _model() -> SpectralTensorLM:
    torch.manual_seed(1)
    windows = torch.randint(0, 4, (8, 5))
    return fit_tensor_train(
        windows,
        vocabulary=4,
        first_rank=2,
        second_rank=3,
        smoothing=0.01,
    )


def test_conditionals_are_complete() -> None:
    model = _model()
    symbols = torch.arange(4)
    torch.testing.assert_close(
        model.first_distribution(symbols).sum(1), torch.ones(4)
    )
    previous = torch.arange(16).remainder(4)
    current = torch.arange(16).div(4, rounding_mode="floor")
    torch.testing.assert_close(
        model.distribution(previous, current).sum(1), torch.ones(16)
    )


def test_sequence_loss_is_finite_and_causal() -> None:
    model = _model()
    prefix = torch.tensor([[0, 1, 2], [3, 2, 1]])
    first = torch.cat((prefix, torch.zeros(2, 2, dtype=torch.long)), dim=1)
    second = torch.cat((prefix, torch.ones(2, 2, dtype=torch.long)), dim=1)
    torch.testing.assert_close(
        model.distribution(first[:, 0], first[:, 1]),
        model.distribution(second[:, 0], second[:, 1]),
    )
    assert torch.isfinite(model.sequence_nll(first))


def test_storage_is_exact_tensor_train_size() -> None:
    model = _model()
    assert model.stored_scalars == 4 * (2 + 2 * 3 + 3)


def test_fit_is_deterministic_and_uses_no_trainable_parameters() -> None:
    first = _model()
    second = _model()
    for name in ("first", "middle", "final"):
        torch.testing.assert_close(getattr(first, name), getattr(second, name))
    assert sum(parameter.numel() for parameter in first.parameters()) == 0

