from __future__ import annotations

import torch

from closed_action_text import ClosedActionLM


def _model() -> ClosedActionLM:
    torch.manual_seed(1)
    return ClosedActionLM(
        torch.rand(7, 2) + 0.1,
        torch.rand(7, 3) + 0.1,
        torch.rand(3, 2, 4) + 0.1,
        torch.rand(4, 2) + 0.1,
        torch.rand(4, 7) + 0.1,
    )


def test_closed_action_distributions_and_states_are_normalized() -> None:
    model = _model()
    symbols = torch.arange(7)
    torch.testing.assert_close(model.first_distribution(symbols).sum(1), torch.ones(7))
    state = model.local_state(symbols, symbols.roll(1))
    torch.testing.assert_close(state.sum(1), torch.ones(7))
    for offset in range(20):
        state = model.apply_action(state, symbols.roll(offset % 7))
        torch.testing.assert_close(state.sum(1), torch.ones(7))
        torch.testing.assert_close(model.distribution(state).sum(1), torch.ones(7))
    assert model.certificate()["valid"]


def test_recurrent_prediction_is_causal_and_finite() -> None:
    model = _model()
    prefix = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
    first = torch.cat((prefix, torch.zeros(2, 3, dtype=torch.long)), 1)
    second = torch.cat((prefix, torch.ones(2, 3, dtype=torch.long)), 1)
    torch.testing.assert_close(model.predict(first[:, :4]), model.predict(second[:, :4]))
    assert torch.isfinite(model.sequence_nll(first))


def test_matched_model_has_exact_storage_and_constant_state() -> None:
    model = ClosedActionLM(
        torch.ones(256, 5),
        torch.ones(256, 74),
        torch.ones(74, 5, 21),
        torch.ones(21, 5),
        torch.ones(21, 256),
    )
    assert model.stored_scalars == 33_475
    assert model.local_state(torch.tensor([0]), torch.tensor([1])).shape == (1, 21)
    assert sum(parameter.numel() for parameter in model.parameters()) == 0
