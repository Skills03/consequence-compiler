from __future__ import annotations

import torch

from mixed_instrument_text import MixedInstrumentLM


def test_mixed_instrument_is_exactly_complete() -> None:
    torch.manual_seed(1)
    model = MixedInstrumentLM(dimension=5, channels=2, vocabulary=7)
    operators = model.operators
    completeness = torch.einsum("vkij,vkil->jl", operators, operators)
    torch.testing.assert_close(completeness, torch.eye(5), atol=1e-6, rtol=1e-6)
    assert model.certificate()["valid"]


def test_density_state_remains_positive_and_normalized() -> None:
    torch.manual_seed(2)
    model = MixedInstrumentLM(dimension=5, channels=2, vocabulary=7)
    state = model.start(12)
    operators = model.operators
    for _ in range(30):
        probabilities = model.distribution(state, operators)
        torch.testing.assert_close(probabilities.sum(1), torch.ones(12))
        symbols = torch.randint(0, model.vocabulary, (12,))
        state, evidence = model.apply_instrument(state, symbols, operators)
        assert bool((evidence > 0.0).all())
        torch.testing.assert_close(
            state.diagonal(dim1=-2, dim2=-1).sum(1),
            torch.ones(12),
            atol=1e-5,
            rtol=1e-5,
        )
        assert float(torch.linalg.eigvalsh(state).min()) >= -1e-6


def test_two_channels_can_turn_a_pure_state_into_a_mixture() -> None:
    torch.manual_seed(3)
    model = MixedInstrumentLM(dimension=4, channels=2, vocabulary=5)
    vector = torch.randn(1, 4)
    vector = vector / vector.norm(dim=1, keepdim=True)
    pure = vector[:, :, None] @ vector[:, None, :]
    updated, _ = model.apply_instrument(pure, torch.tensor([2]))
    assert float((torch.linalg.eigvalsh(updated[0]) > 1e-6).sum()) >= 2


def test_loss_has_finite_gradients_and_matched_parameter_count() -> None:
    torch.manual_seed(4)
    model = MixedInstrumentLM()
    loss = model.sequence_nll(torch.randint(0, 256, (4, 17)))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.raw_operators.grad).all()
    assert sum(parameter.numel() for parameter in model.parameters()) == 32_768


def test_future_symbols_cannot_change_present_prediction() -> None:
    torch.manual_seed(5)
    model = MixedInstrumentLM(dimension=4, channels=2, vocabulary=7)
    prefix = torch.randint(0, 7, (3, 8))
    first = torch.cat((prefix, torch.zeros(3, 4, dtype=torch.long)), dim=1)
    second = torch.cat((prefix, torch.ones(3, 4, dtype=torch.long)), dim=1)
    torch.testing.assert_close(model.predict(first[:, :8]), model.predict(second[:, :8]))
