from __future__ import annotations

import torch

from geometric_instrument_text import CompleteOperatorLM, GeometricInstrumentLM


def test_instrument_is_complete() -> None:
    torch.manual_seed(1)
    model = GeometricInstrumentLM(rank=5, vocabulary=7)
    emissions = model.emissions
    directions = torch.nn.functional.normalize(model.action_vectors, dim=1)
    reference = torch.nn.functional.normalize(model.reference_vector, dim=0)
    identity = torch.eye(model.rank)
    reference_reflection = identity - 2.0 * torch.outer(reference, reference)
    completeness = torch.zeros_like(identity)
    for symbol in range(model.vocabulary):
        symbol_reflection = identity - 2.0 * torch.outer(
            directions[symbol], directions[symbol]
        )
        measurement = torch.diag(emissions[:, symbol].sqrt())
        operator = symbol_reflection @ reference_reflection @ measurement
        completeness += operator.T @ operator
    torch.testing.assert_close(completeness, identity, atol=1e-5, rtol=1e-5)
    assert model.certificate()["valid"]


def test_prediction_and_state_stay_normalized() -> None:
    torch.manual_seed(2)
    model = GeometricInstrumentLM(rank=8, vocabulary=11)
    state = model.start(16)
    for _ in range(100):
        probabilities = model.distribution(state)
        torch.testing.assert_close(probabilities.sum(1), torch.ones(16))
        symbols = torch.randint(0, model.vocabulary, (16,))
        state, evidence = model.apply_instrument(state, symbols)
        assert bool((evidence > 0).all())
        torch.testing.assert_close(state.square().sum(1), torch.ones(16), atol=1e-5, rtol=1e-5)


def test_future_bytes_cannot_change_present_prediction() -> None:
    torch.manual_seed(3)
    model = GeometricInstrumentLM(rank=8, vocabulary=11)
    prefix = torch.randint(0, model.vocabulary, (4, 12))
    first = torch.cat((prefix, torch.zeros(4, 5, dtype=torch.long)), dim=1)
    second = torch.cat((prefix, torch.ones(4, 5, dtype=torch.long)), dim=1)
    torch.testing.assert_close(model.predict(first[:, :12]), model.predict(second[:, :12]))


def test_sequence_loss_has_finite_gradients() -> None:
    torch.manual_seed(4)
    model = GeometricInstrumentLM(rank=8, vocabulary=11)
    tokens = torch.randint(0, model.vocabulary, (6, 17))
    loss = model.sequence_nll(tokens)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )


def test_parameter_count_and_state_are_fixed() -> None:
    model = GeometricInstrumentLM(rank=64)
    assert sum(parameter.numel() for parameter in model.parameters()) == 32_896
    assert model.start(3).shape == (3, 64)


def test_action_has_an_exact_identity_limit() -> None:
    torch.manual_seed(5)
    model = GeometricInstrumentLM(rank=8, vocabulary=11)
    with torch.no_grad():
        model.action_vectors.copy_(model.reference_vector.expand_as(model.action_vectors))
    state = torch.randn(6, model.rank)
    state = state / state.norm(dim=1, keepdim=True)
    emissions = torch.ones(model.rank, model.vocabulary) / model.vocabulary
    acted, _ = model.apply_instrument(
        state, torch.arange(6).remainder(model.vocabulary), emissions
    )
    torch.testing.assert_close(acted, state, atol=1e-6, rtol=1e-6)


def test_general_operators_are_complete_without_a_penalty() -> None:
    torch.manual_seed(6)
    model = CompleteOperatorLM(rank=5, vocabulary=7)
    operators = model.operators
    completeness = torch.einsum("vji,vjk->ik", operators, operators)
    torch.testing.assert_close(completeness, torch.eye(5), atol=1e-6, rtol=1e-6)
    assert model.certificate()["valid"]


def test_general_operator_predictions_and_updates_are_normalized() -> None:
    torch.manual_seed(7)
    model = CompleteOperatorLM(rank=5, vocabulary=7)
    state = model.start(12)
    operators = model.operators
    for _ in range(50):
        probabilities = model.distribution(state, operators)
        torch.testing.assert_close(probabilities.sum(1), torch.ones(12))
        symbols = torch.randint(0, model.vocabulary, (12,))
        state, evidence = model.apply_operator(state, symbols, operators)
        assert bool((evidence > 0).all())
        torch.testing.assert_close(state.square().sum(1), torch.ones(12), atol=1e-5, rtol=1e-5)


def test_general_operator_has_finite_gradients_and_matched_size() -> None:
    torch.manual_seed(8)
    model = CompleteOperatorLM(rank=11)
    loss = model.sequence_nll(torch.randint(0, 256, (4, 17)))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == 30_987
