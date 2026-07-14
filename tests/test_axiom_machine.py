from __future__ import annotations

import torch

from axiom_machine import AxiomMachine


def test_probability_is_positive_and_complete() -> None:
    model = AxiomMachine(rank=5, actions=3, outcomes=4)
    kernels = model.kernels
    assert bool((kernels >= 0).all())
    torch.testing.assert_close(
        kernels.sum(dim=(1, 3)), torch.ones(3, 5), atol=1e-6, rtol=0
    )


def test_prediction_and_conditioning_are_one_operation() -> None:
    torch.manual_seed(3)
    model = AxiomMachine(rank=4, actions=2, outcomes=3)
    state = model.start(7)
    action = torch.randint(0, 2, (7,))
    outcome = torch.randint(0, 3, (7,))
    predicted = model.predict(state, action)
    updated, evidence = model.step(state, action, outcome)
    torch.testing.assert_close(
        evidence, predicted.gather(1, outcome[:, None]).squeeze(1)
    )
    torch.testing.assert_close(updated.sum(1), torch.ones(7), atol=1e-6, rtol=0)


def test_streaming_state_does_not_grow_with_history() -> None:
    model = AxiomMachine(rank=6, actions=2, outcomes=2)
    for length in (1, 10, 1_000):
        actions = torch.zeros((1, length), dtype=torch.long)
        outcomes = torch.arange(length).remainder(2).unsqueeze(0)
        assert model.scan(actions, outcomes).shape == (1, 6)


def test_surprise_is_the_learning_objective() -> None:
    model = AxiomMachine(rank=3, actions=2, outcomes=2)
    state = model.start(8)
    loss = model.surprise(
        state, torch.randint(0, 2, (8,)), torch.randint(0, 2, (8,))
    )
    loss.backward()
    assert model.transition_logits.grad is not None
    assert model.emission_logits.grad is not None
    assert bool(torch.isfinite(model.transition_logits.grad).all())
    assert bool(torch.isfinite(model.emission_logits.grad).all())
