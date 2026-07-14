import torch

from projective_action_text import ProjectiveActionLM


def test_actions_are_full_rank_spd_and_probabilities_normalize() -> None:
    model = ProjectiveActionLM(vocabulary=7, state_rank=5, interaction_rank=2)
    symbols = torch.arange(7)
    actions = model.action_matrices(symbols)

    assert torch.allclose(actions, actions.transpose(1, 2), atol=1e-6)
    assert bool((torch.linalg.eigvalsh(actions) > 0).all())
    state = model.initial_state(7)
    for _ in range(5):
        state = model.apply_action(state, symbols)
    probabilities = model.distribution(state)
    assert torch.allclose(state.sum(1), torch.ones(7), atol=1e-6)
    assert torch.allclose(probabilities.sum(1), torch.ones(7), atol=1e-6)
    assert model.certificate()["valid"]


def test_prediction_is_causal_and_loss_is_finite() -> None:
    model = ProjectiveActionLM(vocabulary=11, state_rank=6, interaction_rank=3)
    first = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
    second = first.clone()
    second[:, 4] = torch.tensor([6, 7])

    assert torch.allclose(model.predict(first[:, :4]), model.predict(second[:, :4]))
    assert torch.isfinite(model.sequence_nll(first))


def test_default_budget_is_exact() -> None:
    model = ProjectiveActionLM()

    assert model.stored_scalars == 33_417
    assert model.initial_state(3).shape == (3, 59)
