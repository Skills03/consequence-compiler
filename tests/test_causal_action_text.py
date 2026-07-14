import torch

from causal_action_text import CausalActionLM


def test_probability_is_action_mass_and_instrument_is_complete() -> None:
    model = CausalActionLM(vocabulary=7, state_rank=5, transition_rank=3, seed=1)
    symbols = torch.arange(7)
    operators = model.action_matrices(symbols)

    assert bool((operators >= 0.0).all())
    torch.testing.assert_close(
        operators.sum(dim=(0, 2)), torch.ones(5), atol=1e-6, rtol=1e-6
    )
    state = torch.rand(7, 5)
    state = state / state.sum(1, keepdim=True)
    posterior, action_probability = model.step(state, symbols)
    predicted_probability = model.distribution(state).diagonal()
    torch.testing.assert_close(action_probability, predicted_probability)
    torch.testing.assert_close(posterior.sum(1), torch.ones(7))
    assert model.certificate()["valid"]


def test_normalized_filter_equals_associative_unnormalized_product() -> None:
    model = CausalActionLM(vocabulary=6, state_rank=4, transition_rank=2, seed=2)
    sequence = torch.tensor([1, 4, 2, 5, 3])
    operators = model.action_matrices(sequence)
    initial = model.initial_state(1)

    state = initial
    probability_product = torch.ones(1)
    for symbol in sequence:
        state, probability = model.step(state, symbol[None])
        probability_product = probability_product * probability

    unnormalized = initial
    for operator in operators:
        unnormalized = unnormalized @ operator
    direct_probability = unnormalized.sum(1)
    direct_state = unnormalized / direct_probability[:, None]

    torch.testing.assert_close(probability_product, direct_probability, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(state, direct_state, atol=1e-6, rtol=1e-5)


def test_prediction_is_causal_finite_and_default_budget_is_matched() -> None:
    model = CausalActionLM(vocabulary=11, state_rank=6, transition_rank=3, seed=3)
    prefix = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    first = torch.cat((prefix, torch.zeros(2, 2, dtype=torch.long)), dim=1)
    second = torch.cat((prefix, torch.ones(2, 2, dtype=torch.long)), dim=1)

    torch.testing.assert_close(model.predict(first[:, :4]), model.predict(second[:, :4]))
    assert torch.isfinite(model.sequence_nll(first))

    default = CausalActionLM()
    assert default.stored_scalars == 33_308
    assert default.stored_scalars < 33_612
    assert default.initial_state(3).shape == (3, 78)
