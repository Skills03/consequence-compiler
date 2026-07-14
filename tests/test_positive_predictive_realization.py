from __future__ import annotations

import numpy as np

from positive_predictive_realization import (
    PositivePredictiveRealization,
    fit_observable_process,
)


def _realization() -> PositivePredictiveRealization:
    operator_weights = np.array(
        [
            [
                [[8.0, 1.0], [1.0, 2.0]],
                [[1.0, 2.0], [2.0, 7.0]],
                [[0.5, 0.5], [0.5, 0.5]],
            ],
            [
                [[1.0, 6.0], [4.0, 1.0]],
                [[5.0, 1.0], [1.0, 5.0]],
                [[0.5, 0.5], [0.5, 0.5]],
            ],
        ],
        dtype=np.float64,
    )
    return PositivePredictiveRealization(
        operator_weights,
        initial=[3.0, 1.0],
        readout=[[9.0, 1.0, 0.0], [1.0, 3.0, 6.0]],
    )


def test_complete_output_operators_preserve_total_mass() -> None:
    model = _realization()
    ones = np.ones(model.state_count)

    for action in range(model.action_count):
        complete_operator = model.operators[action].sum(axis=0)
        np.testing.assert_allclose(complete_operator @ ones, ones, atol=1e-14)
        for state in ([1.0, 0.0], [0.0, 1.0], [0.27, 0.73]):
            before = np.sum(state)
            after = np.sum(np.asarray(state) @ complete_operator)
            np.testing.assert_allclose(after, before, atol=1e-14)


def test_observation_and_consequence_probabilities_sum_to_one() -> None:
    model = _realization()
    states = ([1.0, 0.0], [0.0, 1.0], [0.31, 0.69])

    for state in states:
        for action in range(model.action_count):
            probabilities = model.observation_probabilities(state, action)
            assert np.all(probabilities >= 0.0)
            np.testing.assert_allclose(probabilities.sum(), 1.0, atol=1e-14)
        readout = model.consequence_probabilities(state)
        assert np.all(readout >= 0.0)
        np.testing.assert_allclose(readout.sum(), 1.0, atol=1e-14)


def test_normalized_filtering_remains_in_the_simplex() -> None:
    model = _realization()
    random = np.random.default_rng(17)
    actions = random.integers(0, model.action_count, size=2000)
    observations = random.integers(0, model.observation_count, size=2000)
    state = model.initial_state()

    for action, observation in zip(actions, observations):
        update = model.bayesian_update(state, int(action), int(observation))
        assert 0.0 < update.probability <= 1.0 + 1e-14
        state = update.state
        assert np.all(np.isfinite(state))
        assert np.all(state >= 0.0)
        np.testing.assert_allclose(state.sum(), 1.0, atol=1e-14)

    result = model.filter(actions[:80], observations[:80])
    assert result.states.shape == (81, model.state_count)
    assert np.all(result.states >= 0.0)
    np.testing.assert_allclose(result.states.sum(axis=1), 1.0, atol=1e-14)


def test_long_operator_products_are_power_bounded() -> None:
    model = _realization()
    operators = model.operators
    random = np.random.default_rng(23)
    product = np.eye(model.state_count)

    for _ in range(10_000):
        action = int(random.integers(model.action_count))
        observation = int(random.integers(model.observation_count))
        product = product @ operators[action, observation]
        assert np.linalg.norm(product, ord=np.inf) <= 1.0 + 1e-12

    certificate = model.certify(product_horizon=4096)
    assert certificate.valid
    assert certificate.mass_residual <= 1e-14
    assert certificate.maximum_suboperator_infinity_norm <= 1.0 + 1e-14
    assert certificate.long_product_infinity_norm <= 1.0 + 1e-14


def _observable_sequences(
    sequence_count: int, length: int, seed: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample a controlled binary process; return no internal-state labels."""

    random = np.random.default_rng(seed)
    action_sequences: list[np.ndarray] = []
    observation_sequences: list[np.ndarray] = []
    for _ in range(sequence_count):
        state = int(random.integers(2))
        actions = random.integers(0, 2, size=length, dtype=np.int64)
        observations = np.empty(length, dtype=np.int64)
        for step, action in enumerate(actions):
            switch_probability = 0.08 if action == 0 else 0.92
            if random.random() < switch_probability:
                state = 1 - state
            observations[step] = state
        action_sequences.append(actions)
        observation_sequences.append(observations)
    return action_sequences, observation_sequences


def test_fits_a_small_process_from_observable_sequences_only() -> None:
    train_actions, train_observations = _observable_sequences(24, 24, seed=31)
    test_actions, test_observations = _observable_sequences(16, 30, seed=37)

    model = fit_observable_process(
        train_actions,
        train_observations,
        state_count=2,
        max_iterations=40,
        restarts=2,
        seed=41,
    )
    memoryless = fit_observable_process(
        train_actions,
        train_observations,
        state_count=1,
        max_iterations=40,
        restarts=1,
        seed=43,
    )

    model_score = sum(
        model.log_likelihood(actions, observations)
        for actions, observations in zip(test_actions, test_observations)
    )
    memoryless_score = sum(
        memoryless.log_likelihood(actions, observations)
        for actions, observations in zip(test_actions, test_observations)
    )

    assert model.backend == "numpy-cpu"
    assert model.fit_diagnostics is not None
    assert model.fit_diagnostics.event_count == 24 * 24
    assert model.fit_diagnostics.final_log_likelihood >= (
        model.fit_diagnostics.initial_log_likelihood - 1e-8
    )
    assert model_score > memoryless_score + 150.0
    assert model.certify().valid
