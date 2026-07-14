from __future__ import annotations

from itertools import product
import math
import unittest

import torch

from predictive_state_control import (
    ConsequenceObjective,
    PredictiveOperatorModel,
    fit_predictive_operators,
    plan_intervention,
    select_intervention,
)


ActionSequence = tuple[int, ...]


class PartiallyObservedStochasticTask:
    """A hidden four-state process exposing one terminal Bernoulli outcome."""

    def __init__(self, *, trials_per_query: int = 16_384, seed: int = 2027) -> None:
        # Hidden states are start, bridge, good, and safe.  Action 0 reaches the
        # moderate safe state immediately; action 1 must be composed twice to
        # reach the high-value state.  Neither state nor transition is observed.
        self._transitions = (
            torch.tensor(
                [
                    [0.05, 0.0, 0.0, 0.95],
                    [0.05, 0.0, 0.0, 0.95],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=torch.float64,
                device="cpu",
            ),
            torch.tensor(
                [
                    [0.10, 0.90, 0.0, 0.0],
                    [0.0, 0.10, 0.90, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=torch.float64,
                device="cpu",
            ),
        )
        self._success = torch.tensor(
            [0.20, 0.10, 0.95, 0.60], dtype=torch.float64, device="cpu"
        )
        self._initial = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device="cpu"
        )
        self.trials_per_query = trials_per_query
        self._query_generator = torch.Generator(device="cpu").manual_seed(seed)
        self.observable_queries: dict[ActionSequence, float] = {}

    def _probability(self, actions: ActionSequence) -> float:
        hidden_distribution = self._initial
        for action in actions:
            hidden_distribution = hidden_distribution @ self._transitions[action]
        return float(hidden_distribution @ self._success)

    def query(self, actions: ActionSequence) -> float:
        """Return only a sampled terminal mean; this is the learner interface."""

        if actions not in self.observable_queries:
            draws = torch.rand(
                self.trials_per_query,
                generator=self._query_generator,
                dtype=torch.float64,
                device="cpu",
            )
            self.observable_queries[actions] = float(
                (draws < self._probability(actions)).double().mean()
            )
        return self.observable_queries[actions]

    def rollout_mean(
        self,
        actions: ActionSequence,
        *,
        episodes: int,
        seed: int,
    ) -> float:
        """Score a fixed observable policy; hidden state never leaves this method."""

        generator = torch.Generator(device="cpu").manual_seed(seed)
        hidden = torch.zeros(episodes, dtype=torch.long, device="cpu")
        for action in actions:
            probabilities = self._transitions[action][hidden]
            hidden = torch.multinomial(
                probabilities, 1, replacement=True, generator=generator
            ).squeeze(1)
        terminal_draws = torch.rand(
            episodes, generator=generator, dtype=torch.float64, device="cpu"
        )
        return float((terminal_draws < self._success[hidden]).double().mean())

    def expected_consequence(self, actions: ActionSequence) -> float:
        """Ground truth used only by assertions, never by fitting or policies."""

        return self._probability(actions)


def words(depth: int) -> tuple[ActionSequence, ...]:
    return tuple(
        sequence
        for length in range(depth + 1)
        for sequence in product(range(2), repeat=length)
    )


def repeated_myopic_actions(
    model: PredictiveOperatorModel, horizon: int
) -> ActionSequence:
    state = model.initial_state()
    actions: list[int] = []
    objective = ConsequenceObjective(horizon=1, risk_aversion=0.05)
    for _ in range(horizon):
        action = select_intervention(model, objective, state)
        actions.append(action)
        state = model.advance(state, action)
    return tuple(actions)


class PredictiveStateControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.task = PartiallyObservedStochasticTask()
        basis = words(2)
        query_count_bound = len(words(5))
        confidence_delta = 0.01
        observation_error = math.sqrt(
            math.log(2.0 * query_count_bound / confidence_delta)
            / (2.0 * cls.task.trials_per_query)
        )
        cls.model = fit_predictive_operators(
            cls.task.query,
            action_count=2,
            prefixes=basis,
            suffixes=basis,
            observation_error=observation_error,
        )

    def test_observable_queries_learn_a_compact_cpu_predictive_state(self) -> None:
        self.assertEqual(self.model.rank, 3)
        self.assertEqual(self.model.initial_state().dimension, 3)
        tensors = (
            self.model.initial,
            self.model.consequence,
            *self.model.operators,
        )
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in tensors))
        self.assertGreater(len(self.task.observable_queries), 0)
        self.assertTrue(
            all(
                isinstance(sequence, tuple) and isinstance(mean, float)
                for sequence, mean in self.task.observable_queries.items()
            )
        )

        for length in range(3, 7):
            for actions in product(range(2), repeat=length):
                self.assertAlmostEqual(
                    self.model.predict(actions),
                    self.task.expected_consequence(actions),
                    delta=0.055,
                )

    def test_planning_beats_myopic_and_random_without_hidden_state(self) -> None:
        objective = ConsequenceObjective(horizon=2, risk_aversion=0.05)
        planned = plan_intervention(self.model, objective)
        myopic_actions = repeated_myopic_actions(self.model, horizon=2)

        self.assertEqual(planned.actions, (1, 1))
        self.assertEqual(myopic_actions, (0, 0))
        planned_return = self.task.rollout_mean(
            planned.actions, episodes=30_000, seed=301
        )
        myopic_return = self.task.rollout_mean(
            myopic_actions, episodes=30_000, seed=302
        )
        random_return = sum(
            self.task.rollout_mean(actions, episodes=8_000, seed=400 + index)
            for index, actions in enumerate(product(range(2), repeat=2))
        ) / 4.0

        self.assertGreater(planned_return, myopic_return + 0.12)
        self.assertGreater(planned_return, random_return + 0.10)
        self.assertAlmostEqual(
            planned.expected_consequence,
            self.task.expected_consequence(planned.actions),
            delta=0.035,
        )

    def test_risk_changes_intervention_when_utility_and_safety_trade_off(self) -> None:
        scalar_model = PredictiveOperatorModel(
            initial=torch.ones(1, dtype=torch.float64),
            operators=(
                torch.tensor([[0.90]], dtype=torch.float64),
                torch.tensor([[0.70]], dtype=torch.float64),
            ),
            consequence=torch.ones(1, dtype=torch.float64),
        )
        risk_neutral = plan_intervention(
            scalar_model,
            ConsequenceObjective(horizon=1, action_costs=(0.30, 0.0)),
        )
        risk_aware = plan_intervention(
            scalar_model,
            ConsequenceObjective(
                horizon=1,
                action_costs=(0.30, 0.0),
                risk_aversion=1.0,
            ),
        )
        risk_bounded = plan_intervention(
            scalar_model,
            ConsequenceObjective(
                horizon=1,
                action_costs=(0.30, 0.0),
                max_failure_probability=0.15,
            ),
        )

        self.assertEqual(risk_neutral.actions, (1,))
        self.assertEqual(risk_aware.actions, (0,))
        self.assertEqual(risk_bounded.actions, (0,))
        self.assertAlmostEqual(risk_aware.consequence_std, 0.30)


if __name__ == "__main__":
    unittest.main()
