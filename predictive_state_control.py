"""Finite-horizon control from observable predictive operators.

For a learned row-state ``q``, action ``a`` applies ``q <- q B[a]`` and a
terminal binary consequence has probability ``q @ c``.  Planning therefore
needs neither a latent-state decoder nor access to the process hidden state.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
import math
from typing import Any

import torch


ActionSequence = tuple[int, ...]
ConsequenceEstimate = Callable[[ActionSequence], float]


def _cpu_vector(value: Any, name: str) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach().clone()
    if result.ndim != 1 or result.numel() == 0:
        raise ValueError(f"{name} must be a non-empty vector")
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _cpu_matrix(value: Any, name: str) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach().clone()
    if result.ndim != 2 or 0 in result.shape:
        raise ValueError(f"{name} must be a non-empty matrix")
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    return result


@dataclass(frozen=True)
class PredictiveState:
    """A compact observable state; its coordinates need not be probabilities."""

    vector: torch.Tensor
    steps: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "vector", _cpu_vector(self.vector, "vector"))
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 0:
            raise ValueError("steps must be a non-negative integer")

    @property
    def dimension(self) -> int:
        return self.vector.numel()


@dataclass(frozen=True)
class PredictiveOperatorModel:
    """Learned linear action operators and a terminal consequence functional."""

    initial: torch.Tensor
    operators: tuple[torch.Tensor, ...]
    consequence: torch.Tensor
    singular_values: tuple[float, ...] = ()
    noise_floor: float = 0.0
    observation_error: float = 0.0

    def __post_init__(self) -> None:
        initial = _cpu_vector(self.initial, "initial")
        consequence = _cpu_vector(self.consequence, "consequence")
        operators = tuple(
            _cpu_matrix(operator, f"operators[{index}]")
            for index, operator in enumerate(self.operators)
        )
        if not operators:
            raise ValueError("at least one action operator is required")
        dimension = initial.numel()
        if consequence.shape != initial.shape:
            raise ValueError("initial and consequence must have the same dimension")
        if any(operator.shape != (dimension, dimension) for operator in operators):
            raise ValueError("every action operator must be square with the state dimension")
        singular_values = tuple(float(value) for value in self.singular_values)
        if any(value < 0.0 or not math.isfinite(value) for value in singular_values):
            raise ValueError("singular_values must be finite and non-negative")
        if self.noise_floor < 0.0 or not math.isfinite(self.noise_floor):
            raise ValueError("noise_floor must be finite and non-negative")
        if self.observation_error < 0.0 or not math.isfinite(self.observation_error):
            raise ValueError("observation_error must be finite and non-negative")
        object.__setattr__(self, "initial", initial)
        object.__setattr__(self, "operators", operators)
        object.__setattr__(self, "consequence", consequence)
        object.__setattr__(self, "singular_values", singular_values)

    @property
    def rank(self) -> int:
        return self.initial.numel()

    @property
    def action_count(self) -> int:
        return len(self.operators)

    def initial_state(self) -> PredictiveState:
        return PredictiveState(self.initial)

    def advance(self, state: PredictiveState, action: int) -> PredictiveState:
        if state.dimension != self.rank:
            raise ValueError("state dimension does not match the predictive model")
        if isinstance(action, bool) or not isinstance(action, int):
            raise TypeError("action must be an integer index")
        if not 0 <= action < self.action_count:
            raise IndexError(f"action {action} is outside [0, {self.action_count})")
        return PredictiveState(state.vector @ self.operators[action], state.steps + 1)

    def rollout(
        self,
        actions: Sequence[int],
        state: PredictiveState | None = None,
    ) -> PredictiveState:
        result = self.initial_state() if state is None else state
        for action in actions:
            result = self.advance(result, action)
        return result

    def consequence_probability(self, state: PredictiveState | None = None) -> float:
        current = self.initial_state() if state is None else state
        if current.dimension != self.rank:
            raise ValueError("state dimension does not match the predictive model")
        value = float(current.vector @ self.consequence)
        if not math.isfinite(value):
            raise RuntimeError("the predictive operators produced a non-finite consequence")
        # Finite samples can put a linear spectral estimate just outside the
        # Bernoulli range.  Projection keeps the decision objective well-defined.
        return min(1.0, max(0.0, value))

    def predict(
        self,
        actions: Sequence[int] = (),
        state: PredictiveState | None = None,
    ) -> float:
        return self.consequence_probability(self.rollout(actions, state))

    @classmethod
    def from_controlled_hankel(cls, model: Any) -> "PredictiveOperatorModel":
        """Adapt the repository's learned ``ControlledHankelModel`` by shape."""

        return cls(
            initial=model.initial,
            operators=tuple(model.operators),
            consequence=model.terminal,
            singular_values=tuple(model.singular_values),
            noise_floor=float(model.noise_floor),
        )


def _basis(
    sequences: Sequence[Sequence[int]],
    action_count: int,
    name: str,
) -> tuple[ActionSequence, ...]:
    result = tuple(dict.fromkeys(tuple(sequence) for sequence in sequences))
    if not result:
        raise ValueError(f"{name} must not be empty")
    if () not in result:
        raise ValueError(f"{name} must contain the empty sequence")
    for sequence in result:
        if any(
            isinstance(action, bool)
            or not isinstance(action, int)
            or not 0 <= action < action_count
            for action in sequence
        ):
            raise ValueError(f"{name} contains an invalid action sequence")
    return result


def fit_predictive_operators(
    estimate: ConsequenceEstimate,
    *,
    action_count: int,
    prefixes: Sequence[Sequence[int]],
    suffixes: Sequence[Sequence[int]],
    observation_error: float = 0.0,
    rank: int | None = None,
) -> PredictiveOperatorModel:
    """Fit a low-rank observable operator model from terminal outcome means.

    ``estimate(actions)`` is the only process interface.  If each supplied mean
    is within ``observation_error`` of its population value, singular values at
    most ``sqrt(|P||S|) * observation_error`` can be sampling noise; automatic
    rank selection keeps values above twice that floor.
    """

    if isinstance(action_count, bool) or not isinstance(action_count, int):
        raise TypeError("action_count must be an integer")
    if action_count < 1:
        raise ValueError("action_count must be positive")
    if observation_error < 0.0 or not math.isfinite(observation_error):
        raise ValueError("observation_error must be finite and non-negative")
    prefix_basis = _basis(prefixes, action_count, "prefixes")
    suffix_basis = _basis(suffixes, action_count, "suffixes")

    cache: dict[ActionSequence, float] = {}

    def observed(sequence: ActionSequence) -> float:
        if sequence not in cache:
            value = float(estimate(sequence))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("consequence estimates must be finite probabilities")
            cache[sequence] = value
        return cache[sequence]

    hankel = torch.tensor(
        [
            [observed(prefix + suffix) for suffix in suffix_basis]
            for prefix in prefix_basis
        ],
        dtype=torch.float64,
        device="cpu",
    )
    left, singular, right = torch.linalg.svd(hankel, full_matrices=False)
    noise_floor = math.sqrt(len(prefix_basis) * len(suffix_basis)) * observation_error
    numerical_floor = (
        torch.finfo(torch.float64).eps
        * max(hankel.shape)
        * max(1.0, float(singular[0]))
    )
    cutoff = max(2.0 * noise_floor, numerical_floor)

    if rank is None:
        resolved_rank = int((singular > cutoff).sum())
    else:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise TypeError("rank must be an integer or None")
        if not 1 <= rank <= min(hankel.shape):
            raise ValueError("rank is outside the Hankel matrix dimensions")
        resolved_rank = rank
    if resolved_rank == 0:
        raise RuntimeError("no predictive dimension is resolved above the noise floor")

    root = singular[:resolved_rank].sqrt()
    prefix_features = left[:, :resolved_rank] * root
    suffix_features = root[:, None] * right[:resolved_rank, :]
    prefix_inverse = torch.linalg.pinv(prefix_features)
    suffix_inverse = torch.linalg.pinv(suffix_features)

    operators: list[torch.Tensor] = []
    for action in range(action_count):
        shifted = torch.tensor(
            [
                [
                    observed(prefix + (action,) + suffix)
                    for suffix in suffix_basis
                ]
                for prefix in prefix_basis
            ],
            dtype=torch.float64,
            device="cpu",
        )
        operators.append(prefix_inverse @ shifted @ suffix_inverse)

    empty_row = torch.tensor(
        [observed(suffix) for suffix in suffix_basis], dtype=torch.float64
    )
    empty_column = torch.tensor(
        [observed(prefix) for prefix in prefix_basis], dtype=torch.float64
    )
    return PredictiveOperatorModel(
        initial=empty_row @ suffix_inverse,
        operators=tuple(operators),
        consequence=prefix_inverse @ empty_column,
        singular_values=tuple(float(value) for value in singular),
        noise_floor=noise_floor,
        observation_error=observation_error,
    )


@dataclass(frozen=True)
class ConsequenceObjective:
    """Fixed-horizon utility for a terminal Bernoulli consequence."""

    horizon: int
    action_costs: tuple[float, ...] = ()
    consequence_value: float = 1.0
    risk_aversion: float = 0.0
    max_failure_probability: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
            raise TypeError("horizon must be an integer")
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        costs = tuple(float(cost) for cost in self.action_costs)
        if any(cost < 0.0 or not math.isfinite(cost) for cost in costs):
            raise ValueError("action costs must be finite and non-negative")
        if self.consequence_value <= 0.0 or not math.isfinite(self.consequence_value):
            raise ValueError("consequence_value must be finite and positive")
        if self.risk_aversion < 0.0 or not math.isfinite(self.risk_aversion):
            raise ValueError("risk_aversion must be finite and non-negative")
        if self.max_failure_probability is not None and not (
            0.0 <= self.max_failure_probability <= 1.0
        ):
            raise ValueError("max_failure_probability must lie in [0, 1]")
        object.__setattr__(self, "action_costs", costs)


@dataclass(frozen=True)
class InterventionPlan:
    actions: ActionSequence
    final_state: PredictiveState
    expected_consequence: float
    consequence_std: float
    total_cost: float
    score: float
    evaluated_sequences: int

    @property
    def first_action(self) -> int:
        return self.actions[0]


def plan_intervention(
    model: PredictiveOperatorModel,
    objective: ConsequenceObjective,
    state: PredictiveState | None = None,
    *,
    max_candidates: int = 1_000_000,
) -> InterventionPlan:
    """Enumerate finite action words and maximize mean minus downside risk.

    The score is ``value * p - costs - beta * value * sqrt(p(1-p))``.
    ``max_failure_probability`` optionally imposes the hard constraint
    ``1 - p <= budget``.
    """

    if objective.action_costs and len(objective.action_costs) != model.action_count:
        raise ValueError("action_costs must be empty or contain one cost per action")
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int):
        raise TypeError("max_candidates must be an integer")
    candidate_count = model.action_count**objective.horizon
    if max_candidates < 1 or candidate_count > max_candidates:
        raise ValueError(
            f"planning requires {candidate_count} candidates, "
            f"above max_candidates={max_candidates}"
        )
    start = model.initial_state() if state is None else state
    costs = objective.action_costs or (0.0,) * model.action_count

    best: InterventionPlan | None = None
    best_key: tuple[float, float, float, tuple[int, ...]] | None = None
    for actions in product(range(model.action_count), repeat=objective.horizon):
        final_state = model.rollout(actions, start)
        probability = model.consequence_probability(final_state)
        if (
            objective.max_failure_probability is not None
            and 1.0 - probability > objective.max_failure_probability + 1e-12
        ):
            continue
        total_cost = sum(costs[action] for action in actions)
        variance = probability * (1.0 - probability)
        standard_deviation = math.sqrt(max(0.0, variance))
        score = (
            objective.consequence_value * probability
            - total_cost
            - objective.risk_aversion
            * objective.consequence_value
            * standard_deviation
        )
        # The final component makes ties deterministic in favor of lower action ids.
        key = (
            score,
            probability,
            -total_cost,
            tuple(-action for action in actions),
        )
        if best_key is None or key > best_key:
            best_key = key
            best = InterventionPlan(
                actions=actions,
                final_state=final_state,
                expected_consequence=probability,
                consequence_std=standard_deviation,
                total_cost=total_cost,
                score=score,
                evaluated_sequences=candidate_count,
            )

    if best is None:
        raise LookupError(
            "no intervention satisfies the maximum failure probability"
        )
    return best


def select_intervention(
    model: PredictiveOperatorModel,
    objective: ConsequenceObjective,
    state: PredictiveState | None = None,
    *,
    max_candidates: int = 1_000_000,
) -> int:
    """Return the first action of the best finite-horizon intervention."""

    return plan_intervention(
        model,
        objective,
        state,
        max_candidates=max_candidates,
    ).first_action
