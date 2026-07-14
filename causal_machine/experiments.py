"""Domain-independent causal experiment design and action invention.

The experiment planner in this module reasons about uncertainty over *theories*,
not merely uncertainty over outcomes.  Its expected information gain is the
mutual information between a theory and an intervention result, so a noisy
action on which every theory agrees has no information value.

The public APIs deliberately use structural (duck-typed) protocols.  A theory
can be a :class:`FunctionalTheory`, any object with ``predict`` or
``predict_outcomes``, or a ``CausalProgram``-shaped object.  Interventions can
likewise be the dataclass below or application-specific objects exposing the
same attributes.
"""

from __future__ import annotations

import inspect
import itertools
import math
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, TypeVar, runtime_checkable


State = TypeVar("State")
Outcome = TypeVar("Outcome", bound=Hashable)
UNKNOWN_OUTCOME = "__unknown__"


@runtime_checkable
class Theory(Protocol[State, Outcome]):
    """Structural protocol for a predictive causal hypothesis."""

    name: str

    def predict(
        self,
        state: State,
        intervention: "InterventionProtocol[State]",
    ) -> Mapping[Outcome, float] | Outcome:
        """Return an outcome distribution or a deterministic outcome."""


@runtime_checkable
class InterventionProtocol(Protocol[State]):
    """Structural protocol for an experiment candidate."""

    name: str
    cost: float
    risk: float
    reversible: bool
    resources: Mapping[str, float]

    def applicable(self, state: State) -> bool:
        """Return whether the intervention can run in ``state``."""


# A descriptive alias is useful to callers that prefer explicit protocol names.
TheoryProtocol = Theory


@dataclass(frozen=True)
class FunctionalTheory:
    """A named theory backed by a prediction function."""

    name: str
    predictor: Callable[[Any, Any], Mapping[Hashable, float] | Hashable]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("theory name cannot be empty")
        if not callable(self.predictor):
            raise TypeError("predictor must be callable")

    def predict(self, state: Any, intervention: Any) -> Any:
        return self.predictor(state, intervention)


def _nonnegative_number(
    value: Any,
    label: str,
    *,
    allow_infinite: bool = False,
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be a number") from error
    if math.isnan(result) or result < 0.0:
        raise ValueError(f"{label} must be non-negative")
    if not allow_infinite and not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _validated_resources(resources: Mapping[str, Any], label: str) -> Mapping[str, float]:
    validated: dict[str, float] = {}
    for resource, amount in resources.items():
        if not isinstance(resource, str) or not resource:
            raise ValueError(f"{label} names must be non-empty strings")
        validated[resource] = _nonnegative_number(amount, f"{label}[{resource!r}]")
    return MappingProxyType(validated)


def _binds(function: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
    """Check a call shape without swallowing a TypeError raised by user code."""

    try:
        inspect.signature(function).bind(*args, **kwargs)
    except (TypeError, ValueError):
        return False
    return True


def _call_transition(function: Callable[..., Any], state: Any, outcome: Any) -> Any:
    if _binds(function, state, outcome):
        return function(state, outcome)
    if _binds(function, state):
        return function(state)
    raise TypeError("transition must accept (state) or (state, outcome)")


@dataclass(frozen=True)
class Intervention:
    """A costed, risk-labelled intervention in an execution context.

    ``action`` is an optional canonical operation passed to APIs such as
    ``CausalProcessMachine.predict_outcomes``.  This allows differently costed
    candidates such as sandbox and live executions to share one causal action.
    """

    name: str
    cost: float = 0.0
    risk: float = 0.0
    reversible: bool = True
    resources: Mapping[str, float] = field(default_factory=dict)
    mode: str = "live"
    action: Any | None = None
    precondition: Callable[[Any], bool] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    transition: Callable[..., Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("intervention name cannot be empty")
        if not self.mode:
            raise ValueError("intervention mode cannot be empty")
        object.__setattr__(self, "cost", _nonnegative_number(self.cost, "cost"))
        object.__setattr__(self, "risk", _nonnegative_number(self.risk, "risk"))
        object.__setattr__(
            self,
            "resources",
            _validated_resources(self.resources, "resources"),
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.precondition is not None and not callable(self.precondition):
            raise TypeError("precondition must be callable")
        if self.transition is not None and not callable(self.transition):
            raise TypeError("transition must be callable")

    @property
    def action_key(self) -> Any:
        return self.name if self.action is None else self.action

    def applicable(self, state: Any) -> bool:
        return self.precondition is None or bool(self.precondition(state))

    def apply(self, state: Any, outcome: Any = None) -> Any:
        if not self.applicable(state):
            raise PreconditionError(f"precondition failed for {self.name}")
        if self.transition is None:
            return state
        return _call_transition(self.transition, state, outcome)


def _theory_name(theory: Any, index: int | None = None) -> str:
    for attribute in ("name", "id", "theory_id"):
        value = getattr(theory, attribute, None)
        if value is not None:
            return str(value)
    if all(hasattr(theory, attribute) for attribute in ("action", "outcome")):
        condition = getattr(theory, "condition", ())
        return f"{theory.action}:{theory.outcome}:{tuple(condition)!r}"
    suffix = "" if index is None else f"[{index}]"
    return f"{type(theory).__name__}{suffix}"


def _normalize_distribution(
    prediction: Mapping[Hashable, Any] | Hashable,
) -> dict[Hashable, float]:
    if isinstance(prediction, Mapping):
        if not prediction:
            raise ValueError("prediction distribution cannot be empty")
        weights: dict[Hashable, float] = {}
        for outcome, probability in prediction.items():
            if not isinstance(outcome, Hashable):
                raise TypeError("outcomes must be hashable")
            weights[outcome] = _nonnegative_number(
                probability,
                f"probability for {outcome!r}",
            )
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError("prediction distribution must have positive mass")
        return {
            outcome: probability / total
            for outcome, probability in weights.items()
            if probability > 0.0
        }
    if not isinstance(prediction, Hashable):
        raise TypeError("deterministic outcomes must be hashable")
    return {prediction: 1.0}


def _action_key(intervention: Any) -> Any:
    key = getattr(intervention, "action_key", None)
    if key is not None:
        return key
    action = getattr(intervention, "action", None)
    if action is not None:
        return action
    return getattr(intervention, "name", intervention)


def _mapping_prediction(theory: Mapping[Any, Any], intervention: Any) -> Any:
    candidates = (_action_key(intervention), getattr(intervention, "name", None))
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return theory[candidate]
        except (KeyError, TypeError):
            pass
    raise KeyError(f"theory has no prediction for {_action_key(intervention)!r}")


def predict_distribution(
    theory: Any,
    state: Any,
    intervention: Any,
) -> dict[Hashable, float]:
    """Adapt a theory to a normalized predictive distribution.

    The adapter understands the module's theory protocol, mappings from action
    names to predictions, ``CausalProcessMachine.predict_outcomes``, and
    ``CausalProgram``-shaped hypotheses.
    """

    prediction: Any
    if isinstance(theory, Mapping):
        prediction = _mapping_prediction(theory, intervention)
    elif callable(getattr(theory, "predict_distribution", None)):
        prediction = theory.predict_distribution(state, intervention)
    elif callable(getattr(theory, "predict", None)):
        prediction = theory.predict(state, intervention)
    elif callable(getattr(theory, "predict_outcomes", None)):
        prediction = theory.predict_outcomes(state, _action_key(intervention))
    elif all(
        hasattr(theory, attribute)
        for attribute in ("action", "outcome", "matches")
    ):
        if theory.action != _action_key(intervention) or not theory.matches(state):
            prediction = {UNKNOWN_OUTCOME: 1.0}
        else:
            confidence = float(getattr(theory, "confidence", 1.0))
            confidence = min(1.0, max(0.0, confidence))
            prediction = {theory.outcome: confidence}
            if confidence < 1.0:
                prediction[UNKNOWN_OUTCOME] = 1.0 - confidence
    elif callable(theory):
        prediction = theory(state, intervention)
    else:
        raise TypeError(
            "theory must provide predict, predict_outcomes, or CausalProgram fields"
        )
    return _normalize_distribution(prediction)


class InconsistentObservationError(ValueError):
    """Raised when every active theory assigns zero likelihood to evidence."""


@dataclass(frozen=True, init=False)
class BeliefState:
    """An immutable categorical belief over an ordered set of theories."""

    theories: tuple[Any, ...]
    probabilities: tuple[float, ...]

    def __init__(
        self,
        theories: Sequence[Any] | Mapping[Any, float],
        probabilities: Sequence[float] | None = None,
    ) -> None:
        if isinstance(theories, Mapping):
            if probabilities is not None:
                raise TypeError("probabilities cannot accompany a theory mapping")
            theory_items = tuple(theories.keys())
            probability_items = tuple(theories.values())
        else:
            theory_items = tuple(theories)
            probability_items = (
                tuple(probabilities)
                if probabilities is not None
                else tuple(1.0 for _ in theory_items)
            )
        if not theory_items:
            raise ValueError("belief must contain at least one theory")
        if len(theory_items) != len(probability_items):
            raise ValueError("theories and probabilities must have equal length")
        weights = tuple(
            _nonnegative_number(value, "theory probability")
            for value in probability_items
        )
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("theory probabilities must have positive mass")
        object.__setattr__(self, "theories", theory_items)
        object.__setattr__(
            self,
            "probabilities",
            tuple(weight / total for weight in weights),
        )

    @classmethod
    def uniform(cls, theories: Sequence[Any]) -> "BeliefState":
        return cls(theories)

    def items(self) -> tuple[tuple[Any, float], ...]:
        return tuple(zip(self.theories, self.probabilities))

    @property
    def entropy(self) -> float:
        return -sum(
            probability * math.log2(probability)
            for probability in self.probabilities
            if probability > 0.0
        )

    @property
    def weights(self) -> dict[str, float]:
        """Return probabilities keyed by stable, human-readable theory names."""

        result: dict[str, float] = {}
        for index, (theory, probability) in enumerate(self.items()):
            name = _theory_name(theory, index)
            if name in result:
                name = f"{name}#{index}"
            result[name] = probability
        return result

    def probability_of(self, theory_or_name: Any) -> float:
        for index, (theory, probability) in enumerate(self.items()):
            if theory is theory_or_name:
                return probability
            if isinstance(theory_or_name, str) and _theory_name(theory, index) == theory_or_name:
                return probability
            try:
                if theory == theory_or_name:
                    return probability
            except Exception:
                continue
        raise KeyError(theory_or_name)

    @property
    def most_likely(self) -> Any:
        index = max(range(len(self.theories)), key=self.probabilities.__getitem__)
        return self.theories[index]

    def update(
        self,
        state: Any,
        intervention: Any,
        observation: Hashable,
        *,
        mode: str = "bayesian",
        likelihood_floor: float = 0.0,
        compatibility_threshold: float = 0.0,
    ) -> "BeliefState":
        if mode in {"bayesian", "bayes"}:
            return bayesian_update(
                self,
                state,
                intervention,
                observation,
                likelihood_floor=likelihood_floor,
            )
        if mode in {"version", "version_space", "version-space"}:
            return version_space_update(
                self,
                state,
                intervention,
                observation,
                compatibility_threshold=compatibility_threshold,
            )
        raise ValueError("mode must be 'bayesian' or 'version_space'")


TheoryBelief = BeliefState


def _observation_likelihood(
    distribution: Mapping[Hashable, float],
    observation: Hashable,
) -> float:
    if observation in distribution:
        return distribution[observation]
    # CausalProgram's unknown mass means an unmodelled result, not only the
    # literal sentinel string.
    return distribution.get(UNKNOWN_OUTCOME, 0.0)


def bayesian_update(
    belief: BeliefState,
    state: Any,
    intervention: Any,
    observation: Hashable,
    *,
    likelihood_floor: float = 0.0,
) -> BeliefState:
    """Return ``P(theory | observation, intervention)`` by Bayes' rule."""

    floor = _nonnegative_number(likelihood_floor, "likelihood_floor")
    if floor > 1.0:
        raise ValueError("likelihood_floor cannot exceed 1")
    weights = []
    for theory, prior in belief.items():
        distribution = predict_distribution(theory, state, intervention)
        likelihood = _observation_likelihood(distribution, observation)
        weights.append(prior * max(likelihood, floor))
    if sum(weights) <= 0.0:
        raise InconsistentObservationError(
            f"no theory predicts observation {observation!r}"
        )
    return BeliefState(belief.theories, weights)


def version_space_update(
    belief: BeliefState,
    state: Any,
    intervention: Any,
    observation: Hashable,
    *,
    compatibility_threshold: float = 0.0,
) -> BeliefState:
    """Eliminate theories incompatible with an observation.

    Surviving theories retain their relative prior probabilities instead of
    being weighted by likelihood magnitude.
    """

    threshold = _nonnegative_number(
        compatibility_threshold,
        "compatibility_threshold",
    )
    if threshold >= 1.0:
        raise ValueError("compatibility_threshold must be less than 1")
    survivors: list[Any] = []
    weights: list[float] = []
    for theory, prior in belief.items():
        distribution = predict_distribution(theory, state, intervention)
        if _observation_likelihood(distribution, observation) > threshold:
            survivors.append(theory)
            weights.append(prior)
    if not survivors:
        raise InconsistentObservationError(
            f"observation {observation!r} eliminates every theory"
        )
    return BeliefState(survivors, weights)


def prior_predictive(
    belief: BeliefState,
    state: Any,
    intervention: Any,
) -> dict[Hashable, float]:
    """Return the prior-weighted outcome distribution for an intervention."""

    mixture: defaultdict[Hashable, float] = defaultdict(float)
    for theory, prior in belief.items():
        for outcome, probability in predict_distribution(
            theory,
            state,
            intervention,
        ).items():
            mixture[outcome] += prior * probability
    return dict(mixture)


def expected_information_gain(
    belief: BeliefState,
    state: Any,
    intervention: Any,
) -> float:
    """Return mutual information ``I(Theory; Outcome | intervention)`` in bits."""

    predictions = [
        predict_distribution(theory, state, intervention)
        for theory in belief.theories
    ]
    outcome_mixture: defaultdict[Hashable, float] = defaultdict(float)
    for prior, distribution in zip(belief.probabilities, predictions):
        for outcome, probability in distribution.items():
            outcome_mixture[outcome] += prior * probability

    information = 0.0
    for prior, distribution in zip(belief.probabilities, predictions):
        for outcome, conditional in distribution.items():
            joint = prior * conditional
            marginal = outcome_mixture[outcome]
            if joint > 0.0 and marginal > 0.0:
                information += joint * math.log2(conditional / marginal)
    # Floating-point cancellation can yield a tiny negative result.
    return max(0.0, information)


def _cost_of(action: Any) -> float:
    return _nonnegative_number(getattr(action, "cost", 0.0), "action cost")


def _risk_of(action: Any) -> float:
    return _nonnegative_number(getattr(action, "risk", 0.0), "action risk")


def _resources_of(action: Any) -> Mapping[str, float]:
    return _validated_resources(getattr(action, "resources", {}), "action resources")


def _is_reversible(action: Any) -> bool:
    return bool(getattr(action, "reversible", True))


def _primitive_step_count(action: Any) -> int:
    steps = getattr(action, "steps", None)
    return len(steps) if steps is not None else 1


def _irreversible_count(action: Any) -> int:
    steps = getattr(action, "steps", None)
    if steps is not None:
        return sum(not _is_reversible(step) for step in steps)
    return int(not _is_reversible(action))


def _is_applicable(action: Any, state: Any) -> bool:
    applicable = getattr(action, "applicable", None)
    return True if not callable(applicable) else bool(applicable(state))


@dataclass(frozen=True)
class BudgetUsage:
    """Cumulative resources consumed by experiments or primitive actions."""

    cost: float = 0.0
    risk: float = 0.0
    resources: Mapping[str, float] = field(default_factory=dict)
    steps: int = 0
    irreversible_actions: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "cost", _nonnegative_number(self.cost, "usage cost"))
        object.__setattr__(self, "risk", _nonnegative_number(self.risk, "usage risk"))
        object.__setattr__(
            self,
            "resources",
            _validated_resources(self.resources, "usage resources"),
        )
        if not isinstance(self.steps, int) or self.steps < 0:
            raise ValueError("usage steps must be a non-negative integer")
        if not isinstance(self.irreversible_actions, int) or self.irreversible_actions < 0:
            raise ValueError(
                "usage irreversible_actions must be a non-negative integer"
            )

    @classmethod
    def from_actions(cls, actions: Any | Sequence[Any]) -> "BudgetUsage":
        if isinstance(actions, Sequence) and not isinstance(actions, (str, bytes)):
            action_items = tuple(actions)
        else:
            action_items = (actions,)
        resources: defaultdict[str, float] = defaultdict(float)
        for action in action_items:
            for resource, amount in _resources_of(action).items():
                resources[resource] += amount
        return cls(
            cost=sum(_cost_of(action) for action in action_items),
            risk=sum(_risk_of(action) for action in action_items),
            resources=dict(resources),
            steps=sum(_primitive_step_count(action) for action in action_items),
            irreversible_actions=sum(
                _irreversible_count(action) for action in action_items
            ),
        )

    def combine(self, other: "BudgetUsage") -> "BudgetUsage":
        resources: defaultdict[str, float] = defaultdict(float)
        for source in (self.resources, other.resources):
            for resource, amount in source.items():
                resources[resource] += amount
        return BudgetUsage(
            cost=self.cost + other.cost,
            risk=self.risk + other.risk,
            resources=dict(resources),
            steps=self.steps + other.steps,
            irreversible_actions=(
                self.irreversible_actions + other.irreversible_actions
            ),
        )


@dataclass(frozen=True)
class ExperimentBudget:
    """Hard limits for a single experiment plan."""

    max_cost: float = math.inf
    max_risk: float = math.inf
    resources: Mapping[str, float] = field(default_factory=dict)
    max_steps: int | None = None
    allow_irreversible: bool = True
    max_irreversible: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_cost",
            _nonnegative_number(self.max_cost, "max_cost", allow_infinite=True),
        )
        object.__setattr__(
            self,
            "max_risk",
            _nonnegative_number(self.max_risk, "max_risk", allow_infinite=True),
        )
        object.__setattr__(
            self,
            "resources",
            _validated_resources(self.resources, "resource budget"),
        )
        if self.max_steps is not None and (
            not isinstance(self.max_steps, int) or self.max_steps < 0
        ):
            raise ValueError("max_steps must be a non-negative integer or None")
        if self.max_irreversible is not None and (
            not isinstance(self.max_irreversible, int) or self.max_irreversible < 0
        ):
            raise ValueError(
                "max_irreversible must be a non-negative integer or None"
            )

    def violations(
        self,
        candidate: BudgetUsage | Any | Sequence[Any],
        *,
        current: BudgetUsage | None = None,
    ) -> tuple[str, ...]:
        usage = (
            candidate
            if isinstance(candidate, BudgetUsage)
            else BudgetUsage.from_actions(candidate)
        )
        if current is not None:
            usage = current.combine(usage)
        violations: list[str] = []
        tolerance = 1e-12
        if usage.cost > self.max_cost + tolerance:
            violations.append("cost")
        if usage.risk > self.max_risk + tolerance:
            violations.append("risk")
        if self.max_steps is not None and usage.steps > self.max_steps:
            violations.append("steps")
        if not self.allow_irreversible and usage.irreversible_actions:
            violations.append("reversibility")
        if (
            self.max_irreversible is not None
            and usage.irreversible_actions > self.max_irreversible
        ):
            violations.append("irreversible_actions")
        for resource, limit in self.resources.items():
            if usage.resources.get(resource, 0.0) > limit + tolerance:
                violations.append(f"resource:{resource}")
        return tuple(violations)

    def permits(
        self,
        candidate: BudgetUsage | Any | Sequence[Any],
        *,
        current: BudgetUsage | None = None,
    ) -> bool:
        return not self.violations(candidate, current=current)


Budget = ExperimentBudget


@dataclass(frozen=True)
class ExperimentEvaluation:
    """A feasible or rejected intervention with its decision statistics."""

    intervention: Any
    outcome_distribution: Mapping[Hashable, float]
    expected_information_gain: float
    cost: float
    risk: float
    reversible: bool
    resource_usage: Mapping[str, float]
    score: float
    feasible: bool = True
    rejection_reasons: tuple[str, ...] = ()

    @property
    def information_gain(self) -> float:
        return self.expected_information_gain

    @property
    def action(self) -> Any:
        return self.intervention


def _action_label(action: Any) -> str:
    return str(getattr(action, "name", _action_key(action)))


def _evaluation_score(
    information_gain: float,
    usage: BudgetUsage,
    *,
    information_weight: float,
    cost_weight: float,
    risk_weight: float,
    irreversibility_penalty: float,
) -> float:
    return (
        information_weight * information_gain
        - cost_weight * usage.cost
        - risk_weight * usage.risk
        - irreversibility_penalty * float(usage.irreversible_actions > 0)
    )


def rank_experiments(
    belief: BeliefState,
    state: Any,
    interventions: Iterable[Any],
    *,
    budget: ExperimentBudget | None = None,
    current_usage: BudgetUsage | None = None,
    information_weight: float = 1.0,
    cost_weight: float = 0.1,
    risk_weight: float = 2.0,
    irreversibility_penalty: float = 0.5,
    include_infeasible: bool = False,
) -> list[ExperimentEvaluation]:
    """Rank interventions by theory information value and execution burden."""

    active_budget = budget or ExperimentBudget()
    evaluations: list[ExperimentEvaluation] = []
    for intervention in interventions:
        reasons: list[str] = []
        if not _is_applicable(intervention, state):
            reasons.append("precondition")
        usage = BudgetUsage.from_actions(intervention)
        reasons.extend(active_budget.violations(usage, current=current_usage))
        feasible = not reasons
        if not feasible and not include_infeasible:
            continue
        information_gain = (
            expected_information_gain(belief, state, intervention)
            if "precondition" not in reasons
            else 0.0
        )
        outcome_distribution = (
            prior_predictive(belief, state, intervention)
            if "precondition" not in reasons
            else {}
        )
        score = _evaluation_score(
            information_gain,
            usage,
            information_weight=information_weight,
            cost_weight=cost_weight,
            risk_weight=risk_weight,
            irreversibility_penalty=irreversibility_penalty,
        )
        if not feasible:
            score = -math.inf
        evaluations.append(
            ExperimentEvaluation(
                intervention=intervention,
                outcome_distribution=outcome_distribution,
                expected_information_gain=information_gain,
                cost=usage.cost,
                risk=usage.risk,
                reversible=usage.irreversible_actions == 0,
                resource_usage=usage.resources,
                score=score,
                feasible=feasible,
                rejection_reasons=tuple(dict.fromkeys(reasons)),
            )
        )
    return sorted(
        evaluations,
        key=lambda item: (
            not item.feasible,
            -item.score,
            -item.expected_information_gain,
            item.cost,
            item.risk,
            _action_label(item.intervention),
        ),
    )


class PreconditionError(ValueError):
    """Raised when an action is applied outside its declared state domain."""


def _apply_action(action: Any, state: Any, outcome: Any = None) -> Any:
    apply = getattr(action, "apply", None)
    if not callable(apply):
        transition = getattr(action, "transition", None)
        if callable(transition):
            return _call_transition(transition, state, outcome)
        return state
    if _binds(apply, state, outcome):
        return apply(state, outcome)
    if _binds(apply, state):
        return apply(state)
    raise TypeError("action apply method must accept (state) or (state, outcome)")


def _theory_sequence_distribution(
    theory: Any,
    state: Any,
    interventions: Sequence[Any],
) -> dict[tuple[Hashable, ...], float]:
    branches: list[tuple[tuple[Hashable, ...], Any, float]] = [((), state, 1.0)]
    for intervention in interventions:
        expanded: list[tuple[tuple[Hashable, ...], Any, float]] = []
        for observations, branch_state, branch_probability in branches:
            if not _is_applicable(intervention, branch_state):
                raise PreconditionError(
                    f"{_action_label(intervention)} is not applicable on every branch"
                )
            distribution = predict_distribution(theory, branch_state, intervention)
            for outcome, probability in distribution.items():
                next_state = _apply_action(
                    intervention,
                    branch_state,
                    outcome,
                )
                expanded.append(
                    (
                        observations + (outcome,),
                        next_state,
                        branch_probability * probability,
                    )
                )
        branches = expanded
    result: defaultdict[tuple[Hashable, ...], float] = defaultdict(float)
    for observations, _, probability in branches:
        result[observations] += probability
    return dict(result)


def sequence_prior_predictive(
    belief: BeliefState,
    state: Any,
    interventions: Sequence[Any],
) -> dict[tuple[Hashable, ...], float]:
    mixture: defaultdict[tuple[Hashable, ...], float] = defaultdict(float)
    for theory, prior in belief.items():
        for observations, probability in _theory_sequence_distribution(
            theory,
            state,
            interventions,
        ).items():
            mixture[observations] += prior * probability
    return dict(mixture)


def sequence_expected_information_gain(
    belief: BeliefState,
    state: Any,
    interventions: Sequence[Any],
) -> float:
    """Return expected theory information from a fixed action sequence."""

    predictions = [
        _theory_sequence_distribution(theory, state, interventions)
        for theory in belief.theories
    ]
    mixture: defaultdict[tuple[Hashable, ...], float] = defaultdict(float)
    for prior, distribution in zip(belief.probabilities, predictions):
        for observations, probability in distribution.items():
            mixture[observations] += prior * probability
    information = 0.0
    for prior, distribution in zip(belief.probabilities, predictions):
        for observations, conditional in distribution.items():
            joint = prior * conditional
            marginal = mixture[observations]
            if joint > 0.0 and marginal > 0.0:
                information += joint * math.log2(conditional / marginal)
    return max(0.0, information)


@dataclass(frozen=True)
class ExperimentSequence:
    """A ranked, non-adaptive sequence of discriminating interventions."""

    interventions: tuple[Any, ...]
    outcome_distribution: Mapping[tuple[Hashable, ...], float]
    expected_information_gain: float
    usage: BudgetUsage
    score: float
    feasible: bool = True
    rejection_reasons: tuple[str, ...] = ()

    @property
    def steps(self) -> tuple[Any, ...]:
        return self.interventions

    @property
    def information_gain(self) -> float:
        return self.expected_information_gain

    @property
    def reversible(self) -> bool:
        return self.usage.irreversible_actions == 0


def action_signature(action: Any) -> Hashable:
    """Return a deterministic structural identity for an action."""

    signature = getattr(action, "signature", None)
    if signature is not None:
        return signature
    if isinstance(action, str):
        return ("name", action)
    return ("action", _action_key(action), getattr(action, "mode", None))


def rank_experiment_sequences(
    belief: BeliefState,
    state: Any,
    interventions: Sequence[Any],
    *,
    min_steps: int = 1,
    max_steps: int = 2,
    budget: ExperimentBudget | None = None,
    current_usage: BudgetUsage | None = None,
    information_weight: float = 1.0,
    cost_weight: float = 0.1,
    risk_weight: float = 2.0,
    irreversibility_penalty: float = 0.5,
    allow_repetition: bool = False,
    beam_width: int = 128,
) -> list[ExperimentSequence]:
    """Rank fixed multi-step experiments by joint expected information gain.

    The planner uses a beam to bound combinatorial growth.  Preconditions are
    checked on every positive-probability outcome branch under every theory.
    """

    if min_steps < 1 or max_steps < min_steps:
        raise ValueError("require 1 <= min_steps <= max_steps")
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    active_budget = budget or ExperimentBudget()
    if active_budget.max_steps is not None:
        remaining = active_budget.max_steps - (current_usage.steps if current_usage else 0)
        max_steps = min(max_steps, remaining)
    if max_steps < min_steps:
        return []

    candidates = tuple(interventions)
    frontier: list[tuple[Any, ...]] = [()]
    ranked: list[ExperimentSequence] = []
    for depth in range(1, max_steps + 1):
        expanded: list[ExperimentSequence] = []
        for prefix in frontier:
            used = {action_signature(action) for action in prefix}
            for intervention in candidates:
                signature = action_signature(intervention)
                if not allow_repetition and signature in used:
                    continue
                sequence = prefix + (intervention,)
                usage = BudgetUsage.from_actions(sequence)
                violations = active_budget.violations(usage, current=current_usage)
                if violations:
                    continue
                try:
                    information_gain = sequence_expected_information_gain(
                        belief,
                        state,
                        sequence,
                    )
                    outcome_distribution = sequence_prior_predictive(
                        belief,
                        state,
                        sequence,
                    )
                except PreconditionError:
                    continue
                score = _evaluation_score(
                    information_gain,
                    usage,
                    information_weight=information_weight,
                    cost_weight=cost_weight,
                    risk_weight=risk_weight,
                    irreversibility_penalty=irreversibility_penalty,
                )
                expanded.append(
                    ExperimentSequence(
                        interventions=sequence,
                        outcome_distribution=outcome_distribution,
                        expected_information_gain=information_gain,
                        usage=usage,
                        score=score,
                    )
                )
        expanded.sort(
            key=lambda item: (
                -item.score,
                -item.expected_information_gain,
                item.usage.cost,
                item.usage.risk,
                tuple(_action_label(action) for action in item.interventions),
            )
        )
        if depth >= min_steps:
            ranked.extend(expanded)
        frontier = [item.interventions for item in expanded[:beam_width]]
        if not frontier:
            break
    return sorted(
        ranked,
        key=lambda item: (
            -item.score,
            -item.expected_information_gain,
            len(item.interventions),
            item.usage.cost,
            item.usage.risk,
            tuple(_action_label(action) for action in item.interventions),
        ),
    )


rank_sequences = rank_experiment_sequences


def plan_discriminating_sequence(
    belief: BeliefState,
    state: Any,
    interventions: Sequence[Any],
    **kwargs: Any,
) -> ExperimentSequence:
    ranked = rank_experiment_sequences(belief, state, interventions, **kwargs)
    if not ranked:
        raise ValueError("no feasible discriminating sequence")
    return ranked[0]


def _freeze_value(value: Any) -> Hashable:
    if isinstance(value, Mapping):
        return tuple(
            sorted((str(key), _freeze_value(item)) for key, item in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_freeze_value(item) for item in value), key=repr))
    if isinstance(value, Hashable):
        return value
    return repr(value)


def _call_state_arguments(
    function: Callable[..., Any],
    state: Any,
    arguments: Mapping[str, Any],
) -> Any:
    if _binds(function, state, **arguments):
        return function(state, **arguments)
    if _binds(function, state, arguments):
        return function(state, arguments)
    if _binds(function, state):
        return function(state)
    raise TypeError(
        "schema callbacks must accept (state), (state, arguments), or "
        "(state, **arguments)"
    )


def _type_label(expected: Any) -> str:
    if isinstance(expected, tuple):
        return " | ".join(item.__name__ for item in expected)
    return getattr(expected, "__name__", repr(expected))


@dataclass(frozen=True)
class PrimitiveActionSchema:
    """A typed primitive action with an executable precondition and effect."""

    name: str
    parameter_types: Mapping[str, type | tuple[type, ...]] = field(
        default_factory=dict
    )
    precondition: Callable[..., bool] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    effect: Callable[..., Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    cost: float = 0.0
    risk: float = 0.0
    reversible: bool = True
    resources: Mapping[str, float] = field(default_factory=dict)
    argument_domains: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    defaults: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("schema name cannot be empty")
        parameter_types = dict(self.parameter_types)
        for parameter, expected in parameter_types.items():
            if not isinstance(parameter, str) or not parameter:
                raise ValueError("parameter names must be non-empty strings")
            expected_types = expected if isinstance(expected, tuple) else (expected,)
            if not expected_types or not all(isinstance(item, type) for item in expected_types):
                raise TypeError(
                    f"type for parameter {parameter!r} must be a type or tuple of types"
                )
        unknown_defaults = set(self.defaults) - set(parameter_types)
        unknown_domains = set(self.argument_domains) - set(parameter_types)
        if unknown_defaults:
            raise ValueError(f"defaults contain unknown parameters: {sorted(unknown_defaults)}")
        if unknown_domains:
            raise ValueError(
                f"argument_domains contain unknown parameters: {sorted(unknown_domains)}"
            )
        domains = {
            parameter: tuple(values)
            for parameter, values in self.argument_domains.items()
        }
        object.__setattr__(
            self,
            "parameter_types",
            MappingProxyType(parameter_types),
        )
        object.__setattr__(self, "defaults", MappingProxyType(dict(self.defaults)))
        object.__setattr__(self, "argument_domains", MappingProxyType(domains))
        object.__setattr__(self, "cost", _nonnegative_number(self.cost, "schema cost"))
        object.__setattr__(self, "risk", _nonnegative_number(self.risk, "schema risk"))
        object.__setattr__(
            self,
            "resources",
            _validated_resources(self.resources, "schema resources"),
        )
        if self.precondition is not None and not callable(self.precondition):
            raise TypeError("schema precondition must be callable")
        if self.effect is not None and not callable(self.effect):
            raise TypeError("schema effect must be callable")
        # Validate defaults through the same path used for explicit bindings.
        for parameter, value in self.defaults.items():
            self._validate_argument(parameter, value)

    def _validate_argument(self, parameter: str, value: Any) -> None:
        expected = self.parameter_types[parameter]
        if not isinstance(value, expected):
            raise TypeError(
                f"{self.name}.{parameter} must be {_type_label(expected)}, "
                f"got {type(value).__name__}"
            )

    def bind(
        self,
        arguments: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> "BoundPrimitiveAction":
        supplied = dict(arguments or {})
        overlap = set(supplied).intersection(kwargs)
        if overlap:
            raise TypeError(f"arguments supplied twice: {sorted(overlap)}")
        supplied.update(kwargs)
        unknown = set(supplied) - set(self.parameter_types)
        if unknown:
            raise TypeError(f"unknown parameters for {self.name}: {sorted(unknown)}")
        complete = dict(self.defaults)
        complete.update(supplied)
        missing = set(self.parameter_types) - set(complete)
        if missing:
            raise TypeError(f"missing parameters for {self.name}: {sorted(missing)}")
        for parameter, value in complete.items():
            self._validate_argument(parameter, value)
        ordered = {
            parameter: complete[parameter]
            for parameter in self.parameter_types
        }
        return BoundPrimitiveAction(self, ordered)

    instantiate = bind


@dataclass(frozen=True)
class BoundPrimitiveAction:
    """A fully typed primitive schema instance."""

    schema: PrimitiveActionSchema
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        # Rebind for validation, but keep this instance instead of the temporary.
        supplied = dict(self.arguments)
        unknown = set(supplied) - set(self.schema.parameter_types)
        missing = set(self.schema.parameter_types) - set(supplied)
        if unknown or missing:
            raise TypeError(
                f"invalid arguments for {self.schema.name}; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        for parameter, value in supplied.items():
            self.schema._validate_argument(parameter, value)
        ordered = {
            parameter: supplied[parameter]
            for parameter in self.schema.parameter_types
        }
        object.__setattr__(self, "arguments", MappingProxyType(ordered))

    @property
    def name(self) -> str:
        return self.schema.name

    @property
    def action(self) -> str:
        return self.schema.name

    @property
    def mode(self) -> str:
        return "composed"

    @property
    def cost(self) -> float:
        return self.schema.cost

    @property
    def risk(self) -> float:
        return self.schema.risk

    @property
    def reversible(self) -> bool:
        return self.schema.reversible

    @property
    def resources(self) -> Mapping[str, float]:
        return self.schema.resources

    @property
    def signature(self) -> Hashable:
        return (
            "primitive",
            self.schema.name,
            tuple(
                (parameter, _freeze_value(value))
                for parameter, value in self.arguments.items()
            ),
        )

    @property
    def label(self) -> str:
        if not self.arguments:
            return self.schema.name
        rendered = ", ".join(
            f"{parameter}={value!r}"
            for parameter, value in self.arguments.items()
        )
        return f"{self.schema.name}({rendered})"

    def __hash__(self) -> int:
        return hash(self.signature)

    def __str__(self) -> str:
        return self.label

    def applicable(self, state: Any) -> bool:
        if self.schema.precondition is None:
            return True
        return bool(
            _call_state_arguments(
                self.schema.precondition,
                state,
                self.arguments,
            )
        )

    def apply(self, state: Any, outcome: Any = None) -> Any:
        del outcome
        if not self.applicable(state):
            raise PreconditionError(f"precondition failed for {self.label}")
        if self.schema.effect is None:
            return state
        return _call_state_arguments(self.schema.effect, state, self.arguments)


PrimitiveAction = BoundPrimitiveAction


@dataclass(frozen=True)
class CompositeAction:
    """An executable sequence invented from bound primitive schemas."""

    steps: tuple[BoundPrimitiveAction, ...]
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps:
            raise ValueError("composite action requires at least one step")
        if self.name is None:
            object.__setattr__(
                self,
                "name",
                " -> ".join(step.label for step in self.steps),
            )
        elif not self.name:
            raise ValueError("composite action name cannot be empty")

    @property
    def action(self) -> str:
        assert self.name is not None
        return self.name

    @property
    def mode(self) -> str:
        return "composite"

    @property
    def signature(self) -> Hashable:
        return ("composite", tuple(step.signature for step in self.steps))

    @property
    def cost(self) -> float:
        return sum(step.cost for step in self.steps)

    @property
    def risk(self) -> float:
        return sum(step.risk for step in self.steps)

    @property
    def reversible(self) -> bool:
        return all(step.reversible for step in self.steps)

    @property
    def resources(self) -> Mapping[str, float]:
        resources: defaultdict[str, float] = defaultdict(float)
        for step in self.steps:
            for resource, amount in step.resources.items():
                resources[resource] += amount
        return MappingProxyType(dict(resources))

    def __hash__(self) -> int:
        return hash(self.signature)

    def applicable(self, state: Any) -> bool:
        current = state
        for step in self.steps:
            if not step.applicable(current):
                return False
            current = step.apply(current)
        return True

    def apply(self, state: Any, outcome: Any = None) -> Any:
        del outcome
        current = state
        for step in self.steps:
            current = step.apply(current)
        return current


def _domain_values(values: Any) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        return (values,)
    return tuple(values)


def _demonstration_keys(demonstration: Any) -> set[Hashable]:
    keys: set[Hashable] = set()
    if isinstance(demonstration, CompositeAction):
        keys.add(demonstration.signature)
        keys.add(("name", demonstration.name))
        keys.add(("step_names", tuple(step.name for step in demonstration.steps)))
        return keys
    if isinstance(demonstration, BoundPrimitiveAction):
        keys.add(demonstration.signature)
        keys.add(("name", demonstration.name))
        return keys
    if isinstance(demonstration, Sequence) and not isinstance(
        demonstration,
        (str, bytes),
    ):
        step_names = tuple(_action_label(step) for step in demonstration)
        keys.add(("step_names", step_names))
        keys.add(("name", " -> ".join(step_names)))
        return keys
    keys.add(("name", _action_label(demonstration)))
    keys.add(action_signature(demonstration))
    return keys


def _candidate_novelty_keys(candidate: CompositeAction) -> set[Hashable]:
    return {
        candidate.signature,
        ("name", candidate.name),
        ("step_names", tuple(step.name for step in candidate.steps)),
    }


def _call_goal(goal: Callable[..., bool], state: Any, action: CompositeAction) -> bool:
    if _binds(goal, state, action):
        return bool(goal(state, action))
    if _binds(goal, state):
        return bool(goal(state))
    raise TypeError("goal must accept (state) or (state, composite_action)")


class ActionComposer:
    """Instantiate typed primitives and search for novel valid compositions."""

    def __init__(
        self,
        schemas: Sequence[PrimitiveActionSchema],
        *,
        argument_domains: Mapping[str, Any] | None = None,
    ) -> None:
        self.schemas = tuple(schemas)
        if not self.schemas:
            raise ValueError("at least one primitive schema is required")
        if len({schema.name for schema in self.schemas}) != len(self.schemas):
            raise ValueError("primitive schema names must be unique")
        self.argument_domains = dict(argument_domains or {})

    def _domains_for(
        self,
        schema: PrimitiveActionSchema,
        overrides: Mapping[str, Any] | None,
    ) -> dict[str, tuple[Any, ...]] | None:
        external = dict(self.argument_domains)
        external.update(overrides or {})
        nested = external.get(schema.name, {})
        nested = nested if isinstance(nested, Mapping) else {}
        domains: dict[str, tuple[Any, ...]] = {}
        for parameter in schema.parameter_types:
            if parameter in nested:
                values = _domain_values(nested[parameter])
            elif parameter in external:
                values = _domain_values(external[parameter])
            elif parameter in schema.argument_domains:
                values = tuple(schema.argument_domains[parameter])
            elif parameter in schema.defaults:
                values = (schema.defaults[parameter],)
            else:
                return None
            if not values:
                return None
            domains[parameter] = values
        return domains

    def primitive_candidates(
        self,
        *,
        argument_domains: Mapping[str, Any] | None = None,
    ) -> list[BoundPrimitiveAction]:
        candidates: list[BoundPrimitiveAction] = []
        for schema in self.schemas:
            domains = self._domains_for(schema, argument_domains)
            if domains is None:
                continue
            parameters = tuple(schema.parameter_types)
            products = itertools.product(*(domains[name] for name in parameters))
            if not parameters:
                products = [()]
            for values in products:
                arguments = dict(zip(parameters, values))
                candidates.append(schema.bind(arguments))
        unique = {candidate.signature: candidate for candidate in candidates}
        return sorted(unique.values(), key=lambda item: repr(item.signature))

    def invent(
        self,
        state: Any,
        *,
        demonstrations: Iterable[Any] = (),
        argument_domains: Mapping[str, Any] | None = None,
        min_steps: int = 2,
        max_steps: int = 3,
        budget: ExperimentBudget | None = None,
        current_usage: BudgetUsage | None = None,
        goal: Callable[..., bool] | None = None,
        allow_repetition: bool = False,
        max_candidates: int = 256,
    ) -> list[CompositeAction]:
        """Invent applicable composite actions absent from demonstrations."""

        if min_steps < 1 or max_steps < min_steps:
            raise ValueError("require 1 <= min_steps <= max_steps")
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        primitives = self.primitive_candidates(argument_domains=argument_domains)
        active_budget = budget or ExperimentBudget()
        demonstrated: set[Hashable] = set()
        for example in demonstrations:
            demonstrated.update(_demonstration_keys(example))

        invented: dict[Hashable, CompositeAction] = {}

        def search(
            current_state: Any,
            steps: tuple[BoundPrimitiveAction, ...],
        ) -> None:
            if len(invented) >= max_candidates or len(steps) >= max_steps:
                return
            used = {step.signature for step in steps}
            for primitive in primitives:
                if not allow_repetition and primitive.signature in used:
                    continue
                if not primitive.applicable(current_state):
                    continue
                next_steps = steps + (primitive,)
                candidate = CompositeAction(next_steps)
                if not active_budget.permits(candidate, current=current_usage):
                    continue
                next_state = primitive.apply(current_state)
                if len(next_steps) >= min_steps:
                    novel = not (
                        _candidate_novelty_keys(candidate) & demonstrated
                    )
                    reaches_goal = goal is None or _call_goal(
                        goal,
                        next_state,
                        candidate,
                    )
                    if novel and reaches_goal:
                        invented[candidate.signature] = candidate
                        if len(invented) >= max_candidates:
                            return
                search(next_state, next_steps)

        search(state, ())
        return sorted(
            invented.values(),
            key=lambda item: (
                len(item.steps),
                item.cost,
                item.risk,
                item.name or "",
            ),
        )


def invent_composite_actions(
    state: Any,
    schemas: Sequence[PrimitiveActionSchema],
    **kwargs: Any,
) -> list[CompositeAction]:
    argument_domains = kwargs.pop("argument_domains", None)
    composer = ActionComposer(schemas, argument_domains=argument_domains)
    return composer.invent(state, **kwargs)


@dataclass
class ExperimentDesigner:
    """Stateful facade combining belief revision, ranking, and planning."""

    belief: BeliefState
    budget: ExperimentBudget = field(default_factory=ExperimentBudget)
    information_weight: float = 1.0
    cost_weight: float = 0.1
    risk_weight: float = 2.0
    irreversibility_penalty: float = 0.5

    def rank(
        self,
        state: Any,
        interventions: Iterable[Any],
        *,
        current_usage: BudgetUsage | None = None,
        include_infeasible: bool = False,
    ) -> list[ExperimentEvaluation]:
        return rank_experiments(
            self.belief,
            state,
            interventions,
            budget=self.budget,
            current_usage=current_usage,
            information_weight=self.information_weight,
            cost_weight=self.cost_weight,
            risk_weight=self.risk_weight,
            irreversibility_penalty=self.irreversibility_penalty,
            include_infeasible=include_infeasible,
        )

    def choose(
        self,
        state: Any,
        interventions: Iterable[Any],
        *,
        current_usage: BudgetUsage | None = None,
    ) -> Any:
        ranked = self.rank(state, interventions, current_usage=current_usage)
        if not ranked:
            raise ValueError("no feasible experiment")
        return ranked[0].intervention

    def rank_sequences(
        self,
        state: Any,
        interventions: Sequence[Any],
        **kwargs: Any,
    ) -> list[ExperimentSequence]:
        return rank_experiment_sequences(
            self.belief,
            state,
            interventions,
            budget=self.budget,
            information_weight=self.information_weight,
            cost_weight=self.cost_weight,
            risk_weight=self.risk_weight,
            irreversibility_penalty=self.irreversibility_penalty,
            **kwargs,
        )

    def observe(
        self,
        state: Any,
        intervention: Any,
        observation: Hashable,
        *,
        mode: str = "bayesian",
        likelihood_floor: float = 0.0,
        compatibility_threshold: float = 0.0,
    ) -> BeliefState:
        self.belief = self.belief.update(
            state,
            intervention,
            observation,
            mode=mode,
            likelihood_floor=likelihood_floor,
            compatibility_threshold=compatibility_threshold,
        )
        return self.belief


__all__ = [
    "ActionComposer",
    "BeliefState",
    "BoundPrimitiveAction",
    "Budget",
    "BudgetUsage",
    "CompositeAction",
    "ExperimentBudget",
    "ExperimentDesigner",
    "ExperimentEvaluation",
    "ExperimentSequence",
    "FunctionalTheory",
    "InconsistentObservationError",
    "Intervention",
    "InterventionProtocol",
    "PreconditionError",
    "PrimitiveAction",
    "PrimitiveActionSchema",
    "Theory",
    "TheoryBelief",
    "TheoryProtocol",
    "UNKNOWN_OUTCOME",
    "action_signature",
    "bayesian_update",
    "expected_information_gain",
    "invent_composite_actions",
    "plan_discriminating_sequence",
    "predict_distribution",
    "prior_predictive",
    "rank_experiment_sequences",
    "rank_experiments",
    "rank_sequences",
    "sequence_expected_information_gain",
    "sequence_prior_predictive",
    "version_space_update",
]
