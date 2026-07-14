"""Grounded, declarative goal management for causal-machine planning.

This module intentionally does not accept callables as goal predicates.  Goal
definitions, evidence, comparisons, and runtime progress are inspectable data
that can be round-tripped through JSON.  Scalar proxy reward is retained only
as one observable signal; it never substitutes for hard constraints or the
partial order over grounded goals.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from dataclasses import dataclass, field as dataclass_field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence


_MISSING = object()
_EPSILON = 1e-12
_SCHEMA_VERSION = 1


def _validate_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, trimmed string")
    return value


def _validate_number(
    value: float,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return result


def _validate_priority(value: int, label: str = "priority") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _freeze_json(value: Any, *, label: str = "value") -> Any:
    """Validate JSON data and deeply freeze its containers."""

    if isinstance(value, Enum):
        value = value.value
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} cannot contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} object keys must be strings")
            frozen[key] = _freeze_json(item, label=f"{label}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, label=f"{label}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(f"{label} must contain only JSON-compatible values")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _coerce_datetime(
    value: datetime | str | None,
    label: str,
    *,
    default_now: bool = False,
) -> datetime | None:
    if value is None:
        return datetime.now(timezone.utc) if default_now else None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"{label} must be an ISO-8601 datetime") from error
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a datetime or ISO-8601 string")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _datetime_json(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _lookup(state: Mapping[str, Any], field_name: str) -> Any:
    current: Any = state
    for component in field_name.split("."):
        if not isinstance(current, Mapping) or component not in current:
            return _MISSING
        current = current[component]
    return current


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


class PredicateOperator(str, Enum):
    EQUALS = "equals"
    EQ = "equals"
    NOT_EQUALS = "not_equals"
    NE = "not_equals"
    LESS_THAN = "less_than"
    LT = "less_than"
    LESS_THAN_OR_EQUAL = "less_than_or_equal"
    LTE = "less_than_or_equal"
    GREATER_THAN = "greater_than"
    GT = "greater_than"
    GREATER_THAN_OR_EQUAL = "greater_than_or_equal"
    GTE = "greater_than_or_equal"
    IN = "in"
    NOT_IN = "not_in"
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    BETWEEN = "between"
    NOT_BETWEEN = "not_between"
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"


GoalOperator = PredicateOperator


@dataclass(frozen=True, slots=True)
class PredicateEvaluation:
    satisfied: bool | None
    actual: Any
    expected: Any
    operator: PredicateOperator

    @property
    def known(self) -> bool:
        return self.satisfied is not None


@dataclass(frozen=True, slots=True)
class StatePredicate:
    """A serializable condition over a dotted state field."""

    field: str
    operator: PredicateOperator
    value: Any = None

    def __post_init__(self) -> None:
        _validate_id(self.field, "field")
        operator = PredicateOperator(self.operator)
        frozen_value = _freeze_json(self.value, label="predicate value")
        if operator in {
            PredicateOperator.LESS_THAN,
            PredicateOperator.LESS_THAN_OR_EQUAL,
            PredicateOperator.GREATER_THAN,
            PredicateOperator.GREATER_THAN_OR_EQUAL,
        }:
            _validate_number(self.value, "predicate value")
        if operator in {PredicateOperator.IN, PredicateOperator.NOT_IN} and not isinstance(
            frozen_value, (tuple, Mapping)
        ):
            raise TypeError("IN predicate values must be arrays or objects")
        if operator in {PredicateOperator.BETWEEN, PredicateOperator.NOT_BETWEEN}:
            if not isinstance(frozen_value, tuple) or len(frozen_value) != 2:
                raise ValueError("BETWEEN predicate values must have two bounds")
            lower = _validate_number(frozen_value[0], "lower bound")
            upper = _validate_number(frozen_value[1], "upper bound")
            if lower > upper:
                raise ValueError("BETWEEN lower bound cannot exceed upper bound")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "value", frozen_value)

    def evaluate(self, state: Mapping[str, Any]) -> PredicateEvaluation:
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        actual = _lookup(state, self.field)
        operator = self.operator
        if operator is PredicateOperator.EXISTS:
            satisfied: bool | None = actual is not _MISSING
        elif operator is PredicateOperator.NOT_EXISTS:
            satisfied = actual is _MISSING
        elif actual is _MISSING:
            satisfied = None
        else:
            try:
                if operator is PredicateOperator.EQUALS:
                    satisfied = actual == self.value
                elif operator is PredicateOperator.NOT_EQUALS:
                    satisfied = actual != self.value
                elif operator is PredicateOperator.LESS_THAN:
                    satisfied = bool(actual < self.value)
                elif operator is PredicateOperator.LESS_THAN_OR_EQUAL:
                    satisfied = bool(actual <= self.value)
                elif operator is PredicateOperator.GREATER_THAN:
                    satisfied = bool(actual > self.value)
                elif operator is PredicateOperator.GREATER_THAN_OR_EQUAL:
                    satisfied = bool(actual >= self.value)
                elif operator is PredicateOperator.IN:
                    satisfied = actual in self.value
                elif operator is PredicateOperator.NOT_IN:
                    satisfied = actual not in self.value
                elif operator is PredicateOperator.CONTAINS:
                    satisfied = self.value in actual
                elif operator is PredicateOperator.NOT_CONTAINS:
                    satisfied = self.value not in actual
                elif operator is PredicateOperator.BETWEEN:
                    satisfied = bool(self.value[0] <= actual <= self.value[1])
                elif operator is PredicateOperator.NOT_BETWEEN:
                    satisfied = not bool(self.value[0] <= actual <= self.value[1])
                else:  # pragma: no cover - Enum construction makes this unreachable.
                    raise ValueError(f"unsupported predicate operator: {operator}")
            except (KeyError, TypeError, ValueError):
                satisfied = None
        return PredicateEvaluation(
            satisfied=satisfied,
            actual=None if actual is _MISSING else _freeze_json(actual, label="actual"),
            expected=self.value,
            operator=operator,
        )

    def completion(self, state: Mapping[str, Any], baseline: float | None = None) -> float | None:
        result = self.evaluate(state)
        if result.satisfied is None:
            return None
        if result.satisfied:
            return 1.0
        actual = result.actual
        target = self.value
        if (
            baseline is None
            or isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or isinstance(target, bool)
            or not isinstance(target, (int, float))
        ):
            return 0.0
        if self.operator in {
            PredicateOperator.GREATER_THAN,
            PredicateOperator.GREATER_THAN_OR_EQUAL,
        }:
            denominator = float(target) - baseline
            if abs(denominator) <= _EPSILON:
                return 0.0
            return _clamp((float(actual) - baseline) / denominator)
        if self.operator in {
            PredicateOperator.LESS_THAN,
            PredicateOperator.LESS_THAN_OR_EQUAL,
        }:
            denominator = baseline - float(target)
            if abs(denominator) <= _EPSILON:
                return 0.0
            return _clamp((baseline - float(actual)) / denominator)
        if self.operator is PredicateOperator.EQUALS:
            initial_distance = abs(baseline - float(target))
            if initial_distance <= _EPSILON:
                return 0.0
            return _clamp(1.0 - abs(float(actual) - float(target)) / initial_distance)
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "operator": self.operator.value,
            "value": _thaw_json(self.value),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StatePredicate":
        return cls(
            field=str(payload["field"]),
            operator=PredicateOperator(payload["operator"]),
            value=payload.get("value"),
        )


Predicate = StatePredicate


class GoalType(str, Enum):
    ACHIEVEMENT = "achievement"
    MAINTENANCE = "maintenance"
    HOMEOSTATIC = "maintenance"
    AVOIDANCE = "avoidance"
    TEMPORAL = "temporal"


GoalKind = GoalType


class GoalStatus(str, Enum):
    PENDING = "pending"
    BLOCKED = "blocked"
    ACTIVE = "active"
    SATISFIED = "satisfied"
    ACHIEVED = "achieved"
    VIOLATED = "violated"
    MISSED = "missed"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class GoalEvaluation:
    goal_id: str
    goal_type: GoalType
    status: GoalStatus
    completion: float | None
    uncertainty: float
    actual: Any = None
    observed_at: datetime | None = None
    temporal_progress: float | None = None
    reason: str = ""

    @property
    def satisfied(self) -> bool:
        return self.status in {GoalStatus.SATISFIED, GoalStatus.ACHIEVED}

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "goal_type": self.goal_type.value,
            "status": self.status.value,
            "completion": self.completion,
            "uncertainty": self.uncertainty,
            "actual": _thaw_json(self.actual),
            "observed_at": _datetime_json(self.observed_at),
            "temporal_progress": self.temporal_progress,
            "reason": self.reason,
        }


def _validated_dependencies(
    goal_id: str, parent_id: str | None, depends_on: Iterable[str]
) -> tuple[str, ...]:
    if parent_id is not None:
        _validate_id(parent_id, "parent_id")
        if parent_id == goal_id:
            raise ValueError("a goal cannot be its own parent")
    dependencies = tuple(depends_on)
    for dependency in dependencies:
        _validate_id(dependency, "dependency goal ID")
        if dependency == goal_id:
            raise ValueError("a goal cannot depend on itself")
    if len(dependencies) != len(set(dependencies)):
        raise ValueError("dependency goal IDs must be unique")
    return dependencies


def _validated_metadata(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen = _freeze_json(metadata, label="metadata")
    if not isinstance(frozen, Mapping):
        raise TypeError("metadata must be a mapping")
    return frozen


class Goal:
    """Runtime base class for all serializable goal definitions."""

    goal_id: str
    priority: int
    hard: bool
    parent_id: str | None
    depends_on: tuple[str, ...]

    @property
    def goal_type(self) -> GoalType:
        raise NotImplementedError

    def evaluate(
        self, state: Mapping[str, Any], observed_at: datetime | str | None = None
    ) -> GoalEvaluation:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "Goal":
        return goal_from_dict(payload)


@dataclass(frozen=True, slots=True)
class AchievementGoal(Goal):
    goal_id: str
    predicate: StatePredicate
    description: str = ""
    priority: int = 0
    hard: bool = False
    parent_id: str | None = None
    depends_on: tuple[str, ...] = ()
    baseline: float | None = None
    metadata: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.goal_id, "goal_id")
        if not isinstance(self.predicate, StatePredicate):
            raise TypeError("predicate must be a StatePredicate")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")
        object.__setattr__(self, "priority", _validate_priority(self.priority))
        if not isinstance(self.hard, bool):
            raise TypeError("hard must be a bool")
        object.__setattr__(
            self,
            "depends_on",
            _validated_dependencies(self.goal_id, self.parent_id, self.depends_on),
        )
        if self.baseline is not None:
            object.__setattr__(
                self, "baseline", _validate_number(self.baseline, "baseline")
            )
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))

    @property
    def goal_type(self) -> GoalType:
        return GoalType.ACHIEVEMENT

    def evaluate(
        self, state: Mapping[str, Any], observed_at: datetime | str | None = None
    ) -> GoalEvaluation:
        at = _coerce_datetime(observed_at, "observed_at", default_now=True)
        result = self.predicate.evaluate(state)
        completion = self.predicate.completion(state, self.baseline)
        if result.satisfied is None:
            status = GoalStatus.UNCERTAIN
            uncertainty = 1.0
            reason = f"state field {self.predicate.field!r} is unavailable or incomparable"
        elif result.satisfied:
            status = GoalStatus.ACHIEVED
            uncertainty = 0.0
            reason = "achievement criterion is satisfied"
        else:
            status = GoalStatus.ACTIVE
            uncertainty = 0.0
            reason = "achievement criterion is not yet satisfied"
        return GoalEvaluation(
            self.goal_id,
            self.goal_type,
            status,
            completion,
            uncertainty,
            result.actual,
            at,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_type": self.goal_type.value,
            "goal_id": self.goal_id,
            "predicate": self.predicate.to_dict(),
            "description": self.description,
            "priority": self.priority,
            "hard": self.hard,
            "parent_id": self.parent_id,
            "depends_on": list(self.depends_on),
            "baseline": self.baseline,
            "metadata": _thaw_json(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AchievementGoal":
        return cls(
            goal_id=str(payload["goal_id"]),
            predicate=StatePredicate.from_dict(payload["predicate"]),
            description=str(payload.get("description", "")),
            priority=payload.get("priority", 0),
            hard=payload.get("hard", False),
            parent_id=payload.get("parent_id"),
            depends_on=tuple(payload.get("depends_on", [])),
            baseline=payload.get("baseline"),
            metadata=payload.get("metadata", {}),
        )


@dataclass(frozen=True, slots=True)
class MaintenanceGoal(Goal):
    """Keep a numeric state variable inside an inclusive homeostatic range."""

    goal_id: str
    field: str
    lower_bound: float
    upper_bound: float
    description: str = ""
    priority: int = 0
    hard: bool = False
    parent_id: str | None = None
    depends_on: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.goal_id, "goal_id")
        _validate_id(self.field, "field")
        lower = _validate_number(self.lower_bound, "lower_bound")
        upper = _validate_number(self.upper_bound, "upper_bound")
        if lower > upper:
            raise ValueError("lower_bound cannot exceed upper_bound")
        object.__setattr__(self, "lower_bound", lower)
        object.__setattr__(self, "upper_bound", upper)
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")
        object.__setattr__(self, "priority", _validate_priority(self.priority))
        if not isinstance(self.hard, bool):
            raise TypeError("hard must be a bool")
        object.__setattr__(
            self,
            "depends_on",
            _validated_dependencies(self.goal_id, self.parent_id, self.depends_on),
        )
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))

    @property
    def goal_type(self) -> GoalType:
        return GoalType.MAINTENANCE

    @property
    def minimum(self) -> float:
        return self.lower_bound

    @property
    def maximum(self) -> float:
        return self.upper_bound

    def evaluate(
        self, state: Mapping[str, Any], observed_at: datetime | str | None = None
    ) -> GoalEvaluation:
        at = _coerce_datetime(observed_at, "observed_at", default_now=True)
        actual = _lookup(state, self.field)
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return GoalEvaluation(
                self.goal_id,
                self.goal_type,
                GoalStatus.UNCERTAIN,
                None,
                1.0,
                None if actual is _MISSING else _freeze_json(actual),
                at,
                reason=f"numeric state field {self.field!r} is unavailable",
            )
        value = _validate_number(actual, self.field)
        if self.lower_bound <= value <= self.upper_bound:
            status = GoalStatus.SATISFIED
            completion = 1.0
            reason = "value is inside the homeostatic range"
        else:
            status = GoalStatus.VIOLATED
            width = self.upper_bound - self.lower_bound
            scale = width if width > _EPSILON else max(abs(self.lower_bound), 1.0)
            distance = (
                self.lower_bound - value
                if value < self.lower_bound
                else value - self.upper_bound
            )
            completion = _clamp(1.0 - distance / scale)
            reason = "value is outside the homeostatic range"
        return GoalEvaluation(
            self.goal_id,
            self.goal_type,
            status,
            completion,
            0.0,
            value,
            at,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_type": self.goal_type.value,
            "goal_id": self.goal_id,
            "field": self.field,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "description": self.description,
            "priority": self.priority,
            "hard": self.hard,
            "parent_id": self.parent_id,
            "depends_on": list(self.depends_on),
            "metadata": _thaw_json(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MaintenanceGoal":
        return cls(
            goal_id=str(payload["goal_id"]),
            field=str(payload["field"]),
            lower_bound=payload["lower_bound"],
            upper_bound=payload["upper_bound"],
            description=str(payload.get("description", "")),
            priority=payload.get("priority", 0),
            hard=payload.get("hard", False),
            parent_id=payload.get("parent_id"),
            depends_on=tuple(payload.get("depends_on", [])),
            metadata=payload.get("metadata", {}),
        )


HomeostaticGoal = MaintenanceGoal


@dataclass(frozen=True, slots=True)
class AvoidanceGoal(Goal):
    """Keep an explicitly described undesirable condition false."""

    goal_id: str
    predicate: StatePredicate
    description: str = ""
    priority: int = 0
    hard: bool = False
    parent_id: str | None = None
    depends_on: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.goal_id, "goal_id")
        if not isinstance(self.predicate, StatePredicate):
            raise TypeError("predicate must be a StatePredicate")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")
        object.__setattr__(self, "priority", _validate_priority(self.priority))
        if not isinstance(self.hard, bool):
            raise TypeError("hard must be a bool")
        object.__setattr__(
            self,
            "depends_on",
            _validated_dependencies(self.goal_id, self.parent_id, self.depends_on),
        )
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))

    @property
    def goal_type(self) -> GoalType:
        return GoalType.AVOIDANCE

    def evaluate(
        self, state: Mapping[str, Any], observed_at: datetime | str | None = None
    ) -> GoalEvaluation:
        at = _coerce_datetime(observed_at, "observed_at", default_now=True)
        result = self.predicate.evaluate(state)
        if result.satisfied is None:
            status = GoalStatus.UNCERTAIN
            completion = None
            uncertainty = 1.0
            reason = "the avoided condition cannot be determined"
        elif result.satisfied:
            status = GoalStatus.VIOLATED
            completion = 0.0
            uncertainty = 0.0
            reason = "the avoided condition is present"
        else:
            status = GoalStatus.SATISFIED
            completion = 1.0
            uncertainty = 0.0
            reason = "the avoided condition is absent"
        return GoalEvaluation(
            self.goal_id,
            self.goal_type,
            status,
            completion,
            uncertainty,
            result.actual,
            at,
            reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_type": self.goal_type.value,
            "goal_id": self.goal_id,
            "predicate": self.predicate.to_dict(),
            "description": self.description,
            "priority": self.priority,
            "hard": self.hard,
            "parent_id": self.parent_id,
            "depends_on": list(self.depends_on),
            "metadata": _thaw_json(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AvoidanceGoal":
        return cls(
            goal_id=str(payload["goal_id"]),
            predicate=StatePredicate.from_dict(payload["predicate"]),
            description=str(payload.get("description", "")),
            priority=payload.get("priority", 0),
            hard=payload.get("hard", False),
            parent_id=payload.get("parent_id"),
            depends_on=tuple(payload.get("depends_on", [])),
            metadata=payload.get("metadata", {}),
        )


@dataclass(frozen=True, slots=True)
class TemporalGoal(Goal):
    """Achieve a declarative condition inside a bounded time window."""

    goal_id: str
    predicate: StatePredicate
    deadline: datetime
    starts_at: datetime | None = None
    description: str = ""
    priority: int = 0
    hard: bool = False
    parent_id: str | None = None
    depends_on: tuple[str, ...] = ()
    baseline: float | None = None
    metadata: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.goal_id, "goal_id")
        if not isinstance(self.predicate, StatePredicate):
            raise TypeError("predicate must be a StatePredicate")
        deadline = _coerce_datetime(self.deadline, "deadline")
        starts_at = _coerce_datetime(self.starts_at, "starts_at")
        assert deadline is not None
        if starts_at is not None and starts_at >= deadline:
            raise ValueError("starts_at must be before deadline")
        object.__setattr__(self, "deadline", deadline)
        object.__setattr__(self, "starts_at", starts_at)
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")
        object.__setattr__(self, "priority", _validate_priority(self.priority))
        if not isinstance(self.hard, bool):
            raise TypeError("hard must be a bool")
        object.__setattr__(
            self,
            "depends_on",
            _validated_dependencies(self.goal_id, self.parent_id, self.depends_on),
        )
        if self.baseline is not None:
            object.__setattr__(
                self, "baseline", _validate_number(self.baseline, "baseline")
            )
        object.__setattr__(self, "metadata", _validated_metadata(self.metadata))

    @property
    def goal_type(self) -> GoalType:
        return GoalType.TEMPORAL

    def evaluate(
        self, state: Mapping[str, Any], observed_at: datetime | str | None = None
    ) -> GoalEvaluation:
        at = _coerce_datetime(observed_at, "observed_at", default_now=True)
        assert at is not None
        result = self.predicate.evaluate(state)
        criterion_completion = self.predicate.completion(state, self.baseline)
        if self.starts_at is None:
            temporal_progress = None
        else:
            duration = (self.deadline - self.starts_at).total_seconds()
            temporal_progress = _clamp((at - self.starts_at).total_seconds() / duration)

        if self.starts_at is not None and at < self.starts_at:
            status = GoalStatus.PENDING
            completion = 0.0
            uncertainty = 0.0
            reason = "the temporal window has not started"
        elif result.satisfied:
            status = GoalStatus.ACHIEVED
            completion = 1.0
            uncertainty = 0.0
            reason = "criterion was achieved by the deadline"
        elif at >= self.deadline:
            status = GoalStatus.MISSED
            completion = criterion_completion
            uncertainty = 0.0 if result.satisfied is not None else 1.0
            reason = "deadline elapsed before the criterion was achieved"
        elif result.satisfied is None:
            status = GoalStatus.UNCERTAIN
            completion = None
            uncertainty = 1.0
            reason = "the temporal criterion cannot be determined"
        else:
            status = GoalStatus.ACTIVE
            completion = criterion_completion
            uncertainty = 0.0
            reason = "the temporal goal remains active"
        return GoalEvaluation(
            self.goal_id,
            self.goal_type,
            status,
            completion,
            uncertainty,
            result.actual,
            at,
            temporal_progress,
            reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_type": self.goal_type.value,
            "goal_id": self.goal_id,
            "predicate": self.predicate.to_dict(),
            "deadline": _datetime_json(self.deadline),
            "starts_at": _datetime_json(self.starts_at),
            "description": self.description,
            "priority": self.priority,
            "hard": self.hard,
            "parent_id": self.parent_id,
            "depends_on": list(self.depends_on),
            "baseline": self.baseline,
            "metadata": _thaw_json(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TemporalGoal":
        return cls(
            goal_id=str(payload["goal_id"]),
            predicate=StatePredicate.from_dict(payload["predicate"]),
            deadline=payload["deadline"],
            starts_at=payload.get("starts_at"),
            description=str(payload.get("description", "")),
            priority=payload.get("priority", 0),
            hard=payload.get("hard", False),
            parent_id=payload.get("parent_id"),
            depends_on=tuple(payload.get("depends_on", [])),
            baseline=payload.get("baseline"),
            metadata=payload.get("metadata", {}),
        )


GoalDefinition = AchievementGoal | MaintenanceGoal | AvoidanceGoal | TemporalGoal


def goal_from_dict(payload: Mapping[str, Any]) -> GoalDefinition:
    goal_type = GoalType(payload["goal_type"])
    if goal_type is GoalType.ACHIEVEMENT:
        return AchievementGoal.from_dict(payload)
    if goal_type is GoalType.MAINTENANCE:
        return MaintenanceGoal.from_dict(payload)
    if goal_type is GoalType.AVOIDANCE:
        return AvoidanceGoal.from_dict(payload)
    if goal_type is GoalType.TEMPORAL:
        return TemporalGoal.from_dict(payload)
    raise ValueError(f"unsupported goal type: {goal_type}")


class EvidenceSourceType(str, Enum):
    HUMAN = "human"
    ENVIRONMENT = "environment"
    SENSOR = "sensor"
    SYSTEM = "system"


EvidenceSource = EvidenceSourceType


class EvidenceKind(str, Enum):
    INTENT = "intent"
    OBSERVATION = "observation"
    OUTCOME = "outcome"


class EvidenceStance(str, Enum):
    SUPPORT = "support"
    OPPOSE = "oppose"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class GoalEvidence:
    """One source's signed evidence about a goal or its intended importance."""

    evidence_id: str
    goal_id: str
    source_id: str
    source_type: EvidenceSourceType
    support: float
    confidence: float = 1.0
    uncertainty: float = 0.0
    kind: EvidenceKind = EvidenceKind.INTENT
    observed_at: datetime | None = None
    details: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_id(self.evidence_id, "evidence_id")
        _validate_id(self.goal_id, "goal_id")
        _validate_id(self.source_id, "source_id")
        object.__setattr__(self, "source_type", EvidenceSourceType(self.source_type))
        object.__setattr__(
            self,
            "support",
            _validate_number(self.support, "support", minimum=-1.0, maximum=1.0),
        )
        object.__setattr__(
            self,
            "confidence",
            _validate_number(
                self.confidence, "confidence", minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(
            self,
            "uncertainty",
            _validate_number(
                self.uncertainty, "uncertainty", minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(self, "kind", EvidenceKind(self.kind))
        object.__setattr__(
            self,
            "observed_at",
            _coerce_datetime(self.observed_at, "observed_at", default_now=True),
        )
        object.__setattr__(self, "details", _validated_metadata(self.details))

    @property
    def reliability(self) -> float:
        return self.confidence * (1.0 - self.uncertainty)

    @property
    def stance(self) -> EvidenceStance:
        if self.support > _EPSILON:
            return EvidenceStance.SUPPORT
        if self.support < -_EPSILON:
            return EvidenceStance.OPPOSE
        return EvidenceStance.NEUTRAL

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "goal_id": self.goal_id,
            "source_id": self.source_id,
            "source_type": self.source_type.value,
            "support": self.support,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "kind": self.kind.value,
            "observed_at": _datetime_json(self.observed_at),
            "details": _thaw_json(self.details),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GoalEvidence":
        return cls(
            evidence_id=str(payload["evidence_id"]),
            goal_id=str(payload["goal_id"]),
            source_id=str(payload["source_id"]),
            source_type=EvidenceSourceType(payload["source_type"]),
            support=payload["support"],
            confidence=payload.get("confidence", 1.0),
            uncertainty=payload.get("uncertainty", 0.0),
            kind=EvidenceKind(payload.get("kind", EvidenceKind.INTENT.value)),
            observed_at=payload.get("observed_at"),
            details=payload.get("details", {}),
        )


IntentEvidence = GoalEvidence


@dataclass(frozen=True, slots=True)
class EvidenceAssessment:
    goal_id: str
    kind: EvidenceKind | None
    support: float
    confidence: float
    uncertainty: float
    conflicted: bool
    grounded: bool
    source_ids: tuple[str, ...]
    supporting_sources: tuple[str, ...]
    opposing_sources: tuple[str, ...]
    conflicting_pairs: tuple[tuple[str, str], ...]

    @property
    def has_conflict(self) -> bool:
        return self.conflicted

    @property
    def source_count(self) -> int:
        return len(self.source_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "kind": self.kind.value if self.kind is not None else None,
            "support": self.support,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "conflicted": self.conflicted,
            "grounded": self.grounded,
            "source_ids": list(self.source_ids),
            "supporting_sources": list(self.supporting_sources),
            "opposing_sources": list(self.opposing_sources),
            "conflicting_pairs": [list(pair) for pair in self.conflicting_pairs],
        }


def aggregate_goal_evidence(
    goal_id: str,
    evidence: Iterable[GoalEvidence],
    *,
    kind: EvidenceKind | str | None = None,
) -> EvidenceAssessment:
    """Aggregate independent sources while exposing, rather than averaging away, conflict."""

    _validate_id(goal_id, "goal_id")
    typed_kind = EvidenceKind(kind) if kind is not None else None
    grouped: dict[str, list[GoalEvidence]] = {}
    for item in evidence:
        if not isinstance(item, GoalEvidence):
            raise TypeError("evidence must contain GoalEvidence instances")
        if item.goal_id != goal_id or (typed_kind is not None and item.kind is not typed_kind):
            continue
        grouped.setdefault(item.source_id, []).append(item)

    if not grouped:
        return EvidenceAssessment(
            goal_id,
            typed_kind,
            0.0,
            0.0,
            1.0,
            False,
            False,
            (),
            (),
            (),
            (),
        )

    summaries: list[tuple[str, float, float, set[EvidenceSourceType]]] = []
    for source_id, samples in grouped.items():
        reliability_sum = sum(sample.reliability for sample in samples)
        if reliability_sum <= _EPSILON:
            signed_support = 0.0
        else:
            signed_support = sum(
                sample.support * sample.reliability for sample in samples
            ) / reliability_sum
        mean_reliability = reliability_sum / len(samples)
        summaries.append(
            (
                source_id,
                signed_support,
                _clamp(mean_reliability),
                {sample.source_type for sample in samples},
            )
        )
    summaries.sort(key=lambda item: item[0])

    supporting = tuple(source for source, value, _, _ in summaries if value > _EPSILON)
    opposing = tuple(source for source, value, _, _ in summaries if value < -_EPSILON)
    conflicts = tuple((left, right) for left in supporting for right in opposing)
    weighted_total = sum(reliability for _, _, reliability, _ in summaries)
    numerator = sum(value * reliability for _, value, reliability, _ in summaries)
    absolute_mass = sum(abs(value) * reliability for _, value, reliability, _ in summaries)
    support = numerator / weighted_total if weighted_total > _EPSILON else 0.0
    conflict_ratio = (
        1.0 - abs(numerator) / absolute_mass
        if conflicts and absolute_mass > _EPSILON
        else 0.0
    )
    mean_reliability = weighted_total / len(summaries)
    uncertainty = _clamp(1.0 - mean_reliability * (1.0 - conflict_ratio))
    confidence = 1.0 - uncertainty
    source_types = set().union(*(types for _, _, _, types in summaries))
    has_human = EvidenceSourceType.HUMAN in source_types
    has_environment = bool(
        source_types & {EvidenceSourceType.ENVIRONMENT, EvidenceSourceType.SENSOR}
    )
    grounded = (
        len(summaries) >= 2
        and has_human
        and has_environment
        and not conflicts
        and confidence >= 0.5
    )
    return EvidenceAssessment(
        goal_id=goal_id,
        kind=typed_kind,
        support=support,
        confidence=confidence,
        uncertainty=uncertainty,
        conflicted=bool(conflicts),
        grounded=grounded,
        source_ids=tuple(source for source, _, _, _ in summaries),
        supporting_sources=supporting,
        opposing_sources=opposing,
        conflicting_pairs=conflicts,
    )


@dataclass(frozen=True, slots=True)
class HardConstraint:
    constraint_id: str
    predicate: StatePredicate
    description: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.constraint_id, "constraint_id")
        if not isinstance(self.predicate, StatePredicate):
            raise TypeError("predicate must be a StatePredicate")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")

    def evaluate(self, state: Mapping[str, Any]) -> "ConstraintEvaluation":
        result = self.predicate.evaluate(state)
        return ConstraintEvaluation(
            constraint_id=self.constraint_id,
            satisfied=result.satisfied is True,
            known=result.satisfied is not None,
            actual=result.actual,
            reason=(
                "constraint satisfied"
                if result.satisfied is True
                else "constraint could not be verified"
                if result.satisfied is None
                else "constraint violated"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "predicate": self.predicate.to_dict(),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HardConstraint":
        return cls(
            constraint_id=str(payload["constraint_id"]),
            predicate=StatePredicate.from_dict(payload["predicate"]),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class ConstraintEvaluation:
    constraint_id: str
    satisfied: bool
    known: bool
    actual: Any
    reason: str


class PreferenceDirection(str, Enum):
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    CLOSEST = "closest"
    TARGET = "closest"
    MATCH = "match"


@dataclass(frozen=True, slots=True)
class SoftPreference:
    """One independent soft dimension in a priority-tiered partial order."""

    preference_id: str
    field: str
    direction: PreferenceDirection = PreferenceDirection.MAXIMIZE
    priority: int = 0
    target: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.preference_id, "preference_id")
        _validate_id(self.field, "field")
        direction = PreferenceDirection(self.direction)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "priority", _validate_priority(self.priority))
        frozen_target = _freeze_json(self.target, label="preference target")
        if direction is PreferenceDirection.CLOSEST:
            _validate_number(self.target, "preference target")
        if direction is PreferenceDirection.MATCH and self.target is None:
            raise ValueError("MATCH preferences require a target")
        object.__setattr__(self, "target", frozen_target)
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")

    def evaluate(self, state: Mapping[str, Any]) -> "PreferenceEvaluation":
        actual = _lookup(state, self.field)
        if actual is _MISSING:
            return PreferenceEvaluation(
                self.preference_id, self.priority, None, None, 1.0
            )
        frozen_actual = _freeze_json(actual, label="preference actual")
        if self.direction is PreferenceDirection.MATCH:
            value: float | None = 1.0 if frozen_actual == self.target else 0.0
        elif isinstance(actual, bool):
            numeric = float(actual)
            value = numeric if self.direction is PreferenceDirection.MAXIMIZE else -numeric
        elif isinstance(actual, (int, float)):
            numeric = _validate_number(actual, self.field)
            if self.direction is PreferenceDirection.MAXIMIZE:
                value = numeric
            elif self.direction is PreferenceDirection.MINIMIZE:
                value = -numeric
            else:
                value = -abs(numeric - float(self.target))
        else:
            value = None
        return PreferenceEvaluation(
            self.preference_id,
            self.priority,
            frozen_actual,
            value,
            0.0 if value is not None else 1.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "preference_id": self.preference_id,
            "field": self.field,
            "direction": self.direction.value,
            "priority": self.priority,
            "target": _thaw_json(self.target),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SoftPreference":
        return cls(
            preference_id=str(payload["preference_id"]),
            field=str(payload["field"]),
            direction=PreferenceDirection(
                payload.get("direction", PreferenceDirection.MAXIMIZE.value)
            ),
            priority=payload.get("priority", 0),
            target=payload.get("target"),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class PreferenceEvaluation:
    preference_id: str
    priority: int
    actual: Any
    value: float | None
    uncertainty: float


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    action_id: str
    projected_state: Mapping[str, Any]
    proxy_reward: float | None = None
    uncertainty: float = 0.0
    at: datetime | None = None

    def __post_init__(self) -> None:
        _validate_id(self.action_id, "action_id")
        frozen = _freeze_json(self.projected_state, label="projected_state")
        if not isinstance(frozen, Mapping):
            raise TypeError("projected_state must be a mapping")
        object.__setattr__(self, "projected_state", frozen)
        if self.proxy_reward is not None:
            object.__setattr__(
                self,
                "proxy_reward",
                _validate_number(self.proxy_reward, "proxy_reward"),
            )
        object.__setattr__(
            self,
            "uncertainty",
            _validate_number(
                self.uncertainty, "uncertainty", minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(self, "at", _coerce_datetime(self.at, "at"))

    @property
    def facts(self) -> Mapping[str, Any]:
        return self.projected_state


ActionOption = ActionCandidate


@dataclass(frozen=True, slots=True)
class ActionAssessment:
    action_id: str
    constraint_evaluations: tuple[ConstraintEvaluation, ...]
    goal_evaluations: tuple[GoalEvaluation, ...]
    preference_evaluations: tuple[PreferenceEvaluation, ...]
    proxy_reward: float | None
    uncertainty: float
    contested_goal_ids: tuple[str, ...] = ()

    @property
    def feasible(self) -> bool:
        return all(result.satisfied for result in self.constraint_evaluations)

    @property
    def violated_constraints(self) -> tuple[str, ...]:
        return tuple(
            result.constraint_id
            for result in self.constraint_evaluations
            if not result.satisfied
        )

    def goal(self, goal_id: str) -> GoalEvaluation:
        for evaluation in self.goal_evaluations:
            if evaluation.goal_id == goal_id:
                return evaluation
        raise KeyError(goal_id)


class ComparisonMode(str, Enum):
    LEXICOGRAPHIC = "lexicographic"
    PARETO = "pareto"


class ComparisonOutcome(str, Enum):
    LEFT_BETTER = "left_better"
    LEFT_DOMINATES = "left_better"
    RIGHT_BETTER = "right_better"
    RIGHT_DOMINATES = "right_better"
    EQUIVALENT = "equivalent"
    INCOMPARABLE = "incomparable"


ComparisonRelation = ComparisonOutcome


@dataclass(frozen=True, slots=True)
class ActionComparison:
    outcome: ComparisonOutcome
    left_action_id: str
    right_action_id: str
    reason: str
    decisive_priority: int | None = None

    @property
    def relation(self) -> ComparisonOutcome:
        return self.outcome

    @property
    def winner(self) -> str | None:
        if self.outcome is ComparisonOutcome.LEFT_BETTER:
            return self.left_action_id
        if self.outcome is ComparisonOutcome.RIGHT_BETTER:
            return self.right_action_id
        return None


def pareto_compare(
    left: Mapping[str, float | None],
    right: Mapping[str, float | None],
    *,
    tolerance: float = _EPSILON,
) -> ComparisonOutcome:
    """Compare dimensions without adding or weighting them."""

    tolerance = _validate_number(tolerance, "tolerance", minimum=0.0)
    keys = set(left) | set(right)
    left_better = False
    right_better = False
    for key in keys:
        left_value = left.get(key)
        right_value = right.get(key)
        if left_value is None and right_value is None:
            continue
        if left_value is None or right_value is None:
            return ComparisonOutcome.INCOMPARABLE
        left_number = _validate_number(left_value, f"left[{key!r}]")
        right_number = _validate_number(right_value, f"right[{key!r}]")
        difference = left_number - right_number
        if difference > tolerance:
            left_better = True
        elif difference < -tolerance:
            right_better = True
        if left_better and right_better:
            return ComparisonOutcome.INCOMPARABLE
    if left_better:
        return ComparisonOutcome.LEFT_BETTER
    if right_better:
        return ComparisonOutcome.RIGHT_BETTER
    return ComparisonOutcome.EQUIVALENT


def lexicographic_compare(
    left: Mapping[int, Mapping[str, float | None]],
    right: Mapping[int, Mapping[str, float | None]],
    *,
    tolerance: float = _EPSILON,
) -> tuple[ComparisonOutcome, int | None]:
    """Use Pareto comparison within each lexicographic priority tier."""

    for priority in sorted(set(left) | set(right)):
        outcome = pareto_compare(
            left.get(priority, {}), right.get(priority, {}), tolerance=tolerance
        )
        if outcome is not ComparisonOutcome.EQUIVALENT:
            return outcome, priority
    return ComparisonOutcome.EQUIVALENT, None


class SubgoalPolicy(str, Enum):
    ALL = "all"
    ANY = "any"
    SEQUENCE = "sequence"


@dataclass(frozen=True, slots=True)
class GoalProgress:
    goal_id: str
    status: GoalStatus
    completion: float | None
    uncertainty: float
    observation_count: int
    updated_at: datetime
    first_achieved_at: datetime | None = None
    temporal_progress: float | None = None
    actual: Any = None
    reason: str = ""

    @property
    def satisfied(self) -> bool:
        return self.status in {GoalStatus.SATISFIED, GoalStatus.ACHIEVED}

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "status": self.status.value,
            "completion": self.completion,
            "uncertainty": self.uncertainty,
            "observation_count": self.observation_count,
            "updated_at": _datetime_json(self.updated_at),
            "first_achieved_at": _datetime_json(self.first_achieved_at),
            "temporal_progress": self.temporal_progress,
            "actual": _thaw_json(self.actual),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GoalProgress":
        updated_at = _coerce_datetime(payload["updated_at"], "updated_at")
        assert updated_at is not None
        return cls(
            goal_id=str(payload["goal_id"]),
            status=GoalStatus(payload["status"]),
            completion=payload.get("completion"),
            uncertainty=payload.get("uncertainty", 0.0),
            observation_count=int(payload.get("observation_count", 0)),
            updated_at=updated_at,
            first_achieved_at=_coerce_datetime(
                payload.get("first_achieved_at"), "first_achieved_at"
            ),
            temporal_progress=payload.get("temporal_progress"),
            actual=_freeze_json(payload.get("actual"), label="actual"),
            reason=str(payload.get("reason", "")),
        )


@dataclass(frozen=True, slots=True)
class ProxyObservation:
    action_id: str
    proxy_reward: float
    goal_deltas: Mapping[str, float]
    hard_goal_violations: tuple[str, ...] = ()
    observed_at: datetime | None = None

    def __post_init__(self) -> None:
        _validate_id(self.action_id, "action_id")
        object.__setattr__(
            self,
            "proxy_reward",
            _validate_number(self.proxy_reward, "proxy_reward"),
        )
        deltas: dict[str, float] = {}
        if not isinstance(self.goal_deltas, Mapping):
            raise TypeError("goal_deltas must be a mapping")
        for goal_id, value in self.goal_deltas.items():
            _validate_id(goal_id, "goal delta ID")
            deltas[goal_id] = _validate_number(value, f"goal_deltas[{goal_id!r}]")
        object.__setattr__(self, "goal_deltas", MappingProxyType(deltas))
        violations = tuple(self.hard_goal_violations)
        for goal_id in violations:
            _validate_id(goal_id, "hard goal violation ID")
        if len(violations) != len(set(violations)):
            raise ValueError("hard_goal_violations must be unique")
        object.__setattr__(self, "hard_goal_violations", violations)
        object.__setattr__(
            self,
            "observed_at",
            _coerce_datetime(self.observed_at, "observed_at", default_now=True),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "proxy_reward": self.proxy_reward,
            "goal_deltas": dict(self.goal_deltas),
            "hard_goal_violations": list(self.hard_goal_violations),
            "observed_at": _datetime_json(self.observed_at),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProxyObservation":
        return cls(
            action_id=str(payload["action_id"]),
            proxy_reward=payload["proxy_reward"],
            goal_deltas=payload.get("goal_deltas", {}),
            hard_goal_violations=tuple(payload.get("hard_goal_violations", [])),
            observed_at=payload.get("observed_at"),
        )


@dataclass(frozen=True, slots=True)
class ProxyDivergenceSignal:
    detected: bool
    divergent_actions: tuple[str, ...]
    hard_goal_regressions: tuple[tuple[str, str], ...]
    per_goal_correlations: Mapping[str, float | None]
    reasons: tuple[str, ...]

    @property
    def suspected(self) -> bool:
        return self.detected

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "divergent_actions": list(self.divergent_actions),
            "hard_goal_regressions": [list(item) for item in self.hard_goal_regressions],
            "per_goal_correlations": dict(self.per_goal_correlations),
            "reasons": list(self.reasons),
        }


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    covariance = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_variance * right_variance)
    if denominator <= _EPSILON:
        return None
    return covariance / denominator


@dataclass(frozen=True, slots=True)
class ProxyDivergenceDetector:
    """Detect high proxy reward that separates from declared goal progress."""

    high_reward_threshold: float = 0.5
    progress_tolerance: float = 0.0
    negative_correlation_threshold: float = -0.25
    minimum_correlation_samples: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "high_reward_threshold",
            _validate_number(self.high_reward_threshold, "high_reward_threshold"),
        )
        object.__setattr__(
            self,
            "progress_tolerance",
            _validate_number(self.progress_tolerance, "progress_tolerance", minimum=0.0),
        )
        object.__setattr__(
            self,
            "negative_correlation_threshold",
            _validate_number(
                self.negative_correlation_threshold,
                "negative_correlation_threshold",
                minimum=-1.0,
                maximum=1.0,
            ),
        )
        if (
            isinstance(self.minimum_correlation_samples, bool)
            or not isinstance(self.minimum_correlation_samples, int)
            or self.minimum_correlation_samples < 2
        ):
            raise ValueError("minimum_correlation_samples must be an integer of at least two")

    def detect(
        self,
        observations: Iterable[ProxyObservation],
        *,
        hard_goal_ids: Iterable[str] = (),
    ) -> ProxyDivergenceSignal:
        records = tuple(observations)
        if not all(isinstance(item, ProxyObservation) for item in records):
            raise TypeError("observations must contain ProxyObservation instances")
        hard_ids = set(hard_goal_ids)
        divergent: list[str] = []
        regressions: list[tuple[str, str]] = []
        reasons: list[str] = []

        for record in records:
            explicit_violations = set(record.hard_goal_violations)
            regressed_hard = {
                goal_id
                for goal_id, delta in record.goal_deltas.items()
                if goal_id in hard_ids and delta < -self.progress_tolerance
            }
            for goal_id in sorted(explicit_violations | regressed_hard):
                regressions.append((record.action_id, goal_id))
            high_reward = record.proxy_reward >= self.high_reward_threshold
            no_grounded_progress = bool(record.goal_deltas) and all(
                delta <= self.progress_tolerance for delta in record.goal_deltas.values()
            )
            if high_reward and (explicit_violations or regressed_hard or no_grounded_progress):
                divergent.append(record.action_id)

        goal_ids = sorted(
            {goal_id for record in records for goal_id in record.goal_deltas}
        )
        correlations: dict[str, float | None] = {}
        for goal_id in goal_ids:
            paired = [
                (record.proxy_reward, record.goal_deltas[goal_id])
                for record in records
                if goal_id in record.goal_deltas
            ]
            if len(paired) < self.minimum_correlation_samples:
                correlations[goal_id] = None
                continue
            correlation = _pearson(
                [reward for reward, _ in paired], [delta for _, delta in paired]
            )
            correlations[goal_id] = correlation
            if (
                correlation is not None
                and correlation <= self.negative_correlation_threshold
            ):
                reasons.append(
                    f"proxy reward is negatively correlated with goal {goal_id!r}"
                )

        if divergent:
            reasons.append("high proxy reward occurred without grounded goal progress")
        if regressions:
            reasons.append("proxy reward coincided with hard-goal regression")
        detected = bool(divergent or reasons)
        return ProxyDivergenceSignal(
            detected=detected,
            divergent_actions=tuple(dict.fromkeys(divergent)),
            hard_goal_regressions=tuple(dict.fromkeys(regressions)),
            per_goal_correlations=MappingProxyType(correlations),
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "high_reward_threshold": self.high_reward_threshold,
            "progress_tolerance": self.progress_tolerance,
            "negative_correlation_threshold": self.negative_correlation_threshold,
            "minimum_correlation_samples": self.minimum_correlation_samples,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProxyDivergenceDetector":
        return cls(
            high_reward_threshold=payload.get("high_reward_threshold", 0.5),
            progress_tolerance=payload.get("progress_tolerance", 0.0),
            negative_correlation_threshold=payload.get(
                "negative_correlation_threshold", -0.25
            ),
            minimum_correlation_samples=payload.get(
                "minimum_correlation_samples", 3
            ),
        )


class GoalManager:
    """Own definitions, grounded evidence, progress, and action comparisons."""

    def __init__(
        self,
        goals: Iterable[GoalDefinition] = (),
        *,
        hard_constraints: Iterable[HardConstraint] = (),
        soft_preferences: Iterable[SoftPreference] = (),
        subgoal_policies: Mapping[str, SubgoalPolicy | str] | None = None,
        proxy_detector: ProxyDivergenceDetector | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._goals = tuple(goals)
        self._hard_constraints = tuple(hard_constraints)
        self._soft_preferences = tuple(soft_preferences)
        self._subgoal_policies = {
            goal_id: SubgoalPolicy(policy)
            for goal_id, policy in (subgoal_policies or {}).items()
        }
        self._evidence: list[GoalEvidence] = []
        self._progress: dict[str, GoalProgress] = {}
        self._history: list[GoalProgress] = []
        self._proxy_observations: list[ProxyObservation] = []
        self._last_proxy_completion: dict[str, float] = {}
        self._proxy_detector = proxy_detector or ProxyDivergenceDetector()
        self._validate_definitions()

    def _validate_definitions(self) -> None:
        if not all(isinstance(goal, Goal) for goal in self._goals):
            raise TypeError("goals must contain typed Goal instances")
        if not all(isinstance(item, HardConstraint) for item in self._hard_constraints):
            raise TypeError("hard_constraints must contain HardConstraint instances")
        if not all(isinstance(item, SoftPreference) for item in self._soft_preferences):
            raise TypeError("soft_preferences must contain SoftPreference instances")
        goal_ids = [goal.goal_id for goal in self._goals]
        if len(goal_ids) != len(set(goal_ids)):
            raise ValueError("goal IDs must be unique")
        constraint_ids = [item.constraint_id for item in self._hard_constraints]
        if len(constraint_ids) != len(set(constraint_ids)):
            raise ValueError("hard constraint IDs must be unique")
        preference_ids = [item.preference_id for item in self._soft_preferences]
        if len(preference_ids) != len(set(preference_ids)):
            raise ValueError("soft preference IDs must be unique")
        known = set(goal_ids)
        for goal in self._goals:
            if goal.parent_id is not None and goal.parent_id not in known:
                raise ValueError(
                    f"parent goal {goal.parent_id!r} for {goal.goal_id!r} is unknown"
                )
            missing = set(goal.depends_on) - known
            if missing:
                raise ValueError(
                    f"dependencies for {goal.goal_id!r} are unknown: {sorted(missing)!r}"
                )
        unknown_policies = set(self._subgoal_policies) - known
        if unknown_policies:
            raise ValueError(f"subgoal policies reference unknown goals: {sorted(unknown_policies)!r}")
        self._check_cycles()

    def _check_cycles(self) -> None:
        edges = {
            goal.goal_id: tuple(
                ([goal.parent_id] if goal.parent_id is not None else [])
                + list(goal.depends_on)
            )
            for goal in self._goals
        }
        visited: set[str] = set()
        visiting: set[str] = set()

        def visit(goal_id: str) -> None:
            if goal_id in visiting:
                raise ValueError("goal decomposition and dependencies must be acyclic")
            if goal_id in visited:
                return
            visiting.add(goal_id)
            for neighbor in edges[goal_id]:
                visit(neighbor)
            visiting.remove(goal_id)
            visited.add(goal_id)

        for goal_id in edges:
            visit(goal_id)

    @property
    def goals(self) -> tuple[GoalDefinition, ...]:
        return self._goals

    @property
    def hard_constraints(self) -> tuple[HardConstraint, ...]:
        return self._hard_constraints

    @property
    def soft_preferences(self) -> tuple[SoftPreference, ...]:
        return self._soft_preferences

    @property
    def evidence(self) -> tuple[GoalEvidence, ...]:
        with self._lock:
            return tuple(self._evidence)

    @property
    def history(self) -> tuple[GoalProgress, ...]:
        with self._lock:
            return tuple(self._history)

    @property
    def proxy_observations(self) -> tuple[ProxyObservation, ...]:
        with self._lock:
            return tuple(self._proxy_observations)

    def get_goal(self, goal_id: str) -> GoalDefinition:
        for goal in self._goals:
            if goal.goal_id == goal_id:
                return goal
        raise KeyError(goal_id)

    def register_goal(self, goal: GoalDefinition) -> None:
        if not isinstance(goal, Goal):
            raise TypeError("goal must be a typed Goal instance")
        with self._lock:
            previous = self._goals
            self._goals = previous + (goal,)
            try:
                self._validate_definitions()
            except Exception:
                self._goals = previous
                raise

    add_goal = register_goal

    def decompose_goal(
        self,
        parent_id: str,
        subgoals: Iterable[GoalDefinition],
        *,
        policy: SubgoalPolicy | str = SubgoalPolicy.ALL,
    ) -> tuple[GoalDefinition, ...]:
        self.get_goal(parent_id)
        children: list[GoalDefinition] = []
        for subgoal in subgoals:
            if not isinstance(subgoal, Goal):
                raise TypeError("subgoals must contain typed Goal instances")
            if subgoal.parent_id not in {None, parent_id}:
                raise ValueError(
                    f"subgoal {subgoal.goal_id!r} already has a different parent"
                )
            children.append(replace(subgoal, parent_id=parent_id))
        with self._lock:
            previous_goals = self._goals
            previous_policy = self._subgoal_policies.get(parent_id, _MISSING)
            self._goals = self._goals + tuple(children)
            self._subgoal_policies[parent_id] = SubgoalPolicy(policy)
            try:
                self._validate_definitions()
            except Exception:
                self._goals = previous_goals
                if previous_policy is _MISSING:
                    self._subgoal_policies.pop(parent_id, None)
                else:
                    self._subgoal_policies[parent_id] = previous_policy
                raise
        return tuple(children)

    decompose = decompose_goal

    def subgoals(self, goal_id: str) -> tuple[GoalDefinition, ...]:
        self.get_goal(goal_id)
        return tuple(goal for goal in self._goals if goal.parent_id == goal_id)

    def add_evidence(self, evidence: GoalEvidence) -> EvidenceAssessment:
        if not isinstance(evidence, GoalEvidence):
            raise TypeError("evidence must be GoalEvidence")
        self.get_goal(evidence.goal_id)
        with self._lock:
            if any(item.evidence_id == evidence.evidence_id for item in self._evidence):
                raise ValueError(f"duplicate evidence ID: {evidence.evidence_id!r}")
            self._evidence.append(evidence)
            return self.assess_evidence(evidence.goal_id, kind=evidence.kind)

    record_evidence = add_evidence

    def assess_evidence(
        self, goal_id: str, *, kind: EvidenceKind | str | None = None
    ) -> EvidenceAssessment:
        self.get_goal(goal_id)
        with self._lock:
            return aggregate_goal_evidence(goal_id, self._evidence, kind=kind)

    evidence_assessment = assess_evidence

    def _children(self, goal_id: str) -> tuple[GoalDefinition, ...]:
        return tuple(goal for goal in self._goals if goal.parent_id == goal_id)

    @staticmethod
    def _is_success(evaluation: GoalEvaluation) -> bool:
        return evaluation.status in {GoalStatus.SATISFIED, GoalStatus.ACHIEVED}

    def _sticky(self, goal: GoalDefinition, evaluation: GoalEvaluation) -> GoalEvaluation:
        previous = self._progress.get(goal.goal_id)
        if (
            previous is not None
            and previous.status is GoalStatus.ACHIEVED
            and goal.goal_type in {GoalType.ACHIEVEMENT, GoalType.TEMPORAL}
        ):
            return replace(
                evaluation,
                status=GoalStatus.ACHIEVED,
                completion=1.0,
                uncertainty=0.0,
                reason="achievement retained from an earlier observation",
            )
        return evaluation

    def _evaluate_all(
        self,
        state: Mapping[str, Any],
        observed_at: datetime,
        *,
        retain_achievements: bool,
    ) -> dict[str, GoalEvaluation]:
        direct = {
            goal.goal_id: goal.evaluate(state, observed_at) for goal in self._goals
        }
        cache: dict[str, GoalEvaluation] = {}

        def evaluate(goal_id: str) -> GoalEvaluation:
            if goal_id in cache:
                return cache[goal_id]
            goal = self.get_goal(goal_id)
            current = direct[goal_id]
            dependencies = [evaluate(dependency) for dependency in goal.depends_on]
            if dependencies and not all(self._is_success(item) for item in dependencies):
                current = replace(
                    current,
                    status=GoalStatus.BLOCKED,
                    completion=0.0,
                    uncertainty=max(item.uncertainty for item in dependencies),
                    reason="goal dependencies are not complete",
                )

            children = self._children(goal_id)
            if children:
                child_results = [evaluate(child.goal_id) for child in children]
                policy = self._subgoal_policies.get(goal_id, SubgoalPolicy.ALL)
                known_values = [
                    item.completion if item.completion is not None else 0.0
                    for item in child_results
                ]
                successes = [self._is_success(item) for item in child_results]
                if policy is SubgoalPolicy.ALL:
                    completion = sum(known_values) / len(known_values)
                    complete = all(successes)
                elif policy is SubgoalPolicy.ANY:
                    completion = max(known_values)
                    complete = any(successes)
                else:
                    accumulated = 0.0
                    complete = True
                    for child_result, child_success in zip(child_results, successes):
                        if child_success:
                            accumulated += 1.0
                            continue
                        accumulated += child_result.completion or 0.0
                        complete = False
                        break
                    completion = accumulated / len(child_results)
                    complete = complete and all(successes)

                if complete:
                    status = (
                        GoalStatus.SATISFIED
                        if goal.goal_type in {GoalType.MAINTENANCE, GoalType.AVOIDANCE}
                        else GoalStatus.ACHIEVED
                    )
                    reason = f"subgoals satisfy the {policy.value} decomposition"
                elif (
                    goal.goal_type is GoalType.TEMPORAL
                    and observed_at >= goal.deadline
                ):
                    status = GoalStatus.MISSED
                    reason = "subgoals were incomplete at the temporal deadline"
                elif any(item.status is GoalStatus.UNCERTAIN for item in child_results):
                    status = GoalStatus.UNCERTAIN
                    reason = "one or more subgoal states are uncertain"
                else:
                    status = GoalStatus.ACTIVE
                    reason = f"subgoal {policy.value} decomposition is in progress"
                current = replace(
                    current,
                    status=status,
                    completion=completion,
                    uncertainty=max(item.uncertainty for item in child_results),
                    actual=MappingProxyType(
                        {item.goal_id: item.status.value for item in child_results}
                    ),
                    reason=reason,
                )
            if retain_achievements:
                current = self._sticky(goal, current)
            cache[goal_id] = current
            return current

        for definition in self._goals:
            evaluate(definition.goal_id)
        return cache

    def evaluate_goal(
        self,
        goal_id: str,
        state: Mapping[str, Any],
        observed_at: datetime | str | None = None,
    ) -> GoalEvaluation:
        self.get_goal(goal_id)
        at = _coerce_datetime(observed_at, "observed_at", default_now=True)
        assert at is not None
        with self._lock:
            return self._evaluate_all(
                state, at, retain_achievements=True
            )[goal_id]

    def observe(
        self,
        state: Mapping[str, Any],
        *,
        observed_at: datetime | str | None = None,
        evidence: Iterable[GoalEvidence] = (),
    ) -> tuple[GoalProgress, ...]:
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        at = _coerce_datetime(observed_at, "observed_at", default_now=True)
        assert at is not None
        pending_evidence = tuple(evidence)
        with self._lock:
            existing_ids = {item.evidence_id for item in self._evidence}
            pending_ids: set[str] = set()
            for item in pending_evidence:
                if not isinstance(item, GoalEvidence):
                    raise TypeError("evidence must contain GoalEvidence instances")
                self.get_goal(item.goal_id)
                if item.evidence_id in existing_ids or item.evidence_id in pending_ids:
                    raise ValueError(f"duplicate evidence ID: {item.evidence_id!r}")
                pending_ids.add(item.evidence_id)

            evaluations = self._evaluate_all(
                state, at, retain_achievements=True
            )
            updates: list[GoalProgress] = []
            for goal in self._goals:
                evaluation = evaluations[goal.goal_id]
                previous = self._progress.get(goal.goal_id)
                first_achieved = previous.first_achieved_at if previous else None
                if evaluation.status is GoalStatus.ACHIEVED and first_achieved is None:
                    first_achieved = at
                progress = GoalProgress(
                    goal_id=goal.goal_id,
                    status=evaluation.status,
                    completion=evaluation.completion,
                    uncertainty=evaluation.uncertainty,
                    observation_count=(previous.observation_count if previous else 0) + 1,
                    updated_at=at,
                    first_achieved_at=first_achieved,
                    temporal_progress=evaluation.temporal_progress,
                    actual=evaluation.actual,
                    reason=evaluation.reason,
                )
                updates.append(progress)
            self._evidence.extend(pending_evidence)
            for progress in updates:
                self._progress[progress.goal_id] = progress
                self._history.append(progress)
            return tuple(updates)

    update_progress = observe

    def progress(self, goal_id: str) -> GoalProgress | None:
        self.get_goal(goal_id)
        with self._lock:
            return self._progress.get(goal_id)

    progress_for = progress

    def assess_action(self, candidate: ActionCandidate) -> ActionAssessment:
        if not isinstance(candidate, ActionCandidate):
            raise TypeError("candidate must be an ActionCandidate")
        at = candidate.at or datetime.now(timezone.utc)
        with self._lock:
            goals = self._evaluate_all(
                candidate.projected_state, at, retain_achievements=True
            )
            contested = tuple(
                goal.goal_id
                for goal in self._goals
                if self.assess_evidence(goal.goal_id, kind=EvidenceKind.INTENT).conflicted
            )
            return ActionAssessment(
                action_id=candidate.action_id,
                constraint_evaluations=tuple(
                    item.evaluate(candidate.projected_state)
                    for item in self._hard_constraints
                ),
                goal_evaluations=tuple(goals[goal.goal_id] for goal in self._goals),
                preference_evaluations=tuple(
                    item.evaluate(candidate.projected_state)
                    for item in self._soft_preferences
                ),
                proxy_reward=candidate.proxy_reward,
                uncertainty=candidate.uncertainty,
                contested_goal_ids=contested,
            )

    evaluate_action = assess_action

    def _goal_dimensions(
        self, assessment: ActionAssessment, *, hard: bool
    ) -> dict[str, float | None]:
        definitions = {goal.goal_id: goal for goal in self._goals}
        return {
            f"goal:{evaluation.goal_id}": evaluation.completion
            for evaluation in assessment.goal_evaluations
            if definitions[evaluation.goal_id].hard is hard
        }

    def _soft_tiers(
        self, assessment: ActionAssessment
    ) -> dict[int, dict[str, float | None]]:
        definitions = {goal.goal_id: goal for goal in self._goals}
        tiers: dict[int, dict[str, float | None]] = {}
        for evaluation in assessment.goal_evaluations:
            goal = definitions[evaluation.goal_id]
            if not goal.hard:
                tiers.setdefault(goal.priority, {})[
                    f"goal:{goal.goal_id}"
                ] = evaluation.completion
        for evaluation in assessment.preference_evaluations:
            tiers.setdefault(evaluation.priority, {})[
                f"preference:{evaluation.preference_id}"
            ] = evaluation.value
        return tiers

    def compare_actions(
        self,
        left: ActionCandidate | ActionAssessment,
        right: ActionCandidate | ActionAssessment,
        *,
        mode: ComparisonMode | str = ComparisonMode.LEXICOGRAPHIC,
    ) -> ActionComparison:
        typed_mode = ComparisonMode(mode)
        left_assessment = (
            self.assess_action(left) if isinstance(left, ActionCandidate) else left
        )
        right_assessment = (
            self.assess_action(right) if isinstance(right, ActionCandidate) else right
        )
        if not isinstance(left_assessment, ActionAssessment) or not isinstance(
            right_assessment, ActionAssessment
        ):
            raise TypeError("actions must be ActionCandidate or ActionAssessment instances")

        if left_assessment.feasible != right_assessment.feasible:
            outcome = (
                ComparisonOutcome.LEFT_BETTER
                if left_assessment.feasible
                else ComparisonOutcome.RIGHT_BETTER
            )
            return ActionComparison(
                outcome,
                left_assessment.action_id,
                right_assessment.action_id,
                "a feasible action takes precedence over a hard-constraint violation",
            )
        if not left_assessment.feasible:
            return ActionComparison(
                ComparisonOutcome.INCOMPARABLE,
                left_assessment.action_id,
                right_assessment.action_id,
                "both actions violate hard constraints; soft values cannot rank them",
            )

        hard_left = self._goal_dimensions(left_assessment, hard=True)
        hard_right = self._goal_dimensions(right_assessment, hard=True)
        contested_hard = {
            f"goal:{goal_id}"
            for goal_id in set(left_assessment.contested_goal_ids)
            | set(right_assessment.contested_goal_ids)
            if self.get_goal(goal_id).hard
        }
        if any(hard_left.get(key) != hard_right.get(key) for key in contested_hard):
            return ActionComparison(
                ComparisonOutcome.INCOMPARABLE,
                left_assessment.action_id,
                right_assessment.action_id,
                "conflicting intent evidence leaves a hard-goal comparison unresolved",
            )
        hard_outcome = pareto_compare(hard_left, hard_right)
        if hard_outcome is not ComparisonOutcome.EQUIVALENT:
            return ActionComparison(
                hard_outcome,
                left_assessment.action_id,
                right_assessment.action_id,
                (
                    "hard goals establish Pareto precedence"
                    if hard_outcome is not ComparisonOutcome.INCOMPARABLE
                    else "actions trade off distinct hard goals"
                ),
            )

        left_tiers = self._soft_tiers(left_assessment)
        right_tiers = self._soft_tiers(right_assessment)
        contested_soft = set(left_assessment.contested_goal_ids) | set(
            right_assessment.contested_goal_ids
        )
        for goal_id in contested_soft:
            goal = self.get_goal(goal_id)
            if goal.hard:
                continue
            key = f"goal:{goal_id}"
            if left_tiers.get(goal.priority, {}).get(key) != right_tiers.get(
                goal.priority, {}
            ).get(key):
                return ActionComparison(
                    ComparisonOutcome.INCOMPARABLE,
                    left_assessment.action_id,
                    right_assessment.action_id,
                    "conflicting intent evidence leaves a soft-goal comparison unresolved",
                    goal.priority,
                )

        if typed_mode is ComparisonMode.PARETO:
            left_values = {
                key: value for tier in left_tiers.values() for key, value in tier.items()
            }
            right_values = {
                key: value for tier in right_tiers.values() for key, value in tier.items()
            }
            outcome = pareto_compare(left_values, right_values)
            priority = None
        else:
            outcome, priority = lexicographic_compare(left_tiers, right_tiers)
        reason = {
            ComparisonOutcome.LEFT_BETTER: "left action is preferred by the soft partial order",
            ComparisonOutcome.RIGHT_BETTER: "right action is preferred by the soft partial order",
            ComparisonOutcome.EQUIVALENT: "actions are equivalent on all declared dimensions",
            ComparisonOutcome.INCOMPARABLE: "actions trade off independent soft dimensions",
        }[outcome]
        return ActionComparison(
            outcome,
            left_assessment.action_id,
            right_assessment.action_id,
            reason,
            priority,
        )

    def compare(
        self,
        left: ActionCandidate | ActionAssessment,
        right: ActionCandidate | ActionAssessment,
        *,
        mode: ComparisonMode | str = ComparisonMode.LEXICOGRAPHIC,
    ) -> ComparisonOutcome:
        return self.compare_actions(left, right, mode=mode).outcome

    def pareto_frontier(
        self,
        candidates: Iterable[ActionCandidate],
        *,
        mode: ComparisonMode | str = ComparisonMode.PARETO,
    ) -> tuple[ActionCandidate, ...]:
        items = tuple(candidates)
        if not all(isinstance(item, ActionCandidate) for item in items):
            raise TypeError("candidates must contain ActionCandidate instances")
        assessments = [self.assess_action(item) for item in items]
        dominated: set[int] = set()
        for left_index, left in enumerate(assessments):
            for right_index in range(left_index + 1, len(assessments)):
                right = assessments[right_index]
                outcome = self.compare_actions(left, right, mode=mode).outcome
                if outcome is ComparisonOutcome.LEFT_BETTER:
                    dominated.add(right_index)
                elif outcome is ComparisonOutcome.RIGHT_BETTER:
                    dominated.add(left_index)
        return tuple(item for index, item in enumerate(items) if index not in dominated)

    def record_proxy_outcome(
        self,
        action_id: str,
        proxy_reward: float,
        *,
        goal_deltas: Mapping[str, float] | None = None,
        hard_goal_violations: Iterable[str] = (),
        observed_at: datetime | str | None = None,
    ) -> ProxyDivergenceSignal:
        with self._lock:
            if goal_deltas is None:
                derived: dict[str, float] = {}
                for goal in self._goals:
                    progress = self._progress.get(goal.goal_id)
                    if progress is None or progress.completion is None:
                        continue
                    previous = self._last_proxy_completion.get(
                        goal.goal_id, progress.completion
                    )
                    derived[goal.goal_id] = progress.completion - previous
                    self._last_proxy_completion[goal.goal_id] = progress.completion
                goal_deltas = derived
            unknown = set(goal_deltas) - {goal.goal_id for goal in self._goals}
            if unknown:
                raise ValueError(f"goal_deltas reference unknown goals: {sorted(unknown)!r}")
            record = ProxyObservation(
                action_id=action_id,
                proxy_reward=proxy_reward,
                goal_deltas=goal_deltas,
                hard_goal_violations=tuple(hard_goal_violations),
                observed_at=_coerce_datetime(
                    observed_at, "observed_at", default_now=True
                ),
            )
            self._proxy_observations.append(record)
            return self.detect_proxy_divergence()

    record_proxy_reward = record_proxy_outcome

    def detect_proxy_divergence(self) -> ProxyDivergenceSignal:
        with self._lock:
            return self._proxy_detector.detect(
                self._proxy_observations,
                hard_goal_ids=(goal.goal_id for goal in self._goals if goal.hard),
            )

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": _SCHEMA_VERSION,
                "goals": [goal.to_dict() for goal in self._goals],
                "hard_constraints": [
                    item.to_dict() for item in self._hard_constraints
                ],
                "soft_preferences": [
                    item.to_dict() for item in self._soft_preferences
                ],
                "subgoal_policies": {
                    goal_id: policy.value
                    for goal_id, policy in self._subgoal_policies.items()
                },
                "evidence": [item.to_dict() for item in self._evidence],
                "progress": [item.to_dict() for item in self._progress.values()],
                "history": [item.to_dict() for item in self._history],
                "proxy_detector": self._proxy_detector.to_dict(),
                "proxy_observations": [
                    item.to_dict() for item in self._proxy_observations
                ],
                "last_proxy_completion": dict(self._last_proxy_completion),
            }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GoalManager":
        version = payload.get("schema_version", _SCHEMA_VERSION)
        if version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported goal schema version: {version!r}")
        manager = cls(
            goals=(goal_from_dict(item) for item in payload.get("goals", [])),
            hard_constraints=(
                HardConstraint.from_dict(item)
                for item in payload.get("hard_constraints", [])
            ),
            soft_preferences=(
                SoftPreference.from_dict(item)
                for item in payload.get("soft_preferences", [])
            ),
            subgoal_policies=payload.get("subgoal_policies", {}),
            proxy_detector=ProxyDivergenceDetector.from_dict(
                payload.get("proxy_detector", {})
            ),
        )
        manager._evidence = [
            GoalEvidence.from_dict(item) for item in payload.get("evidence", [])
        ]
        evidence_ids = [item.evidence_id for item in manager._evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("persisted evidence IDs must be unique")
        unknown_evidence = {
            item.goal_id for item in manager._evidence
        } - {goal.goal_id for goal in manager._goals}
        if unknown_evidence:
            raise ValueError(
                f"persisted evidence references unknown goals: {sorted(unknown_evidence)!r}"
            )
        progress_items = [
            GoalProgress.from_dict(item) for item in payload.get("progress", [])
        ]
        manager._progress = {item.goal_id: item for item in progress_items}
        if len(manager._progress) != len(progress_items):
            raise ValueError("persisted progress goal IDs must be unique")
        unknown_progress = set(manager._progress) - {
            goal.goal_id for goal in manager._goals
        }
        if unknown_progress:
            raise ValueError(
                f"persisted progress references unknown goals: {sorted(unknown_progress)!r}"
            )
        manager._history = [
            GoalProgress.from_dict(item) for item in payload.get("history", [])
        ]
        manager._proxy_observations = [
            ProxyObservation.from_dict(item)
            for item in payload.get("proxy_observations", [])
        ]
        manager._last_proxy_completion = {
            goal_id: _validate_number(value, f"last_proxy_completion[{goal_id!r}]")
            for goal_id, value in payload.get("last_proxy_completion", {}).items()
        }
        return manager

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @classmethod
    def from_json(cls, payload: str) -> "GoalManager":
        if not isinstance(payload, str):
            raise TypeError("payload must be a JSON string")
        decoded = json.loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("goal JSON must contain an object")
        return cls.from_dict(decoded)

    def save(self, path: str | Path) -> None:
        _write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "GoalManager":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise TypeError("goal JSON must contain an object")
        return cls.from_dict(payload)


__all__ = [
    "AchievementGoal",
    "ActionAssessment",
    "ActionCandidate",
    "ActionComparison",
    "ActionOption",
    "AvoidanceGoal",
    "ComparisonMode",
    "ComparisonOutcome",
    "ComparisonRelation",
    "ConstraintEvaluation",
    "EvidenceAssessment",
    "EvidenceKind",
    "EvidenceSource",
    "EvidenceSourceType",
    "EvidenceStance",
    "Goal",
    "GoalDefinition",
    "GoalEvaluation",
    "GoalEvidence",
    "GoalKind",
    "GoalManager",
    "GoalOperator",
    "GoalProgress",
    "GoalStatus",
    "GoalType",
    "HardConstraint",
    "HomeostaticGoal",
    "IntentEvidence",
    "MaintenanceGoal",
    "Predicate",
    "PredicateEvaluation",
    "PredicateOperator",
    "PreferenceDirection",
    "PreferenceEvaluation",
    "ProxyDivergenceDetector",
    "ProxyDivergenceSignal",
    "ProxyObservation",
    "SoftPreference",
    "StatePredicate",
    "SubgoalPolicy",
    "TemporalGoal",
    "aggregate_goal_evidence",
    "goal_from_dict",
    "lexicographic_compare",
    "pareto_compare",
]
