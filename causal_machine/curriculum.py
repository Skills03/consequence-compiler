"""Autonomous, data-only curriculum generation and scheduling.

The engine never evaluates user-provided code.  Environments contain JSON-safe
data and perturbations select from a small interpreter of validated operations.
This makes generated tasks reproducible, inspectable, and safe to persist.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping


_MISSING = object()
_OPERATION_ALIASES = {
    "add": "increment",
    "delete": "remove",
    "multiply": "scale",
    "replace": "set",
}
_OPERATIONS = {"append", "increment", "remove", "scale", "set", "toggle"}


def _number(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return result


def _probability(value: Any, name: str) -> float:
    result = _number(value, name)
    if result > 1.0:
        raise ValueError(f"{name} must be between zero and one")
    return result


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{name} must not have surrounding whitespace")
    return value


def _freeze_json(value: Any, location: str = "value") -> Any:
    """Validate JSON-like input and return an immutable defensive copy."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        keys = tuple(value)
        if any(not isinstance(key, str) or not key for key in keys):
            raise ValueError(f"{location} keys must be non-empty strings")
        for key in sorted(keys):
            if not isinstance(key, str) or not key:
                raise ValueError(f"{location} keys must be non-empty strings")
            frozen[key] = _freeze_json(value[key], f"{location}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, f"{location}[{index}]")
            for index, item in enumerate(value)
        )
    if callable(value):
        raise TypeError(f"{location} cannot contain executable callables")
    raise TypeError(f"{location} contains unsupported type {type(value).__name__}")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw_json(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _path_parts(field_name: str) -> tuple[str, ...]:
    field_name = _name(field_name, "field")
    parts = tuple(field_name.split("."))
    if any(not part or part.startswith("__") for part in parts):
        raise ValueError("field must be a dotted path of ordinary mapping keys")
    return parts


def _read_path(state: Mapping[str, Any], parts: tuple[str, ...]) -> Any:
    current: Any = state
    for part in parts:
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _write_path(
    state: Mapping[str, Any], parts: tuple[str, ...], value: Any = _MISSING
) -> Mapping[str, Any]:
    result = _thaw_json(state)
    current = result
    for part in parts[:-1]:
        child = current.get(part)
        if child is None:
            child = {}
            current[part] = child
        if not isinstance(child, dict):
            raise ValueError("perturbation path crosses a non-mapping value")
        current = child
    if value is _MISSING:
        if parts[-1] not in current:
            raise ValueError("cannot remove a missing field")
        del current[parts[-1]]
    else:
        current[parts[-1]] = _thaw_json(value)
    return _freeze_json(result, "parameters")


@dataclass(frozen=True)
class Environment:
    """A previously observed, structured environment used as a task seed."""

    environment_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    mechanisms: tuple[str, ...] = ()
    difficulty: float = 0.0
    cost: float = 1.0
    risk: float = 0.0
    held_out: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "environment_id", _name(self.environment_id, "environment_id"))
        if not isinstance(self.parameters, Mapping):
            raise TypeError("parameters must be a mapping")
        object.__setattr__(self, "parameters", _freeze_json(self.parameters, "parameters"))
        mechanisms = tuple(sorted({_name(item, "mechanism") for item in self.mechanisms}))
        object.__setattr__(self, "mechanisms", mechanisms)
        object.__setattr__(self, "difficulty", _probability(self.difficulty, "difficulty"))
        object.__setattr__(self, "cost", _number(self.cost, "cost"))
        object.__setattr__(self, "risk", _probability(self.risk, "risk"))
        if not isinstance(self.held_out, bool):
            raise TypeError("held_out must be a boolean")

    @property
    def state(self) -> Mapping[str, Any]:
        return self.parameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment_id": self.environment_id,
            "parameters": _thaw_json(self.parameters),
            "mechanisms": list(self.mechanisms),
            "difficulty": self.difficulty,
            "cost": self.cost,
            "risk": self.risk,
            "held_out": self.held_out,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Environment":
        if not isinstance(value, Mapping):
            raise TypeError("environment must be an object")
        return cls(
            environment_id=value["environment_id"],
            parameters=value.get("parameters", value.get("state", {})),
            mechanisms=tuple(value.get("mechanisms", ())),
            difficulty=value.get("difficulty", 0.0),
            cost=value.get("cost", 1.0),
            risk=value.get("risk", 0.0),
            held_out=value.get("held_out", False),
        )


EnvironmentSpec = Environment


@dataclass(frozen=True)
class PerturbationOperator:
    """A declarative transformation interpreted by the engine.

    ``operation`` is one of ``set``, ``increment``, ``scale``, ``toggle``,
    ``append``, or ``remove``.  No function or source code can be registered.
    """

    name: str
    mechanism: str
    field: str
    operation: str
    values: tuple[Any, ...] = ()
    difficulty_delta: float = 0.1
    cost: float = 0.0
    risk: float = 0.0
    safe: bool = True
    composable: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, "operator name"))
        object.__setattr__(self, "mechanism", _name(self.mechanism, "mechanism"))
        _path_parts(self.field)
        operation = _OPERATION_ALIASES.get(self.operation, self.operation)
        if operation not in _OPERATIONS:
            supported = ", ".join(sorted(_OPERATIONS))
            raise ValueError(f"unsupported operation {self.operation!r}; expected {supported}")
        object.__setattr__(self, "operation", operation)
        if not isinstance(self.values, (list, tuple)):
            raise TypeError("values must be a finite sequence, not executable code")
        values = tuple(
            _freeze_json(item, f"operator {self.name} value") for item in self.values
        )
        if len(values) > 64:
            raise ValueError("an operator may define at most 64 variants")
        if operation in {"remove", "toggle"} and values:
            raise ValueError(f"{operation} does not accept values")
        if operation not in {"remove", "toggle"} and not values:
            raise ValueError(f"{operation} requires at least one value")
        object.__setattr__(self, "values", values)
        object.__setattr__(
            self,
            "difficulty_delta",
            _probability(self.difficulty_delta, "difficulty_delta"),
        )
        object.__setattr__(self, "cost", _number(self.cost, "cost"))
        object.__setattr__(self, "risk", _probability(self.risk, "risk"))
        if not isinstance(self.safe, bool) or not isinstance(self.composable, bool):
            raise TypeError("safe and composable must be booleans")

    @property
    def operator_id(self) -> str:
        return self.name

    def variants(self) -> tuple[Any, ...]:
        return self.values if self.values else (_MISSING,)

    def apply(self, parameters: Mapping[str, Any], value: Any = _MISSING) -> Mapping[str, Any]:
        """Apply this operator using only the built-in data interpreter."""

        if not self.safe:
            raise ValueError("unsafe perturbation operators cannot be applied")
        if not isinstance(parameters, Mapping):
            raise TypeError("parameters must be a mapping")
        state = _freeze_json(parameters, "parameters")
        parts = _path_parts(self.field)
        before = _read_path(state, parts)

        if self.operation in {"remove", "toggle"}:
            if value is not _MISSING:
                raise ValueError(f"{self.operation} does not accept a variant value")
        elif value is _MISSING:
            raise ValueError(f"{self.operation} requires a variant value")
        else:
            value = _freeze_json(value, "perturbation value")
            if not any(_canonical_json(value) == _canonical_json(item) for item in self.values):
                raise ValueError("variant value was not registered for this operator")

        if self.operation == "set":
            after = value
        elif self.operation == "remove":
            return _write_path(state, parts)
        elif self.operation == "toggle":
            if not isinstance(before, bool):
                raise ValueError("toggle requires an existing boolean field")
            after = not before
        elif self.operation in {"increment", "scale"}:
            if (
                before is _MISSING
                or isinstance(before, bool)
                or not isinstance(before, (int, float))
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise ValueError(f"{self.operation} requires numeric field and value")
            after = before + value if self.operation == "increment" else before * value
            if isinstance(after, float) and not math.isfinite(after):
                raise ValueError("numeric perturbation produced a non-finite value")
        else:  # append
            if before is _MISSING or not isinstance(before, tuple):
                raise ValueError("append requires an existing list field")
            after = (*before, value)
        return _write_path(state, parts, after)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mechanism": self.mechanism,
            "field": self.field,
            "operation": self.operation,
            "values": [_thaw_json(item) for item in self.values],
            "difficulty_delta": self.difficulty_delta,
            "cost": self.cost,
            "risk": self.risk,
            "safe": self.safe,
            "composable": self.composable,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PerturbationOperator":
        if not isinstance(value, Mapping):
            raise TypeError("operator must be an object")
        return cls(
            name=value["name"],
            mechanism=value["mechanism"],
            field=value["field"],
            operation=value["operation"],
            values=tuple(value.get("values", ())),
            difficulty_delta=value.get("difficulty_delta", 0.1),
            cost=value.get("cost", 0.0),
            risk=value.get("risk", 0.0),
            safe=value.get("safe", True),
            composable=value.get("composable", True),
        )


SafePerturbationOperator = PerturbationOperator


@dataclass(frozen=True)
class CurriculumFeedback:
    """Calibrated evidence about one mechanism on one attempted task."""

    mechanism: str
    prediction_error: float
    contradictions: int = 0
    intervention_uncertainty: float = 0.0
    transfer_failures: int = 0
    cost: float = 1.0
    risk: float = 0.0
    task_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mechanism", _name(self.mechanism, "mechanism"))
        object.__setattr__(
            self, "prediction_error", _number(self.prediction_error, "prediction_error")
        )
        object.__setattr__(
            self, "contradictions", _count(self.contradictions, "contradictions")
        )
        object.__setattr__(
            self,
            "intervention_uncertainty",
            _probability(self.intervention_uncertainty, "intervention_uncertainty"),
        )
        object.__setattr__(
            self, "transfer_failures", _count(self.transfer_failures, "transfer_failures")
        )
        object.__setattr__(self, "cost", _number(self.cost, "cost"))
        object.__setattr__(self, "risk", _probability(self.risk, "risk"))
        if self.task_id is not None:
            object.__setattr__(self, "task_id", _name(self.task_id, "task_id"))

    @property
    def contradiction_count(self) -> int:
        return self.contradictions

    @property
    def severity(self) -> float:
        return (
            0.45 * min(1.0, self.prediction_error)
            + 0.20 * (self.contradictions / (self.contradictions + 1.0))
            + 0.20 * self.intervention_uncertainty
            + 0.15 * (self.transfer_failures / (self.transfer_failures + 1.0))
        )

    def demonstrates_mastery(self, threshold: float, max_risk: float) -> bool:
        return (
            self.prediction_error <= threshold
            and self.contradictions == 0
            and self.intervention_uncertainty <= threshold
            and self.transfer_failures == 0
            and self.risk <= max_risk
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "prediction_error": self.prediction_error,
            "contradictions": self.contradictions,
            "intervention_uncertainty": self.intervention_uncertainty,
            "transfer_failures": self.transfer_failures,
            "cost": self.cost,
            "risk": self.risk,
            "task_id": self.task_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CurriculumFeedback":
        if not isinstance(value, Mapping):
            raise TypeError("feedback must be an object")
        return cls(
            mechanism=value["mechanism"],
            prediction_error=value["prediction_error"],
            contradictions=value.get("contradictions", value.get("contradiction_count", 0)),
            intervention_uncertainty=value.get("intervention_uncertainty", 0.0),
            transfer_failures=value.get("transfer_failures", 0),
            cost=value.get("cost", 1.0),
            risk=value.get("risk", 0.0),
            task_id=value.get("task_id"),
        )


CurriculumSignal = CurriculumFeedback
EvaluationSignal = CurriculumFeedback


@dataclass(frozen=True)
class CapabilityGap:
    mechanism: str
    score: float
    prediction_error: float
    contradiction_rate: float
    intervention_uncertainty: float
    transfer_failure_rate: float
    average_cost: float
    average_risk: float
    evidence_count: int
    learning_progress: float
    mastered: bool

    @property
    def severity(self) -> float:
        return self.score

    @property
    def expected_learning_progress(self) -> float:
        exploration = 1.0 / math.sqrt(self.evidence_count + 1.0)
        return max(0.0, 0.7 * self.score + 0.2 * self.learning_progress + 0.1 * exploration)


@dataclass(frozen=True)
class PerturbationApplication:
    operator_name: str
    operation: str
    field: str
    value: Any = None
    has_value: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "operator_name", _name(self.operator_name, "operator_name"))
        if self.operation not in _OPERATIONS:
            raise ValueError("application contains an unsupported operation")
        _path_parts(self.field)
        object.__setattr__(self, "value", _freeze_json(self.value, "application value"))
        if not isinstance(self.has_value, bool):
            raise TypeError("has_value must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator_name": self.operator_name,
            "operation": self.operation,
            "field": self.field,
            "value": _thaw_json(self.value),
            "has_value": self.has_value,
        }


@dataclass(frozen=True)
class CurriculumTask:
    task_id: str
    source_environment_id: str
    parameters: Mapping[str, Any]
    mechanisms: tuple[str, ...]
    perturbations: tuple[PerturbationApplication, ...]
    difficulty: float
    cost: float
    risk: float
    depth: int
    held_out: bool
    prerequisite_task_ids: tuple[str, ...] = ()
    expected_learning_progress: float = 0.0
    priority: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _name(self.task_id, "task_id"))
        object.__setattr__(
            self,
            "source_environment_id",
            _name(self.source_environment_id, "source_environment_id"),
        )
        object.__setattr__(self, "parameters", _freeze_json(self.parameters, "parameters"))
        mechanisms = tuple(sorted({_name(item, "mechanism") for item in self.mechanisms}))
        if not mechanisms:
            raise ValueError("a task must target at least one mechanism")
        object.__setattr__(self, "mechanisms", mechanisms)
        if not self.perturbations or not all(
            isinstance(item, PerturbationApplication) for item in self.perturbations
        ):
            raise TypeError("perturbations must contain PerturbationApplication records")
        object.__setattr__(self, "difficulty", _probability(self.difficulty, "difficulty"))
        object.__setattr__(self, "cost", _number(self.cost, "cost"))
        object.__setattr__(self, "risk", _probability(self.risk, "risk"))
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError("depth must be a positive integer")
        if self.depth != len(self.perturbations):
            raise ValueError("depth must equal the number of perturbations")
        if not isinstance(self.held_out, bool):
            raise TypeError("held_out must be a boolean")
        prerequisites = tuple(sorted({_name(item, "prerequisite task id") for item in self.prerequisite_task_ids}))
        object.__setattr__(self, "prerequisite_task_ids", prerequisites)
        object.__setattr__(
            self,
            "expected_learning_progress",
            _number(self.expected_learning_progress, "expected_learning_progress"),
        )
        object.__setattr__(self, "priority", _number(self.priority, "priority"))

    @property
    def environment(self) -> Mapping[str, Any]:
        return self.parameters

    @property
    def operator_names(self) -> tuple[str, ...]:
        return tuple(item.operator_name for item in self.perturbations)

    @property
    def operators(self) -> tuple[str, ...]:
        return self.operator_names

    @property
    def score(self) -> float:
        return self.priority


@dataclass(frozen=True)
class TaskProgress:
    task_id: str
    scheduled_count: int = 0
    completion_count: int = 0
    consecutive_mastery: int = 0
    pending_count: int = 0
    mastered: bool = False
    last_scheduled: int = -1
    last_feedback: int = -1
    recent_severity: tuple[float, ...] = ()


@dataclass
class _MutableTaskProgress:
    scheduled_count: int = 0
    completion_count: int = 0
    consecutive_mastery: int = 0
    pending_count: int = 0
    mastered: bool = False
    last_scheduled: int = -1
    last_feedback: int = -1
    recent_severity: list[float] = field(default_factory=list)

    def snapshot(self, task_id: str) -> TaskProgress:
        return TaskProgress(
            task_id=task_id,
            scheduled_count=self.scheduled_count,
            completion_count=self.completion_count,
            consecutive_mastery=self.consecutive_mastery,
            pending_count=self.pending_count,
            mastered=self.mastered,
            last_scheduled=self.last_scheduled,
            last_feedback=self.last_feedback,
            recent_severity=tuple(self.recent_severity),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheduled_count": self.scheduled_count,
            "completion_count": self.completion_count,
            "consecutive_mastery": self.consecutive_mastery,
            "pending_count": self.pending_count,
            "mastered": self.mastered,
            "last_scheduled": self.last_scheduled,
            "last_feedback": self.last_feedback,
            "recent_severity": list(self.recent_severity),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "_MutableTaskProgress":
        if not isinstance(value, Mapping):
            raise TypeError("task progress must be an object")
        progress = cls(
            scheduled_count=_count(value.get("scheduled_count", 0), "scheduled_count"),
            completion_count=_count(value.get("completion_count", 0), "completion_count"),
            consecutive_mastery=_count(
                value.get("consecutive_mastery", 0), "consecutive_mastery"
            ),
            pending_count=_count(value.get("pending_count", 0), "pending_count"),
            mastered=value.get("mastered", False),
            last_scheduled=value.get("last_scheduled", -1),
            last_feedback=value.get("last_feedback", -1),
            recent_severity=[
                _probability(item, "recent severity")
                for item in value.get("recent_severity", ())
            ],
        )
        if not isinstance(progress.mastered, bool):
            raise TypeError("mastered must be a boolean")
        for attribute in ("last_scheduled", "last_feedback"):
            item = getattr(progress, attribute)
            if isinstance(item, bool) or not isinstance(item, int) or item < -1:
                raise ValueError(f"{attribute} must be an integer of at least -1")
        return progress


class CurriculumEngine:
    """Identify capability gaps and autonomously schedule safe generated tasks."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        *,
        max_risk: float = 0.25,
        mastery_threshold: float = 0.15,
        mastery_streak: int = 2,
        history_window: int = 8,
        diversity_window: int = 6,
        max_composition_depth: int = 2,
        composition_difficulty: float = 0.1,
        difficulty_band: float = 0.05,
        max_attempts_per_task: int = 8,
        risk_penalty: float = 3.0,
    ) -> None:
        self.max_risk = _probability(max_risk, "max_risk")
        self.mastery_threshold = _probability(mastery_threshold, "mastery_threshold")
        self.mastery_streak = self._positive_int(mastery_streak, "mastery_streak")
        self.history_window = self._positive_int(history_window, "history_window")
        self.diversity_window = self._positive_int(diversity_window, "diversity_window")
        self.max_composition_depth = self._positive_int(
            max_composition_depth, "max_composition_depth"
        )
        if self.max_composition_depth > 4:
            raise ValueError("max_composition_depth may not exceed four")
        self.composition_difficulty = _probability(
            composition_difficulty, "composition_difficulty"
        )
        self.difficulty_band = _probability(difficulty_band, "difficulty_band")
        self.max_attempts_per_task = self._positive_int(
            max_attempts_per_task, "max_attempts_per_task"
        )
        self.risk_penalty = _number(risk_penalty, "risk_penalty")

        self._environments: dict[str, Environment] = {}
        self._operators: dict[str, PerturbationOperator] = {}
        self._feedback: dict[str, list[CurriculumFeedback]] = {}
        self._progress: dict[str, _MutableTaskProgress] = {}
        self._catalog: dict[str, CurriculumTask] = {}
        self._recent_task_ids: list[str] = []
        self._recent_mechanisms: list[str] = []
        self._clock = 0

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        result = _count(value, name)
        if result == 0:
            raise ValueError(f"{name} must be positive")
        return result

    @property
    def environments(self) -> tuple[Environment, ...]:
        return tuple(self._environments[key] for key in sorted(self._environments))

    @property
    def operators(self) -> tuple[PerturbationOperator, ...]:
        return tuple(self._operators[key] for key in sorted(self._operators))

    @property
    def feedback(self) -> tuple[CurriculumFeedback, ...]:
        return tuple(
            item
            for mechanism in sorted(self._feedback)
            for item in self._feedback[mechanism]
        )

    @property
    def mastered_task_ids(self) -> tuple[str, ...]:
        return tuple(sorted(key for key, value in self._progress.items() if value.mastered))

    def register_environment(
        self,
        environment: Environment | Mapping[str, Any] | str,
        parameters: Mapping[str, Any] | None = None,
        **attributes: Any,
    ) -> Environment:
        if isinstance(environment, str):
            item = Environment(environment, parameters or {}, **attributes)
        elif isinstance(environment, Mapping):
            if parameters is not None or attributes:
                raise TypeError("mapping environment cannot be combined with extra arguments")
            item = Environment.from_dict(environment)
        elif isinstance(environment, Environment):
            if parameters is not None or attributes:
                raise TypeError("Environment cannot be combined with extra arguments")
            item = environment
        else:
            raise TypeError("environment must be an Environment, mapping, or identifier")
        existing = self._environments.get(item.environment_id)
        if existing is not None and existing != item:
            raise ValueError(f"environment {item.environment_id!r} is already registered")
        self._environments[item.environment_id] = item
        self._catalog.clear()
        return item

    add_environment = register_environment

    def register_operator(
        self, operator: PerturbationOperator | Mapping[str, Any]
    ) -> PerturbationOperator:
        if callable(operator):
            raise TypeError("callable perturbations are forbidden; register a data-only operator")
        if isinstance(operator, Mapping):
            item = PerturbationOperator.from_dict(operator)
        elif type(operator) is PerturbationOperator:
            item = operator
        else:
            raise TypeError("operator must be an exact PerturbationOperator or mapping")
        if not item.safe:
            raise ValueError("only operators explicitly marked safe may be registered")
        existing = self._operators.get(item.name)
        if existing is not None and existing != item:
            raise ValueError(f"operator {item.name!r} is already registered")
        self._operators[item.name] = item
        self._catalog.clear()
        return item

    register_perturbation = register_operator

    def ingest_feedback(
        self,
        feedback: CurriculumFeedback | Mapping[str, Any] | str | None = None,
        **metrics: Any,
    ) -> CapabilityGap:
        if feedback is None:
            item = CurriculumFeedback(**metrics)
        elif isinstance(feedback, str):
            item = CurriculumFeedback(mechanism=feedback, **metrics)
        elif isinstance(feedback, Mapping):
            if metrics:
                raise TypeError("mapping feedback cannot be combined with keyword metrics")
            item = CurriculumFeedback.from_dict(feedback)
        elif isinstance(feedback, CurriculumFeedback):
            if metrics:
                raise TypeError("CurriculumFeedback cannot be combined with keyword metrics")
            item = feedback
        else:
            raise TypeError("feedback must be CurriculumFeedback, a mapping, or a mechanism")
        self._append_feedback(item, update_task=True)
        return self._gap(item.mechanism)

    ingest = ingest_feedback
    observe = ingest_feedback

    def _append_feedback(self, item: CurriculumFeedback, *, update_task: bool) -> None:
        self._feedback.setdefault(item.mechanism, []).append(item)
        self._clock += 1
        if update_task and item.task_id is not None:
            self._update_task_progress(
                item.task_id,
                item.severity,
                item.demonstrates_mastery(self.mastery_threshold, self.max_risk),
            )

    def _update_task_progress(
        self, task_id: str, severity: float, demonstrates_mastery: bool
    ) -> None:
        progress = self._progress.setdefault(task_id, _MutableTaskProgress())
        progress.completion_count += 1
        progress.pending_count = max(0, progress.pending_count - 1)
        progress.last_feedback = self._clock
        progress.recent_severity.append(severity)
        del progress.recent_severity[:-self.history_window]
        if demonstrates_mastery:
            progress.consecutive_mastery += 1
        else:
            progress.consecutive_mastery = 0
        if progress.consecutive_mastery >= self.mastery_streak:
            progress.mastered = True

    def record_result(
        self,
        task_id: str,
        *,
        prediction_error: float,
        contradictions: int = 0,
        intervention_uncertainty: float = 0.0,
        transfer_failures: int = 0,
        cost: float | None = None,
        risk: float | None = None,
        mechanism: str | None = None,
    ) -> tuple[CapabilityGap, ...]:
        self.generate_tasks()
        task = self._catalog.get(task_id)
        if task is None:
            raise KeyError(f"unknown generated task {task_id!r}")
        mechanisms = (mechanism,) if mechanism is not None else task.mechanisms
        if mechanism is not None and mechanism not in task.mechanisms:
            raise ValueError("result mechanism is not targeted by the task")
        severities: list[float] = []
        mastery_observations: list[bool] = []
        for target in mechanisms:
            item = CurriculumFeedback(
                mechanism=target,
                prediction_error=prediction_error,
                contradictions=contradictions,
                intervention_uncertainty=intervention_uncertainty,
                transfer_failures=transfer_failures,
                cost=task.cost if cost is None else cost,
                risk=task.risk if risk is None else risk,
                task_id=task_id,
            )
            self._append_feedback(item, update_task=False)
            severities.append(item.severity)
            mastery_observations.append(
                item.demonstrates_mastery(self.mastery_threshold, self.max_risk)
            )
        self._update_task_progress(
            task_id, max(severities), all(mastery_observations)
        )
        return tuple(self._gap(target) for target in mechanisms)

    complete_task = record_result

    def _gap(self, mechanism: str) -> CapabilityGap:
        history = self._feedback.get(mechanism, [])[-self.history_window :]
        if not history:
            return CapabilityGap(
                mechanism=mechanism,
                score=1.0,
                prediction_error=1.0,
                contradiction_rate=0.0,
                intervention_uncertainty=1.0,
                transfer_failure_rate=0.0,
                average_cost=1.0,
                average_risk=0.0,
                evidence_count=0,
                learning_progress=0.0,
                mastered=False,
            )

        def mean(values: Iterable[float]) -> float:
            items = list(values)
            return sum(items) / len(items)

        prediction_error = mean(min(1.0, item.prediction_error) for item in history)
        contradiction_rate = mean(
            item.contradictions / (item.contradictions + 1.0) for item in history
        )
        uncertainty = mean(item.intervention_uncertainty for item in history)
        transfer_rate = mean(
            item.transfer_failures / (item.transfer_failures + 1.0) for item in history
        )
        severities = [item.severity for item in history]
        score = mean(severities)
        learning_progress = 0.0
        if len(severities) >= 4:
            middle = len(severities) // 2
            learning_progress = max(
                0.0, mean(severities[:middle]) - mean(severities[middle:])
            )
        recent_feedback = history[-self.mastery_streak :]
        mastered = (
            len(recent_feedback) == self.mastery_streak
            and all(
                item.demonstrates_mastery(self.mastery_threshold, self.max_risk)
                for item in recent_feedback
            )
        )
        return CapabilityGap(
            mechanism=mechanism,
            score=score,
            prediction_error=prediction_error,
            contradiction_rate=contradiction_rate,
            intervention_uncertainty=uncertainty,
            transfer_failure_rate=transfer_rate,
            average_cost=mean(item.cost for item in history),
            average_risk=mean(item.risk for item in history),
            evidence_count=len(history),
            learning_progress=learning_progress,
            mastered=mastered,
        )

    def identify_capability_gaps(
        self, *, include_mastered: bool = True
    ) -> tuple[CapabilityGap, ...]:
        mechanisms = set(self._feedback)
        mechanisms.update(item.mechanism for item in self._operators.values())
        gaps = [self._gap(mechanism) for mechanism in mechanisms]
        if not include_mastered:
            gaps = [item for item in gaps if not item.mastered]
        return tuple(sorted(gaps, key=lambda item: (-item.score, item.mechanism)))

    capability_gaps = identify_capability_gaps

    def weakest_mechanism(self) -> CapabilityGap | None:
        gaps = self.identify_capability_gaps(include_mastered=False)
        return gaps[0] if gaps else None

    @staticmethod
    def _combined_risk(values: Iterable[float]) -> float:
        survival = 1.0
        for value in values:
            survival *= 1.0 - value
        return min(1.0, max(0.0, 1.0 - survival))

    def _make_task(
        self,
        environment: Environment,
        parameters: Mapping[str, Any],
        applications: tuple[PerturbationApplication, ...],
        operators: tuple[PerturbationOperator, ...],
        prerequisites: tuple[str, ...],
    ) -> CurriculumTask:
        identity = {
            "source_environment_id": environment.environment_id,
            "applications": [item.to_dict() for item in applications],
        }
        task_id = f"task-{_digest(identity)[:24]}"
        depth = len(applications)
        difficulty = min(
            1.0,
            environment.difficulty
            + sum(item.difficulty_delta for item in operators)
            + self.composition_difficulty * (depth - 1),
        )
        return CurriculumTask(
            task_id=task_id,
            source_environment_id=environment.environment_id,
            parameters=parameters,
            mechanisms=tuple(item.mechanism for item in operators),
            perturbations=applications,
            difficulty=difficulty,
            cost=environment.cost + sum(item.cost for item in operators),
            risk=self._combined_risk(
                (environment.risk, *(item.risk for item in operators))
            ),
            depth=depth,
            held_out=environment.held_out or depth > 1,
            prerequisite_task_ids=prerequisites,
        )

    def generate_tasks(self) -> tuple[CurriculumTask, ...]:
        """Generate deterministic safe tasks from every registered environment."""

        catalog: dict[str, CurriculumTask] = {}
        operators = self.operators
        for environment in self.environments:
            simple: list[tuple[CurriculumTask, PerturbationOperator, Any]] = []
            for operator in operators:
                for value in operator.variants():
                    try:
                        parameters = operator.apply(environment.parameters, value)
                    except ValueError:
                        continue
                    if _canonical_json(parameters) == _canonical_json(environment.parameters):
                        continue
                    application = PerturbationApplication(
                        operator_name=operator.name,
                        operation=operator.operation,
                        field=operator.field,
                        value=None if value is _MISSING else value,
                        has_value=value is not _MISSING,
                    )
                    task = self._make_task(
                        environment,
                        parameters,
                        (application,),
                        (operator,),
                        (),
                    )
                    if task.risk <= self.max_risk:
                        catalog[task.task_id] = task
                        simple.append((task, operator, value))

            for depth in range(2, self.max_composition_depth + 1):
                for combination in itertools.combinations(simple, depth):
                    tasks = tuple(item[0] for item in combination)
                    selected_operators = tuple(item[1] for item in combination)
                    if (
                        len({item.name for item in selected_operators}) != depth
                        or not all(item.composable for item in selected_operators)
                        or len({item.field for item in selected_operators}) != depth
                    ):
                        continue
                    parameters = environment.parameters
                    applications: list[PerturbationApplication] = []
                    try:
                        for _, operator, value in combination:
                            parameters = operator.apply(parameters, value)
                            applications.append(
                                PerturbationApplication(
                                    operator_name=operator.name,
                                    operation=operator.operation,
                                    field=operator.field,
                                    value=None if value is _MISSING else value,
                                    has_value=value is not _MISSING,
                                )
                            )
                    except ValueError:
                        continue
                    task = self._make_task(
                        environment,
                        parameters,
                        tuple(applications),
                        selected_operators,
                        tuple(item.task_id for item in tasks),
                    )
                    if task.risk <= self.max_risk:
                        catalog[task.task_id] = task

        self._catalog = catalog
        return tuple(
            sorted(catalog.values(), key=lambda item: (item.depth, item.difficulty, item.task_id))
        )

    def _progression_pool(
        self, candidates: tuple[CurriculumTask, ...]
    ) -> list[CurriculumTask]:
        result: list[CurriculumTask] = []
        for task in candidates:
            progress = self._progress.get(task.task_id)
            if progress is not None and (
                progress.mastered or progress.completion_count >= self.max_attempts_per_task
            ):
                continue
            if any(
                not self._progress.get(item, _MutableTaskProgress()).mastered
                for item in task.prerequisite_task_ids
            ):
                continue
            result.append(task)
        return result

    def _eligible_tasks(self) -> tuple[CurriculumTask, ...]:
        candidates = self.generate_tasks()
        progression_pool = self._progression_pool(candidates)
        frontier: dict[str, float] = {}
        for task in progression_pool:
            for mechanism in task.mechanisms:
                frontier[mechanism] = min(frontier.get(mechanism, 1.0), task.difficulty)

        eligible: list[CurriculumTask] = []
        for task in progression_pool:
            progress = self._progress.get(task.task_id)
            if progress is not None and progress.pending_count:
                continue
            if any(
                task.difficulty > frontier[mechanism] + self.difficulty_band + 1e-12
                for mechanism in task.mechanisms
            ):
                continue
            eligible.append(task)
        return tuple(eligible)

    def _score_task(self, task: CurriculumTask) -> CurriculumTask:
        gaps = [self._gap(mechanism) for mechanism in task.mechanisms]
        expected_values = [item.expected_learning_progress for item in gaps]
        expected = max(expected_values) + 0.1 * sum(expected_values) / len(expected_values)
        if task.held_out:
            expected *= 1.0 + 0.15 * max(
                0.2, max(item.transfer_failure_rate for item in gaps)
            )

        recent_mechanism_count = sum(
            mechanism in task.mechanisms for mechanism in self._recent_mechanisms
        )
        diversity = 1.0 / (1.0 + 0.35 * recent_mechanism_count)
        recent_task_overlap = 0
        for task_id in self._recent_task_ids:
            previous = self._catalog.get(task_id)
            if previous is not None and (
                previous.source_environment_id == task.source_environment_id
                or set(previous.operator_names) & set(task.operator_names)
            ):
                recent_task_overlap += 1
        diversity /= 1.0 + 0.2 * recent_task_overlap

        progress = self._progress.get(task.task_id, _MutableTaskProgress())
        repetition = 1.0 / (1.0 + 0.4 * progress.completion_count)
        observed_cost = sum(item.average_cost for item in gaps) / len(gaps)
        observed_risk = sum(item.average_risk for item in gaps) / len(gaps)
        effective_cost = max(0.05, task.cost, observed_cost) * (
            1.0 + self.risk_penalty * max(task.risk, observed_risk)
        )
        priority = expected * diversity * repetition / effective_cost
        return replace(
            task,
            expected_learning_progress=expected,
            priority=priority,
        )

    def available_tasks(self) -> tuple[CurriculumTask, ...]:
        return tuple(
            sorted(
                (self._score_task(item) for item in self._eligible_tasks()),
                key=lambda item: (-item.priority, item.difficulty, item.task_id),
            )
        )

    def schedule(self, limit: int = 1) -> tuple[CurriculumTask, ...]:
        limit = self._positive_int(limit, "limit")
        selected: list[CurriculumTask] = []
        for _ in range(limit):
            available = self.available_tasks()
            if not available:
                break
            task = available[0]
            progress = self._progress.setdefault(task.task_id, _MutableTaskProgress())
            self._clock += 1
            progress.scheduled_count += 1
            progress.pending_count += 1
            progress.last_scheduled = self._clock
            self._recent_task_ids.append(task.task_id)
            del self._recent_task_ids[:-self.diversity_window]
            self._recent_mechanisms.extend(task.mechanisms)
            del self._recent_mechanisms[:-self.diversity_window]
            selected.append(task)
        return tuple(selected)

    def schedule_next(self) -> CurriculumTask | None:
        tasks = self.schedule(1)
        return tasks[0] if tasks else None

    next_task = schedule_next

    def task_progress(self, task_id: str) -> TaskProgress:
        self.generate_tasks()
        if task_id not in self._catalog and task_id not in self._progress:
            raise KeyError(f"unknown task {task_id!r}")
        return self._progress.get(task_id, _MutableTaskProgress()).snapshot(task_id)

    def _config_dict(self) -> dict[str, Any]:
        return {
            "max_risk": self.max_risk,
            "mastery_threshold": self.mastery_threshold,
            "mastery_streak": self.mastery_streak,
            "history_window": self.history_window,
            "diversity_window": self.diversity_window,
            "max_composition_depth": self.max_composition_depth,
            "composition_difficulty": self.composition_difficulty,
            "difficulty_band": self.difficulty_band,
            "max_attempts_per_task": self.max_attempts_per_task,
            "risk_penalty": self.risk_penalty,
        }

    def to_dict(self) -> dict[str, Any]:
        body = {
            "format_version": self.FORMAT_VERSION,
            "config": self._config_dict(),
            "environments": [item.to_dict() for item in self.environments],
            "operators": [item.to_dict() for item in self.operators],
            "feedback": [item.to_dict() for item in self.feedback],
            "task_progress": {
                key: value.to_dict() for key, value in sorted(self._progress.items())
            },
            "recent_task_ids": list(self._recent_task_ids),
            "recent_mechanisms": list(self._recent_mechanisms),
            "clock": self._clock,
        }
        return {**body, "checksum": _digest(body)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CurriculumEngine":
        if not isinstance(value, Mapping):
            raise TypeError("curriculum state must be an object")
        body = dict(value)
        checksum = body.pop("checksum", None)
        if checksum is not None and checksum != _digest(body):
            raise ValueError("curriculum state checksum does not match its content")
        if body.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported curriculum state format")
        config = body.get("config", {})
        if not isinstance(config, Mapping):
            raise TypeError("config must be an object")
        engine = cls(**config)
        for environment in body.get("environments", ()):
            engine.register_environment(Environment.from_dict(environment))
        for operator in body.get("operators", ()):
            engine.register_operator(PerturbationOperator.from_dict(operator))
        for raw_feedback in body.get("feedback", ()):
            item = CurriculumFeedback.from_dict(raw_feedback)
            engine._feedback.setdefault(item.mechanism, []).append(item)
        raw_progress = body.get("task_progress", {})
        if not isinstance(raw_progress, Mapping):
            raise TypeError("task_progress must be an object")
        engine._progress = {
            _name(task_id, "task progress id"): _MutableTaskProgress.from_dict(progress)
            for task_id, progress in raw_progress.items()
        }
        engine._recent_task_ids = [
            _name(item, "recent task id") for item in body.get("recent_task_ids", ())
        ][-engine.diversity_window :]
        engine._recent_mechanisms = [
            _name(item, "recent mechanism") for item in body.get("recent_mechanisms", ())
        ][-engine.diversity_window :]
        engine._clock = _count(body.get("clock", 0), "clock")
        engine.generate_tasks()
        return engine

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)

    save_state = save

    @classmethod
    def load(cls, path: str | Path) -> "CurriculumEngine":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(value)

    load_state = load


AutonomousCurriculumEngine = CurriculumEngine


__all__ = [
    "AutonomousCurriculumEngine",
    "CapabilityGap",
    "CurriculumEngine",
    "CurriculumFeedback",
    "CurriculumSignal",
    "CurriculumTask",
    "Environment",
    "EnvironmentSpec",
    "EvaluationSignal",
    "PerturbationApplication",
    "PerturbationOperator",
    "SafePerturbationOperator",
    "TaskProgress",
]
