"""Bounded, evidence-gated self-improvement for causal agents.

The controller in this module can change JSON configuration only through an
explicitly populated :class:`MutationRegistry`.  Candidate configurations are
evaluated as immutable snapshots and never become active before all promotion
gates pass.  This keeps mutation, evaluation, and deployment separate and
prevents proposals from becoming an arbitrary code-execution interface.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol


_ZERO_HASH = "0" * 64
_OPERATOR_NAME = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")


class SelfImprovementError(RuntimeError):
    """Base error for bounded self-improvement operations."""


class UnknownMutationError(SelfImprovementError):
    """Raised when a proposal names an unregistered mutation."""


class MutationApplicationError(SelfImprovementError):
    """Raised when a registered mutation cannot produce a valid config."""


class ControllerStateError(SelfImprovementError):
    """Raised when a requested state transition is invalid."""


class AuditIntegrityError(ValueError):
    """Raised when persisted immutable history fails validation."""


@dataclass(frozen=True, slots=True)
class FrozenMap(Mapping[str, Any]):
    """A small recursively immutable JSON object."""

    _items: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        items = tuple(self._items)
        keys = tuple(key for key, _ in items)
        if any(not isinstance(key, str) for key in keys):
            raise TypeError("JSON object keys must be strings")
        if keys != tuple(sorted(keys)) or len(keys) != len(set(keys)):
            raise ValueError("FrozenMap items must have unique sorted keys")
        object.__setattr__(
            self,
            "_items",
            tuple(
                (key, _freeze_json(value, label=f"FrozenMap.{key}"))
                for key, value in items
            ),
        )

    def __getitem__(self, key: str) -> Any:
        for candidate, value in self._items:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def to_dict(self) -> dict[str, Any]:
        return {key: _thaw_json(value) for key, value in self._items}


def _freeze_json(value: Any, *, label: str = "value") -> Any:
    if isinstance(value, FrozenMap):
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} contains a non-string object key")
            items.append((key, _freeze_json(item, label=f"{label}.{key}")))
        return FrozenMap(tuple(sorted(items)))
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, label=f"{label}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"{label} must contain JSON values, not {type(value).__name__}"
    )


def _freeze_object(value: Mapping[str, Any], *, label: str) -> FrozenMap:
    frozen = _freeze_json(value, label=label)
    if not isinstance(frozen, FrozenMap):  # pragma: no cover - guarded by typing
        raise TypeError(f"{label} must be a JSON object")
    return frozen


def _thaw_json(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw_json(_freeze_json(value)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _json_complexity(value: Any) -> int:
    frozen = _freeze_json(value)
    if isinstance(frozen, FrozenMap):
        return 1 + sum(_json_complexity(item) for _, item in frozen._items)
    if isinstance(frozen, tuple):
        return 1 + sum(_json_complexity(item) for item in frozen)
    return 1


def _finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _timestamp(value: float, *, label: str = "timestamp") -> float:
    result = _finite_number(value, label=label)
    if result < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return result


def _required_text(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _enum_value(enum_type: type[Enum], value: Any, *, label: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        allowed = ", ".join(repr(item.value) for item in enum_type)
        raise ValueError(f"{label} must be one of {allowed}") from error


class FailureKind(str, Enum):
    PREDICTION = "prediction"
    PLAN = "plan"


class MutationKind(str, Enum):
    OPERATOR = "operator"
    CONFIG = "config"


class SuiteKind(str, Enum):
    TRAIN = "train"
    HOLDOUT = "holdout"
    CANARY = "canary"


class ComparisonVerdict(str, Enum):
    IMPROVED = "improved"
    REGRESSED = "regressed"
    INCONCLUSIVE = "inconclusive"


class LineageEvent(str, Enum):
    ROOT = "root"
    PROMOTION = "promotion"
    ROLLBACK = "rollback"


class DecisionReason(str, Enum):
    PROMOTED = "promoted"
    HOLDOUT_NOT_IMPROVED = "holdout_not_improved"
    TRAIN_REGRESSION = "train_regression"
    CANARY_REGRESSION = "canary_regression"
    STALE_PROPOSAL = "stale_proposal"
    EVALUATION_ERROR = "evaluation_error"


@dataclass(frozen=True, slots=True)
class FailureRecord:
    failure_id: str
    kind: FailureKind
    task_id: str
    capability: str
    expected: Any
    observed: Any
    severity: float
    reason: str
    occurred_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _enum_value(FailureKind, self.kind, label="kind"))
        _required_text(self.failure_id, label="failure_id")
        _required_text(self.task_id, label="task_id")
        _required_text(self.capability, label="capability")
        object.__setattr__(self, "expected", _freeze_json(self.expected, label="expected"))
        object.__setattr__(self, "observed", _freeze_json(self.observed, label="observed"))
        severity = _finite_number(self.severity, label="severity")
        if not 0.0 < severity <= 1.0:
            raise ValueError("severity must be in (0, 1]")
        object.__setattr__(self, "severity", severity)
        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string")
        object.__setattr__(self, "occurred_at", _timestamp(self.occurred_at))

    @classmethod
    def create(
        cls,
        *,
        kind: FailureKind | str,
        task_id: str,
        capability: str,
        expected: Any = None,
        observed: Any = None,
        severity: float = 1.0,
        reason: str = "",
        occurred_at: float | None = None,
    ) -> "FailureRecord":
        moment = time.time() if occurred_at is None else occurred_at
        body = {
            "kind": FailureKind(kind).value,
            "task_id": task_id,
            "capability": capability,
            "expected": expected,
            "observed": observed,
            "severity": severity,
            "reason": reason,
            "occurred_at": moment,
        }
        return cls(_content_hash(body), **body)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_id": self.failure_id,
            "kind": self.kind.value,
            "task_id": self.task_id,
            "capability": self.capability,
            "expected": _thaw_json(self.expected),
            "observed": _thaw_json(self.observed),
            "severity": self.severity,
            "reason": self.reason,
            "occurred_at": self.occurred_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FailureRecord":
        record = cls(
            failure_id=value["failure_id"],
            kind=value["kind"],
            task_id=value["task_id"],
            capability=value["capability"],
            expected=value.get("expected"),
            observed=value.get("observed"),
            severity=value["severity"],
            reason=value.get("reason", ""),
            occurred_at=value["occurred_at"],
        )
        expected_id = _content_hash(
            {key: item for key, item in record.to_dict().items() if key != "failure_id"}
        )
        if record.failure_id != expected_id:
            raise AuditIntegrityError("failure record content hash is invalid")
        return record


@dataclass(frozen=True, slots=True)
class CapabilityGap:
    gap_id: str
    kind: FailureKind
    capability: str
    failure_ids: tuple[str, ...]
    task_ids: tuple[str, ...]
    occurrences: int
    total_severity: float
    mean_severity: float
    identified_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _enum_value(FailureKind, self.kind, label="kind"))
        _required_text(self.gap_id, label="gap_id")
        _required_text(self.capability, label="capability")
        object.__setattr__(self, "failure_ids", tuple(self.failure_ids))
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        if not self.failure_ids or any(not item for item in self.failure_ids):
            raise ValueError("a capability gap must reference failures")
        if len(set(self.failure_ids)) != len(self.failure_ids):
            raise ValueError("failure_ids must be unique")
        if self.occurrences != len(self.failure_ids):
            raise ValueError("occurrences must match failure_ids")
        if self.occurrences <= 0 or not self.task_ids:
            raise ValueError("gap counts must be positive")
        total = _finite_number(self.total_severity, label="total_severity")
        mean = _finite_number(self.mean_severity, label="mean_severity")
        if total <= 0.0 or not 0.0 < mean <= 1.0:
            raise ValueError("gap severities are invalid")
        object.__setattr__(self, "total_severity", total)
        object.__setattr__(self, "mean_severity", mean)
        object.__setattr__(self, "identified_at", _timestamp(self.identified_at))

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "kind": self.kind.value,
            "capability": self.capability,
            "failure_ids": list(self.failure_ids),
            "task_ids": list(self.task_ids),
            "occurrences": self.occurrences,
            "total_severity": self.total_severity,
            "mean_severity": self.mean_severity,
            "identified_at": self.identified_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CapabilityGap":
        gap = cls(
            gap_id=value["gap_id"],
            kind=value["kind"],
            capability=value["capability"],
            failure_ids=tuple(value["failure_ids"]),
            task_ids=tuple(value["task_ids"]),
            occurrences=value["occurrences"],
            total_severity=value["total_severity"],
            mean_severity=value["mean_severity"],
            identified_at=value["identified_at"],
        )
        expected_id = _content_hash(
            {
                "kind": gap.kind.value,
                "capability": gap.capability,
                "failure_ids": list(gap.failure_ids),
            }
        )
        if gap.gap_id != expected_id:
            raise AuditIntegrityError("capability gap content hash is invalid")
        return gap


Mutator = Callable[[dict[str, Any], Mapping[str, Any]], Mapping[str, Any]]
ParameterValidator = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True, slots=True)
class RegisteredMutation:
    name: str
    kind: MutationKind
    mutator: Mutator
    complexity: float = 1.0
    capabilities: tuple[str, ...] = ()
    schema_id: str = "json-object-v1"
    validator: ParameterValidator | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _OPERATOR_NAME.fullmatch(self.name):
            raise ValueError("mutation name must be a bounded lowercase identifier")
        object.__setattr__(self, "kind", _enum_value(MutationKind, self.kind, label="kind"))
        if not callable(self.mutator):
            raise TypeError("mutator must be callable")
        complexity = _finite_number(self.complexity, label="complexity")
        if complexity < 0.0:
            raise ValueError("complexity must be non-negative")
        object.__setattr__(self, "complexity", complexity)
        capabilities = tuple(sorted(set(self.capabilities)))
        if any(not isinstance(item, str) or not item for item in capabilities):
            raise ValueError("capabilities must be non-empty strings")
        object.__setattr__(self, "capabilities", capabilities)
        _required_text(self.schema_id, label="schema_id")
        if self.validator is not None and not callable(self.validator):
            raise TypeError("validator must be callable")

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "complexity": self.complexity,
            "capabilities": list(self.capabilities),
            "schema_id": self.schema_id,
        }


class MutationRegistry:
    """Explicit trust boundary for executable mutation behavior.

    Callbacks can only enter through registration.  Proposals themselves carry
    JSON parameters, never callables or source code, and persistence records a
    stable descriptor for every registered callback.
    """

    def __init__(self) -> None:
        self._operators: dict[str, RegisteredMutation] = {}
        self._lock = threading.RLock()

    @property
    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._operators))

    def register(
        self,
        name: str,
        mutator: Mutator,
        *,
        kind: MutationKind | str = MutationKind.OPERATOR,
        complexity: float = 1.0,
        capabilities: Iterable[str] = (),
        schema_id: str = "json-object-v1",
        validator: ParameterValidator | None = None,
    ) -> RegisteredMutation:
        registered = RegisteredMutation(
            name=name,
            kind=MutationKind(kind),
            mutator=mutator,
            complexity=complexity,
            capabilities=tuple(capabilities),
            schema_id=schema_id,
            validator=validator,
        )
        with self._lock:
            if name in self._operators:
                raise ValueError(f"mutation {name!r} is already registered")
            self._operators[name] = registered
        return registered

    register_operator = register

    def register_config_mutation(
        self,
        name: str,
        *,
        path: str | Sequence[str],
        allowed_values: Iterable[Any],
        complexity: float = 0.25,
        capabilities: Iterable[str] = (),
        allow_create: bool = False,
    ) -> RegisteredMutation:
        """Register a single-path config assignment with an explicit allow-list."""

        keys = (path,) if isinstance(path, str) else tuple(path)
        if not keys or any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("config path must contain non-empty string keys")
        allowed = tuple(_freeze_json(item, label="allowed_values") for item in allowed_values)
        if not allowed:
            raise ValueError("allowed_values cannot be empty")
        canonical_allowed = {_canonical_json(item): item for item in allowed}
        if len(canonical_allowed) != len(allowed):
            raise ValueError("allowed_values must be unique")

        def validate(parameters: Mapping[str, Any]) -> None:
            if set(parameters) != {"value"}:
                raise ValueError("config mutation parameters must contain only 'value'")
            if _canonical_json(parameters["value"]) not in canonical_allowed:
                raise ValueError("config mutation value is not registered")

        def mutate(config: dict[str, Any], parameters: Mapping[str, Any]) -> Mapping[str, Any]:
            cursor = config
            for key in keys[:-1]:
                child = cursor.get(key)
                if not isinstance(child, dict):
                    raise ValueError(f"config path component {key!r} is not an object")
                cursor = child
            final_key = keys[-1]
            if not allow_create and final_key not in cursor:
                raise ValueError(f"config path {'.'.join(keys)!r} does not exist")
            selected = canonical_allowed[_canonical_json(parameters["value"])]
            cursor[final_key] = _thaw_json(selected)
            return config

        schema_id = _content_hash(
            {
                "type": "allowed-config-assignment-v1",
                "path": list(keys),
                "allowed_values": [_thaw_json(item) for item in allowed],
                "allow_create": allow_create,
            }
        )
        return self.register(
            name,
            mutate,
            kind=MutationKind.CONFIG,
            complexity=complexity,
            capabilities=capabilities,
            schema_id=schema_id,
            validator=validate,
        )

    def resolve(self, name: str) -> RegisteredMutation:
        with self._lock:
            try:
                return self._operators[name]
            except KeyError as error:
                raise UnknownMutationError(
                    f"mutation {name!r} is not registered"
                ) from error

    def apply(
        self,
        name: str,
        config: Mapping[str, Any],
        parameters: Mapping[str, Any] | None = None,
    ) -> tuple[RegisteredMutation, FrozenMap]:
        operator = self.resolve(name)
        frozen_config = _freeze_object(config, label="config")
        frozen_parameters = _freeze_object(parameters or {}, label="parameters")
        try:
            if operator.validator is not None:
                operator.validator(frozen_parameters)
            result = operator.mutator(frozen_config.to_dict(), frozen_parameters)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            raise MutationApplicationError(
                f"registered mutation {name!r} failed: {type(error).__name__}: {error}"
            ) from error
        if not isinstance(result, Mapping):
            raise MutationApplicationError("registered mutations must return a JSON object")
        try:
            candidate = _freeze_object(result, label="candidate config")
        except (TypeError, ValueError) as error:
            raise MutationApplicationError(str(error)) from error
        if candidate == frozen_config:
            raise MutationApplicationError("registered mutation produced no config change")
        return operator, candidate

    def descriptors(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(
                self._operators[name].descriptor() for name in sorted(self._operators)
            )

    def verify_descriptors(self, values: Iterable[Mapping[str, Any]]) -> None:
        persisted = {value.get("name"): dict(value) for value in values}
        if None in persisted:
            raise AuditIntegrityError("persisted mutation descriptor has no name")
        current = {item["name"]: item for item in self.descriptors()}
        for name, descriptor in persisted.items():
            if name not in current:
                raise UnknownMutationError(
                    f"persisted mutation {name!r} is not registered"
                )
            if current[name] != descriptor:
                raise AuditIntegrityError(
                    f"registered mutation descriptor changed for {name!r}"
                )


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    inputs: FrozenMap | Mapping[str, Any]
    expected: Any
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _required_text(self.case_id, label="case_id")
        object.__setattr__(self, "inputs", _freeze_object(self.inputs, label="inputs"))
        object.__setattr__(self, "expected", _freeze_json(self.expected, label="expected"))
        tags = tuple(sorted(set(self.tags)))
        if any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError("tags must be non-empty strings")
        object.__setattr__(self, "tags", tags)

    @property
    def inputs_dict(self) -> dict[str, Any]:
        return self.inputs.to_dict()

    @property
    def expected_value(self) -> Any:
        return _thaw_json(self.expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "inputs": self.inputs.to_dict(),
            "expected": self.expected_value,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EvaluationCase":
        return cls(
            case_id=value["case_id"],
            inputs=value["inputs"],
            expected=value.get("expected"),
            tags=tuple(value.get("tags", ())),
        )


@dataclass(frozen=True, slots=True)
class EvaluationSuite:
    name: str
    kind: SuiteKind
    cases: tuple[EvaluationCase, ...]

    def __post_init__(self) -> None:
        _required_text(self.name, label="suite name")
        object.__setattr__(self, "kind", _enum_value(SuiteKind, self.kind, label="suite kind"))
        cases = tuple(self.cases)
        if not cases or any(not isinstance(case, EvaluationCase) for case in cases):
            raise ValueError("evaluation suites require EvaluationCase records")
        identifiers = tuple(case.case_id for case in cases)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("case IDs must be unique within a suite")
        object.__setattr__(self, "cases", cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EvaluationSuite":
        return cls(
            name=value["name"],
            kind=value["kind"],
            cases=tuple(EvaluationCase.from_dict(case) for case in value["cases"]),
        )


class CandidateEvaluator(Protocol):
    def __call__(self, config: Mapping[str, Any], case: EvaluationCase) -> float:
        """Return a finite score in [0, 1] for one immutable case."""


@dataclass(frozen=True, slots=True)
class ImprovementPolicy:
    confidence: float = 0.95
    min_samples: int = 20
    batch_size: int = 10
    minimum_holdout_gain: float = 0.01
    maximum_train_regression: float = 0.0
    maximum_canary_mean_regression: float = 0.0
    maximum_canary_case_regression: float = 0.0
    complexity_penalty_weight: float = 0.01
    regression_penalty_weight: float = 0.25
    maximum_complexity: float = 20.0

    def __post_init__(self) -> None:
        confidence = _finite_number(self.confidence, label="confidence")
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be in (0, 1)")
        if isinstance(self.min_samples, bool) or not isinstance(self.min_samples, int):
            raise TypeError("min_samples must be an integer")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError("batch_size must be an integer")
        if self.min_samples <= 0 or self.batch_size <= 0:
            raise ValueError("sample counts must be positive")
        non_negative = (
            "minimum_holdout_gain",
            "maximum_train_regression",
            "maximum_canary_mean_regression",
            "maximum_canary_case_regression",
            "complexity_penalty_weight",
            "regression_penalty_weight",
            "maximum_complexity",
        )
        for name in non_negative:
            value = _finite_number(getattr(self, name), label=name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": self.confidence,
            "min_samples": self.min_samples,
            "batch_size": self.batch_size,
            "minimum_holdout_gain": self.minimum_holdout_gain,
            "maximum_train_regression": self.maximum_train_regression,
            "maximum_canary_mean_regression": self.maximum_canary_mean_regression,
            "maximum_canary_case_regression": self.maximum_canary_case_regression,
            "complexity_penalty_weight": self.complexity_penalty_weight,
            "regression_penalty_weight": self.regression_penalty_weight,
            "maximum_complexity": self.maximum_complexity,
        }


@dataclass(frozen=True, slots=True)
class SequentialLook:
    look: int
    samples: int
    mean_difference: float
    lower_bound: float
    upper_bound: float
    alpha_spent: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "look": self.look,
            "samples": self.samples,
            "mean_difference": self.mean_difference,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "alpha_spent": self.alpha_spent,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SequentialLook":
        return cls(**value)


@dataclass(frozen=True, slots=True)
class SequentialComparison:
    verdict: ComparisonVerdict
    samples_used: int
    total_samples: int
    minimum_effect: float
    regression_margin: float
    looks: tuple[SequentialLook, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "verdict",
            _enum_value(ComparisonVerdict, self.verdict, label="verdict"),
        )
        object.__setattr__(self, "looks", tuple(self.looks))
        if self.samples_used <= 0 or self.total_samples < self.samples_used:
            raise ValueError("sequential comparison sample counts are invalid")
        if not self.looks or self.looks[-1].samples != self.samples_used:
            raise ValueError("sequential looks do not match samples_used")

    @property
    def final(self) -> SequentialLook:
        return self.looks[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "samples_used": self.samples_used,
            "total_samples": self.total_samples,
            "minimum_effect": self.minimum_effect,
            "regression_margin": self.regression_margin,
            "looks": [look.to_dict() for look in self.looks],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SequentialComparison":
        return cls(
            verdict=value["verdict"],
            samples_used=value["samples_used"],
            total_samples=value["total_samples"],
            minimum_effect=value["minimum_effect"],
            regression_margin=value["regression_margin"],
            looks=tuple(SequentialLook.from_dict(item) for item in value["looks"]),
        )


def sequential_compare(
    differences: Sequence[float],
    *,
    confidence: float = 0.95,
    min_samples: int = 20,
    batch_size: int = 10,
    minimum_effect: float = 0.0,
    regression_margin: float = 0.0,
) -> SequentialComparison:
    """Compare paired bounded scores with an anytime-valid alpha-spending test.

    Score differences must have range at most two (candidate and baseline are
    each in [0, 1]).  At look ``k`` this allocates ``alpha/(k*(k+1))``; the
    allocations sum to at most alpha, so checking repeatedly does not inflate
    the configured family-wise error for this comparison.
    """

    values = tuple(_finite_number(item, label="difference") for item in differences)
    if not values:
        raise ValueError("sequential comparison requires paired differences")
    if isinstance(min_samples, bool) or not isinstance(min_samples, int):
        raise TypeError("min_samples must be an integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if min_samples <= 0 or batch_size <= 0:
        raise ValueError("sample counts must be positive")
    confidence = _finite_number(confidence, label="confidence")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    minimum_effect = _finite_number(minimum_effect, label="minimum_effect")
    regression_margin = _finite_number(regression_margin, label="regression_margin")
    if regression_margin < 0.0:
        raise ValueError("regression_margin must be non-negative")

    total = len(values)
    checkpoints: list[int] = []
    if total < min_samples:
        checkpoints.append(total)
    else:
        current = min_samples
        while current < total:
            checkpoints.append(current)
            current += batch_size
        checkpoints.append(total)

    alpha = 1.0 - confidence
    looks: list[SequentialLook] = []
    verdict = ComparisonVerdict.INCONCLUSIVE
    for look_index, sample_count in enumerate(checkpoints, start=1):
        alpha_spent = alpha / (look_index * (look_index + 1))
        mean = sum(values[:sample_count]) / sample_count
        # Hoeffding for paired differences in an interval of width two.
        radius = math.sqrt(2.0 * math.log(2.0 / alpha_spent) / sample_count)
        lower = mean - radius
        upper = mean + radius
        looks.append(
            SequentialLook(
                look=look_index,
                samples=sample_count,
                mean_difference=mean,
                lower_bound=lower,
                upper_bound=upper,
                alpha_spent=alpha_spent,
            )
        )
        if sample_count < min_samples:
            continue
        if lower > minimum_effect:
            verdict = ComparisonVerdict.IMPROVED
            break
        if upper < -regression_margin:
            verdict = ComparisonVerdict.REGRESSED
            break

    return SequentialComparison(
        verdict=verdict,
        samples_used=looks[-1].samples,
        total_samples=total,
        minimum_effect=minimum_effect,
        regression_margin=regression_margin,
        looks=tuple(looks),
    )


@dataclass(frozen=True, slots=True)
class CaseResult:
    case_id: str
    baseline_score: float
    candidate_score: float

    @property
    def difference(self) -> float:
        return self.candidate_score - self.baseline_score

    @property
    def regression(self) -> float:
        return max(0.0, -self.difference)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "baseline_score": self.baseline_score,
            "candidate_score": self.candidate_score,
        }


@dataclass(frozen=True, slots=True)
class SuiteResult:
    suite_name: str
    kind: SuiteKind
    cases: tuple[CaseResult, ...]
    baseline_mean: float
    candidate_mean: float
    mean_difference: float
    mean_regression: float
    worst_difference: float
    comparison: SequentialComparison

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", _enum_value(SuiteKind, self.kind, label="kind"))
        object.__setattr__(self, "cases", tuple(self.cases))
        if not self.cases:
            raise ValueError("suite result requires cases")

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "kind": self.kind.value,
            "cases": [case.to_dict() for case in self.cases],
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "mean_difference": self.mean_difference,
            "mean_regression": self.mean_regression,
            "worst_difference": self.worst_difference,
            "comparison": self.comparison.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SuiteResult":
        return cls(
            suite_name=value["suite_name"],
            kind=value["kind"],
            cases=tuple(CaseResult(**item) for item in value["cases"]),
            baseline_mean=value["baseline_mean"],
            candidate_mean=value["candidate_mean"],
            mean_difference=value["mean_difference"],
            mean_regression=value["mean_regression"],
            worst_difference=value["worst_difference"],
            comparison=SequentialComparison.from_dict(value["comparison"]),
        )


@dataclass(frozen=True, slots=True)
class MutationProposal:
    proposal_id: str
    gap_id: str
    parent_version_id: str
    operator_name: str
    kind: MutationKind
    parameters: FrozenMap | Mapping[str, Any]
    candidate_config: FrozenMap | Mapping[str, Any]
    candidate_config_hash: str
    complexity: float
    proposed_at: float

    def __post_init__(self) -> None:
        _required_text(self.proposal_id, label="proposal_id")
        _required_text(self.gap_id, label="gap_id")
        _required_text(self.parent_version_id, label="parent_version_id")
        _required_text(self.operator_name, label="operator_name")
        object.__setattr__(self, "kind", _enum_value(MutationKind, self.kind, label="kind"))
        object.__setattr__(
            self, "parameters", _freeze_object(self.parameters, label="parameters")
        )
        object.__setattr__(
            self,
            "candidate_config",
            _freeze_object(self.candidate_config, label="candidate_config"),
        )
        if self.candidate_config_hash != _content_hash(self.candidate_config):
            raise AuditIntegrityError("candidate config hash is invalid")
        complexity = _finite_number(self.complexity, label="complexity")
        if complexity < 0.0:
            raise ValueError("complexity must be non-negative")
        object.__setattr__(self, "complexity", complexity)
        object.__setattr__(self, "proposed_at", _timestamp(self.proposed_at))

    def identity_body(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "parent_version_id": self.parent_version_id,
            "operator_name": self.operator_name,
            "kind": self.kind.value,
            "parameters": self.parameters.to_dict(),
            "candidate_config_hash": self.candidate_config_hash,
            "complexity": self.complexity,
            "proposed_at": self.proposed_at,
        }

    def verify(self) -> bool:
        return (
            self.candidate_config_hash == _content_hash(self.candidate_config)
            and self.proposal_id == _content_hash(self.identity_body())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            **self.identity_body(),
            "candidate_config": self.candidate_config.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MutationProposal":
        proposal = cls(
            proposal_id=value["proposal_id"],
            gap_id=value["gap_id"],
            parent_version_id=value["parent_version_id"],
            operator_name=value["operator_name"],
            kind=value["kind"],
            parameters=value["parameters"],
            candidate_config=value["candidate_config"],
            candidate_config_hash=value["candidate_config_hash"],
            complexity=value["complexity"],
            proposed_at=value["proposed_at"],
        )
        if not proposal.verify():
            raise AuditIntegrityError("mutation proposal content hash is invalid")
        return proposal


@dataclass(frozen=True, slots=True)
class LineageRecord:
    version_id: str
    parent_version_id: str | None
    event: LineageEvent
    config: FrozenMap | Mapping[str, Any]
    config_hash: str
    proposal_id: str | None
    source_version_id: str | None
    created_at: float

    def __post_init__(self) -> None:
        _required_text(self.version_id, label="version_id")
        if self.parent_version_id is not None:
            _required_text(self.parent_version_id, label="parent_version_id")
        object.__setattr__(self, "event", _enum_value(LineageEvent, self.event, label="event"))
        object.__setattr__(self, "config", _freeze_object(self.config, label="config"))
        if self.config_hash != _content_hash(self.config):
            raise AuditIntegrityError("lineage config hash is invalid")
        if self.proposal_id is not None:
            _required_text(self.proposal_id, label="proposal_id")
        if self.source_version_id is not None:
            _required_text(self.source_version_id, label="source_version_id")
        object.__setattr__(self, "created_at", _timestamp(self.created_at))
        if self.event is LineageEvent.ROOT:
            if any(
                item is not None
                for item in (self.parent_version_id, self.proposal_id, self.source_version_id)
            ):
                raise ValueError("root lineage records cannot reference parents or mutations")
        elif self.event is LineageEvent.PROMOTION:
            if self.parent_version_id is None or self.proposal_id is None:
                raise ValueError("promotion lineage requires parent and proposal IDs")
            if self.source_version_id is not None:
                raise ValueError("promotion lineage cannot have a rollback source")
        elif self.event is LineageEvent.ROLLBACK:
            if self.parent_version_id is None or self.source_version_id is None:
                raise ValueError("rollback lineage requires parent and source IDs")
            if self.proposal_id is not None:
                raise ValueError("rollback lineage cannot reference a proposal")

    def identity_body(self) -> dict[str, Any]:
        return {
            "parent_version_id": self.parent_version_id,
            "event": self.event.value,
            "config_hash": self.config_hash,
            "proposal_id": self.proposal_id,
            "source_version_id": self.source_version_id,
            "created_at": self.created_at,
        }

    @classmethod
    def create(
        cls,
        *,
        event: LineageEvent,
        config: Mapping[str, Any],
        created_at: float,
        parent_version_id: str | None = None,
        proposal_id: str | None = None,
        source_version_id: str | None = None,
    ) -> "LineageRecord":
        frozen = _freeze_object(config, label="config")
        body = {
            "parent_version_id": parent_version_id,
            "event": event.value,
            "config_hash": _content_hash(frozen),
            "proposal_id": proposal_id,
            "source_version_id": source_version_id,
            "created_at": created_at,
        }
        return cls(
            version_id=_content_hash(body),
            config=frozen,
            **body,
        )

    def verify(self) -> bool:
        return (
            self.config_hash == _content_hash(self.config)
            and self.version_id == _content_hash(self.identity_body())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            **self.identity_body(),
            "config": self.config.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LineageRecord":
        record = cls(
            version_id=value["version_id"],
            parent_version_id=value.get("parent_version_id"),
            event=value["event"],
            config=value["config"],
            config_hash=value["config_hash"],
            proposal_id=value.get("proposal_id"),
            source_version_id=value.get("source_version_id"),
            created_at=value["created_at"],
        )
        if not record.verify():
            raise AuditIntegrityError("lineage record content hash is invalid")
        return record


@dataclass(frozen=True, slots=True)
class AuditRecord:
    sequence: int
    event: str
    subject_id: str
    payload: FrozenMap | Mapping[str, Any]
    previous_hash: str
    record_hash: str
    recorded_at: float

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise TypeError("audit sequence must be an integer")
        if self.sequence < 0:
            raise ValueError("audit sequence must be non-negative")
        _required_text(self.event, label="audit event")
        _required_text(self.subject_id, label="audit subject_id")
        object.__setattr__(self, "payload", _freeze_object(self.payload, label="audit payload"))
        if not isinstance(self.previous_hash, str) or not isinstance(self.record_hash, str):
            raise TypeError("audit hashes must be strings")
        object.__setattr__(self, "recorded_at", _timestamp(self.recorded_at))

    def identity_body(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "event": self.event,
            "subject_id": self.subject_id,
            "payload": self.payload.to_dict(),
            "previous_hash": self.previous_hash,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def create(
        cls,
        *,
        sequence: int,
        event: str,
        subject_id: str,
        payload: Mapping[str, Any],
        previous_hash: str,
        recorded_at: float,
    ) -> "AuditRecord":
        frozen = _freeze_object(payload, label="audit payload")
        body = {
            "sequence": sequence,
            "event": event,
            "subject_id": subject_id,
            "payload": frozen.to_dict(),
            "previous_hash": previous_hash,
            "recorded_at": recorded_at,
        }
        return cls(record_hash=_content_hash(body), **body)

    def verify(self, *, sequence: int, previous_hash: str) -> bool:
        return (
            self.sequence == sequence
            and self.previous_hash == previous_hash
            and self.record_hash == _content_hash(self.identity_body())
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity_body(), "record_hash": self.record_hash}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AuditRecord":
        return cls(
            sequence=value["sequence"],
            event=value["event"],
            subject_id=value["subject_id"],
            payload=value["payload"],
            previous_hash=value["previous_hash"],
            record_hash=value["record_hash"],
            recorded_at=value["recorded_at"],
        )


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    decision_id: str
    proposal_id: str
    accepted: bool
    reasons: tuple[DecisionReason, ...]
    suite_results: tuple[SuiteResult, ...]
    penalized_holdout: SequentialComparison | None
    complexity_penalty: float
    regression_penalty: float
    previous_version_id: str
    active_version_id: str
    promoted_version_id: str | None
    rolled_back: bool
    notes: tuple[str, ...]
    decided_at: float

    def __post_init__(self) -> None:
        _required_text(self.decision_id, label="decision_id")
        _required_text(self.proposal_id, label="proposal_id")
        reasons = tuple(DecisionReason(item) for item in self.reasons)
        if not reasons:
            raise ValueError("promotion decisions require reason codes")
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "suite_results", tuple(self.suite_results))
        object.__setattr__(self, "notes", tuple(self.notes))
        if any(not isinstance(note, str) for note in self.notes):
            raise TypeError("decision notes must be strings")
        for label in ("complexity_penalty", "regression_penalty"):
            value = _finite_number(getattr(self, label), label=label)
            if value < 0.0:
                raise ValueError(f"{label} must be non-negative")
            object.__setattr__(self, label, value)
        _required_text(self.previous_version_id, label="previous_version_id")
        _required_text(self.active_version_id, label="active_version_id")
        if self.accepted:
            if self.reasons != (DecisionReason.PROMOTED,):
                raise ValueError("accepted decisions must have the promoted reason")
            if self.promoted_version_id != self.active_version_id or self.rolled_back:
                raise ValueError("accepted decision version fields are inconsistent")
        elif self.promoted_version_id is not None or not self.rolled_back:
            raise ValueError("rejected candidates must be atomically rolled back")
        object.__setattr__(self, "decided_at", _timestamp(self.decided_at))

    def identity_body(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "accepted": self.accepted,
            "reasons": [item.value for item in self.reasons],
            "suite_results": [item.to_dict() for item in self.suite_results],
            "penalized_holdout": (
                None if self.penalized_holdout is None else self.penalized_holdout.to_dict()
            ),
            "complexity_penalty": self.complexity_penalty,
            "regression_penalty": self.regression_penalty,
            "previous_version_id": self.previous_version_id,
            "active_version_id": self.active_version_id,
            "promoted_version_id": self.promoted_version_id,
            "rolled_back": self.rolled_back,
            "notes": list(self.notes),
            "decided_at": self.decided_at,
        }

    @classmethod
    def create(cls, **values: Any) -> "PromotionDecision":
        temporary = {**values}
        body = {
            "proposal_id": temporary["proposal_id"],
            "accepted": temporary["accepted"],
            "reasons": [DecisionReason(item).value for item in temporary["reasons"]],
            "suite_results": [item.to_dict() for item in temporary["suite_results"]],
            "penalized_holdout": (
                None
                if temporary["penalized_holdout"] is None
                else temporary["penalized_holdout"].to_dict()
            ),
            "complexity_penalty": temporary["complexity_penalty"],
            "regression_penalty": temporary["regression_penalty"],
            "previous_version_id": temporary["previous_version_id"],
            "active_version_id": temporary["active_version_id"],
            "promoted_version_id": temporary["promoted_version_id"],
            "rolled_back": temporary["rolled_back"],
            "notes": list(temporary.get("notes", ())),
            "decided_at": temporary["decided_at"],
        }
        return cls(decision_id=_content_hash(body), **values)

    def verify(self) -> bool:
        return self.decision_id == _content_hash(self.identity_body())

    def to_dict(self) -> dict[str, Any]:
        return {"decision_id": self.decision_id, **self.identity_body()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PromotionDecision":
        decision = cls(
            decision_id=value["decision_id"],
            proposal_id=value["proposal_id"],
            accepted=value["accepted"],
            reasons=tuple(value["reasons"]),
            suite_results=tuple(
                SuiteResult.from_dict(item) for item in value.get("suite_results", ())
            ),
            penalized_holdout=(
                None
                if value.get("penalized_holdout") is None
                else SequentialComparison.from_dict(value["penalized_holdout"])
            ),
            complexity_penalty=value["complexity_penalty"],
            regression_penalty=value["regression_penalty"],
            previous_version_id=value["previous_version_id"],
            active_version_id=value["active_version_id"],
            promoted_version_id=value.get("promoted_version_id"),
            rolled_back=value["rolled_back"],
            notes=tuple(value.get("notes", ())),
            decided_at=value["decided_at"],
        )
        if not decision.verify():
            raise AuditIntegrityError("promotion decision content hash is invalid")
        return decision


def _normalize_suites(
    suites: Iterable[EvaluationSuite]
    | Mapping[SuiteKind | str, EvaluationSuite | Sequence[EvaluationCase]],
) -> tuple[EvaluationSuite, ...]:
    if isinstance(suites, Mapping):
        normalized: list[EvaluationSuite] = []
        for raw_kind, raw_suite in suites.items():
            kind = SuiteKind(raw_kind)
            if isinstance(raw_suite, EvaluationSuite):
                if raw_suite.kind is not kind:
                    raise ValueError("suite mapping key does not match suite kind")
                normalized.append(raw_suite)
            else:
                normalized.append(
                    EvaluationSuite(kind.value, kind, tuple(raw_suite))
                )
    else:
        normalized = list(suites)
    if any(not isinstance(item, EvaluationSuite) for item in normalized):
        raise TypeError("suites must contain EvaluationSuite records")
    by_kind = {suite.kind: suite for suite in normalized}
    if len(by_kind) != len(normalized):
        raise ValueError("exactly one suite of each kind is supported")
    required = set(SuiteKind)
    if set(by_kind) != required:
        missing = ", ".join(sorted(item.value for item in required - set(by_kind)))
        raise ValueError(f"train, holdout, and canary suites are required; missing {missing}")
    return tuple(by_kind[kind] for kind in SuiteKind)


class SelfImprovementController:
    """Evaluate allow-listed mutations and atomically advance immutable lineage."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        initial_config: Mapping[str, Any],
        *,
        registry: MutationRegistry,
        evaluator: CandidateEvaluator,
        suites: Iterable[EvaluationSuite]
        | Mapping[SuiteKind | str, EvaluationSuite | Sequence[EvaluationCase]],
        policy: ImprovementPolicy | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(registry, MutationRegistry):
            raise TypeError("registry must be a MutationRegistry")
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._registry = registry
        self._evaluator = evaluator
        self._suites = _normalize_suites(suites)
        self._policy = policy or ImprovementPolicy()
        self._clock = clock
        self._lock = threading.RLock()
        self._failures: list[FailureRecord] = []
        self._gaps: list[CapabilityGap] = []
        self._proposals: list[MutationProposal] = []
        self._decisions: list[PromotionDecision] = []
        self._audit: list[AuditRecord] = []
        self._inflight: set[str] = set()

        root = LineageRecord.create(
            event=LineageEvent.ROOT,
            config=initial_config,
            created_at=self._now(),
        )
        self._lineage: list[LineageRecord] = [root]
        self._active_version_id = root.version_id
        self._append_audit(
            "controller_initialized",
            root.version_id,
            {"config_hash": root.config_hash, "format_version": self.FORMAT_VERSION},
        )

    def _now(self) -> float:
        return _timestamp(self._clock(), label="clock result")

    @property
    def policy(self) -> ImprovementPolicy:
        return self._policy

    @property
    def suites(self) -> tuple[EvaluationSuite, ...]:
        return self._suites

    @property
    def failures(self) -> tuple[FailureRecord, ...]:
        with self._lock:
            return tuple(self._failures)

    @property
    def gaps(self) -> tuple[CapabilityGap, ...]:
        with self._lock:
            return tuple(self._gaps)

    @property
    def proposals(self) -> tuple[MutationProposal, ...]:
        with self._lock:
            return tuple(self._proposals)

    @property
    def decisions(self) -> tuple[PromotionDecision, ...]:
        with self._lock:
            return tuple(self._decisions)

    @property
    def lineage(self) -> tuple[LineageRecord, ...]:
        with self._lock:
            return tuple(self._lineage)

    @property
    def audit_records(self) -> tuple[AuditRecord, ...]:
        with self._lock:
            return tuple(self._audit)

    @property
    def active_version_id(self) -> str:
        with self._lock:
            return self._active_version_id

    @property
    def active_record(self) -> LineageRecord:
        with self._lock:
            return self._lineage_by_id(self._active_version_id)

    @property
    def active_config(self) -> dict[str, Any]:
        return self.active_record.config.to_dict()

    def _lineage_by_id(self, version_id: str) -> LineageRecord:
        for record in self._lineage:
            if record.version_id == version_id:
                return record
        raise ControllerStateError(f"unknown lineage version {version_id!r}")

    def _append_audit(
        self, event: str, subject_id: str, payload: Mapping[str, Any]
    ) -> AuditRecord:
        previous = self._audit[-1].record_hash if self._audit else _ZERO_HASH
        record = AuditRecord.create(
            sequence=len(self._audit),
            event=event,
            subject_id=subject_id,
            payload=payload,
            previous_hash=previous,
            recorded_at=self._now(),
        )
        self._audit.append(record)
        return record

    def verify_audit(self) -> bool:
        with self._lock:
            previous = _ZERO_HASH
            for sequence, record in enumerate(self._audit):
                if not record.verify(sequence=sequence, previous_hash=previous):
                    return False
                previous = record.record_hash
            return True

    def record_failure(
        self,
        failure: FailureRecord | None = None,
        *,
        kind: FailureKind | str | None = None,
        task_id: str | None = None,
        capability: str | None = None,
        expected: Any = None,
        observed: Any = None,
        severity: float = 1.0,
        reason: str = "",
    ) -> FailureRecord:
        if failure is not None:
            if any(item is not None for item in (kind, task_id, capability)):
                raise TypeError("pass a FailureRecord or failure fields, not both")
            if not isinstance(failure, FailureRecord):
                raise TypeError("failure must be a FailureRecord")
            record = failure
        else:
            if kind is None or task_id is None or capability is None:
                raise TypeError("kind, task_id, and capability are required")
            record = FailureRecord.create(
                kind=kind,
                task_id=task_id,
                capability=capability,
                expected=expected,
                observed=observed,
                severity=severity,
                reason=reason,
                occurred_at=self._now(),
            )
        with self._lock:
            if any(item.failure_id == record.failure_id for item in self._failures):
                raise ControllerStateError("failure record is already present")
            self._failures.append(record)
            self._append_audit(
                "failure_recorded",
                record.failure_id,
                {
                    "kind": record.kind.value,
                    "task_id": record.task_id,
                    "capability": record.capability,
                    "severity": record.severity,
                },
            )
        return record

    def record_prediction_failure(self, task_id: str, capability: str, **values: Any) -> FailureRecord:
        return self.record_failure(
            kind=FailureKind.PREDICTION,
            task_id=task_id,
            capability=capability,
            **values,
        )

    def record_plan_failure(self, task_id: str, capability: str, **values: Any) -> FailureRecord:
        return self.record_failure(
            kind=FailureKind.PLAN,
            task_id=task_id,
            capability=capability,
            **values,
        )

    def identify_capability_gaps(
        self,
        *,
        min_failures: int = 1,
        min_total_severity: float = 0.0,
    ) -> tuple[CapabilityGap, ...]:
        if isinstance(min_failures, bool) or not isinstance(min_failures, int):
            raise TypeError("min_failures must be an integer")
        if min_failures <= 0:
            raise ValueError("min_failures must be positive")
        threshold = _finite_number(min_total_severity, label="min_total_severity")
        if threshold < 0.0:
            raise ValueError("min_total_severity must be non-negative")
        with self._lock:
            groups: dict[tuple[FailureKind, str], list[FailureRecord]] = {}
            for failure in self._failures:
                groups.setdefault((failure.kind, failure.capability), []).append(failure)
            existing = {gap.gap_id for gap in self._gaps}
            current: list[CapabilityGap] = []
            for (kind, capability), failures in sorted(
                groups.items(), key=lambda item: (item[0][0].value, item[0][1])
            ):
                ordered = sorted(failures, key=lambda item: (item.occurred_at, item.failure_id))
                total = sum(item.severity for item in ordered)
                if len(ordered) < min_failures or total < threshold:
                    continue
                failure_ids = tuple(item.failure_id for item in ordered)
                gap_id = _content_hash(
                    {
                        "kind": kind.value,
                        "capability": capability,
                        "failure_ids": list(failure_ids),
                    }
                )
                gap = CapabilityGap(
                    gap_id=gap_id,
                    kind=kind,
                    capability=capability,
                    failure_ids=failure_ids,
                    task_ids=tuple(sorted({item.task_id for item in ordered})),
                    occurrences=len(ordered),
                    total_severity=total,
                    mean_severity=total / len(ordered),
                    identified_at=self._now(),
                )
                current.append(gap)
                if gap_id not in existing:
                    self._gaps.append(gap)
                    existing.add(gap_id)
                    self._append_audit(
                        "capability_gap_identified",
                        gap_id,
                        {
                            "kind": kind.value,
                            "capability": capability,
                            "occurrences": len(ordered),
                            "failure_ids": list(failure_ids),
                        },
                    )
                else:
                    gap = next(item for item in self._gaps if item.gap_id == gap_id)
                    current[-1] = gap
            return tuple(
                sorted(current, key=lambda item: (-item.total_severity, item.gap_id))
            )

    identify_gaps = identify_capability_gaps

    def propose_mutation(
        self,
        gap_id: str | CapabilityGap,
        operator_name: str,
        parameters: Mapping[str, Any] | None = None,
    ) -> MutationProposal:
        identifier = gap_id.gap_id if isinstance(gap_id, CapabilityGap) else gap_id
        with self._lock:
            gap = next((item for item in self._gaps if item.gap_id == identifier), None)
            if gap is None:
                raise ControllerStateError("mutation proposal must reference an identified gap")
            parent = self._lineage_by_id(self._active_version_id)
            operator = self._registry.resolve(operator_name)
            if operator.capabilities and gap.capability not in operator.capabilities:
                raise MutationApplicationError(
                    f"mutation {operator_name!r} is not registered for capability {gap.capability!r}"
                )
            frozen_parameters = _freeze_object(parameters or {}, label="parameters")
            applied_operator, candidate = self._registry.apply(
                operator_name, parent.config, frozen_parameters
            )
            complexity = applied_operator.complexity + max(
                0, _json_complexity(candidate) - _json_complexity(parent.config)
            )
            if complexity > self._policy.maximum_complexity:
                raise MutationApplicationError(
                    "candidate complexity exceeds the configured hard bound"
                )
            proposed_at = self._now()
            body = {
                "gap_id": identifier,
                "parent_version_id": parent.version_id,
                "operator_name": operator_name,
                "kind": applied_operator.kind.value,
                "parameters": frozen_parameters.to_dict(),
                "candidate_config_hash": _content_hash(candidate),
                "complexity": complexity,
                "proposed_at": proposed_at,
            }
            proposal = MutationProposal(
                proposal_id=_content_hash(body),
                candidate_config=candidate,
                **body,
            )
            self._proposals.append(proposal)
            self._append_audit(
                "mutation_proposed",
                proposal.proposal_id,
                {
                    "gap_id": identifier,
                    "parent_version_id": parent.version_id,
                    "operator_name": operator_name,
                    "kind": proposal.kind.value,
                    "candidate_config_hash": proposal.candidate_config_hash,
                    "complexity": proposal.complexity,
                },
            )
            return proposal

    propose = propose_mutation

    def _proposal(self, value: str | MutationProposal) -> MutationProposal:
        identifier = value.proposal_id if isinstance(value, MutationProposal) else value
        proposal = next(
            (item for item in self._proposals if item.proposal_id == identifier), None
        )
        if proposal is None:
            raise ControllerStateError(f"unknown proposal {identifier!r}")
        if isinstance(value, MutationProposal) and value != proposal:
            raise ControllerStateError("proposal does not match immutable controller history")
        return proposal

    def _score(self, config: FrozenMap, case: EvaluationCase) -> float:
        score = self._evaluator(config.to_dict(), case)
        value = _finite_number(score, label=f"score for {case.case_id}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"score for {case.case_id} must be in [0, 1]")
        return value

    def _evaluate_suite(
        self,
        suite: EvaluationSuite,
        baseline: FrozenMap,
        candidate: FrozenMap,
    ) -> SuiteResult:
        results = tuple(
            CaseResult(
                case_id=case.case_id,
                baseline_score=self._score(baseline, case),
                candidate_score=self._score(candidate, case),
            )
            for case in suite.cases
        )
        count = len(results)
        baseline_mean = sum(item.baseline_score for item in results) / count
        candidate_mean = sum(item.candidate_score for item in results) / count
        differences = tuple(item.difference for item in results)
        comparison = sequential_compare(
            differences,
            confidence=self._policy.confidence,
            min_samples=self._policy.min_samples,
            batch_size=self._policy.batch_size,
            minimum_effect=(
                self._policy.minimum_holdout_gain
                if suite.kind is SuiteKind.HOLDOUT
                else 0.0
            ),
            regression_margin=(
                self._policy.maximum_train_regression
                if suite.kind is SuiteKind.TRAIN
                else self._policy.maximum_canary_mean_regression
                if suite.kind is SuiteKind.CANARY
                else 0.0
            ),
        )
        return SuiteResult(
            suite_name=suite.name,
            kind=suite.kind,
            cases=results,
            baseline_mean=baseline_mean,
            candidate_mean=candidate_mean,
            mean_difference=candidate_mean - baseline_mean,
            mean_regression=sum(item.regression for item in results) / count,
            worst_difference=min(differences),
            comparison=comparison,
        )

    @staticmethod
    def _suite_by_kind(
        results: Sequence[SuiteResult], kind: SuiteKind
    ) -> SuiteResult:
        return next(item for item in results if item.kind is kind)

    def _make_rejection(
        self,
        proposal: MutationProposal,
        *,
        reason: DecisionReason,
        previous_version_id: str,
        suite_results: tuple[SuiteResult, ...] = (),
        penalized_holdout: SequentialComparison | None = None,
        complexity_penalty: float = 0.0,
        regression_penalty: float = 0.0,
        notes: tuple[str, ...] = (),
    ) -> PromotionDecision:
        return PromotionDecision.create(
            proposal_id=proposal.proposal_id,
            accepted=False,
            reasons=(reason,),
            suite_results=suite_results,
            penalized_holdout=penalized_holdout,
            complexity_penalty=complexity_penalty,
            regression_penalty=regression_penalty,
            previous_version_id=previous_version_id,
            active_version_id=self._active_version_id,
            promoted_version_id=None,
            rolled_back=True,
            notes=notes,
            decided_at=self._now(),
        )

    def _commit_decision(self, decision: PromotionDecision) -> None:
        decisions_before = len(self._decisions)
        audit_before = len(self._audit)
        try:
            self._decisions.append(decision)
            self._append_audit(
                "candidate_decided",
                decision.decision_id,
                {
                    "proposal_id": decision.proposal_id,
                    "accepted": decision.accepted,
                    "reasons": [item.value for item in decision.reasons],
                    "previous_version_id": decision.previous_version_id,
                    "active_version_id": decision.active_version_id,
                    "promoted_version_id": decision.promoted_version_id,
                    "rolled_back": decision.rolled_back,
                    "complexity_penalty": decision.complexity_penalty,
                    "regression_penalty": decision.regression_penalty,
                },
            )
        except Exception:
            del self._decisions[decisions_before:]
            del self._audit[audit_before:]
            raise

    def evaluate_and_promote(
        self, proposal: str | MutationProposal
    ) -> PromotionDecision:
        """Evaluate a candidate and atomically promote it or retain the parent."""

        with self._lock:
            candidate = self._proposal(proposal)
            prior = next(
                (
                    decision
                    for decision in self._decisions
                    if decision.proposal_id == candidate.proposal_id
                ),
                None,
            )
            if prior is not None:
                return prior
            if candidate.proposal_id in self._inflight:
                raise ControllerStateError("proposal evaluation is already in progress")
            if candidate.parent_version_id != self._active_version_id:
                rejection = self._make_rejection(
                    candidate,
                    reason=DecisionReason.STALE_PROPOSAL,
                    previous_version_id=candidate.parent_version_id,
                )
                self._commit_decision(rejection)
                return rejection
            parent = self._lineage_by_id(candidate.parent_version_id)
            self._inflight.add(candidate.proposal_id)

        try:
            suite_results = tuple(
                self._evaluate_suite(suite, parent.config, candidate.candidate_config)
                for suite in self._suites
            )
        except (KeyboardInterrupt, SystemExit):
            with self._lock:
                self._inflight.discard(candidate.proposal_id)
            raise
        except Exception as error:
            with self._lock:
                self._inflight.discard(candidate.proposal_id)
                rejection = self._make_rejection(
                    candidate,
                    reason=DecisionReason.EVALUATION_ERROR,
                    previous_version_id=parent.version_id,
                    notes=(f"{type(error).__name__}: {str(error)[:500]}",),
                )
                self._commit_decision(rejection)
                return rejection

        complexity_penalty = (
            self._policy.complexity_penalty_weight * candidate.complexity
        )
        total_cases = sum(len(result.cases) for result in suite_results)
        regression_loss = sum(
            case.regression
            for result in suite_results
            for case in result.cases
        ) / total_cases
        regression_penalty = self._policy.regression_penalty_weight * regression_loss
        holdout = self._suite_by_kind(suite_results, SuiteKind.HOLDOUT)
        adjusted_differences = tuple(
            case.difference - complexity_penalty - regression_penalty
            for case in holdout.cases
        )
        penalized = sequential_compare(
            adjusted_differences,
            confidence=self._policy.confidence,
            min_samples=self._policy.min_samples,
            batch_size=self._policy.batch_size,
            minimum_effect=self._policy.minimum_holdout_gain,
        )
        train = self._suite_by_kind(suite_results, SuiteKind.TRAIN)
        canary = self._suite_by_kind(suite_results, SuiteKind.CANARY)
        reasons: list[DecisionReason] = []
        if (
            train.mean_difference < -self._policy.maximum_train_regression
            or train.comparison.verdict is ComparisonVerdict.REGRESSED
        ):
            reasons.append(DecisionReason.TRAIN_REGRESSION)
        if penalized.verdict is not ComparisonVerdict.IMPROVED:
            reasons.append(DecisionReason.HOLDOUT_NOT_IMPROVED)
        if (
            canary.mean_difference < -self._policy.maximum_canary_mean_regression
            or canary.worst_difference < -self._policy.maximum_canary_case_regression
            or canary.comparison.verdict is ComparisonVerdict.REGRESSED
        ):
            reasons.append(DecisionReason.CANARY_REGRESSION)

        with self._lock:
            self._inflight.discard(candidate.proposal_id)
            if self._active_version_id != parent.version_id:
                decision = self._make_rejection(
                    candidate,
                    reason=DecisionReason.STALE_PROPOSAL,
                    previous_version_id=parent.version_id,
                    suite_results=suite_results,
                    penalized_holdout=penalized,
                    complexity_penalty=complexity_penalty,
                    regression_penalty=regression_penalty,
                )
                self._commit_decision(decision)
                return decision

            decided_at = self._now()
            if reasons:
                decision = PromotionDecision.create(
                    proposal_id=candidate.proposal_id,
                    accepted=False,
                    reasons=tuple(reasons),
                    suite_results=suite_results,
                    penalized_holdout=penalized,
                    complexity_penalty=complexity_penalty,
                    regression_penalty=regression_penalty,
                    previous_version_id=parent.version_id,
                    active_version_id=parent.version_id,
                    promoted_version_id=None,
                    rolled_back=True,
                    notes=(),
                    decided_at=decided_at,
                )
                self._commit_decision(decision)
                return decision

            promoted = LineageRecord.create(
                event=LineageEvent.PROMOTION,
                config=candidate.candidate_config,
                parent_version_id=parent.version_id,
                proposal_id=candidate.proposal_id,
                created_at=decided_at,
            )
            decision = PromotionDecision.create(
                proposal_id=candidate.proposal_id,
                accepted=True,
                reasons=(DecisionReason.PROMOTED,),
                suite_results=suite_results,
                penalized_holdout=penalized,
                complexity_penalty=complexity_penalty,
                regression_penalty=regression_penalty,
                previous_version_id=parent.version_id,
                active_version_id=promoted.version_id,
                promoted_version_id=promoted.version_id,
                rolled_back=False,
                notes=(),
                decided_at=decided_at,
            )
            old_active = self._active_version_id
            try:
                self._lineage.append(promoted)
                self._active_version_id = promoted.version_id
                self._commit_decision(decision)
            except Exception:
                self._active_version_id = old_active
                if self._lineage and self._lineage[-1] == promoted:
                    self._lineage.pop()
                raise
            return decision

    evaluate_candidate = evaluate_and_promote
    promote = evaluate_and_promote

    def rollback(
        self,
        target_version_id: str | None = None,
        *,
        reason: str = "operator requested rollback",
    ) -> LineageRecord:
        """Atomically restore an ancestor config while appending lineage."""

        _required_text(reason, label="rollback reason")
        with self._lock:
            current = self._lineage_by_id(self._active_version_id)
            target_id = target_version_id or current.parent_version_id
            if target_id is None:
                raise ControllerStateError("root version has no rollback target")
            ancestors: set[str] = set()
            cursor = current.parent_version_id
            while cursor is not None:
                ancestors.add(cursor)
                cursor = self._lineage_by_id(cursor).parent_version_id
            if target_id not in ancestors:
                raise ControllerStateError("rollback target must be an active ancestor")
            target = self._lineage_by_id(target_id)
            record = LineageRecord.create(
                event=LineageEvent.ROLLBACK,
                config=target.config,
                parent_version_id=current.version_id,
                source_version_id=target.version_id,
                created_at=self._now(),
            )
            old_active = self._active_version_id
            audit_before = len(self._audit)
            try:
                self._lineage.append(record)
                self._active_version_id = record.version_id
                self._append_audit(
                    "version_rolled_back",
                    record.version_id,
                    {
                        "from_version_id": current.version_id,
                        "source_version_id": target.version_id,
                        "reason": reason,
                        "config_hash": record.config_hash,
                    },
                )
            except Exception:
                self._active_version_id = old_active
                del self._audit[audit_before:]
                if self._lineage and self._lineage[-1] == record:
                    self._lineage.pop()
                raise
            return record

    rollback_to = rollback

    def _validate_history(self) -> None:
        if not self._lineage or self._lineage[0].event is not LineageEvent.ROOT:
            raise AuditIntegrityError("lineage must begin with a root record")
        versions: dict[str, LineageRecord] = {}
        proposals = {item.proposal_id: item for item in self._proposals}
        for index, record in enumerate(self._lineage):
            if not record.verify() or record.version_id in versions:
                raise AuditIntegrityError(f"invalid lineage record at index {index}")
            if record.parent_version_id is not None and record.parent_version_id not in versions:
                raise AuditIntegrityError("lineage parent must precede its child")
            if record.event is LineageEvent.PROMOTION:
                proposal = proposals.get(record.proposal_id or "")
                if proposal is None:
                    raise AuditIntegrityError("promoted lineage references an unknown proposal")
                if (
                    proposal.parent_version_id != record.parent_version_id
                    or proposal.candidate_config_hash != record.config_hash
                ):
                    raise AuditIntegrityError("promotion lineage disagrees with its proposal")
            if record.event is LineageEvent.ROLLBACK:
                source = versions.get(record.source_version_id or "")
                if source is None or source.config_hash != record.config_hash:
                    raise AuditIntegrityError("rollback lineage source is invalid")
            versions[record.version_id] = record
        if self._active_version_id not in versions:
            raise AuditIntegrityError("active version is absent from lineage")
        gap_ids = {item.gap_id for item in self._gaps}
        failure_ids = {item.failure_id for item in self._failures}
        for gap in self._gaps:
            if not set(gap.failure_ids).issubset(failure_ids):
                raise AuditIntegrityError("capability gap references an unknown failure")
        for proposal in self._proposals:
            if not proposal.verify():
                raise AuditIntegrityError("proposal hash is invalid")
            if proposal.gap_id not in gap_ids or proposal.parent_version_id not in versions:
                raise AuditIntegrityError("proposal ancestry is invalid")
            operator = self._registry.resolve(proposal.operator_name)
            if operator.kind is not proposal.kind:
                raise AuditIntegrityError("proposal mutation kind changed")
        seen_decisions: set[str] = set()
        for decision in self._decisions:
            if not decision.verify() or decision.decision_id in seen_decisions:
                raise AuditIntegrityError("promotion decision hash is invalid")
            if decision.proposal_id not in proposals:
                raise AuditIntegrityError("decision references an unknown proposal")
            if decision.active_version_id not in versions:
                raise AuditIntegrityError("decision active version is absent from lineage")
            if decision.promoted_version_id is not None:
                record = versions.get(decision.promoted_version_id)
                if record is None or record.proposal_id != decision.proposal_id:
                    raise AuditIntegrityError("decision promotion lineage is invalid")
            seen_decisions.add(decision.decision_id)
        if not self.verify_audit():
            raise AuditIntegrityError("audit hash chain is invalid")

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            self._validate_history()
            return {
                "format_version": self.FORMAT_VERSION,
                "policy": self._policy.to_dict(),
                "registered_mutations": list(self._registry.descriptors()),
                "suites": [suite.to_dict() for suite in self._suites],
                "active_version_id": self._active_version_id,
                "lineage": [record.to_dict() for record in self._lineage],
                "failures": [record.to_dict() for record in self._failures],
                "gaps": [gap.to_dict() for gap in self._gaps],
                "proposals": [proposal.to_dict() for proposal in self._proposals],
                "decisions": [decision.to_dict() for decision in self._decisions],
                "audit": [record.to_dict() for record in self._audit],
            }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )

    def save(self, path: str | Path) -> None:
        """Atomically persist controller state as validated JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json() + "\n"
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, destination)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise

    save_json = save

    @staticmethod
    def _json_object(value: Any, *, label: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise TypeError(f"{label} must be a JSON object")
        return value

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        registry: MutationRegistry,
        evaluator: CandidateEvaluator,
        clock: Callable[[], float] = time.time,
    ) -> "SelfImprovementController":
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported self-improvement persistence format")
        if not isinstance(registry, MutationRegistry):
            raise TypeError("registry must be a MutationRegistry")
        if not callable(evaluator) or not callable(clock):
            raise TypeError("evaluator and clock must be callable")
        descriptors = payload.get("registered_mutations", ())
        if not isinstance(descriptors, list):
            raise TypeError("registered_mutations must be an array")
        registry.verify_descriptors(
            cls._json_object(item, label="mutation descriptor") for item in descriptors
        )

        controller = cls.__new__(cls)
        controller._registry = registry
        controller._evaluator = evaluator
        controller._suites = _normalize_suites(
            EvaluationSuite.from_dict(
                cls._json_object(item, label="evaluation suite")
            )
            for item in payload["suites"]
        )
        controller._policy = ImprovementPolicy(**payload["policy"])
        controller._clock = clock
        controller._lock = threading.RLock()
        controller._failures = [
            FailureRecord.from_dict(cls._json_object(item, label="failure"))
            for item in payload.get("failures", ())
        ]
        controller._gaps = [
            CapabilityGap.from_dict(cls._json_object(item, label="gap"))
            for item in payload.get("gaps", ())
        ]
        controller._proposals = [
            MutationProposal.from_dict(cls._json_object(item, label="proposal"))
            for item in payload.get("proposals", ())
        ]
        controller._decisions = [
            PromotionDecision.from_dict(cls._json_object(item, label="decision"))
            for item in payload.get("decisions", ())
        ]
        controller._lineage = [
            LineageRecord.from_dict(cls._json_object(item, label="lineage record"))
            for item in payload["lineage"]
        ]
        controller._active_version_id = payload["active_version_id"]
        controller._audit = [
            AuditRecord.from_dict(cls._json_object(item, label="audit record"))
            for item in payload.get("audit", ())
        ]
        controller._inflight = set()
        controller._validate_history()
        return controller

    @classmethod
    def from_json(
        cls,
        value: str | bytes | bytearray,
        *,
        registry: MutationRegistry,
        evaluator: CandidateEvaluator,
        clock: Callable[[], float] = time.time,
    ) -> "SelfImprovementController":
        try:
            payload = json.loads(
                value,
                parse_constant=lambda constant: (_ for _ in ()).throw(
                    ValueError(f"invalid JSON constant {constant}")
                ),
            )
        except json.JSONDecodeError as error:
            raise ValueError("invalid self-improvement JSON") from error
        if not isinstance(payload, Mapping):
            raise TypeError("self-improvement JSON root must be an object")
        return cls.from_dict(
            payload, registry=registry, evaluator=evaluator, clock=clock
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        registry: MutationRegistry,
        evaluator: CandidateEvaluator,
        clock: Callable[[], float] = time.time,
    ) -> "SelfImprovementController":
        return cls.from_json(
            Path(path).read_text(encoding="utf-8"),
            registry=registry,
            evaluator=evaluator,
            clock=clock,
        )

    load_json = load


# Intent-revealing aliases for callers that use "candidate" terminology.
CandidateMutation = MutationProposal
SelfImprovementPolicy = ImprovementPolicy
FailureType = FailureKind


__all__ = [
    "AuditIntegrityError",
    "AuditRecord",
    "CandidateEvaluator",
    "CandidateMutation",
    "CapabilityGap",
    "CaseResult",
    "ComparisonVerdict",
    "ControllerStateError",
    "DecisionReason",
    "EvaluationCase",
    "EvaluationSuite",
    "FailureKind",
    "FailureRecord",
    "FailureType",
    "FrozenMap",
    "ImprovementPolicy",
    "LineageEvent",
    "LineageRecord",
    "MutationApplicationError",
    "MutationKind",
    "MutationProposal",
    "MutationRegistry",
    "PromotionDecision",
    "RegisteredMutation",
    "SelfImprovementController",
    "SelfImprovementError",
    "SelfImprovementPolicy",
    "SequentialComparison",
    "SequentialLook",
    "SuiteKind",
    "SuiteResult",
    "UnknownMutationError",
    "sequential_compare",
]
