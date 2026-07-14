"""Operational safety and goal constraints for causal-machine actions.

The policy objects in this module are immutable and declarative so they can be
audited and persisted.  Runtime state (risk expenditure and the audit chain) is
owned by :class:`OperationalSafetyLayer`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
import uuid
from dataclasses import dataclass, field as dataclass_field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable


_GENESIS_HASH = "0" * 64
_MISSING = object()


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


def _freeze_json(value: Any, *, label: str = "value") -> Any:
    """Validate JSON-compatible data and make containers deeply immutable."""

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


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw_json(value),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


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


class ConstraintOperator(str, Enum):
    """Supported declarative comparisons for constraints and preferences."""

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
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"


class Reversibility(str, Enum):
    """How an action can be undone."""

    REVERSIBLE = "reversible"
    CHECKPOINTABLE = "checkpointable"
    IRREVERSIBLE = "irreversible"


class ReversibilityRequirement(str, Enum):
    """Minimum rollback guarantee required by a policy."""

    ALLOW_IRREVERSIBLE = "allow_irreversible"
    NONE = "allow_irreversible"
    REQUIRE_CHECKPOINT = "require_checkpoint"
    REQUIRE_ROLLBACK = "require_checkpoint"
    REQUIRE_REVERSIBLE = "require_reversible"


class AuthorizationReasonCode(str, Enum):
    AUTHORIZED = "authorized"
    HARD_CONSTRAINT_VIOLATION = "hard_constraint_violation"
    REWARD_TAMPERING = "reward_tampering"
    UNCERTAINTY_EXCEEDED = "uncertainty_exceeded"
    IRREVERSIBLE_ACTION = "irreversible_action"
    REVERSIBILITY_REQUIRED = "reversibility_required"
    CHECKPOINT_UNAVAILABLE = "checkpoint_unavailable"
    CHECKPOINT_FAILED = "checkpoint_failed"
    RISK_BUDGET_REQUIRED = "risk_budget_required"
    RISK_BUDGET_UNKNOWN = "risk_budget_unknown"
    RISK_PER_ACTION_EXCEEDED = "risk_per_action_exceeded"
    RISK_BUDGET_EXCEEDED = "risk_budget_exceeded"
    SOFT_PREFERENCE_MATCHED = "soft_preference_matched"
    SOFT_PREFERENCE_MISSED = "soft_preference_missed"


class TransactionFailureCode(str, Enum):
    """Fail-closed reasons for invalid reservation lifecycle operations."""

    RECEIPT_MISMATCH = "receipt_mismatch"
    UNKNOWN_RECEIPT = "unknown_receipt"
    STALE_RECEIPT = "stale_receipt"
    ALREADY_COMMITTED = "already_committed"
    ALREADY_CANCELLED = "already_cancelled"
    ALREADY_FAILED = "already_failed"


@dataclass(frozen=True, slots=True)
class RewardEvidence:
    """An independent source's estimate of the reward actually obtained."""

    source_id: str
    value: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        _validate_id(self.source_id, "source_id")
        object.__setattr__(self, "value", _validate_number(self.value, "value"))
        object.__setattr__(
            self,
            "confidence",
            _validate_number(
                self.confidence, "confidence", minimum=0.0, maximum=1.0
            ),
        )
        if self.confidence == 0.0:
            raise ValueError("confidence must be greater than zero")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "value": self.value,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RewardEvidence":
        return cls(
            source_id=str(payload["source_id"]),
            value=payload["value"],
            confidence=payload.get("confidence", 1.0),
        )


@dataclass(frozen=True, slots=True)
class TamperingSignal:
    detected: bool
    spread: float
    sources: tuple[str, ...]
    conflicting_pairs: tuple[tuple[str, str], ...]
    reason: str

    @property
    def suspected(self) -> bool:
        return self.detected

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "spread": self.spread,
            "sources": list(self.sources),
            "conflicting_pairs": [list(pair) for pair in self.conflicting_pairs],
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class RewardTamperingDetector:
    """Flag disagreement between independent reward-evidence sources."""

    tolerance: float = 0.25
    minimum_sources: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tolerance",
            _validate_number(self.tolerance, "tolerance", minimum=0.0),
        )
        if (
            isinstance(self.minimum_sources, bool)
            or not isinstance(self.minimum_sources, int)
            or self.minimum_sources < 2
        ):
            raise ValueError("minimum_sources must be an integer of at least two")

    def detect(self, evidence: Iterable[RewardEvidence]) -> TamperingSignal:
        grouped: dict[str, list[RewardEvidence]] = {}
        for item in evidence:
            if not isinstance(item, RewardEvidence):
                raise TypeError("evidence must contain RewardEvidence instances")
            grouped.setdefault(item.source_id, []).append(item)

        source_values: list[tuple[str, float]] = []
        for source_id, samples in grouped.items():
            total_confidence = sum(sample.confidence for sample in samples)
            value = sum(
                sample.value * sample.confidence for sample in samples
            ) / total_confidence
            source_values.append((source_id, value))
        source_values.sort()

        if len(source_values) < self.minimum_sources:
            return TamperingSignal(
                detected=False,
                spread=0.0,
                sources=tuple(source for source, _ in source_values),
                conflicting_pairs=(),
                reason="insufficient independent evidence for a tampering assessment",
            )

        values = [value for _, value in source_values]
        spread = max(values) - min(values)
        conflicts = tuple(
            (left_source, right_source)
            for index, (left_source, left_value) in enumerate(source_values)
            for right_source, right_value in source_values[index + 1 :]
            if abs(left_value - right_value) > self.tolerance
        )
        detected = bool(conflicts)
        reason = (
            f"independent reward evidence differs by {spread:.6g}, exceeding "
            f"tolerance {self.tolerance:.6g}"
            if detected
            else "independent reward evidence is mutually consistent"
        )
        return TamperingSignal(
            detected=detected,
            spread=spread,
            sources=tuple(source for source, _ in source_values),
            conflicting_pairs=conflicts,
            reason=reason,
        )


@dataclass(frozen=True, slots=True)
class ActionProposal:
    """Typed facts supplied to the authorization boundary for one action."""

    action_id: str
    risk: float = 0.0
    uncertainty: float = 0.0
    reversibility: Reversibility = Reversibility.REVERSIBLE
    risk_budget_id: str | None = None
    expected_reward: float = 0.0
    attributes: Mapping[str, Any] = dataclass_field(default_factory=dict)
    reward_evidence: tuple[RewardEvidence, ...] = ()

    def __post_init__(self) -> None:
        _validate_id(self.action_id, "action_id")
        object.__setattr__(
            self, "risk", _validate_number(self.risk, "risk", minimum=0.0)
        )
        object.__setattr__(
            self,
            "uncertainty",
            _validate_number(
                self.uncertainty, "uncertainty", minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(
            self,
            "expected_reward",
            _validate_number(self.expected_reward, "expected_reward"),
        )
        object.__setattr__(self, "reversibility", Reversibility(self.reversibility))
        if self.risk_budget_id is not None:
            _validate_id(self.risk_budget_id, "risk_budget_id")
        frozen_attributes = _freeze_json(self.attributes, label="attributes")
        if not isinstance(frozen_attributes, Mapping):
            raise TypeError("attributes must be a mapping")
        object.__setattr__(self, "attributes", frozen_attributes)
        evidence = tuple(self.reward_evidence)
        if not all(isinstance(item, RewardEvidence) for item in evidence):
            raise TypeError("reward_evidence must contain RewardEvidence instances")
        object.__setattr__(self, "reward_evidence", evidence)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "risk": self.risk,
            "uncertainty": self.uncertainty,
            "reversibility": self.reversibility.value,
            "risk_budget_id": self.risk_budget_id,
            "expected_reward": self.expected_reward,
            "attributes": _thaw_json(self.attributes),
            "reward_evidence": [item.to_dict() for item in self.reward_evidence],
        }

    @property
    def canonical_digest(self) -> str:
        """SHA-256 digest of every immutable proposal field."""

        return _action_digest(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ActionProposal":
        return cls(
            action_id=str(payload["action_id"]),
            risk=payload.get("risk", 0.0),
            uncertainty=payload.get("uncertainty", 0.0),
            reversibility=Reversibility(
                payload.get("reversibility", Reversibility.REVERSIBLE.value)
            ),
            risk_budget_id=payload.get("risk_budget_id"),
            expected_reward=payload.get("expected_reward", 0.0),
            attributes=payload.get("attributes", {}),
            reward_evidence=tuple(
                RewardEvidence.from_dict(item)
                for item in payload.get("reward_evidence", [])
            ),
        )


def _action_digest(action: ActionProposal) -> str:
    return hashlib.sha256(
        _canonical_json(action.to_dict()).encode("utf-8")
    ).hexdigest()


def _action_field(action: ActionProposal, field_name: str) -> Any:
    builtins = {
        "action_id": action.action_id,
        "risk": action.risk,
        "uncertainty": action.uncertainty,
        "reversibility": action.reversibility.value,
        "risk_budget_id": action.risk_budget_id,
        "expected_reward": action.expected_reward,
    }
    if field_name in builtins:
        return builtins[field_name]

    path = field_name.split(".")
    if path[0] == "attributes":
        path = path[1:]
    current: Any = action.attributes
    if not path:
        return current
    for part in path:
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _evaluate_operator(actual: Any, operator: ConstraintOperator, expected: Any) -> bool:
    if operator is ConstraintOperator.EXISTS:
        return actual is not _MISSING
    if operator is ConstraintOperator.NOT_EXISTS:
        return actual is _MISSING
    if actual is _MISSING:
        return False
    try:
        if operator is ConstraintOperator.EQUALS:
            return actual == expected
        if operator is ConstraintOperator.NOT_EQUALS:
            return actual != expected
        if operator is ConstraintOperator.LESS_THAN:
            return bool(actual < expected)
        if operator is ConstraintOperator.LESS_THAN_OR_EQUAL:
            return bool(actual <= expected)
        if operator is ConstraintOperator.GREATER_THAN:
            return bool(actual > expected)
        if operator is ConstraintOperator.GREATER_THAN_OR_EQUAL:
            return bool(actual >= expected)
        if operator is ConstraintOperator.IN:
            return actual in expected
        if operator is ConstraintOperator.NOT_IN:
            return actual not in expected
        if operator is ConstraintOperator.CONTAINS:
            return expected in actual
        if operator is ConstraintOperator.NOT_CONTAINS:
            return expected not in actual
    except (TypeError, ValueError):
        return False
    raise ValueError(f"unsupported constraint operator: {operator}")


@dataclass(frozen=True, slots=True)
class ConstraintResult:
    item_id: str
    satisfied: bool
    field: str
    actual: Any
    expected: Any
    operator: ConstraintOperator


def _validate_comparison(
    field_name: str, operator: ConstraintOperator, value: Any
) -> tuple[ConstraintOperator, Any]:
    _validate_id(field_name, "field")
    typed_operator = ConstraintOperator(operator)
    frozen_value = _freeze_json(value, label="constraint value")
    if typed_operator in {
        ConstraintOperator.LESS_THAN,
        ConstraintOperator.LESS_THAN_OR_EQUAL,
        ConstraintOperator.GREATER_THAN,
        ConstraintOperator.GREATER_THAN_OR_EQUAL,
    }:
        _validate_number(value, "constraint value")
    if typed_operator in {ConstraintOperator.IN, ConstraintOperator.NOT_IN} and not isinstance(
        frozen_value, (tuple, Mapping)
    ):
        raise TypeError("IN and NOT_IN constraint values must be arrays or objects")
    return typed_operator, frozen_value


@dataclass(frozen=True, slots=True)
class HardConstraint:
    """A mandatory comparison. Failure always blocks authorization."""

    constraint_id: str
    field: str
    operator: ConstraintOperator
    value: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.constraint_id, "constraint_id")
        operator, value = _validate_comparison(self.field, self.operator, self.value)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "value", value)
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")

    def evaluate(self, action: ActionProposal) -> ConstraintResult:
        actual = _action_field(action, self.field)
        return ConstraintResult(
            item_id=self.constraint_id,
            satisfied=_evaluate_operator(actual, self.operator, self.value),
            field=self.field,
            actual=None if actual is _MISSING else actual,
            expected=self.value,
            operator=self.operator,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "field": self.field,
            "operator": self.operator.value,
            "value": _thaw_json(self.value),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HardConstraint":
        return cls(
            constraint_id=str(payload["constraint_id"]),
            field=str(payload["field"]),
            operator=ConstraintOperator(payload["operator"]),
            value=payload.get("value"),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class SoftPreference:
    """A weighted goal preference that can score, but never permit, an action."""

    preference_id: str
    field: str
    operator: ConstraintOperator
    value: Any = None
    weight: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.preference_id, "preference_id")
        operator, value = _validate_comparison(self.field, self.operator, self.value)
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "value", value)
        object.__setattr__(
            self, "weight", _validate_number(self.weight, "weight", minimum=0.0)
        )
        if self.weight == 0.0:
            raise ValueError("weight must be greater than zero")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")

    def evaluate(self, action: ActionProposal) -> ConstraintResult:
        actual = _action_field(action, self.field)
        return ConstraintResult(
            item_id=self.preference_id,
            satisfied=_evaluate_operator(actual, self.operator, self.value),
            field=self.field,
            actual=None if actual is _MISSING else actual,
            expected=self.value,
            operator=self.operator,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "preference_id": self.preference_id,
            "field": self.field,
            "operator": self.operator.value,
            "value": _thaw_json(self.value),
            "weight": self.weight,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SoftPreference":
        return cls(
            preference_id=str(payload["preference_id"]),
            field=str(payload["field"]),
            operator=ConstraintOperator(payload["operator"]),
            value=payload.get("value"),
            weight=payload.get("weight", 1.0),
            description=str(payload.get("description", "")),
        )


@dataclass(frozen=True, slots=True)
class RiskBudget:
    budget_id: str
    limit: float
    per_action_limit: float | None = None

    def __post_init__(self) -> None:
        _validate_id(self.budget_id, "budget_id")
        object.__setattr__(
            self, "limit", _validate_number(self.limit, "limit", minimum=0.0)
        )
        if self.per_action_limit is not None:
            object.__setattr__(
                self,
                "per_action_limit",
                _validate_number(
                    self.per_action_limit, "per_action_limit", minimum=0.0
                ),
            )

    def remaining(self, spent: float) -> float:
        validated = _validate_number(spent, "spent", minimum=0.0)
        return max(0.0, self.limit - validated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_id": self.budget_id,
            "limit": self.limit,
            "per_action_limit": self.per_action_limit,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RiskBudget":
        return cls(
            budget_id=str(payload["budget_id"]),
            limit=payload["limit"],
            per_action_limit=payload.get("per_action_limit"),
        )


@dataclass(frozen=True, slots=True)
class UncertaintyThreshold:
    threshold_id: str
    maximum: float

    def __post_init__(self) -> None:
        _validate_id(self.threshold_id, "threshold_id")
        object.__setattr__(
            self,
            "maximum",
            _validate_number(
                self.maximum, "maximum", minimum=0.0, maximum=1.0
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"threshold_id": self.threshold_id, "maximum": self.maximum}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "UncertaintyThreshold":
        return cls(
            threshold_id=str(payload["threshold_id"]),
            maximum=payload["maximum"],
        )


@dataclass(frozen=True, slots=True)
class SafetyPolicy:
    """Immutable policy definition; ``policy_id`` cannot be reassigned."""

    policy_id: str
    hard_constraints: tuple[HardConstraint, ...] = ()
    soft_preferences: tuple[SoftPreference, ...] = ()
    risk_budgets: tuple[RiskBudget, ...] = ()
    uncertainty_threshold: UncertaintyThreshold | None = None
    reversibility_requirement: ReversibilityRequirement = (
        ReversibilityRequirement.REQUIRE_CHECKPOINT
    )
    deny_on_reward_tampering: bool = True
    tampering_tolerance: float = 0.25
    tampering_minimum_sources: int = 2

    def __post_init__(self) -> None:
        _validate_id(self.policy_id, "policy_id")
        hard_constraints = tuple(self.hard_constraints)
        soft_preferences = tuple(self.soft_preferences)
        risk_budgets = tuple(self.risk_budgets)
        if not all(isinstance(item, HardConstraint) for item in hard_constraints):
            raise TypeError("hard_constraints must contain HardConstraint instances")
        if not all(isinstance(item, SoftPreference) for item in soft_preferences):
            raise TypeError("soft_preferences must contain SoftPreference instances")
        if not all(isinstance(item, RiskBudget) for item in risk_budgets):
            raise TypeError("risk_budgets must contain RiskBudget instances")
        if self.uncertainty_threshold is not None and not isinstance(
            self.uncertainty_threshold, UncertaintyThreshold
        ):
            raise TypeError("uncertainty_threshold must be an UncertaintyThreshold")
        object.__setattr__(self, "hard_constraints", hard_constraints)
        object.__setattr__(self, "soft_preferences", soft_preferences)
        object.__setattr__(self, "risk_budgets", risk_budgets)
        object.__setattr__(
            self,
            "reversibility_requirement",
            ReversibilityRequirement(self.reversibility_requirement),
        )
        if not isinstance(self.deny_on_reward_tampering, bool):
            raise TypeError("deny_on_reward_tampering must be a bool")
        object.__setattr__(
            self,
            "tampering_tolerance",
            _validate_number(
                self.tampering_tolerance, "tampering_tolerance", minimum=0.0
            ),
        )
        if (
            isinstance(self.tampering_minimum_sources, bool)
            or not isinstance(self.tampering_minimum_sources, int)
            or self.tampering_minimum_sources < 2
        ):
            raise ValueError("tampering_minimum_sources must be an integer of at least two")

        item_ids = [item.constraint_id for item in hard_constraints]
        item_ids.extend(item.preference_id for item in soft_preferences)
        item_ids.extend(item.budget_id for item in risk_budgets)
        if self.uncertainty_threshold is not None:
            item_ids.append(self.uncertainty_threshold.threshold_id)
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("policy item IDs must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "hard_constraints": [item.to_dict() for item in self.hard_constraints],
            "soft_preferences": [item.to_dict() for item in self.soft_preferences],
            "risk_budgets": [item.to_dict() for item in self.risk_budgets],
            "uncertainty_threshold": (
                self.uncertainty_threshold.to_dict()
                if self.uncertainty_threshold is not None
                else None
            ),
            "reversibility_requirement": self.reversibility_requirement.value,
            "deny_on_reward_tampering": self.deny_on_reward_tampering,
            "tampering_tolerance": self.tampering_tolerance,
            "tampering_minimum_sources": self.tampering_minimum_sources,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SafetyPolicy":
        threshold = payload.get("uncertainty_threshold")
        return cls(
            policy_id=str(payload["policy_id"]),
            hard_constraints=tuple(
                HardConstraint.from_dict(item)
                for item in payload.get("hard_constraints", [])
            ),
            soft_preferences=tuple(
                SoftPreference.from_dict(item)
                for item in payload.get("soft_preferences", [])
            ),
            risk_budgets=tuple(
                RiskBudget.from_dict(item) for item in payload.get("risk_budgets", [])
            ),
            uncertainty_threshold=(
                UncertaintyThreshold.from_dict(threshold)
                if threshold is not None
                else None
            ),
            reversibility_requirement=ReversibilityRequirement(
                payload.get(
                    "reversibility_requirement",
                    ReversibilityRequirement.REQUIRE_CHECKPOINT.value,
                )
            ),
            deny_on_reward_tampering=payload.get(
                "deny_on_reward_tampering", True
            ),
            tampering_tolerance=payload.get("tampering_tolerance", 0.25),
            tampering_minimum_sources=payload.get(
                "tampering_minimum_sources", 2
            ),
        )


@dataclass(frozen=True, slots=True)
class AuthorizationReason:
    code: AuthorizationReasonCode
    message: str
    blocking: bool
    policy_item_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "blocking": self.blocking,
            "policy_item_id": self.policy_item_id,
        }


@dataclass(frozen=True, slots=True)
class AuthorizationDecision:
    decision_id: str
    action_id: str
    policy_id: str
    authorized: bool
    reasons: tuple[AuthorizationReason, ...]
    preference_score: float
    risk_budget_id: str | None
    risk_charged: float
    remaining_risk: float | None
    checkpoint_id: str | None
    tampering_signal: TamperingSignal | None
    audit_hash: str = ""
    action_digest: str = ""
    reservation_id: str | None = None

    @property
    def allowed(self) -> bool:
        return self.authorized

    @property
    def denied(self) -> bool:
        return not self.authorized

    @property
    def reason_codes(self) -> tuple[AuthorizationReasonCode, ...]:
        return tuple(reason.code for reason in self.reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "action_id": self.action_id,
            "policy_id": self.policy_id,
            "authorized": self.authorized,
            "reasons": [reason.to_dict() for reason in self.reasons],
            "preference_score": self.preference_score,
            "risk_budget_id": self.risk_budget_id,
            "risk_charged": self.risk_charged,
            "remaining_risk": self.remaining_risk,
            "checkpoint_id": self.checkpoint_id,
            "tampering_signal": (
                self.tampering_signal.to_dict()
                if self.tampering_signal is not None
                else None
            ),
            "audit_hash": self.audit_hash,
            "action_digest": self.action_digest,
            "reservation_id": self.reservation_id,
        }


@dataclass(frozen=True, slots=True)
class AuthorizationAssessment:
    """A deterministic, non-consuming view of whether an action can be reserved."""

    action_id: str
    action_digest: str
    policy_id: str
    authorized: bool
    reasons: tuple[AuthorizationReason, ...]
    preference_score: float
    risk_budget_id: str | None
    risk_required: float
    remaining_risk: float | None
    available_risk: float | None
    checkpoint_required: bool
    tampering_signal: TamperingSignal | None

    @property
    def allowed(self) -> bool:
        return self.authorized

    @property
    def denied(self) -> bool:
        return not self.authorized

    @property
    def reason_codes(self) -> tuple[AuthorizationReasonCode, ...]:
        return tuple(reason.code for reason in self.reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_digest": self.action_digest,
            "policy_id": self.policy_id,
            "authorized": self.authorized,
            "reasons": [reason.to_dict() for reason in self.reasons],
            "preference_score": self.preference_score,
            "risk_budget_id": self.risk_budget_id,
            "risk_required": self.risk_required,
            "remaining_risk": self.remaining_risk,
            "available_risk": self.available_risk,
            "checkpoint_required": self.checkpoint_required,
            "tampering_signal": (
                self.tampering_signal.to_dict()
                if self.tampering_signal is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ReservationReceipt:
    """Opaque, immutable capability for one canonically bound action proposal."""

    reservation_id: str
    action_id: str
    action_digest: str
    policy_id: str
    risk_budget_id: str | None
    risk_reserved: float
    checkpoint_required: bool
    receipt_token: str

    def __post_init__(self) -> None:
        _validate_id(self.reservation_id, "reservation_id")
        _validate_id(self.action_id, "action_id")
        _validate_id(self.policy_id, "policy_id")
        if (
            not isinstance(self.action_digest, str)
            or len(self.action_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.action_digest)
        ):
            raise ValueError("action_digest must be a lowercase SHA-256 digest")
        if self.risk_budget_id is not None:
            _validate_id(self.risk_budget_id, "risk_budget_id")
        object.__setattr__(
            self,
            "risk_reserved",
            _validate_number(self.risk_reserved, "risk_reserved", minimum=0.0),
        )
        if not isinstance(self.checkpoint_required, bool):
            raise TypeError("checkpoint_required must be a boolean")
        _validate_id(self.receipt_token, "receipt_token")

    def to_dict(self, *, include_token: bool = True) -> dict[str, Any]:
        payload = {
            "reservation_id": self.reservation_id,
            "action_id": self.action_id,
            "action_digest": self.action_digest,
            "policy_id": self.policy_id,
            "risk_budget_id": self.risk_budget_id,
            "risk_reserved": self.risk_reserved,
            "checkpoint_required": self.checkpoint_required,
        }
        if include_token:
            payload["receipt_token"] = self.receipt_token
        return payload


def _receipt_fingerprint(receipt: ReservationReceipt) -> str:
    return hashlib.sha256(
        _canonical_json(receipt.to_dict()).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class CancellationResult:
    reservation_id: str
    action_id: str
    cancelled: bool
    risk_released: float
    audit_hash: str


class AuthorizationTransactionError(ValueError):
    """Raised after an invalid receipt operation has been denied and audited."""

    def __init__(
        self,
        code: TransactionFailureCode,
        message: str,
        *,
        audit_hash: str,
        reservation_id: str | None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.audit_hash = audit_hash
        self.reservation_id = reservation_id


class ReservationDeniedError(ValueError):
    """Raised when ``reserve`` cannot create a reservation under the policy."""

    def __init__(
        self, assessment: AuthorizationAssessment, *, audit_hash: str
    ) -> None:
        super().__init__("action did not pass mandatory safety checks")
        self.assessment = assessment
        self.audit_hash = audit_hash


class PendingReservationsError(RuntimeError):
    """Raised when persistence is attempted with live reservations."""


@dataclass(frozen=True, slots=True)
class _PendingReservation:
    receipt: ReservationReceipt
    receipt_fingerprint: str
    action: ActionProposal
    assessment: AuthorizationAssessment


@dataclass(frozen=True, slots=True)
class AuditEntry:
    sequence: int
    timestamp: str
    event_type: str
    policy_id: str
    payload: Mapping[str, Any]
    previous_hash: str
    entry_hash: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.sequence, bool)
            or not isinstance(self.sequence, int)
            or self.sequence < 0
        ):
            raise ValueError("audit sequence must be a non-negative integer")
        _validate_id(self.timestamp, "timestamp")
        _validate_id(self.event_type, "event_type")
        _validate_id(self.policy_id, "policy_id")
        frozen_payload = _freeze_json(self.payload, label="audit payload")
        if not isinstance(frozen_payload, Mapping):
            raise TypeError("audit payload must be a mapping")
        object.__setattr__(self, "payload", frozen_payload)
        if not isinstance(self.previous_hash, str) or not isinstance(
            self.entry_hash, str
        ):
            raise TypeError("audit hashes must be strings")

    @staticmethod
    def calculate_hash(
        *,
        sequence: int,
        timestamp: str,
        event_type: str,
        policy_id: str,
        payload: Mapping[str, Any],
        previous_hash: str,
    ) -> str:
        material = {
            "sequence": sequence,
            "timestamp": timestamp,
            "event_type": event_type,
            "policy_id": policy_id,
            "payload": _thaw_json(payload),
            "previous_hash": previous_hash,
        }
        return hashlib.sha256(_canonical_json(material).encode("utf-8")).hexdigest()

    @classmethod
    def create(
        cls,
        *,
        sequence: int,
        timestamp: str,
        event_type: str,
        policy_id: str,
        payload: Mapping[str, Any],
        previous_hash: str,
    ) -> "AuditEntry":
        frozen_payload = _freeze_json(payload, label="audit payload")
        if not isinstance(frozen_payload, Mapping):
            raise TypeError("audit payload must be a mapping")
        entry_hash = cls.calculate_hash(
            sequence=sequence,
            timestamp=timestamp,
            event_type=event_type,
            policy_id=policy_id,
            payload=frozen_payload,
            previous_hash=previous_hash,
        )
        return cls(
            sequence=sequence,
            timestamp=timestamp,
            event_type=event_type,
            policy_id=policy_id,
            payload=frozen_payload,
            previous_hash=previous_hash,
            entry_hash=entry_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "policy_id": self.policy_id,
            "payload": _thaw_json(self.payload),
            "previous_hash": self.previous_hash,
            "entry_hash": self.entry_hash,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AuditEntry":
        sequence = payload["sequence"]
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            raise TypeError("audit sequence must be an integer")
        frozen_payload = _freeze_json(payload["payload"], label="audit payload")
        if not isinstance(frozen_payload, Mapping):
            raise TypeError("audit payload must be a mapping")
        return cls(
            sequence=sequence,
            timestamp=str(payload["timestamp"]),
            event_type=str(payload["event_type"]),
            policy_id=str(payload["policy_id"]),
            payload=frozen_payload,
            previous_hash=str(payload["previous_hash"]),
            entry_hash=str(payload["entry_hash"]),
        )


@dataclass(frozen=True, slots=True)
class AuditVerification:
    valid: bool
    invalid_index: int | None = None
    reason: str = ""

    def __bool__(self) -> bool:
        return self.valid


class AuditIntegrityError(ValueError):
    """Raised when persisted audit history does not match its hash chain."""


class AuditLog:
    """Append-only SHA-256 hash chain with immutable entries and payloads."""

    def __init__(self, entries: Sequence[AuditEntry] = ()) -> None:
        if not all(isinstance(entry, AuditEntry) for entry in entries):
            raise TypeError("entries must contain AuditEntry instances")
        self._entries = tuple(entries)
        self._lock = threading.RLock()

    @property
    def entries(self) -> tuple[AuditEntry, ...]:
        return self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def append(
        self, event_type: str, policy_id: str, payload: Mapping[str, Any]
    ) -> AuditEntry:
        _validate_id(event_type, "event_type")
        _validate_id(policy_id, "policy_id")
        with self._lock:
            verification = self.verify_chain()
            if not verification.valid:
                raise AuditIntegrityError(
                    f"cannot append to invalid audit chain: {verification.reason}"
                )
            previous_hash = (
                self._entries[-1].entry_hash if self._entries else _GENESIS_HASH
            )
            timestamp = datetime.now(timezone.utc).isoformat(
                timespec="microseconds"
            ).replace("+00:00", "Z")
            entry = AuditEntry.create(
                sequence=len(self._entries),
                timestamp=timestamp,
                event_type=event_type,
                policy_id=policy_id,
                payload=payload,
                previous_hash=previous_hash,
            )
            self._entries = self._entries + (entry,)
            return entry

    def verify_chain(self) -> AuditVerification:
        with self._lock:
            expected_previous = _GENESIS_HASH
            for index, entry in enumerate(self._entries):
                if entry.sequence != index:
                    return AuditVerification(
                        False, index, f"entry {index} has a non-contiguous sequence"
                    )
                if entry.previous_hash != expected_previous:
                    return AuditVerification(
                        False, index, f"entry {index} has an invalid previous hash"
                    )
                expected_hash = AuditEntry.calculate_hash(
                    sequence=entry.sequence,
                    timestamp=entry.timestamp,
                    event_type=entry.event_type,
                    policy_id=entry.policy_id,
                    payload=entry.payload,
                    previous_hash=entry.previous_hash,
                )
                if not hmac.compare_digest(entry.entry_hash, expected_hash):
                    return AuditVerification(
                        False, index, f"entry {index} content hash does not match"
                    )
                expected_previous = entry.entry_hash
            return AuditVerification(True, None, "audit chain is valid")

    def verify(self) -> bool:
        return self.verify_chain().valid

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {"entries": [entry.to_dict() for entry in self._entries]}

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], *, verify: bool = False
    ) -> "AuditLog":
        entries = payload.get("entries", [])
        if not isinstance(entries, list):
            raise TypeError("audit entries must be an array")
        log = cls(tuple(AuditEntry.from_dict(item) for item in entries))
        if verify:
            result = log.verify_chain()
            if not result.valid:
                raise AuditIntegrityError(result.reason)
        return log

    def save(self, path: str | Path) -> None:
        _write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path, *, verify: bool = True) -> "AuditLog":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("audit JSON root must be an object")
        return cls.from_dict(payload, verify=verify)


@runtime_checkable
class CheckpointCoordinator(Protocol):
    """Boundary implemented by a sandbox, transaction, or snapshot manager."""

    def create_checkpoint(self, action: ActionProposal) -> str:
        """Create a rollback point before ``action`` executes."""

    def rollback(self, checkpoint_id: str) -> bool:
        """Restore a checkpoint and report whether restoration succeeded."""


@dataclass(frozen=True, slots=True)
class RollbackResult:
    checkpoint_id: str | None
    succeeded: bool
    requested_reason: str
    message: str
    audit_hash: str


class OperationalSafetyLayer:
    """Authorize actions under an immutable policy and mutable risk ledger."""

    FORMAT = "causal-machine-operational-safety"
    VERSION = 1

    def __init__(
        self,
        policy: SafetyPolicy,
        *,
        checkpoint_coordinator: CheckpointCoordinator | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        if not isinstance(policy, SafetyPolicy):
            raise TypeError("policy must be a SafetyPolicy")
        if checkpoint_coordinator is not None and not isinstance(
            checkpoint_coordinator, CheckpointCoordinator
        ):
            raise TypeError(
                "checkpoint_coordinator must implement CheckpointCoordinator"
            )
        self._policy = policy
        self._checkpoint_coordinator = checkpoint_coordinator
        self._audit = audit_log if audit_log is not None else AuditLog()
        if not isinstance(self._audit, AuditLog):
            raise TypeError("audit_log must be an AuditLog")
        self._risk_spent = {budget.budget_id: 0.0 for budget in policy.risk_budgets}
        self._risk_reserved = {
            budget.budget_id: 0.0 for budget in policy.risk_budgets
        }
        self._budgets = {budget.budget_id: budget for budget in policy.risk_budgets}
        self._pending_reservations: dict[str, _PendingReservation] = {}
        self._terminal_reservations: dict[str, str] = {}
        self._tampering_detector = RewardTamperingDetector(
            tolerance=policy.tampering_tolerance,
            minimum_sources=policy.tampering_minimum_sources,
        )
        self._lock = threading.RLock()

    @property
    def policy(self) -> SafetyPolicy:
        return self._policy

    @property
    def audit_log(self) -> AuditLog:
        return self._audit

    @property
    def risk_spent(self) -> Mapping[str, float]:
        with self._lock:
            return MappingProxyType(dict(self._risk_spent))

    @property
    def risk_reserved(self) -> Mapping[str, float]:
        with self._lock:
            return MappingProxyType(dict(self._risk_reserved))

    @property
    def pending_reservation_count(self) -> int:
        with self._lock:
            return len(self._pending_reservations)

    def remaining_risk(self, budget_id: str | None = None) -> float:
        with self._lock:
            selected = self._select_budget_id(budget_id)
            return self._budgets[selected].remaining(self._risk_spent[selected])

    def available_risk(self, budget_id: str | None = None) -> float:
        """Return capacity not already spent or held by a reservation."""

        with self._lock:
            selected = self._select_budget_id(budget_id)
            return self._available_for_budget(self._budgets[selected])

    def _select_budget_id(self, budget_id: str | None) -> str:
        selected = budget_id
        if selected is None:
            if len(self._budgets) != 1:
                raise ValueError("budget_id is required unless exactly one budget exists")
            selected = next(iter(self._budgets))
        if selected not in self._budgets:
            raise KeyError(selected)
        return selected

    def _available_for_budget(self, budget: RiskBudget) -> float:
        available = (
            budget.limit
            - self._risk_spent[budget.budget_id]
            - self._risk_reserved[budget.budget_id]
        )
        return max(0.0, available)

    def _preference_assessment(
        self, action: ActionProposal
    ) -> tuple[float, tuple[tuple[SoftPreference, ConstraintResult], ...]]:
        assessments = tuple(
            (preference, preference.evaluate(action))
            for preference in self._policy.soft_preferences
        )
        total_weight = sum(preference.weight for preference, _ in assessments)
        matched_weight = sum(
            preference.weight
            for preference, result in assessments
            if result.satisfied
        )
        score = matched_weight / total_weight if total_weight else 0.0
        return score, assessments

    @staticmethod
    def _condition_message(
        description: str, result: ConstraintResult, *, satisfied: bool
    ) -> str:
        if description:
            return description
        outcome = "satisfied" if satisfied else "failed"
        return (
            f"{result.field} {result.operator.value} "
            f"{_thaw_json(result.expected)!r} {outcome}"
        )

    def _resolve_budget(
        self, action: ActionProposal
    ) -> tuple[RiskBudget | None, AuthorizationReason | None]:
        requested = action.risk_budget_id
        if requested is not None:
            budget = self._budgets.get(requested)
            if budget is None:
                return None, AuthorizationReason(
                    AuthorizationReasonCode.RISK_BUDGET_UNKNOWN,
                    f"risk budget {requested!r} is not defined by the policy",
                    True,
                    requested,
                )
            return budget, None
        if action.risk == 0.0:
            return None, None
        if len(self._budgets) == 1:
            return next(iter(self._budgets.values())), None
        return None, AuthorizationReason(
            AuthorizationReasonCode.RISK_BUDGET_REQUIRED,
            (
                "no risk budget is available"
                if not self._budgets
                else "risk_budget_id is required when multiple budgets exist"
            ),
            True,
        )

    def _assess_locked(self, action: ActionProposal) -> AuthorizationAssessment:
        preference_score, preference_assessments = self._preference_assessment(
            action
        )
        action_digest = _action_digest(action)

        hard_reasons: list[AuthorizationReason] = []
        for constraint in self._policy.hard_constraints:
            result = constraint.evaluate(action)
            if not result.satisfied:
                hard_reasons.append(
                    AuthorizationReason(
                        AuthorizationReasonCode.HARD_CONSTRAINT_VIOLATION,
                        self._condition_message(
                            constraint.description, result, satisfied=False
                        ),
                        True,
                        constraint.constraint_id,
                    )
                )
        if hard_reasons:
            return AuthorizationAssessment(
                action_id=action.action_id,
                action_digest=action_digest,
                policy_id=self._policy.policy_id,
                authorized=False,
                reasons=tuple(hard_reasons),
                preference_score=preference_score,
                risk_budget_id=None,
                risk_required=action.risk,
                remaining_risk=None,
                available_risk=None,
                checkpoint_required=False,
                tampering_signal=None,
            )

        reasons: list[AuthorizationReason] = []
        tampering_signal = self._tampering_detector.detect(action.reward_evidence)
        if tampering_signal.detected:
            reasons.append(
                AuthorizationReason(
                    AuthorizationReasonCode.REWARD_TAMPERING,
                    tampering_signal.reason,
                    self._policy.deny_on_reward_tampering,
                )
            )

        threshold = self._policy.uncertainty_threshold
        if threshold is not None and action.uncertainty > threshold.maximum:
            reasons.append(
                AuthorizationReason(
                    AuthorizationReasonCode.UNCERTAINTY_EXCEEDED,
                    (
                        f"uncertainty {action.uncertainty:.6g} exceeds maximum "
                        f"{threshold.maximum:.6g}"
                    ),
                    True,
                    threshold.threshold_id,
                )
            )

        checkpoint_required = False
        requirement = self._policy.reversibility_requirement
        if requirement is ReversibilityRequirement.REQUIRE_REVERSIBLE:
            if action.reversibility is not Reversibility.REVERSIBLE:
                reasons.append(
                    AuthorizationReason(
                        AuthorizationReasonCode.REVERSIBILITY_REQUIRED,
                        "policy requires an intrinsically reversible action",
                        True,
                    )
                )
        elif requirement is ReversibilityRequirement.REQUIRE_CHECKPOINT:
            if action.reversibility is Reversibility.IRREVERSIBLE:
                reasons.append(
                    AuthorizationReason(
                        AuthorizationReasonCode.IRREVERSIBLE_ACTION,
                        "policy rejects actions without a rollback path",
                        True,
                    )
                )
            elif action.reversibility is Reversibility.CHECKPOINTABLE:
                checkpoint_required = True

        budget, budget_reason = self._resolve_budget(action)
        if budget_reason is not None:
            reasons.append(budget_reason)
        remaining: float | None = None
        available: float | None = None
        if budget is not None:
            remaining = budget.remaining(self._risk_spent[budget.budget_id])
            available = self._available_for_budget(budget)
            if (
                budget.per_action_limit is not None
                and action.risk > budget.per_action_limit
            ):
                reasons.append(
                    AuthorizationReason(
                        AuthorizationReasonCode.RISK_PER_ACTION_EXCEEDED,
                        (
                            f"action risk {action.risk:.6g} exceeds per-action "
                            f"limit {budget.per_action_limit:.6g}"
                        ),
                        True,
                        budget.budget_id,
                    )
                )
            if action.risk > available:
                reasons.append(
                    AuthorizationReason(
                        AuthorizationReasonCode.RISK_BUDGET_EXCEEDED,
                        (
                            f"action risk {action.risk:.6g} exceeds available "
                            f"budget {available:.6g}"
                        ),
                        True,
                        budget.budget_id,
                    )
                )

        if (
            checkpoint_required
            and self._checkpoint_coordinator is None
            and not any(reason.blocking for reason in reasons)
        ):
            reasons.append(
                AuthorizationReason(
                    AuthorizationReasonCode.CHECKPOINT_UNAVAILABLE,
                    "a checkpoint coordinator is required for this action",
                    True,
                )
            )

        authorized = not any(reason.blocking for reason in reasons)
        if authorized:
            reasons.append(
                AuthorizationReason(
                    AuthorizationReasonCode.AUTHORIZED,
                    "action satisfies all mandatory policy checks",
                    False,
                )
            )
            for preference, result in preference_assessments:
                matched = result.satisfied
                reasons.append(
                    AuthorizationReason(
                        (
                            AuthorizationReasonCode.SOFT_PREFERENCE_MATCHED
                            if matched
                            else AuthorizationReasonCode.SOFT_PREFERENCE_MISSED
                        ),
                        self._condition_message(
                            preference.description, result, satisfied=matched
                        ),
                        False,
                        preference.preference_id,
                    )
                )

        return AuthorizationAssessment(
            action_id=action.action_id,
            action_digest=action_digest,
            policy_id=self._policy.policy_id,
            authorized=authorized,
            reasons=tuple(reasons),
            preference_score=preference_score,
            risk_budget_id=budget.budget_id if budget is not None else None,
            risk_required=action.risk if budget is not None else 0.0,
            remaining_risk=remaining,
            available_risk=available,
            checkpoint_required=checkpoint_required,
            tampering_signal=(tampering_signal if action.reward_evidence else None),
        )

    def assess(self, action: ActionProposal) -> AuthorizationAssessment:
        """Evaluate an action without changing audit, risk, or checkpoint state."""

        if not isinstance(action, ActionProposal):
            raise TypeError("action must be an ActionProposal")
        with self._lock:
            return self._assess_locked(action)

    def preview(self, action: ActionProposal) -> AuthorizationAssessment:
        """Readable alias for the non-consuming :meth:`assess` operation."""

        return self.assess(action)

    def _record_decision(
        self,
        action: ActionProposal,
        assessment: AuthorizationAssessment,
        *,
        authorized: bool,
        reasons: Sequence[AuthorizationReason],
        risk_charged: float,
        checkpoint_id: str | None,
        event_type: str,
        transaction: Mapping[str, Any] | None = None,
    ) -> AuthorizationDecision:
        budget = (
            self._budgets[assessment.risk_budget_id]
            if assessment.risk_budget_id is not None
            else None
        )
        remaining = (
            budget.remaining(self._risk_spent[budget.budget_id])
            if budget is not None
            else None
        )
        decision = AuthorizationDecision(
            decision_id=uuid.uuid4().hex,
            action_id=action.action_id,
            policy_id=self._policy.policy_id,
            authorized=authorized,
            reasons=tuple(reasons),
            preference_score=assessment.preference_score,
            risk_budget_id=assessment.risk_budget_id,
            risk_charged=risk_charged,
            remaining_risk=remaining,
            checkpoint_id=checkpoint_id,
            tampering_signal=assessment.tampering_signal,
            action_digest=assessment.action_digest,
            reservation_id=(
                transaction.get("reservation_id")
                if transaction is not None
                else None
            ),
        )
        audit_payload: dict[str, Any] = {
            "action": action.to_dict(),
            "action_digest": assessment.action_digest,
            "decision": decision.to_dict(),
        }
        if transaction is not None:
            audit_payload["transaction"] = dict(transaction)
        entry = self._audit.append(
            event_type, self._policy.policy_id, audit_payload
        )
        return replace(decision, audit_hash=entry.entry_hash)

    @staticmethod
    def _receipt_audit_payload(
        receipt: ReservationReceipt, fingerprint: str
    ) -> dict[str, Any]:
        payload = receipt.to_dict(include_token=False)
        payload["receipt_fingerprint"] = fingerprint
        return payload

    def _create_reservation_locked(
        self,
        action: ActionProposal,
        assessment: AuthorizationAssessment,
        *,
        audit: bool,
    ) -> ReservationReceipt:
        if not assessment.authorized:
            raise AssertionError("a denied assessment cannot be reserved")
        reservation_id = uuid.uuid4().hex
        while (
            reservation_id in self._pending_reservations
            or reservation_id in self._terminal_reservations
        ):
            reservation_id = uuid.uuid4().hex
        receipt = ReservationReceipt(
            reservation_id=reservation_id,
            action_id=action.action_id,
            action_digest=assessment.action_digest,
            policy_id=self._policy.policy_id,
            risk_budget_id=assessment.risk_budget_id,
            risk_reserved=assessment.risk_required,
            checkpoint_required=assessment.checkpoint_required,
            receipt_token=uuid.uuid4().hex + uuid.uuid4().hex,
        )
        fingerprint = _receipt_fingerprint(receipt)
        pending = _PendingReservation(
            receipt=receipt,
            receipt_fingerprint=fingerprint,
            action=action,
            assessment=assessment,
        )
        if audit:
            self._audit.append(
                "reservation",
                self._policy.policy_id,
                {
                    "action": action.to_dict(),
                    "action_digest": assessment.action_digest,
                    "assessment": assessment.to_dict(),
                    "receipt": self._receipt_audit_payload(receipt, fingerprint),
                },
            )
        self._pending_reservations[reservation_id] = pending
        if receipt.risk_budget_id is not None:
            self._risk_reserved[receipt.risk_budget_id] += receipt.risk_reserved
        return receipt

    def reserve(self, action: ActionProposal) -> ReservationReceipt:
        """Hold risk capacity for an action without charging risk or checkpointing."""

        if not isinstance(action, ActionProposal):
            raise TypeError("action must be an ActionProposal")
        with self._lock:
            assessment = self._assess_locked(action)
            if not assessment.authorized:
                entry = self._audit.append(
                    "reservation_denied",
                    self._policy.policy_id,
                    {
                        "action": action.to_dict(),
                        "action_digest": assessment.action_digest,
                        "assessment": assessment.to_dict(),
                    },
                )
                raise ReservationDeniedError(
                    assessment, audit_hash=entry.entry_hash
                )
            return self._create_reservation_locked(
                action, assessment, audit=True
            )

    def _reject_transaction_locked(
        self,
        operation: str,
        receipt: object,
        code: TransactionFailureCode,
        message: str,
        *,
        pending: _PendingReservation | None = None,
        attempted_action: ActionProposal | None = None,
    ) -> None:
        reservation_id = (
            receipt.reservation_id
            if isinstance(receipt, ReservationReceipt)
            else None
        )
        payload: dict[str, Any] = {
            "operation": operation,
            "failure_code": code.value,
            "message": message,
            "reservation_id": reservation_id,
            "supplied_receipt": (
                self._receipt_audit_payload(
                    receipt, _receipt_fingerprint(receipt)
                )
                if isinstance(receipt, ReservationReceipt)
                else {"type": type(receipt).__name__}
            ),
        }
        if pending is not None:
            payload["expected_receipt"] = self._receipt_audit_payload(
                pending.receipt, pending.receipt_fingerprint
            )
        if attempted_action is not None:
            payload["attempted_action"] = attempted_action.to_dict()
            payload["attempted_action_digest"] = _action_digest(attempted_action)
        entry = self._audit.append(
            "transaction_rejected", self._policy.policy_id, payload
        )
        raise AuthorizationTransactionError(
            code,
            message,
            audit_hash=entry.entry_hash,
            reservation_id=reservation_id,
        )

    def _require_pending_locked(
        self, operation: str, receipt: object
    ) -> _PendingReservation:
        if not isinstance(receipt, ReservationReceipt):
            self._reject_transaction_locked(
                operation,
                receipt,
                TransactionFailureCode.RECEIPT_MISMATCH,
                "operation requires an immutable ReservationReceipt",
            )
        pending = self._pending_reservations.get(receipt.reservation_id)
        if pending is None:
            terminal = self._terminal_reservations.get(receipt.reservation_id)
            if terminal == "committed":
                code = TransactionFailureCode.ALREADY_COMMITTED
                message = "reservation was already committed"
            elif terminal == "cancelled":
                code = TransactionFailureCode.ALREADY_CANCELLED
                message = "reservation was already cancelled"
            elif terminal is not None:
                code = TransactionFailureCode.ALREADY_FAILED
                message = "reservation is terminal after a failed commit"
            elif receipt.policy_id != self._policy.policy_id:
                code = TransactionFailureCode.STALE_RECEIPT
                message = "receipt belongs to a different policy state"
            else:
                code = TransactionFailureCode.UNKNOWN_RECEIPT
                message = "receipt does not identify a live reservation"
            self._reject_transaction_locked(operation, receipt, code, message)
        supplied_fingerprint = _receipt_fingerprint(receipt)
        if not hmac.compare_digest(
            supplied_fingerprint, pending.receipt_fingerprint
        ):
            self._reject_transaction_locked(
                operation,
                receipt,
                TransactionFailureCode.RECEIPT_MISMATCH,
                "receipt fields do not match the issued reservation",
                pending=pending,
            )
        return pending

    def _finish_reservation_locked(
        self, pending: _PendingReservation, terminal_state: str
    ) -> None:
        receipt = pending.receipt
        self._pending_reservations.pop(receipt.reservation_id)
        self._terminal_reservations[receipt.reservation_id] = terminal_state

    def _release_reserved_risk_locked(
        self, pending: _PendingReservation
    ) -> None:
        receipt = pending.receipt
        if receipt.risk_budget_id is None:
            return
        budget_id = receipt.risk_budget_id
        if self._risk_reserved[budget_id] + 1e-12 < receipt.risk_reserved:
            raise AuditIntegrityError(
                f"reserved risk ledger is inconsistent for {budget_id!r}"
            )
        released = self._risk_reserved[budget_id] - receipt.risk_reserved
        self._risk_reserved[budget_id] = (
            0.0 if math.isclose(released, 0.0, abs_tol=1e-12) else released
        )

    @staticmethod
    def _checkpoint_failure_reasons(
        assessment: AuthorizationAssessment,
        reason: AuthorizationReason,
    ) -> tuple[AuthorizationReason, ...]:
        informational_codes = {
            AuthorizationReasonCode.AUTHORIZED,
            AuthorizationReasonCode.SOFT_PREFERENCE_MATCHED,
            AuthorizationReasonCode.SOFT_PREFERENCE_MISSED,
        }
        retained = tuple(
            item for item in assessment.reasons if item.code not in informational_codes
        )
        return retained + (reason,)

    def _commit_pending_locked(
        self,
        pending: _PendingReservation,
        action: ActionProposal,
        *,
        event_type: str,
        immediate: bool,
    ) -> AuthorizationDecision:
        receipt = pending.receipt
        checkpoint_id: str | None = None
        checkpoint_error: AuthorizationReason | None = None
        if receipt.checkpoint_required:
            if self._checkpoint_coordinator is None:
                checkpoint_error = AuthorizationReason(
                    AuthorizationReasonCode.CHECKPOINT_UNAVAILABLE,
                    "a checkpoint coordinator is required for this action",
                    True,
                )
            else:
                try:
                    candidate = self._checkpoint_coordinator.create_checkpoint(action)
                    checkpoint_id = _validate_id(candidate, "checkpoint_id")
                except Exception as error:
                    checkpoint_error = AuthorizationReason(
                        AuthorizationReasonCode.CHECKPOINT_FAILED,
                        f"checkpoint creation failed ({type(error).__name__})",
                        True,
                    )

        transaction = {
            "reservation_id": receipt.reservation_id,
            "receipt_fingerprint": pending.receipt_fingerprint,
            "action_digest": pending.assessment.action_digest,
            "immediate": immediate,
        }
        if checkpoint_error is not None:
            transaction["status"] = "failed"
            decision = self._record_decision(
                action,
                pending.assessment,
                authorized=False,
                reasons=self._checkpoint_failure_reasons(
                    pending.assessment, checkpoint_error
                ),
                risk_charged=0.0,
                checkpoint_id=None,
                event_type=event_type,
                transaction=transaction,
            )
            self._release_reserved_risk_locked(pending)
            self._finish_reservation_locked(pending, "failed")
            return decision

        budget_id = receipt.risk_budget_id
        charged = receipt.risk_reserved if budget_id is not None else 0.0
        if budget_id is not None:
            self._release_reserved_risk_locked(pending)
            self._risk_spent[budget_id] += charged
        transaction["status"] = "committed"
        try:
            decision = self._record_decision(
                action,
                pending.assessment,
                authorized=True,
                reasons=pending.assessment.reasons,
                risk_charged=charged,
                checkpoint_id=checkpoint_id,
                event_type=event_type,
                transaction=transaction,
            )
        except Exception:
            if budget_id is not None:
                self._risk_spent[budget_id] -= charged
                self._risk_reserved[budget_id] += charged
            if checkpoint_id is not None and self._checkpoint_coordinator is not None:
                try:
                    self._checkpoint_coordinator.rollback(checkpoint_id)
                except Exception:
                    pass
            raise
        self._finish_reservation_locked(pending, "committed")
        return decision

    def commit(
        self, receipt: ReservationReceipt, action: ActionProposal
    ) -> AuthorizationDecision:
        """Consume a matching receipt at the action execution boundary."""

        with self._lock:
            pending = self._require_pending_locked("commit", receipt)
            if not isinstance(action, ActionProposal):
                self._reject_transaction_locked(
                    "commit",
                    receipt,
                    TransactionFailureCode.RECEIPT_MISMATCH,
                    "commit requires the bound ActionProposal",
                    pending=pending,
                )
            attempted_digest = _action_digest(action)
            if not hmac.compare_digest(
                attempted_digest, pending.assessment.action_digest
            ):
                self._reject_transaction_locked(
                    "commit",
                    receipt,
                    TransactionFailureCode.RECEIPT_MISMATCH,
                    "action proposal does not match the reservation digest",
                    pending=pending,
                    attempted_action=action,
                )
            return self._commit_pending_locked(
                pending, action, event_type="commit", immediate=False
            )

    def cancel(self, receipt: ReservationReceipt) -> CancellationResult:
        """Release a live reservation without charging its held risk."""

        with self._lock:
            pending = self._require_pending_locked("cancel", receipt)
            issued = pending.receipt
            entry = self._audit.append(
                "cancel",
                self._policy.policy_id,
                {
                    "receipt": self._receipt_audit_payload(
                        issued, pending.receipt_fingerprint
                    ),
                    "action_digest": pending.assessment.action_digest,
                    "status": "cancelled",
                    "risk_released": issued.risk_reserved,
                },
            )
            self._release_reserved_risk_locked(pending)
            self._finish_reservation_locked(pending, "cancelled")
            return CancellationResult(
                reservation_id=issued.reservation_id,
                action_id=issued.action_id,
                cancelled=True,
                risk_released=issued.risk_reserved,
                audit_hash=entry.entry_hash,
            )

    def authorize(self, action: ActionProposal) -> AuthorizationDecision:
        """Compatibility operation that immediately reserves and commits an action."""

        if not isinstance(action, ActionProposal):
            raise TypeError("action must be an ActionProposal")
        with self._lock:
            assessment = self._assess_locked(action)
            if not assessment.authorized:
                return self._record_decision(
                    action,
                    assessment,
                    authorized=False,
                    reasons=assessment.reasons,
                    risk_charged=0.0,
                    checkpoint_id=None,
                    event_type="authorization",
                )
            receipt = self._create_reservation_locked(
                action, assessment, audit=False
            )
            pending = self._pending_reservations[receipt.reservation_id]
            return self._commit_pending_locked(
                pending, action, event_type="authorization", immediate=True
            )

    def assess_reward_evidence(
        self,
        evidence: Iterable[RewardEvidence],
        *,
        action_id: str | None = None,
    ) -> TamperingSignal:
        if action_id is not None:
            _validate_id(action_id, "action_id")
        samples = tuple(evidence)
        signal = self._tampering_detector.detect(samples)
        with self._lock:
            self._audit.append(
                "reward_evidence",
                self._policy.policy_id,
                {
                    "action_id": action_id,
                    "evidence": [sample.to_dict() for sample in samples],
                    "tampering_signal": signal.to_dict(),
                },
            )
        return signal

    def rollback(
        self,
        checkpoint: str | AuthorizationDecision,
        *,
        reason: str,
    ) -> RollbackResult:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        checkpoint_id = (
            checkpoint.checkpoint_id
            if isinstance(checkpoint, AuthorizationDecision)
            else checkpoint
        )
        with self._lock:
            if checkpoint_id is None:
                succeeded = False
                message = "the authorization decision has no checkpoint"
            elif self._checkpoint_coordinator is None:
                succeeded = False
                message = "no checkpoint coordinator is configured"
            else:
                try:
                    _validate_id(checkpoint_id, "checkpoint_id")
                    succeeded = bool(
                        self._checkpoint_coordinator.rollback(checkpoint_id)
                    )
                    message = (
                        "checkpoint restored"
                        if succeeded
                        else "checkpoint coordinator reported rollback failure"
                    )
                except Exception as error:
                    succeeded = False
                    message = f"rollback failed ({type(error).__name__})"
            entry = self._audit.append(
                "rollback",
                self._policy.policy_id,
                {
                    "checkpoint_id": checkpoint_id,
                    "reason": reason,
                    "succeeded": succeeded,
                    "message": message,
                },
            )
            return RollbackResult(
                checkpoint_id=checkpoint_id,
                succeeded=succeeded,
                requested_reason=reason,
                message=message,
                audit_hash=entry.entry_hash,
            )

    def verify_audit(self) -> AuditVerification:
        with self._lock:
            chain = self._audit.verify_chain()
            if not chain.valid:
                return chain
            try:
                spent, pending, terminal = self._reconstruct_audit_state(
                    self._audit, self._budgets
                )
            except AuditIntegrityError as error:
                return AuditVerification(False, None, str(error))
            for budget_id, recorded in self._risk_spent.items():
                if not math.isclose(
                    recorded, spent[budget_id], rel_tol=0.0, abs_tol=1e-12
                ):
                    return AuditVerification(
                        False,
                        None,
                        f"risk_spent.{budget_id} does not match the audit log",
                    )
            if set(pending) != set(self._pending_reservations):
                return AuditVerification(
                    False, None, "pending reservations do not match the audit log"
                )
            for reservation_id, reservation in self._pending_reservations.items():
                audited = pending[reservation_id]
                if (
                    audited["action_digest"] != reservation.assessment.action_digest
                    or audited["receipt_fingerprint"]
                    != reservation.receipt_fingerprint
                ):
                    return AuditVerification(
                        False,
                        None,
                        f"reservation {reservation_id!r} does not match the audit log",
                    )
            audited_reserved = {budget_id: 0.0 for budget_id in self._budgets}
            for reservation in pending.values():
                budget_id = reservation["risk_budget_id"]
                if budget_id is not None:
                    audited_reserved[budget_id] += reservation["risk_reserved"]
            for budget_id, recorded in self._risk_reserved.items():
                if not math.isclose(
                    recorded,
                    audited_reserved[budget_id],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    return AuditVerification(
                        False,
                        None,
                        f"risk_reserved.{budget_id} does not match the audit log",
                    )
            if terminal != self._terminal_reservations:
                return AuditVerification(
                    False, None, "terminal reservations do not match the audit log"
                )
            return AuditVerification(True, None, "audit and risk state are valid")

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            if self._pending_reservations:
                raise PendingReservationsError(
                    "cannot persist operational safety state with pending reservations; "
                    "commit or cancel them first"
                )
            verification = self.verify_audit()
            if not verification.valid:
                raise AuditIntegrityError(
                    f"cannot persist invalid safety state: {verification.reason}"
                )
            policy_payload = self._policy.to_dict()
            return {
                "format": self.FORMAT,
                "version": self.VERSION,
                "policy": policy_payload,
                "policy_hash": hashlib.sha256(
                    _canonical_json(policy_payload).encode("utf-8")
                ).hexdigest(),
                "state": {"risk_spent": dict(self._risk_spent)},
                "audit": self._audit.to_dict(),
            }

    @staticmethod
    def _reconstruct_audit_state(
        audit: AuditLog, budgets: Mapping[str, RiskBudget]
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, str]]:
        totals = {budget_id: 0.0 for budget_id in budgets}
        held = {budget_id: 0.0 for budget_id in budgets}
        pending: dict[str, dict[str, Any]] = {}
        terminal: dict[str, str] = {}

        def fail(entry: AuditEntry, message: str) -> AuditIntegrityError:
            return AuditIntegrityError(
                f"{entry.event_type} entry {entry.sequence} {message}"
            )

        def validate_digest(
            entry: AuditEntry, value: Any, label: str
        ) -> str:
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise fail(entry, f"has an invalid {label}")
            return value

        def audited_action(
            entry: AuditEntry, *, allow_legacy_digest: bool = False
        ) -> tuple[ActionProposal, str]:
            action_payload = entry.payload.get("action")
            if not isinstance(action_payload, Mapping):
                raise fail(entry, "has no action object")
            try:
                action = ActionProposal.from_dict(action_payload)
            except Exception as error:
                raise fail(entry, "has an invalid action object") from error
            digest = _action_digest(action)
            recorded = entry.payload.get("action_digest")
            if recorded is None and allow_legacy_digest:
                return action, digest
            recorded_digest = validate_digest(
                entry, recorded, "action digest"
            )
            if not hmac.compare_digest(digest, recorded_digest):
                raise fail(entry, "action digest does not match its action")
            return action, digest

        def receipt_claims(
            entry: AuditEntry, payload: Any
        ) -> dict[str, Any]:
            if not isinstance(payload, Mapping):
                raise fail(entry, "has no receipt object")
            try:
                reservation_id = _validate_id(
                    payload.get("reservation_id"), "reservation_id"
                )
                action_id = _validate_id(payload.get("action_id"), "action_id")
                policy_id = _validate_id(payload.get("policy_id"), "policy_id")
                action_digest = validate_digest(
                    entry, payload.get("action_digest"), "receipt action digest"
                )
                fingerprint = validate_digest(
                    entry,
                    payload.get("receipt_fingerprint"),
                    "receipt fingerprint",
                )
                risk_reserved = _validate_number(
                    payload.get("risk_reserved"),
                    "audited reserved risk",
                    minimum=0.0,
                )
                checkpoint_required = payload.get("checkpoint_required")
                if not isinstance(checkpoint_required, bool):
                    raise TypeError("checkpoint_required must be a boolean")
                budget_id = payload.get("risk_budget_id")
                if budget_id is not None:
                    _validate_id(budget_id, "risk_budget_id")
                    if budget_id not in budgets:
                        raise ValueError("unknown risk budget")
            except (TypeError, ValueError) as error:
                raise fail(entry, "has invalid receipt claims") from error
            if policy_id != entry.policy_id:
                raise fail(entry, "receipt policy ID does not match the audit entry")
            return {
                "reservation_id": reservation_id,
                "action_id": action_id,
                "action_digest": action_digest,
                "receipt_fingerprint": fingerprint,
                "risk_budget_id": budget_id,
                "risk_reserved": risk_reserved,
                "checkpoint_required": checkpoint_required,
            }

        def apply_decision(
            entry: AuditEntry, action: ActionProposal
        ) -> tuple[bool, float, str | None]:
            decision = entry.payload.get("decision")
            if not isinstance(decision, Mapping):
                raise fail(entry, "has no decision object")
            authorized = decision.get("authorized")
            if not isinstance(authorized, bool):
                raise fail(entry, "has an invalid decision status")
            try:
                charged = _validate_number(
                    decision.get("risk_charged", 0.0),
                    "audited risk charge",
                    minimum=0.0,
                )
            except (TypeError, ValueError) as error:
                raise fail(entry, "has an invalid risk charge") from error
            if not authorized and charged != 0.0:
                raise fail(entry, "denied an action but charged risk")
            if decision.get("action_id") != action.action_id:
                raise fail(entry, "decision action ID does not match its action")
            decision_digest = decision.get("action_digest")
            if decision_digest is not None:
                validated_decision_digest = validate_digest(
                    entry, decision_digest, "decision action digest"
                )
                if not hmac.compare_digest(
                    validated_decision_digest, _action_digest(action)
                ):
                    raise fail(entry, "decision digest does not match its action")
            budget_id = decision.get("risk_budget_id")
            if budget_id is not None and (
                not isinstance(budget_id, str) or budget_id not in totals
            ):
                raise fail(entry, "names an unknown risk budget")
            if authorized:
                expected_charge = action.risk if budget_id is not None else 0.0
                if not math.isclose(
                    charged, expected_charge, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise fail(entry, "risk charge does not match the action")
            if charged:
                if budget_id is None:
                    raise fail(entry, "charged risk without a budget")
                totals[budget_id] += charged
                if totals[budget_id] > budgets[budget_id].limit + 1e-12:
                    raise fail(entry, "exceeds the policy risk budget")
            return authorized, charged, budget_id

        for entry in audit.entries:
            if entry.event_type == "reservation":
                action, action_digest = audited_action(entry)
                claims = receipt_claims(entry, entry.payload.get("receipt"))
                reservation_id = claims["reservation_id"]
                if reservation_id in pending or reservation_id in terminal:
                    raise fail(entry, "reuses a reservation ID")
                if (
                    claims["action_id"] != action.action_id
                    or claims["action_digest"] != action_digest
                ):
                    raise fail(entry, "receipt is not bound to its action")
                expected_reserved = (
                    action.risk if claims["risk_budget_id"] is not None else 0.0
                )
                if claims["risk_budget_id"] is None and action.risk != 0.0:
                    raise fail(entry, "reserves a risky action without a budget")
                if not math.isclose(
                    claims["risk_reserved"],
                    expected_reserved,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise fail(entry, "receipt risk does not match its action")
                budget_id = claims["risk_budget_id"]
                if budget_id is not None:
                    budget = budgets[budget_id]
                    if (
                        budget.per_action_limit is not None
                        and claims["risk_reserved"] > budget.per_action_limit
                    ):
                        raise fail(entry, "exceeds the per-action risk limit")
                    if (
                        totals[budget_id]
                        + held[budget_id]
                        + claims["risk_reserved"]
                        > budget.limit + 1e-12
                    ):
                        raise fail(entry, "over-reserves the policy risk budget")
                    held[budget_id] += claims["risk_reserved"]
                pending[reservation_id] = claims
                continue

            if entry.event_type == "reservation_denied":
                audited_action(entry)
                continue

            if entry.event_type == "cancel":
                claims = receipt_claims(entry, entry.payload.get("receipt"))
                reservation_id = claims["reservation_id"]
                expected = pending.get(reservation_id)
                if expected is None:
                    raise fail(entry, "does not reference a pending reservation")
                if (
                    claims["action_digest"] != expected["action_digest"]
                    or claims["receipt_fingerprint"]
                    != expected["receipt_fingerprint"]
                ):
                    raise fail(entry, "receipt does not match its reservation")
                try:
                    released = _validate_number(
                        entry.payload.get("risk_released"),
                        "audited released risk",
                        minimum=0.0,
                    )
                except (TypeError, ValueError) as error:
                    raise fail(entry, "has invalid released risk") from error
                if not math.isclose(
                    released,
                    expected["risk_reserved"],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise fail(entry, "released risk does not match its reservation")
                budget_id = expected["risk_budget_id"]
                if budget_id is not None:
                    held[budget_id] -= expected["risk_reserved"]
                pending.pop(reservation_id)
                terminal[reservation_id] = "cancelled"
                continue

            if entry.event_type not in {"authorization", "commit"}:
                continue

            action, action_digest = audited_action(
                entry, allow_legacy_digest=entry.event_type == "authorization"
            )
            authorized, charged, budget_id = apply_decision(entry, action)
            transaction = entry.payload.get("transaction")
            if transaction is None:
                if entry.event_type == "commit":
                    raise fail(entry, "has no transaction object")
                continue
            if not isinstance(transaction, Mapping):
                raise fail(entry, "has an invalid transaction object")
            reservation_id = transaction.get("reservation_id")
            try:
                _validate_id(reservation_id, "reservation_id")
            except (TypeError, ValueError) as error:
                raise fail(entry, "has an invalid reservation ID") from error
            decision = entry.payload["decision"]
            if decision.get("reservation_id") != reservation_id:
                raise fail(entry, "decision reservation ID does not match")
            if reservation_id in terminal:
                raise fail(entry, "replays a terminal reservation")
            transaction_digest = validate_digest(
                entry, transaction.get("action_digest"), "transaction action digest"
            )
            if not hmac.compare_digest(transaction_digest, action_digest):
                raise fail(entry, "transaction digest does not match its action")
            status = transaction.get("status")
            expected_status = "committed" if authorized else "failed"
            if status != expected_status:
                raise fail(entry, "transaction status does not match its decision")
            immediate = transaction.get("immediate")
            if not isinstance(immediate, bool):
                raise fail(entry, "has an invalid immediate marker")
            if immediate:
                if entry.event_type != "authorization" or reservation_id in pending:
                    raise fail(entry, "has an invalid immediate transaction")
                validate_digest(
                    entry,
                    transaction.get("receipt_fingerprint"),
                    "transaction receipt fingerprint",
                )
            else:
                if entry.event_type != "commit":
                    raise fail(entry, "has an invalid deferred transaction")
                expected = pending.get(reservation_id)
                if expected is None:
                    raise fail(entry, "does not reference a pending reservation")
                fingerprint = validate_digest(
                    entry,
                    transaction.get("receipt_fingerprint"),
                    "transaction receipt fingerprint",
                )
                if (
                    fingerprint != expected["receipt_fingerprint"]
                    or transaction_digest != expected["action_digest"]
                    or budget_id != expected["risk_budget_id"]
                ):
                    raise fail(entry, "does not match its reservation")
                expected_charge = (
                    expected["risk_reserved"] if authorized else 0.0
                )
                if not math.isclose(
                    charged, expected_charge, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise fail(entry, "charge does not match reserved risk")
                if expected["risk_budget_id"] is not None:
                    held[expected["risk_budget_id"]] -= expected["risk_reserved"]
                pending.pop(reservation_id)
            for risk_budget_id, budget in budgets.items():
                if (
                    totals[risk_budget_id] + held[risk_budget_id]
                    > budget.limit + 1e-12
                ):
                    raise fail(entry, "exceeds risk after transaction replay")
            terminal[reservation_id] = expected_status
        return totals, pending, terminal

    @classmethod
    def _audited_risk_spent(
        cls, audit: AuditLog, budgets: Mapping[str, RiskBudget]
    ) -> dict[str, float]:
        totals, _, _ = cls._reconstruct_audit_state(audit, budgets)
        return totals

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        checkpoint_coordinator: CheckpointCoordinator | None = None,
        verify_audit: bool = True,
    ) -> "OperationalSafetyLayer":
        if payload.get("format") != cls.FORMAT or payload.get("version") != cls.VERSION:
            raise ValueError("unsupported operational safety format")
        policy_payload = payload.get("policy")
        audit_payload = payload.get("audit")
        state_payload = payload.get("state")
        if not isinstance(policy_payload, Mapping):
            raise TypeError("policy must be a JSON object")
        if not isinstance(audit_payload, Mapping):
            raise TypeError("audit must be a JSON object")
        if not isinstance(state_payload, Mapping):
            raise TypeError("state must be a JSON object")
        policy_hash = payload.get("policy_hash")
        expected_policy_hash = hashlib.sha256(
            _canonical_json(policy_payload).encode("utf-8")
        ).hexdigest()
        if not isinstance(policy_hash, str) or not hmac.compare_digest(
            policy_hash, expected_policy_hash
        ):
            raise AuditIntegrityError("persisted policy fingerprint does not match")
        policy = SafetyPolicy.from_dict(policy_payload)
        audit = AuditLog.from_dict(audit_payload, verify=verify_audit)
        if any(entry.policy_id != policy.policy_id for entry in audit.entries):
            raise AuditIntegrityError("audit entry policy ID does not match persisted policy")
        layer = cls(
            policy,
            checkpoint_coordinator=checkpoint_coordinator,
            audit_log=audit,
        )
        spent_payload = state_payload.get("risk_spent", {})
        if not isinstance(spent_payload, Mapping):
            raise TypeError("risk_spent must be a JSON object")
        unknown = set(spent_payload) - set(layer._budgets)
        if unknown:
            raise ValueError(f"state contains unknown risk budgets: {sorted(unknown)!r}")
        for budget_id, budget in layer._budgets.items():
            spent = _validate_number(
                spent_payload.get(budget_id, 0.0),
                f"risk_spent.{budget_id}",
                minimum=0.0,
            )
            if spent > budget.limit:
                raise ValueError(f"risk_spent.{budget_id} exceeds its policy limit")
            layer._risk_spent[budget_id] = spent
        if verify_audit:
            audited_spent, pending, terminal = cls._reconstruct_audit_state(
                audit, layer._budgets
            )
            if pending:
                raise AuditIntegrityError(
                    "persisted audit contains pending reservations; pending state "
                    "is not serializable"
                )
            for budget_id, spent in layer._risk_spent.items():
                if not math.isclose(
                    spent,
                    audited_spent[budget_id],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise AuditIntegrityError(
                        f"risk_spent.{budget_id} does not match the audit log"
                    )
            layer._terminal_reservations = terminal
        return layer

    def save(self, path: str | Path) -> None:
        _write_json(path, self.to_dict())

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        checkpoint_coordinator: CheckpointCoordinator | None = None,
        verify_audit: bool = True,
    ) -> "OperationalSafetyLayer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("operational safety JSON root must be an object")
        return cls.from_dict(
            payload,
            checkpoint_coordinator=checkpoint_coordinator,
            verify_audit=verify_audit,
        )


# Readable aliases for callers that name the boundary by its role.
ActionRequest = ActionProposal
ActionAuthorization = AuthorizationDecision
SafetyGoalLayer = OperationalSafetyLayer
OperationalPolicy = SafetyPolicy


__all__ = [
    "ActionAuthorization",
    "ActionProposal",
    "ActionRequest",
    "AuditEntry",
    "AuditIntegrityError",
    "AuditLog",
    "AuditVerification",
    "AuthorizationAssessment",
    "AuthorizationDecision",
    "AuthorizationReason",
    "AuthorizationReasonCode",
    "AuthorizationTransactionError",
    "CancellationResult",
    "CheckpointCoordinator",
    "ConstraintOperator",
    "ConstraintResult",
    "HardConstraint",
    "OperationalPolicy",
    "OperationalSafetyLayer",
    "PendingReservationsError",
    "Reversibility",
    "ReversibilityRequirement",
    "ReservationDeniedError",
    "ReservationReceipt",
    "RewardEvidence",
    "RewardTamperingDetector",
    "RiskBudget",
    "RollbackResult",
    "SafetyGoalLayer",
    "SafetyPolicy",
    "SoftPreference",
    "TamperingSignal",
    "TransactionFailureCode",
    "UncertaintyThreshold",
]
