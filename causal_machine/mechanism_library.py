"""Durable, content-addressed storage for verified causal mechanisms.

The library deliberately keeps mechanism snapshots immutable.  Every change to
evidence, confidence, or theory content appends a revision, which makes rollback
and audit operations deterministic and preserves the identities of old records.
Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar


SCHEMA_NAME = "causal-machine.mechanism-library"
SCHEMA_VERSION = 1
_UNSET = object()
_MISSING = object()


class MechanismLibraryError(ValueError):
    """Base class for mechanism-library validation errors."""


class IntegrityError(MechanismLibraryError):
    """Raised when persisted identities or history links fail verification."""


class SchemaVersionError(MechanismLibraryError):
    """Raised when JSON uses an unsupported schema version."""


class DependencyError(MechanismLibraryError):
    """Raised for missing or cyclic mechanism dependencies."""


class CompositionError(MechanismLibraryError):
    """Raised when mechanisms cannot form a valid composition."""


class MechanismConflictError(MechanismLibraryError):
    """Raised when an identity is reused for different immutable content."""


def _require_text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    return normalized


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class FrozenMap(Mapping[str, Any]):
    """Small recursively immutable mapping used inside frozen records."""

    _entries: tuple[tuple[str, Any], ...] = field(default_factory=tuple, repr=False)

    def __post_init__(self) -> None:
        keys: set[str] = set()
        normalized: list[tuple[str, Any]] = []
        for key, value in self._entries:
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            if key in keys:
                raise ValueError(f"duplicate mapping key: {key!r}")
            keys.add(key)
            normalized.append((key, _freeze_json(value, "mapping value")))
        normalized.sort(key=lambda item: item[0])
        object.__setattr__(self, "_entries", tuple(normalized))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None = None) -> FrozenMap:
        if value is None:
            return cls()
        if isinstance(value, FrozenMap):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("value must be a mapping")
        return cls(tuple(value.items()))

    def __getitem__(self, key: str) -> Any:
        for candidate, value in self._entries:
            if candidate == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __hash__(self) -> int:
        return hash(self._entries)

    def to_dict(self) -> dict[str, Any]:
        return {key: _thaw_json(value) for key, value in self._entries}


def _freeze_json(value: Any, name: str = "value") -> Any:
    if isinstance(value, FrozenMap):
        return value
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must not contain NaN or infinity")
        return value
    if isinstance(value, Mapping):
        return FrozenMap.from_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, name) for item in value)
    raise TypeError(
        f"{name} must contain only JSON values, not {type(value).__name__}"
    )


def _thaw_json(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw_json(_freeze_json(value)),
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EvidenceReference:
    """An immutable, weighted reference to supporting or contradicting evidence."""

    reference: str
    source: str = ""
    supports: bool = True
    weight: float = 1.0
    reliability: float = 1.0
    observed_at: str | None = None
    metadata: FrozenMap | Mapping[str, Any] = field(default_factory=FrozenMap)
    evidence_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference", _require_text(self.reference, "reference"))
        object.__setattr__(
            self, "source", _require_text(self.source, "source", allow_empty=True)
        )
        if not isinstance(self.supports, bool):
            raise TypeError("supports must be a bool")
        weight = _finite_number(self.weight, "weight")
        reliability = _finite_number(self.reliability, "reliability")
        if weight <= 0.0:
            raise ValueError("weight must be greater than zero")
        if not 0.0 < reliability <= 1.0:
            raise ValueError("reliability must be in (0, 1]")
        if self.observed_at is not None:
            object.__setattr__(
                self,
                "observed_at",
                _require_text(self.observed_at, "observed_at"),
            )
        metadata = FrozenMap.from_mapping(self.metadata)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "reliability", reliability)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "evidence_id", f"e-{_digest(self._identity_payload())}")

    @property
    def effective_weight(self) -> float:
        return self.weight * self.reliability

    @property
    def id(self) -> str:
        return self.evidence_id

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "source": self.source,
            "supports": self.supports,
            "weight": self.weight,
            "reliability": self.reliability,
            "observed_at": self.observed_at,
            "metadata": self.metadata.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"evidence_id": self.evidence_id, **self._identity_payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EvidenceReference:
        if not isinstance(value, Mapping):
            raise TypeError("evidence must be an object")
        item = cls(
            reference=value.get("reference"),
            source=value.get("source", ""),
            supports=value.get("supports", True),
            weight=value.get("weight", 1.0),
            reliability=value.get("reliability", 1.0),
            observed_at=value.get("observed_at"),
            metadata=value.get("metadata", {}),
        )
        expected = value.get("evidence_id")
        if expected is not None and expected != item.evidence_id:
            raise IntegrityError("evidence_id does not match evidence content")
        return item


@dataclass(frozen=True)
class ProvenanceReference:
    """An immutable reference describing where a mechanism claim came from."""

    source: str
    reference: str = ""
    method: str = ""
    recorded_at: str | None = None
    metadata: FrozenMap | Mapping[str, Any] = field(default_factory=FrozenMap)
    provenance_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _require_text(self.source, "source"))
        object.__setattr__(
            self,
            "reference",
            _require_text(self.reference, "reference", allow_empty=True),
        )
        object.__setattr__(
            self, "method", _require_text(self.method, "method", allow_empty=True)
        )
        if self.recorded_at is not None:
            object.__setattr__(
                self,
                "recorded_at",
                _require_text(self.recorded_at, "recorded_at"),
            )
        metadata = FrozenMap.from_mapping(self.metadata)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(
            self, "provenance_id", f"p-{_digest(self._identity_payload())}"
        )

    @property
    def id(self) -> str:
        return self.provenance_id

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "reference": self.reference,
            "method": self.method,
            "recorded_at": self.recorded_at,
            "metadata": self.metadata.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"provenance_id": self.provenance_id, **self._identity_payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ProvenanceReference:
        if not isinstance(value, Mapping):
            raise TypeError("provenance must be an object")
        item = cls(
            source=value.get("source"),
            reference=value.get("reference", ""),
            method=value.get("method", ""),
            recorded_at=value.get("recorded_at"),
            metadata=value.get("metadata", {}),
        )
        expected = value.get("provenance_id")
        if expected is not None and expected != item.provenance_id:
            raise IntegrityError("provenance_id does not match provenance content")
        return item


_OPERATOR_ALIASES = {
    "=": "eq",
    "==": "eq",
    "eq": "eq",
    "!=": "ne",
    "ne": "ne",
    "in": "in",
    "not_in": "not_in",
    "contains": "contains",
    "exists": "exists",
    "not_exists": "not_exists",
    ">": "gt",
    "gt": "gt",
    ">=": "gte",
    "gte": "gte",
    "<": "lt",
    "lt": "lt",
    "<=": "lte",
    "lte": "lte",
}


def _state_value(state: Any, field_name: str) -> Any:
    if isinstance(state, Mapping):
        if field_name in state:
            return state[field_name]
        current: Any = state
        for part in field_name.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
        return current
    if isinstance(state, str):
        return True if field_name in state.split() else _MISSING
    if isinstance(state, (set, frozenset, list, tuple)):
        return True if field_name in state else _MISSING
    return _MISSING


@dataclass(frozen=True)
class ApplicabilityCondition:
    """A deterministic predicate over mapping-like or feature-set state."""

    field: str
    operator: str = "eq"
    value: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "field", _require_text(self.field, "condition field"))
        operator = _OPERATOR_ALIASES.get(str(self.operator).lower())
        if operator is None:
            choices = ", ".join(sorted(set(_OPERATOR_ALIASES.values())))
            raise ValueError(f"unsupported condition operator; expected one of: {choices}")
        object.__setattr__(self, "operator", operator)
        object.__setattr__(self, "value", _freeze_json(self.value, "condition value"))

    def matches(self, state: Any) -> bool:
        actual = _state_value(state, self.field)
        expected = self.value
        if self.operator == "exists":
            return actual is not _MISSING
        if self.operator == "not_exists":
            return actual is _MISSING
        if actual is _MISSING:
            return False
        frozen_actual = _freeze_json(actual, "state value")
        if self.operator == "eq":
            return frozen_actual == expected
        if self.operator == "ne":
            return frozen_actual != expected
        if self.operator == "in":
            return isinstance(expected, (tuple, FrozenMap, str)) and frozen_actual in expected
        if self.operator == "not_in":
            return not (
                isinstance(expected, (tuple, FrozenMap, str))
                and frozen_actual in expected
            )
        if self.operator == "contains":
            try:
                return expected in frozen_actual
            except TypeError:
                return False
        try:
            if self.operator == "gt":
                return frozen_actual > expected
            if self.operator == "gte":
                return frozen_actual >= expected
            if self.operator == "lt":
                return frozen_actual < expected
            if self.operator == "lte":
                return frozen_actual <= expected
        except TypeError:
            return False
        return False

    applies = matches

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "operator": self.operator,
            "value": _thaw_json(self.value),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ApplicabilityCondition:
        if not isinstance(value, Mapping):
            raise TypeError("condition must be an object")
        return cls(
            field=value.get("field"),
            operator=value.get("operator", "eq"),
            value=value.get("value"),
        )


def _condition_sort_key(condition: ApplicabilityCondition) -> str:
    return _canonical_json(condition.to_dict())


def _coerce_conditions(value: Any) -> tuple[ApplicabilityCondition, ...]:
    if value is None:
        return ()
    if isinstance(value, ApplicabilityCondition):
        items: list[Any] = [value]
    elif isinstance(value, Mapping):
        items = [ApplicabilityCondition(str(key), "eq", expected) for key, expected in value.items()]
    elif isinstance(value, str):
        items = [ApplicabilityCondition(value, "exists")]
    elif isinstance(value, Sequence):
        items = list(value)
    else:
        raise TypeError("conditions must be a mapping or a sequence of conditions")

    result: dict[str, ApplicabilityCondition] = {}
    for item in items:
        if isinstance(item, ApplicabilityCondition):
            condition = item
        elif isinstance(item, str):
            condition = ApplicabilityCondition(item, "exists")
        elif isinstance(item, Mapping):
            condition = ApplicabilityCondition.from_dict(item)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            if len(item) == 2:
                condition = ApplicabilityCondition(item[0], "eq", item[1])
            elif len(item) == 3:
                condition = ApplicabilityCondition(item[0], item[1], item[2])
            else:
                raise ValueError("condition tuples must have two or three items")
        else:
            raise TypeError(f"unsupported condition type: {type(item).__name__}")
        result[_condition_sort_key(condition)] = condition
    return tuple(result[key] for key in sorted(result))


def _conditions_compatible(conditions: Sequence[ApplicabilityCondition]) -> bool:
    by_field: dict[str, list[ApplicabilityCondition]] = {}
    for condition in conditions:
        by_field.setdefault(condition.field, []).append(condition)
    for candidates in by_field.values():
        equal_values = {candidate.value for candidate in candidates if candidate.operator == "eq"}
        if len(equal_values) > 1:
            return False
        if any(candidate.operator == "exists" for candidate in candidates) and any(
            candidate.operator == "not_exists" for candidate in candidates
        ):
            return False
        for candidate in candidates:
            if candidate.operator == "ne" and candidate.value in equal_values:
                return False
    return True


@dataclass(frozen=True)
class CalibratedConfidence:
    """Beta-binomial evidence calibration represented by immutable counts."""

    alpha: float = 1.0
    beta: float = 1.0
    MODEL: ClassVar[str] = "beta-binomial-v1"

    def __post_init__(self) -> None:
        alpha = _finite_number(self.alpha, "alpha")
        beta = _finite_number(self.beta, "beta")
        if alpha < 0.0 or beta < 0.0 or alpha + beta <= 0.0:
            raise ValueError("alpha and beta must be non-negative with a positive sum")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)

    @classmethod
    def from_estimate(
        cls, confidence: float = 0.5, strength: float = 2.0
    ) -> CalibratedConfidence:
        confidence = _finite_number(confidence, "confidence")
        strength = _finite_number(strength, "calibration_strength")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if strength <= 0.0:
            raise ValueError("calibration_strength must be greater than zero")
        return cls(confidence * strength, (1.0 - confidence) * strength)

    @property
    def value(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def score(self) -> float:
        return self.value

    @property
    def effective_sample_size(self) -> float:
        return self.alpha + self.beta

    def updated(
        self, *, supports: bool, weight: float = 1.0, reliability: float = 1.0
    ) -> CalibratedConfidence:
        weight = _finite_number(weight, "weight")
        reliability = _finite_number(reliability, "reliability")
        if weight <= 0.0 or not 0.0 < reliability <= 1.0:
            raise ValueError("weight must be positive and reliability must be in (0, 1]")
        effective = weight * reliability
        if supports:
            return CalibratedConfidence(self.alpha + effective, self.beta)
        return CalibratedConfidence(self.alpha, self.beta + effective)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.MODEL,
            "alpha": self.alpha,
            "beta": self.beta,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CalibratedConfidence:
        if not isinstance(value, Mapping):
            raise TypeError("confidence must be an object")
        if value.get("model", cls.MODEL) != cls.MODEL:
            raise IntegrityError("unsupported confidence calibration model")
        item = cls(value.get("alpha"), value.get("beta"))
        expected = value.get("value")
        if expected is not None and not math.isclose(
            _finite_number(expected, "confidence value"),
            item.value,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise IntegrityError("calibrated confidence value does not match counts")
        return item


@dataclass(frozen=True)
class ContradictionRecord:
    """Audit entry for a confidence-downgrading evidence reference."""

    evidence_id: str
    reason: str
    sequence: int
    prior_confidence: float
    resulting_confidence: float
    contradiction_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "evidence_id", _require_text(self.evidence_id, "evidence_id")
        )
        object.__setattr__(
            self, "reason", _require_text(self.reason, "reason", allow_empty=True)
        )
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise TypeError("sequence must be an integer")
        if self.sequence < 1:
            raise ValueError("sequence must be positive")
        prior = _finite_number(self.prior_confidence, "prior_confidence")
        resulting = _finite_number(self.resulting_confidence, "resulting_confidence")
        if not 0.0 <= prior <= 1.0 or not 0.0 <= resulting <= 1.0:
            raise ValueError("contradiction confidence values must be in [0, 1]")
        if resulting > prior + 1e-15:
            raise ValueError("a contradiction cannot increase calibrated confidence")
        object.__setattr__(self, "prior_confidence", prior)
        object.__setattr__(self, "resulting_confidence", resulting)
        object.__setattr__(
            self, "contradiction_id", f"c-{_digest(self._identity_payload())}"
        )

    @property
    def id(self) -> str:
        return self.contradiction_id

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "reason": self.reason,
            "sequence": self.sequence,
            "prior_confidence": self.prior_confidence,
            "resulting_confidence": self.resulting_confidence,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"contradiction_id": self.contradiction_id, **self._identity_payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ContradictionRecord:
        if not isinstance(value, Mapping):
            raise TypeError("contradiction must be an object")
        item = cls(
            evidence_id=value.get("evidence_id"),
            reason=value.get("reason", ""),
            sequence=value.get("sequence"),
            prior_confidence=value.get("prior_confidence"),
            resulting_confidence=value.get("resulting_confidence"),
        )
        expected = value.get("contradiction_id")
        if expected is not None and expected != item.contradiction_id:
            raise IntegrityError("contradiction_id does not match contradiction content")
        return item


def _theory_payload(
    *,
    domain: str,
    action: str,
    conditions: Sequence[ApplicabilityCondition],
    effect: Any,
    dependencies: Sequence[str],
    components: Sequence[str],
) -> dict[str, Any]:
    return {
        "domain": domain,
        "action": action,
        "conditions": [condition.to_dict() for condition in conditions],
        "effect": _thaw_json(effect),
        "dependencies": list(dependencies),
        "components": list(components),
    }


@dataclass(frozen=True)
class Mechanism:
    """One immutable, content-verified revision of a causal mechanism."""

    mechanism_id: str
    version: int
    domain: str
    action: str
    conditions: tuple[ApplicabilityCondition, ...]
    effect: Any
    dependencies: tuple[str, ...] = ()
    components: tuple[str, ...] = ()
    provenance: tuple[ProvenanceReference, ...] = ()
    evidence: tuple[EvidenceReference, ...] = ()
    confidence_model: CalibratedConfidence = field(default_factory=CalibratedConfidence)
    contradictions: tuple[ContradictionRecord, ...] = ()
    supersedes: str | None = None
    rollback_of: str | None = None
    revision_reason: str = ""
    content_hash: str = field(init=False)
    revision_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mechanism_id", _require_text(self.mechanism_id, "mechanism_id")
        )
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise TypeError("version must be an integer")
        if self.version < 1:
            raise ValueError("version must be positive")
        object.__setattr__(self, "domain", _require_text(self.domain, "domain"))
        object.__setattr__(self, "action", _require_text(self.action, "action"))
        conditions = _coerce_conditions(self.conditions)
        effect = _freeze_json(self.effect, "effect")
        dependencies = tuple(sorted({_require_text(item, "dependency") for item in self.dependencies}))
        components = tuple(_require_text(item, "component") for item in self.components)
        if len(set(components)) != len(components):
            raise ValueError("components must not contain duplicates")
        if set(dependencies) & set(components):
            raise ValueError("a mechanism cannot be both a dependency and a component")
        if not all(isinstance(item, ProvenanceReference) for item in self.provenance):
            raise TypeError("provenance entries must be ProvenanceReference instances")
        if not all(isinstance(item, EvidenceReference) for item in self.evidence):
            raise TypeError("evidence entries must be EvidenceReference instances")
        provenance = tuple(sorted(set(self.provenance), key=lambda item: item.provenance_id))
        evidence = tuple(sorted(set(self.evidence), key=lambda item: item.evidence_id))
        if not isinstance(self.confidence_model, CalibratedConfidence):
            raise TypeError("confidence_model must be CalibratedConfidence")
        contradictions = tuple(
            sorted(
                set(self.contradictions),
                key=lambda item: (item.sequence, item.contradiction_id),
            )
        )
        if not all(isinstance(item, ContradictionRecord) for item in contradictions):
            raise TypeError("contradictions must be ContradictionRecord instances")
        evidence_by_id = {item.evidence_id: item for item in evidence}
        for contradiction in contradictions:
            linked = evidence_by_id.get(contradiction.evidence_id)
            if linked is None or linked.supports:
                raise IntegrityError(
                    "each contradiction must reference included contradicting evidence"
                )
        if self.supersedes is not None:
            object.__setattr__(
                self, "supersedes", _require_text(self.supersedes, "supersedes")
            )
        if self.rollback_of is not None:
            object.__setattr__(
                self, "rollback_of", _require_text(self.rollback_of, "rollback_of")
            )
        object.__setattr__(
            self,
            "revision_reason",
            _require_text(self.revision_reason, "revision_reason", allow_empty=True),
        )
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "effect", effect)
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "contradictions", contradictions)

        content_hash = _digest(self.theory_payload())
        object.__setattr__(self, "content_hash", content_hash)
        object.__setattr__(self, "revision_id", f"r-{_digest(self._revision_payload())}")

    @property
    def id(self) -> str:
        return self.mechanism_id

    @property
    def record_id(self) -> str:
        return self.revision_id

    @property
    def confidence(self) -> float:
        return self.confidence_model.value

    @property
    def outcome(self) -> Any:
        return self.effect

    @property
    def applicability(self) -> tuple[ApplicabilityCondition, ...]:
        return self.conditions

    @property
    def applicability_conditions(self) -> tuple[ApplicabilityCondition, ...]:
        return self.conditions

    @property
    def evidence_references(self) -> tuple[EvidenceReference, ...]:
        return self.evidence

    @property
    def provenance_references(self) -> tuple[ProvenanceReference, ...]:
        return self.provenance

    @property
    def contradiction_history(self) -> tuple[ContradictionRecord, ...]:
        return self.contradictions

    def is_applicable(self, state: Any) -> bool:
        return all(condition.matches(state) for condition in self.conditions)

    matches = is_applicable

    def theory_payload(self) -> dict[str, Any]:
        return _theory_payload(
            domain=self.domain,
            action=self.action,
            conditions=self.conditions,
            effect=self.effect,
            dependencies=self.dependencies,
            components=self.components,
        )

    def _revision_payload(self) -> dict[str, Any]:
        return {
            "mechanism_id": self.mechanism_id,
            "version": self.version,
            "content_hash": self.content_hash,
            "theory": self.theory_payload(),
            "provenance": [item.to_dict() for item in self.provenance],
            "evidence": [item.to_dict() for item in self.evidence],
            "confidence": self.confidence_model.to_dict(),
            "contradictions": [item.to_dict() for item in self.contradictions],
            "supersedes": self.supersedes,
            "rollback_of": self.rollback_of,
            "revision_reason": self.revision_reason,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"revision_id": self.revision_id, **self._revision_payload()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Mechanism:
        if not isinstance(value, Mapping):
            raise TypeError("mechanism must be an object")
        theory = value.get("theory")
        if not isinstance(theory, Mapping):
            raise IntegrityError("mechanism theory must be an object")
        item = cls(
            mechanism_id=value.get("mechanism_id"),
            version=value.get("version"),
            domain=theory.get("domain"),
            action=theory.get("action"),
            conditions=tuple(
                ApplicabilityCondition.from_dict(condition)
                for condition in theory.get("conditions", [])
            ),
            effect=theory.get("effect"),
            dependencies=tuple(theory.get("dependencies", [])),
            components=tuple(theory.get("components", [])),
            provenance=tuple(
                ProvenanceReference.from_dict(reference)
                for reference in value.get("provenance", [])
            ),
            evidence=tuple(
                EvidenceReference.from_dict(reference)
                for reference in value.get("evidence", [])
            ),
            confidence_model=CalibratedConfidence.from_dict(value.get("confidence", {})),
            contradictions=tuple(
                ContradictionRecord.from_dict(record)
                for record in value.get("contradictions", [])
            ),
            supersedes=value.get("supersedes"),
            rollback_of=value.get("rollback_of"),
            revision_reason=value.get("revision_reason", ""),
        )
        if value.get("content_hash") != item.content_hash:
            raise IntegrityError("content_hash does not match mechanism theory")
        if value.get("revision_id") != item.revision_id:
            raise IntegrityError("revision_id does not match immutable revision content")
        return item


MechanismRecord = Mechanism
EvidenceRef = EvidenceReference
ProvenanceRef = ProvenanceReference
Condition = ApplicabilityCondition


@dataclass(frozen=True)
class MergeConflict:
    kind: str
    local_mechanism_id: str
    incoming_mechanism_id: str
    message: str


class MergeConflictError(MechanismLibraryError):
    """Raised before mutation when libraries contain incompatible theories."""

    def __init__(self, conflicts: Iterable[MergeConflict]) -> None:
        self.conflicts = tuple(conflicts)
        detail = "; ".join(conflict.message for conflict in self.conflicts)
        super().__init__(f"mechanism library merge conflict: {detail}")


@dataclass(frozen=True)
class MergeResult:
    added_mechanisms: int
    added_versions: int
    deduplicated_mechanisms: int
    aliases_added: int


def _as_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, Mapping, EvidenceReference, ProvenanceReference)):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _coerce_evidence(value: Any, *, default_supports: bool = True) -> tuple[EvidenceReference, ...]:
    result: dict[str, EvidenceReference] = {}
    for item in _as_items(value):
        if isinstance(item, EvidenceReference):
            reference = item
        elif isinstance(item, str):
            reference = EvidenceReference(item, supports=default_supports)
        elif isinstance(item, Mapping):
            payload = dict(item)
            payload.setdefault("supports", default_supports)
            reference = EvidenceReference.from_dict(payload)
        else:
            raise TypeError(f"unsupported evidence reference: {type(item).__name__}")
        result[reference.evidence_id] = reference
    return tuple(result[key] for key in sorted(result))


def _coerce_provenance(value: Any) -> tuple[ProvenanceReference, ...]:
    result: dict[str, ProvenanceReference] = {}
    for item in _as_items(value):
        if isinstance(item, ProvenanceReference):
            reference = item
        elif isinstance(item, str):
            reference = ProvenanceReference(item)
        elif isinstance(item, Mapping):
            reference = ProvenanceReference.from_dict(item)
        else:
            raise TypeError(f"unsupported provenance reference: {type(item).__name__}")
        result[reference.provenance_id] = reference
    return tuple(result[key] for key in sorted(result))


def _merge_unique(items: Iterable[Any], key_name: str) -> tuple[Any, ...]:
    indexed = {getattr(item, key_name): item for item in items}
    return tuple(indexed[key] for key in sorted(indexed))


class MechanismLibrary:
    """Append-only mechanism histories with verified persistence and merging."""

    schema_name = SCHEMA_NAME
    schema_version = SCHEMA_VERSION

    def __init__(self) -> None:
        self._histories: dict[str, list[Mechanism]] = {}
        self._aliases: dict[str, str] = {}
        self._retired: set[str] = set()
        self._event_sequence = 0

    def __len__(self) -> int:
        return len(self._histories)

    def __iter__(self) -> Iterator[Mechanism]:
        return iter(self.mechanisms)

    def __contains__(self, identifier: object) -> bool:
        if not isinstance(identifier, (str, Mechanism)):
            return False
        try:
            self.get(identifier)
        except KeyError:
            return False
        return True

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MechanismLibrary) and self.to_dict() == other.to_dict()

    @property
    def mechanisms(self) -> tuple[Mechanism, ...]:
        return tuple(self._histories[key][-1] for key in sorted(self._histories))

    @property
    def active_mechanisms(self) -> tuple[Mechanism, ...]:
        return tuple(
            mechanism
            for mechanism in self.mechanisms
            if mechanism.mechanism_id not in self._retired
        )

    @property
    def retired_mechanism_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._retired))

    def retire(self, identifier: str | Mechanism) -> Mechanism:
        mechanism_id = self._canonical_id(identifier)
        dependents = [
            mechanism.mechanism_id
            for mechanism in self.active_mechanisms
            if mechanism.mechanism_id != mechanism_id
            and mechanism_id in (*mechanism.dependencies, *mechanism.components)
        ]
        if dependents:
            raise DependencyError(
                f"cannot retire {mechanism_id}; active dependents: {sorted(dependents)}"
            )
        self._retired.add(mechanism_id)
        return self.get(mechanism_id)

    def activate(self, identifier: str | Mechanism) -> Mechanism:
        mechanism_id = self._canonical_id(identifier)
        was_retired = mechanism_id in self._retired
        self._retired.discard(mechanism_id)
        try:
            self._validate_graph()
        except Exception:
            if was_retired:
                self._retired.add(mechanism_id)
            raise
        return self.get(mechanism_id)

    @property
    def revision_count(self) -> int:
        return sum(len(history) for history in self._histories.values())

    @property
    def aliases(self) -> Mapping[str, str]:
        return FrozenMap.from_mapping(self._aliases)

    def _canonical_id(self, identifier: str | Mechanism) -> str:
        candidate = identifier.mechanism_id if isinstance(identifier, Mechanism) else identifier
        candidate = _require_text(candidate, "mechanism identifier")
        seen: set[str] = set()
        while candidate in self._aliases:
            if candidate in seen:
                raise IntegrityError("mechanism alias cycle detected")
            seen.add(candidate)
            candidate = self._aliases[candidate]
        if candidate in self._histories:
            return candidate
        for mechanism_id, history in self._histories.items():
            if any(revision.revision_id == candidate for revision in history):
                return mechanism_id
        matches = [
            mechanism.mechanism_id
            for mechanism in self.mechanisms
            if mechanism.content_hash == candidate
        ]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"unknown mechanism: {candidate}")

    def get(
        self, identifier: str | Mechanism, version: int | None = None
    ) -> Mechanism:
        original = identifier.mechanism_id if isinstance(identifier, Mechanism) else identifier
        mechanism_id = self._canonical_id(identifier)
        history = self._histories[mechanism_id]
        if version is None and isinstance(original, str):
            for revision in history:
                if revision.revision_id == original:
                    return revision
        if version is None:
            return history[-1]
        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError("version must be an integer")
        if version < 1 or version > len(history):
            raise KeyError(f"unknown version {version} for mechanism {mechanism_id}")
        return history[version - 1]

    def history(self, identifier: str | Mechanism) -> tuple[Mechanism, ...]:
        return tuple(self._histories[self._canonical_id(identifier)])

    versions = history

    def contradiction_history(
        self, identifier: str | Mechanism
    ) -> tuple[ContradictionRecord, ...]:
        records: dict[str, ContradictionRecord] = {}
        for revision in self.history(identifier):
            for record in revision.contradictions:
                records[record.contradiction_id] = record
        return tuple(
            sorted(records.values(), key=lambda item: (item.sequence, item.contradiction_id))
        )

    def evidence_history(
        self, identifier: str | Mechanism
    ) -> tuple[EvidenceReference, ...]:
        references: dict[str, EvidenceReference] = {}
        for revision in self.history(identifier):
            for reference in revision.evidence:
                references[reference.evidence_id] = reference
        return tuple(references[key] for key in sorted(references))

    def _append(self, mechanism: Mechanism) -> None:
        history = self._histories.setdefault(mechanism.mechanism_id, [])
        expected_version = len(history) + 1
        if mechanism.version != expected_version:
            raise IntegrityError(
                f"expected version {expected_version} for {mechanism.mechanism_id}, "
                f"got {mechanism.version}"
            )
        expected_parent = history[-1].revision_id if history else None
        if mechanism.supersedes != expected_parent:
            raise IntegrityError("revision supersedes link does not match prior version")
        if any(
            existing.revision_id == mechanism.revision_id
            for revisions in self._histories.values()
            for existing in revisions
        ):
            raise IntegrityError(f"duplicate revision_id: {mechanism.revision_id}")
        history.append(mechanism)

    def _resolve_references(self, identifiers: Iterable[str | Mechanism]) -> tuple[str, ...]:
        return tuple(self._canonical_id(identifier) for identifier in identifiers)

    def _active_with_content(self, content_hash: str) -> Mechanism | None:
        for mechanism in self.active_mechanisms:
            if mechanism.content_hash == content_hash:
                return mechanism
        return None

    def _new_contradictions(
        self,
        model: CalibratedConfidence,
        evidence: Sequence[EvidenceReference],
        reason: str,
    ) -> tuple[CalibratedConfidence, tuple[ContradictionRecord, ...], int]:
        records: list[ContradictionRecord] = []
        sequence = self._event_sequence
        current = model
        for reference in evidence:
            prior = current.value
            current = current.updated(
                supports=reference.supports,
                weight=reference.weight,
                reliability=reference.reliability,
            )
            if not reference.supports:
                sequence += 1
                records.append(
                    ContradictionRecord(
                        evidence_id=reference.evidence_id,
                        reason=reason,
                        sequence=sequence,
                        prior_confidence=prior,
                        resulting_confidence=current.value,
                    )
                )
        return current, tuple(records), sequence

    def _validate_graph(self, replacement: Mechanism | None = None) -> None:
        active = {item.mechanism_id: item for item in self.active_mechanisms}
        if replacement is not None:
            active[replacement.mechanism_id] = replacement
        graph: dict[str, tuple[str, ...]] = {}
        for mechanism_id, mechanism in active.items():
            targets: list[str] = []
            for target in (*mechanism.dependencies, *mechanism.components):
                try:
                    canonical = self._canonical_id(target)
                except KeyError as error:
                    if replacement is not None and target == replacement.mechanism_id:
                        canonical = target
                    else:
                        raise DependencyError(
                            f"{mechanism_id} references unknown mechanism {target}"
                        ) from error
                if canonical not in active:
                    raise DependencyError(
                        f"{mechanism_id} references inactive mechanism {target}"
                    )
                targets.append(canonical)
            graph[mechanism_id] = tuple(dict.fromkeys(targets))

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise DependencyError(f"dependency cycle includes {node}")
            if node in visited:
                return
            visiting.add(node)
            for target in graph.get(node, ()):
                visit(target)
            visiting.remove(node)
            visited.add(node)

        for node in sorted(graph):
            visit(node)

    def _augment(
        self,
        mechanism: Mechanism,
        *,
        evidence: Sequence[EvidenceReference] = (),
        provenance: Sequence[ProvenanceReference] = (),
        contradiction_reason: str = "",
        revision_reason: str = "evidence updated",
    ) -> Mechanism:
        known_evidence = {item.evidence_id for item in mechanism.evidence}
        new_evidence = tuple(
            item for item in evidence if item.evidence_id not in known_evidence
        )
        known_provenance = {item.provenance_id for item in mechanism.provenance}
        new_provenance = tuple(
            item for item in provenance if item.provenance_id not in known_provenance
        )
        if not new_evidence and not new_provenance:
            return mechanism
        model, records, sequence = self._new_contradictions(
            mechanism.confidence_model, new_evidence, contradiction_reason
        )
        revision = Mechanism(
            mechanism_id=mechanism.mechanism_id,
            version=mechanism.version + 1,
            domain=mechanism.domain,
            action=mechanism.action,
            conditions=mechanism.conditions,
            effect=mechanism.effect,
            dependencies=mechanism.dependencies,
            components=mechanism.components,
            provenance=_merge_unique(
                (*mechanism.provenance, *new_provenance), "provenance_id"
            ),
            evidence=_merge_unique((*mechanism.evidence, *new_evidence), "evidence_id"),
            confidence_model=model,
            contradictions=(*mechanism.contradictions, *records),
            supersedes=mechanism.revision_id,
            revision_reason=revision_reason,
        )
        self._append(revision)
        self._event_sequence = sequence
        return revision

    def add_mechanism(
        self,
        domain: str,
        action: str,
        effect: Any = _UNSET,
        *,
        outcome: Any = _UNSET,
        conditions: Any = None,
        applicability: Any = None,
        confidence: float = 0.5,
        calibration_strength: float = 2.0,
        provenance: Any = (),
        evidence: Any = (),
        dependencies: Iterable[str | Mechanism] = (),
        components: Iterable[str | Mechanism] = (),
        mechanism_id: str | None = None,
        revision_reason: str = "registered",
    ) -> Mechanism:
        """Register a mechanism, deduplicating identical active theory content."""

        if effect is _UNSET:
            if outcome is _UNSET:
                raise TypeError("effect is required")
            effect = outcome
        elif outcome is not _UNSET:
            raise TypeError("specify effect or outcome, not both")
        if applicability is not None:
            if conditions is not None:
                raise TypeError("specify conditions or applicability, not both")
            conditions = applicability
        domain = _require_text(domain, "domain")
        action = _require_text(action, "action")
        normalized_conditions = _coerce_conditions(conditions)
        frozen_effect = _freeze_json(effect, "effect")
        dependency_ids = self._resolve_references(dependencies)
        component_ids = self._resolve_references(components)
        if len(set(component_ids)) != len(component_ids):
            raise ValueError("components must not contain duplicates")
        if set(dependency_ids) & set(component_ids):
            raise ValueError("dependencies and components must be disjoint")
        evidence_items = _coerce_evidence(evidence)
        provenance_items = _coerce_provenance(provenance)
        base_model = CalibratedConfidence.from_estimate(
            confidence, calibration_strength
        )
        model, contradiction_records, sequence = self._new_contradictions(
            base_model, evidence_items, "registered contradiction"
        )

        theory = _theory_payload(
            domain=domain,
            action=action,
            conditions=normalized_conditions,
            effect=frozen_effect,
            dependencies=tuple(sorted(set(dependency_ids))),
            components=component_ids,
        )
        content_hash = _digest(theory)
        requested_id = (
            _require_text(mechanism_id, "mechanism_id")
            if mechanism_id is not None
            else f"m-{content_hash[:24]}"
        )

        duplicate = self._active_with_content(content_hash)
        if duplicate is not None:
            if duplicate.theory_payload() != theory:
                raise IntegrityError("SHA-256 content collision detected")
            if requested_id in self._histories and requested_id != duplicate.mechanism_id:
                raise MechanismConflictError(
                    f"mechanism_id {requested_id!r} already has different content"
                )
            updated = self._augment(
                duplicate,
                evidence=evidence_items,
                provenance=provenance_items,
                contradiction_reason="deduplicated contradiction",
                revision_reason="deduplicated evidence",
            )
            if requested_id != duplicate.mechanism_id:
                existing_target = self._aliases.get(requested_id)
                if existing_target is not None and existing_target != duplicate.mechanism_id:
                    raise MechanismConflictError(
                        f"alias {requested_id!r} already points to another mechanism"
                    )
                self._aliases[requested_id] = duplicate.mechanism_id
            return updated

        if requested_id in self._aliases:
            existing = self.get(requested_id)
            raise MechanismConflictError(
                f"mechanism_id {requested_id!r} aliases different content "
                f"({existing.content_hash})"
            )
        if requested_id in self._histories:
            raise MechanismConflictError(
                f"mechanism_id {requested_id!r} already exists; use supersede()"
            )
        if requested_id in dependency_ids or requested_id in component_ids:
            raise DependencyError("a mechanism cannot depend on itself")

        mechanism = Mechanism(
            mechanism_id=requested_id,
            version=1,
            domain=domain,
            action=action,
            conditions=normalized_conditions,
            effect=frozen_effect,
            dependencies=tuple(dependency_ids),
            components=tuple(component_ids),
            provenance=provenance_items,
            evidence=evidence_items,
            confidence_model=model,
            contradictions=contradiction_records,
            revision_reason=revision_reason,
        )
        self._validate_graph(mechanism)
        self._append(mechanism)
        self._event_sequence = sequence
        return mechanism

    add = add_mechanism
    register = add_mechanism

    def record_evidence(
        self,
        identifier: str | Mechanism,
        evidence: Any,
        *,
        supports: bool = True,
        revision_reason: str = "evidence updated",
    ) -> Mechanism:
        items = _coerce_evidence(evidence, default_supports=supports)
        return self._augment(
            self.get(identifier),
            evidence=items,
            contradiction_reason="contradicting evidence",
            revision_reason=revision_reason,
        )

    def record_support(
        self,
        identifier: str | Mechanism,
        reference: str | EvidenceReference | Mapping[str, Any],
        *,
        source: str = "",
        weight: float = 1.0,
        reliability: float = 1.0,
        observed_at: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Mechanism:
        if isinstance(reference, str):
            evidence = EvidenceReference(
                reference,
                source=source,
                supports=True,
                weight=weight,
                reliability=reliability,
                observed_at=observed_at,
                metadata=metadata or {},
            )
        else:
            evidence = _coerce_evidence(reference, default_supports=True)[0]
            if not evidence.supports:
                evidence = replace(evidence, supports=True)
        return self._augment(
            self.get(identifier), evidence=(evidence,), revision_reason="support recorded"
        )

    def record_contradiction(
        self,
        identifier: str | Mechanism,
        reference: str | EvidenceReference | Mapping[str, Any],
        *,
        reason: str = "",
        source: str = "",
        weight: float = 1.0,
        reliability: float = 1.0,
        observed_at: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Mechanism:
        if isinstance(reference, str):
            evidence = EvidenceReference(
                reference,
                source=source,
                supports=False,
                weight=weight,
                reliability=reliability,
                observed_at=observed_at,
                metadata=metadata or {},
            )
        else:
            evidence = _coerce_evidence(reference, default_supports=False)[0]
            if evidence.supports:
                evidence = replace(evidence, supports=False)
        return self._augment(
            self.get(identifier),
            evidence=(evidence,),
            contradiction_reason=reason,
            revision_reason="contradiction recorded",
        )

    def supersede(
        self,
        identifier: str | Mechanism,
        *,
        domain: Any = _UNSET,
        action: Any = _UNSET,
        effect: Any = _UNSET,
        outcome: Any = _UNSET,
        conditions: Any = _UNSET,
        applicability: Any = _UNSET,
        confidence: float | None = None,
        calibration_strength: float = 2.0,
        provenance: Any = (),
        evidence: Any = (),
        dependencies: Any = _UNSET,
        components: Any = _UNSET,
        reason: str = "superseded",
    ) -> Mechanism:
        current = self.get(identifier)
        if effect is not _UNSET and outcome is not _UNSET:
            raise TypeError("specify effect or outcome, not both")
        if effect is _UNSET and outcome is not _UNSET:
            effect = outcome
        if conditions is not _UNSET and applicability is not _UNSET:
            raise TypeError("specify conditions or applicability, not both")
        if conditions is _UNSET and applicability is not _UNSET:
            conditions = applicability

        new_domain = current.domain if domain is _UNSET else _require_text(domain, "domain")
        new_action = current.action if action is _UNSET else _require_text(action, "action")
        new_effect = current.effect if effect is _UNSET else _freeze_json(effect, "effect")
        new_conditions = (
            current.conditions if conditions is _UNSET else _coerce_conditions(conditions)
        )
        new_dependencies = (
            current.dependencies
            if dependencies is _UNSET
            else self._resolve_references(dependencies)
        )
        new_components = (
            current.components
            if components is _UNSET
            else self._resolve_references(components)
        )
        if current.mechanism_id in (*new_dependencies, *new_components):
            raise DependencyError("a mechanism cannot depend on itself")
        if set(new_dependencies) & set(new_components):
            raise ValueError("dependencies and components must be disjoint")

        evidence_items = _coerce_evidence(evidence)
        provenance_items = _coerce_provenance(provenance)
        known_evidence = {item.evidence_id for item in current.evidence}
        new_evidence = tuple(
            item for item in evidence_items if item.evidence_id not in known_evidence
        )
        model = (
            current.confidence_model
            if confidence is None
            else CalibratedConfidence.from_estimate(confidence, calibration_strength)
        )
        model, records, sequence = self._new_contradictions(
            model, new_evidence, "superseding evidence contradiction"
        )
        revision = Mechanism(
            mechanism_id=current.mechanism_id,
            version=current.version + 1,
            domain=new_domain,
            action=new_action,
            conditions=new_conditions,
            effect=new_effect,
            dependencies=tuple(new_dependencies),
            components=tuple(new_components),
            provenance=_merge_unique(
                (*current.provenance, *provenance_items), "provenance_id"
            ),
            evidence=_merge_unique((*current.evidence, *new_evidence), "evidence_id"),
            confidence_model=model,
            contradictions=(*current.contradictions, *records),
            supersedes=current.revision_id,
            revision_reason=reason,
        )
        if (
            revision.content_hash == current.content_hash
            and revision.provenance == current.provenance
            and revision.evidence == current.evidence
            and revision.confidence_model == current.confidence_model
        ):
            raise ValueError("supersession must change theory, evidence, provenance, or confidence")
        duplicate = self._active_with_content(revision.content_hash)
        if duplicate is not None and duplicate.mechanism_id != current.mechanism_id:
            raise MechanismConflictError(
                f"superseding content duplicates active mechanism {duplicate.mechanism_id}"
            )
        self._validate_graph(revision)
        self._append(revision)
        self._event_sequence = sequence
        return revision

    def rollback(
        self,
        identifier: str | Mechanism,
        to_version: int | None = None,
        *,
        reason: str = "rollback",
    ) -> Mechanism:
        current = self.get(identifier)
        target_version = current.version - 1 if to_version is None else to_version
        if isinstance(target_version, bool) or not isinstance(target_version, int):
            raise TypeError("to_version must be an integer")
        if target_version < 1 or target_version >= current.version:
            raise ValueError("rollback target must be an earlier existing version")
        target = self.get(current.mechanism_id, target_version)
        revision = Mechanism(
            mechanism_id=current.mechanism_id,
            version=current.version + 1,
            domain=target.domain,
            action=target.action,
            conditions=target.conditions,
            effect=target.effect,
            dependencies=target.dependencies,
            components=target.components,
            provenance=target.provenance,
            evidence=target.evidence,
            confidence_model=target.confidence_model,
            contradictions=target.contradictions,
            supersedes=current.revision_id,
            rollback_of=target.revision_id,
            revision_reason=reason,
        )
        self._validate_graph(revision)
        self._append(revision)
        return revision

    def compose(
        self,
        component_ids: Iterable[str | Mechanism],
        *,
        domain: str | None = None,
        action: str | None = None,
        effect: Any = _UNSET,
        conditions: Any = None,
        dependencies: Iterable[str | Mechanism] = (),
        confidence: float | None = None,
        provenance: Any = (),
        evidence: Any = (),
        mechanism_id: str | None = None,
    ) -> Mechanism:
        components = tuple(self.get(identifier) for identifier in component_ids)
        if not components:
            raise CompositionError("a composition requires at least one component")
        if len({item.mechanism_id for item in components}) != len(components):
            raise CompositionError("composition components must be unique")
        domains = {item.domain for item in components}
        if domain is None:
            if len(domains) != 1:
                raise CompositionError("domain is required for cross-domain composition")
            domain = next(iter(domains))
        if action is None:
            action = " -> ".join(item.action for item in components)
        if effect is _UNSET:
            effect = [item.outcome for item in components]

        combined = [condition for item in components for condition in item.conditions]
        combined.extend(_coerce_conditions(conditions))
        normalized_conditions = _coerce_conditions(combined)
        if not _conditions_compatible(normalized_conditions):
            raise CompositionError("component applicability conditions are incompatible")
        if confidence is None:
            confidence = math.prod(item.confidence for item in components)
        return self.add_mechanism(
            domain,
            action,
            effect,
            conditions=normalized_conditions,
            confidence=confidence,
            provenance=provenance,
            evidence=evidence,
            dependencies=dependencies,
            components=tuple(item.mechanism_id for item in components),
            mechanism_id=mechanism_id,
            revision_reason="composed",
        )

    compose_mechanisms = compose

    def dependency_graph(self) -> dict[str, tuple[str, ...]]:
        return {
            mechanism.mechanism_id: tuple(
                dict.fromkeys(
                    self._canonical_id(item)
                    for item in (*mechanism.dependencies, *mechanism.components)
                )
            )
            for mechanism in self.active_mechanisms
        }

    def composition_graph(self) -> dict[str, tuple[str, ...]]:
        return {
            mechanism.mechanism_id: tuple(
                self._canonical_id(item) for item in mechanism.components
            )
            for mechanism in self.active_mechanisms
        }

    def dependencies_of(
        self,
        identifier: str | Mechanism,
        *,
        transitive: bool = False,
        include_components: bool = True,
    ) -> tuple[str, ...]:
        mechanism_id = self._canonical_id(identifier)
        graph = self.dependency_graph() if include_components else {
            item.mechanism_id: tuple(self._canonical_id(dep) for dep in item.dependencies)
            for item in self.active_mechanisms
        }
        if not transitive:
            return graph[mechanism_id]
        result: set[str] = set()

        def collect(node: str) -> None:
            for target in graph[node]:
                if target not in result:
                    result.add(target)
                    collect(target)

        collect(mechanism_id)
        return tuple(sorted(result))

    def dependents_of(
        self, identifier: str | Mechanism, *, transitive: bool = False
    ) -> tuple[str, ...]:
        mechanism_id = self._canonical_id(identifier)
        graph = self.dependency_graph()
        direct = {node for node, targets in graph.items() if mechanism_id in targets}
        if not transitive:
            return tuple(sorted(direct))
        result = set(direct)
        frontier = list(direct)
        while frontier:
            target = frontier.pop()
            for node, targets in graph.items():
                if target in targets and node not in result:
                    result.add(node)
                    frontier.append(node)
        return tuple(sorted(result))

    def _topological_order(
        self, identifier: str | Mechanism, graph: Mapping[str, Sequence[str]]
    ) -> tuple[str, ...]:
        root = self._canonical_id(identifier)
        result: list[str] = []
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visited:
                return
            for target in graph[node]:
                visit(target)
            visited.add(node)
            result.append(node)

        visit(root)
        return tuple(result)

    def dependency_order(self, identifier: str | Mechanism) -> tuple[str, ...]:
        return self._topological_order(identifier, self.dependency_graph())

    def composition_order(self, identifier: str | Mechanism) -> tuple[str, ...]:
        return self._topological_order(identifier, self.composition_graph())

    @staticmethod
    def _filter_matches(value: str, requested: str | Iterable[str] | None) -> bool:
        if requested is None:
            return True
        if isinstance(requested, str):
            return value == requested
        return value in set(requested)

    def retrieve(
        self,
        *,
        state: Any = None,
        action: str | Iterable[str] | None = None,
        domain: str | Iterable[str] | None = None,
        min_confidence: float = 0.0,
        limit: int | None = None,
        include_superseded: bool = False,
    ) -> tuple[Mechanism, ...]:
        threshold = _finite_number(min_confidence, "min_confidence")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer or None")
        candidates: Iterable[Mechanism]
        if include_superseded:
            candidates = (
                revision
                for mechanism_id in sorted(self._histories)
                for revision in self._histories[mechanism_id]
            )
        else:
            candidates = self.active_mechanisms
        matches = [
            mechanism
            for mechanism in candidates
            if mechanism.confidence >= threshold
            and self._filter_matches(mechanism.action, action)
            and self._filter_matches(mechanism.domain, domain)
            and (state is None or mechanism.is_applicable(state))
        ]
        matches.sort(
            key=lambda item: (-item.confidence, item.mechanism_id, -item.version)
        )
        return tuple(matches if limit is None else matches[:limit])

    query = retrieve

    def by_state(self, state: Any, **filters: Any) -> tuple[Mechanism, ...]:
        return self.retrieve(state=state, **filters)

    def by_action(self, action: str, **filters: Any) -> tuple[Mechanism, ...]:
        return self.retrieve(action=action, **filters)

    def by_domain(self, domain: str, **filters: Any) -> tuple[Mechanism, ...]:
        return self.retrieve(domain=domain, **filters)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema_name,
            "schema_version": self.schema_version,
            "event_sequence": self._event_sequence,
            "aliases": dict(sorted(self._aliases.items())),
            "retired_mechanisms": list(self.retired_mechanism_ids),
            "active_versions": {
                mechanism_id: history[-1].version
                for mechanism_id, history in sorted(self._histories.items())
            },
            "mechanisms": [
                revision.to_dict()
                for mechanism_id in sorted(self._histories)
                for revision in self._histories[mechanism_id]
            ],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MechanismLibrary:
        if not isinstance(value, Mapping):
            raise TypeError("mechanism library JSON root must be an object")
        if value.get("schema") != SCHEMA_NAME:
            raise IntegrityError(f"expected schema {SCHEMA_NAME!r}")
        if value.get("schema_version") != SCHEMA_VERSION:
            raise SchemaVersionError(
                f"unsupported mechanism library schema version: "
                f"{value.get('schema_version')!r}"
            )
        records = value.get("mechanisms")
        aliases = value.get("aliases", {})
        active_versions = value.get("active_versions")
        retired = value.get("retired_mechanisms", [])
        if not isinstance(records, list):
            raise IntegrityError("mechanisms must be an array")
        if not isinstance(aliases, Mapping):
            raise IntegrityError("aliases must be an object")
        if not isinstance(active_versions, Mapping):
            raise IntegrityError("active_versions must be an object")
        if not isinstance(retired, list) or any(not isinstance(item, str) for item in retired):
            raise IntegrityError("retired_mechanisms must be an array of identifiers")

        library = cls()
        mechanisms = [Mechanism.from_dict(record) for record in records]
        mechanisms.sort(key=lambda item: (item.mechanism_id, item.version))
        for mechanism in mechanisms:
            library._append(mechanism)

        for alias, target in aliases.items():
            alias = _require_text(alias, "alias")
            target = _require_text(target, "alias target")
            if alias in library._histories:
                raise IntegrityError("an alias cannot also be a canonical mechanism_id")
            library._aliases[alias] = target
        for alias in library._aliases:
            try:
                library._canonical_id(alias)
            except KeyError as error:
                raise IntegrityError(f"alias {alias!r} has an unknown target") from error

        expected_active = {
            mechanism_id: history[-1].version
            for mechanism_id, history in sorted(library._histories.items())
        }
        if dict(active_versions) != expected_active:
            raise IntegrityError("active_versions does not match revision histories")
        unknown_retired = set(retired) - set(library._histories)
        if unknown_retired:
            raise IntegrityError(
                f"retired_mechanisms contains unknown IDs: {sorted(unknown_retired)}"
            )
        library._retired = set(retired)
        sequence = value.get("event_sequence", 0)
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise IntegrityError("event_sequence must be a non-negative integer")
        maximum_sequence = max(
            (
                record.sequence
                for history in library._histories.values()
                for revision in history
                for record in revision.contradictions
            ),
            default=0,
        )
        if sequence < maximum_sequence:
            raise IntegrityError("event_sequence precedes contradiction history")
        library._event_sequence = sequence
        library._validate_graph()

        active_hashes: dict[str, str] = {}
        for mechanism in library.active_mechanisms:
            prior = active_hashes.get(mechanism.content_hash)
            if prior is not None and prior != mechanism.mechanism_id:
                raise IntegrityError("duplicate active mechanism content is not aliased")
            active_hashes[mechanism.content_hash] = mechanism.mechanism_id
        return library

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            indent=indent,
        )

    @classmethod
    def from_json(cls, value: str | bytes | bytearray) -> MechanismLibrary:
        return cls.from_dict(json.loads(value))

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Atomically persist the library after serializing all integrity fields."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="\n",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_name = stream.name
                stream.write(self.to_json())
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, destination)
        except Exception:
            if temporary_name is not None:
                try:
                    Path(temporary_name).unlink()
                except FileNotFoundError:
                    pass
            raise
        return destination

    save_json = save

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> MechanismLibrary:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    load_json = load

    @staticmethod
    def _scope_key(mechanism: Mechanism) -> str:
        return _canonical_json(
            {
                "domain": mechanism.domain,
                "action": mechanism.action,
                "conditions": [item.to_dict() for item in mechanism.conditions],
            }
        )

    def detect_merge_conflicts(
        self, other: MechanismLibrary
    ) -> tuple[MergeConflict, ...]:
        if not isinstance(other, MechanismLibrary):
            raise TypeError("other must be a MechanismLibrary")
        conflicts: list[MergeConflict] = []
        for mechanism_id in sorted(set(self._histories) & set(other._histories)):
            local = self._histories[mechanism_id]
            incoming = other._histories[mechanism_id]
            for index in range(min(len(local), len(incoming))):
                if local[index].revision_id != incoming[index].revision_id:
                    conflicts.append(
                        MergeConflict(
                            kind="divergent_version",
                            local_mechanism_id=mechanism_id,
                            incoming_mechanism_id=mechanism_id,
                            message=(
                                f"{mechanism_id} version {index + 1} has divergent "
                                "immutable revisions"
                            ),
                        )
                    )
                    break

        for local in self.mechanisms:
            for incoming in other.mechanisms:
                if local.mechanism_id == incoming.mechanism_id:
                    continue
                if local.content_hash == incoming.content_hash:
                    continue
                if self._scope_key(local) != self._scope_key(incoming):
                    continue
                if _canonical_json(local.outcome) == _canonical_json(incoming.outcome):
                    continue
                conflicts.append(
                    MergeConflict(
                        kind="incompatible_theory",
                        local_mechanism_id=local.mechanism_id,
                        incoming_mechanism_id=incoming.mechanism_id,
                        message=(
                            f"{local.mechanism_id} and {incoming.mechanism_id} assign "
                            "different effects to the same domain/action/applicability scope"
                        ),
                    )
                )

        for incoming_id in sorted(other._histories):
            if incoming_id not in self._aliases:
                continue
            local = self.get(incoming_id)
            incoming = other.get(incoming_id)
            if local.content_hash != incoming.content_hash:
                conflicts.append(
                    MergeConflict(
                        kind="alias_collision",
                        local_mechanism_id=local.mechanism_id,
                        incoming_mechanism_id=incoming.mechanism_id,
                        message=f"incoming mechanism_id {incoming_id!r} collides with a local alias",
                    )
                )
        unique = {
            (
                item.kind,
                item.local_mechanism_id,
                item.incoming_mechanism_id,
                item.message,
            ): item
            for item in conflicts
        }
        return tuple(unique[key] for key in sorted(unique))

    def _merge_compatible(self, other: MechanismLibrary) -> MergeResult:
        initial_revisions = self.revision_count
        initial_aliases = len(self._aliases)
        added_mechanisms = 0
        deduplicated = 0
        id_map: dict[str, str] = {}

        for incoming_id in sorted(other._histories):
            incoming_history = other._histories[incoming_id]
            if incoming_id in self._histories:
                local_history = self._histories[incoming_id]
                for revision in incoming_history[len(local_history) :]:
                    self._append(revision)
                id_map[incoming_id] = incoming_id
                continue

            incoming_active = incoming_history[-1]
            duplicate = self._active_with_content(incoming_active.content_hash)
            if duplicate is not None:
                deduplicated += 1
                id_map[incoming_id] = duplicate.mechanism_id
                self._aliases[incoming_id] = duplicate.mechanism_id
                self._augment(
                    duplicate,
                    evidence=incoming_active.evidence,
                    provenance=incoming_active.provenance,
                    contradiction_reason="merged contradiction",
                    revision_reason="merged duplicate evidence",
                )
                continue

            if incoming_id in self._aliases:
                canonical = self._canonical_id(incoming_id)
                id_map[incoming_id] = canonical
                continue
            for revision in incoming_history:
                self._append(revision)
            id_map[incoming_id] = incoming_id
            added_mechanisms += 1

        for alias, target in sorted(other._aliases.items()):
            mapped_target = id_map.get(other._canonical_id(target), other._canonical_id(target))
            if alias in self._histories:
                continue
            existing = self._aliases.get(alias)
            if existing is not None and self._canonical_id(existing) != mapped_target:
                raise MechanismConflictError(f"alias {alias!r} has incompatible targets")
            self._aliases[alias] = mapped_target

        self._event_sequence = max(self._event_sequence, other._event_sequence)
        self._validate_graph()
        return MergeResult(
            added_mechanisms=added_mechanisms,
            added_versions=self.revision_count - initial_revisions,
            deduplicated_mechanisms=deduplicated,
            aliases_added=len(self._aliases) - initial_aliases,
        )

    def merge(self, other: MechanismLibrary) -> MergeResult:
        """Transactionally merge compatible histories or raise before mutation."""

        conflicts = self.detect_merge_conflicts(other)
        if conflicts:
            raise MergeConflictError(conflicts)
        working = MechanismLibrary.from_dict(self.to_dict())
        result = working._merge_compatible(other)
        self._histories = working._histories
        self._aliases = working._aliases
        self._event_sequence = working._event_sequence
        return result

    def merged(self, other: MechanismLibrary) -> MechanismLibrary:
        result = MechanismLibrary.from_dict(self.to_dict())
        result.merge(other)
        return result


__all__ = [
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "ApplicabilityCondition",
    "CalibratedConfidence",
    "CompositionError",
    "Condition",
    "ContradictionRecord",
    "DependencyError",
    "EvidenceRef",
    "EvidenceReference",
    "FrozenMap",
    "IntegrityError",
    "Mechanism",
    "MechanismConflictError",
    "MechanismLibrary",
    "MechanismLibraryError",
    "MechanismRecord",
    "MergeConflict",
    "MergeConflictError",
    "MergeResult",
    "ProvenanceRef",
    "ProvenanceReference",
    "SchemaVersionError",
]
