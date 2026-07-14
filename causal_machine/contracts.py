"""Domain-neutral contracts for observations, interventions, and evidence.

Every higher-level subsystem exchanges these immutable records. Content hashes
make provenance explicit and allow mechanism libraries and self-improvement
controllers to reject silently mutated history.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


Scalar = bool | int | float | str | None
_DIGEST_LENGTH = 64
_GENESIS_HASH = "0" * _DIGEST_LENGTH


def _validate_scalar(value: Scalar) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite numbers are not valid evidence values")
    if not isinstance(value, (bool, int, float, str, type(None))):
        raise TypeError(f"unsupported evidence value: {type(value).__name__}")


def _canonical_attributes(
    values: Iterable[tuple[str, Scalar]],
) -> tuple[tuple[str, Scalar], ...]:
    result: list[tuple[str, Scalar]] = []
    seen: set[str] = set()
    for pair in values:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError("attributes must contain key/value pairs")
        key, value = pair
        if not isinstance(key, str) or not key:
            raise ValueError("attribute keys must be non-empty strings")
        if key in seen:
            raise ValueError(f"duplicate attribute key: {key!r}")
        _validate_scalar(value)
        seen.add(key)
        result.append((key, value))
    return tuple(sorted(result))


def _frozen_attributes(
    values: Mapping[str, Scalar] | None,
) -> tuple[tuple[str, Scalar], ...]:
    if values is None:
        return ()
    if not isinstance(values, Mapping):
        raise TypeError("attributes must be a mapping")
    return _canonical_attributes(values.items())


def _validate_text(value: object, name: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str) or (not allow_empty and not value):
        requirement = "a string" if allow_empty else "a non-empty string"
        raise ValueError(f"{name} must be {requirement}")


def _validate_finite_number(value: object, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite")


def _validate_digest(value: object, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != _DIGEST_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Observation:
    observation_id: str
    timestamp: float
    source: str
    raw: str
    attributes: tuple[tuple[str, Scalar], ...] = ()
    confidence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", _canonical_attributes(self.attributes))
        self._validate_integrity()

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "raw": self.raw,
            "attributes": self.attributes,
            "confidence": self.confidence,
        }

    def _validate_integrity(self) -> None:
        _validate_digest(self.observation_id, "observation_id")
        _validate_text(self.source, "source")
        _validate_text(self.raw, "raw", allow_empty=True)
        _validate_finite_number(self.timestamp, "timestamp")
        _validate_finite_number(self.confidence, "confidence")
        canonical_attributes = _canonical_attributes(self.attributes)
        if canonical_attributes != self.attributes:
            raise ValueError("observation attributes are not canonical")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between zero and one")
        expected = content_hash(self._identity_payload())
        if self.observation_id != expected:
            raise ValueError("observation_id does not match observation content")

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            **self._identity_payload(),
        }

    @classmethod
    def create(
        cls,
        *,
        timestamp: float,
        source: str,
        raw: str,
        attributes: Mapping[str, Scalar] | None = None,
        confidence: float = 1.0,
    ) -> "Observation":
        frozen = _frozen_attributes(attributes)
        payload = {
            "timestamp": timestamp,
            "source": source,
            "raw": raw,
            "attributes": frozen,
            "confidence": confidence,
        }
        return cls(
            observation_id=content_hash(payload),
            timestamp=timestamp,
            source=source,
            raw=raw,
            attributes=frozen,
            confidence=confidence,
        )


@dataclass(frozen=True)
class Intervention:
    intervention_id: str
    operator: str
    arguments: tuple[tuple[str, Scalar], ...] = ()
    cost: float = 0.0
    risk: float = 0.0
    reversible: bool = False
    sandboxed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", _canonical_attributes(self.arguments))
        self._validate_integrity()

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "arguments": self.arguments,
            "cost": self.cost,
            "risk": self.risk,
            "reversible": self.reversible,
            "sandboxed": self.sandboxed,
        }

    def _validate_integrity(self) -> None:
        _validate_digest(self.intervention_id, "intervention_id")
        _validate_text(self.operator, "operator")
        _validate_finite_number(self.cost, "cost")
        _validate_finite_number(self.risk, "risk")
        canonical_arguments = _canonical_attributes(self.arguments)
        if canonical_arguments != self.arguments:
            raise ValueError("intervention arguments are not canonical")
        if self.cost < 0.0:
            raise ValueError("cost must be finite and non-negative")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("risk must be between zero and one")
        if not isinstance(self.reversible, bool) or not isinstance(self.sandboxed, bool):
            raise ValueError("reversible and sandboxed must be booleans")
        expected = content_hash(self._identity_payload())
        if self.intervention_id != expected:
            raise ValueError("intervention_id does not match intervention content")

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_id": self.intervention_id,
            **self._identity_payload(),
        }

    @classmethod
    def create(
        cls,
        operator: str,
        *,
        arguments: Mapping[str, Scalar] | None = None,
        cost: float = 0.0,
        risk: float = 0.0,
        reversible: bool = False,
        sandboxed: bool = False,
    ) -> "Intervention":
        frozen = _frozen_attributes(arguments)
        payload = {
            "operator": operator,
            "arguments": frozen,
            "cost": cost,
            "risk": risk,
            "reversible": reversible,
            "sandboxed": sandboxed,
        }
        return cls(
            intervention_id=content_hash(payload),
            operator=operator,
            arguments=frozen,
            cost=cost,
            risk=risk,
            reversible=reversible,
            sandboxed=sandboxed,
        )


@dataclass(frozen=True)
class StateChange:
    entity_id: str
    variable: str
    before: Scalar
    after: Scalar

    def __post_init__(self) -> None:
        self._validate_integrity()

    def _validate_integrity(self) -> None:
        _validate_text(self.entity_id, "entity_id")
        _validate_text(self.variable, "variable")
        _validate_scalar(self.before)
        _validate_scalar(self.after)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "variable": self.variable,
            "before": self.before,
            "after": self.after,
        }


@dataclass(frozen=True)
class Consequence:
    observations: tuple[Observation, ...] = ()
    state_changes: tuple[StateChange, ...] = ()
    utility: float = 0.0
    risk: float = 0.0
    terminal: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "state_changes", tuple(self.state_changes))
        self._validate_integrity()

    def _validate_integrity(self) -> None:
        _validate_finite_number(self.utility, "utility")
        _validate_finite_number(self.risk, "risk")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("risk must be between zero and one")
        if not isinstance(self.terminal, bool):
            raise ValueError("terminal must be a boolean")
        for observation in self.observations:
            if not isinstance(observation, Observation):
                raise TypeError("consequence observations must be Observation records")
            observation._validate_integrity()
        for change in self.state_changes:
            if not isinstance(change, StateChange):
                raise TypeError("consequence state_changes must be StateChange records")
            change._validate_integrity()

    @property
    def consequence_id(self) -> str:
        self._validate_integrity()
        return content_hash(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations": tuple(item.to_dict() for item in self.observations),
            "state_changes": tuple(item.to_dict() for item in self.state_changes),
            "utility": self.utility,
            "risk": self.risk,
            "terminal": self.terminal,
        }


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    prior_state_hash: str
    intervention: Intervention
    consequence: Consequence
    parent_evidence_ids: tuple[str, ...] = ()
    environment: str = "unknown"

    def __post_init__(self) -> None:
        parents = tuple(self.parent_evidence_ids)
        if any(not isinstance(parent, str) for parent in parents):
            raise TypeError("parent_evidence_ids must contain strings")
        canonical_parents = tuple(sorted(set(parents)))
        object.__setattr__(self, "parent_evidence_ids", canonical_parents)
        self._validate_integrity()

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "prior_state_hash": self.prior_state_hash,
            "intervention": self.intervention.to_dict(),
            "consequence": self.consequence.to_dict(),
            "parent_evidence_ids": self.parent_evidence_ids,
            "environment": self.environment,
        }

    def _validate_integrity(self) -> None:
        _validate_digest(self.evidence_id, "evidence_id")
        _validate_digest(self.prior_state_hash, "prior_state_hash")
        _validate_text(self.environment, "environment")
        if not isinstance(self.intervention, Intervention):
            raise TypeError("evidence intervention must be an Intervention record")
        if not isinstance(self.consequence, Consequence):
            raise TypeError("evidence consequence must be a Consequence record")
        self.intervention._validate_integrity()
        self.consequence._validate_integrity()
        canonical_parents = tuple(sorted(set(self.parent_evidence_ids)))
        if canonical_parents != self.parent_evidence_ids:
            raise ValueError("parent_evidence_ids are not canonical")
        for parent in self.parent_evidence_ids:
            _validate_digest(parent, "parent evidence ID")
        expected = content_hash(self._identity_payload())
        if self.evidence_id != expected:
            raise ValueError("evidence_id does not match evidence content")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            **self._identity_payload(),
        }

    @classmethod
    def create(
        cls,
        *,
        prior_state: Mapping[str, Any],
        intervention: Intervention,
        consequence: Consequence,
        parent_evidence_ids: Iterable[str] = (),
        environment: str,
    ) -> "Evidence":
        prior_hash = content_hash(prior_state)
        parents = tuple(sorted(set(parent_evidence_ids)))
        body = {
            "prior_state_hash": prior_hash,
            "intervention": intervention.to_dict(),
            "consequence": consequence.to_dict(),
            "parent_evidence_ids": parents,
            "environment": environment,
        }
        return cls(
            evidence_id=content_hash(body),
            prior_state_hash=prior_hash,
            intervention=intervention,
            consequence=consequence,
            parent_evidence_ids=parents,
            environment=environment,
        )


def _ledger_entry_hash(sequence: int, previous_hash: str, evidence: Evidence) -> str:
    return content_hash(
        {
            "sequence": sequence,
            "previous_hash": previous_hash,
            "evidence": evidence.to_dict(),
        }
    )


def _require_fields(
    value: object,
    expected_fields: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be an object")
    actual_fields = set(value)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields, key=repr)
        unexpected = sorted(actual_fields - expected_fields, key=repr)
        details: list[str] = []
        if missing:
            details.append(f"missing {missing}")
        if unexpected:
            details.append(f"unexpected {unexpected}")
        raise ValueError(f"invalid {context} fields: {', '.join(details)}")
    return dict(value)


def _require_list(value: object, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    return value


def _decode_attributes(value: object, context: str) -> tuple[tuple[str, Scalar], ...]:
    pairs = _require_list(value, context)
    decoded: list[tuple[str, Scalar]] = []
    for index, pair in enumerate(pairs):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{context}[{index}] must be a two-item list")
        decoded.append((pair[0], pair[1]))
    return tuple(decoded)


def _decode_evidence(value: object, context: str) -> Evidence:
    raw = _require_fields(
        value,
        {
            "evidence_id",
            "prior_state_hash",
            "intervention",
            "consequence",
            "parent_evidence_ids",
            "environment",
        },
        context,
    )
    intervention_raw = _require_fields(
        raw["intervention"],
        {
            "intervention_id",
            "operator",
            "arguments",
            "cost",
            "risk",
            "reversible",
            "sandboxed",
        },
        f"{context}.intervention",
    )
    intervention = Intervention(
        intervention_id=intervention_raw["intervention_id"],
        operator=intervention_raw["operator"],
        arguments=_decode_attributes(
            intervention_raw["arguments"],
            f"{context}.intervention.arguments",
        ),
        cost=intervention_raw["cost"],
        risk=intervention_raw["risk"],
        reversible=intervention_raw["reversible"],
        sandboxed=intervention_raw["sandboxed"],
    )

    consequence_raw = _require_fields(
        raw["consequence"],
        {"observations", "state_changes", "utility", "risk", "terminal"},
        f"{context}.consequence",
    )
    observations: list[Observation] = []
    for index, item in enumerate(
        _require_list(
            consequence_raw["observations"],
            f"{context}.consequence.observations",
        )
    ):
        observation_context = f"{context}.consequence.observations[{index}]"
        observation_raw = _require_fields(
            item,
            {
                "observation_id",
                "timestamp",
                "source",
                "raw",
                "attributes",
                "confidence",
            },
            observation_context,
        )
        observations.append(
            Observation(
                observation_id=observation_raw["observation_id"],
                timestamp=observation_raw["timestamp"],
                source=observation_raw["source"],
                raw=observation_raw["raw"],
                attributes=_decode_attributes(
                    observation_raw["attributes"],
                    f"{observation_context}.attributes",
                ),
                confidence=observation_raw["confidence"],
            )
        )

    changes: list[StateChange] = []
    for index, item in enumerate(
        _require_list(
            consequence_raw["state_changes"],
            f"{context}.consequence.state_changes",
        )
    ):
        change_context = f"{context}.consequence.state_changes[{index}]"
        change_raw = _require_fields(
            item,
            {"entity_id", "variable", "before", "after"},
            change_context,
        )
        changes.append(
            StateChange(
                entity_id=change_raw["entity_id"],
                variable=change_raw["variable"],
                before=change_raw["before"],
                after=change_raw["after"],
            )
        )

    consequence = Consequence(
        observations=tuple(observations),
        state_changes=tuple(changes),
        utility=consequence_raw["utility"],
        risk=consequence_raw["risk"],
        terminal=consequence_raw["terminal"],
    )
    parents = tuple(
        _require_list(raw["parent_evidence_ids"], f"{context}.parent_evidence_ids")
    )
    return Evidence(
        evidence_id=raw["evidence_id"],
        prior_state_hash=raw["prior_state_hash"],
        intervention=intervention,
        consequence=consequence,
        parent_evidence_ids=parents,
        environment=raw["environment"],
    )


@dataclass(frozen=True)
class LedgerEntry:
    sequence: int
    previous_hash: str
    evidence: Evidence
    entry_hash: str

    def __post_init__(self) -> None:
        self._validate_integrity()

    def _validate_integrity(self) -> None:
        if type(self.sequence) is not int or self.sequence < 0:
            raise ValueError("ledger sequence must be a non-negative integer")
        _validate_digest(self.previous_hash, "previous_hash")
        _validate_digest(self.entry_hash, "entry_hash")
        if not isinstance(self.evidence, Evidence):
            raise TypeError("ledger evidence must be an Evidence record")
        self.evidence._validate_integrity()
        expected = _ledger_entry_hash(
            self.sequence,
            self.previous_hash,
            self.evidence,
        )
        if self.entry_hash != expected:
            raise ValueError("entry_hash does not match complete evidence content")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "previous_hash": self.previous_hash,
            "evidence": self.evidence.to_dict(),
            "entry_hash": self.entry_hash,
        }


class EvidenceLedger:
    """Append-only, hash-chained evidence storage.

    Internal verification detects mutation and reordering. Detecting deletion of a
    valid suffix requires a previously stored external head or count anchor.
    """

    FORMAT_VERSION = 2

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def head_hash(self) -> str:
        return self._entries[-1].entry_hash if self._entries else _GENESIS_HASH

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def manifest(self) -> dict[str, int | str]:
        """Return an integrity anchor intended for storage outside the ledger file."""
        if not self.verify():
            raise ValueError("cannot anchor an invalid evidence ledger")
        return {
            "format": self.FORMAT_VERSION,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
        }

    def append(self, evidence: Evidence) -> LedgerEntry:
        if not isinstance(evidence, Evidence):
            raise TypeError("ledger evidence must be an Evidence record")
        evidence._validate_integrity()
        previous = self.head_hash
        sequence = self.entry_count
        entry = LedgerEntry(
            sequence=sequence,
            previous_hash=previous,
            evidence=evidence,
            entry_hash=_ledger_entry_hash(sequence, previous, evidence),
        )
        self._entries.append(entry)
        return entry

    def verify(
        self,
        *,
        expected_head: str | None = None,
        expected_count: int | None = None,
    ) -> bool:
        if expected_count is not None and (
            type(expected_count) is not int or expected_count < 0
        ):
            return False
        if expected_head is not None:
            try:
                _validate_digest(expected_head, "expected_head")
            except ValueError:
                return False
        if expected_count is not None and self.entry_count != expected_count:
            return False

        previous = _GENESIS_HASH
        for sequence, entry in enumerate(self._entries):
            if not isinstance(entry, LedgerEntry):
                return False
            try:
                entry._validate_integrity()
                expected = _ledger_entry_hash(sequence, previous, entry.evidence)
            except (TypeError, ValueError):
                return False
            if (
                entry.sequence != sequence
                or entry.previous_hash != previous
                or entry.entry_hash != expected
            ):
                return False
            previous = entry.entry_hash
        return expected_head is None or previous == expected_head

    def save(self, path: str | Path) -> None:
        if not self.verify():
            raise ValueError("cannot save an invalid evidence ledger")
        payload = {
            "format": self.FORMAT_VERSION,
            "entries": [entry.to_dict() for entry in self._entries],
        }
        serialized = json.dumps(payload, indent=2, ensure_ascii=True)
        target = Path(path)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, target)
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_head: str | None = None,
        expected_count: int | None = None,
        expected_manifest: Mapping[str, Any] | None = None,
    ) -> "EvidenceLedger":
        if expected_manifest is not None:
            manifest = _require_fields(
                expected_manifest,
                {"format", "entry_count", "head_hash"},
                "expected manifest",
            )
            if manifest["format"] != cls.FORMAT_VERSION:
                raise ValueError("expected manifest format does not match ledger format")
            manifest_head = manifest["head_hash"]
            manifest_count = manifest["entry_count"]
            if expected_head is not None and expected_head != manifest_head:
                raise ValueError("conflicting expected ledger heads")
            if expected_count is not None and expected_count != manifest_count:
                raise ValueError("conflicting expected ledger counts")
            expected_head = manifest_head
            expected_count = manifest_count
        if expected_count is not None and (
            type(expected_count) is not int or expected_count < 0
        ):
            raise ValueError("expected_count must be a non-negative integer")
        if expected_head is not None:
            _validate_digest(expected_head, "expected_head")

        payload = _require_fields(
            json.loads(Path(path).read_text(encoding="utf-8")),
            {"format", "entries"},
            "evidence ledger",
        )
        if payload["format"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported evidence ledger format")
        entries = _require_list(payload["entries"], "evidence ledger entries")
        ledger = cls()
        for index, value in enumerate(entries):
            context = f"evidence ledger entry {index}"
            try:
                raw = _require_fields(
                    value,
                    {"sequence", "previous_hash", "evidence", "entry_hash"},
                    context,
                )
                evidence = _decode_evidence(raw["evidence"], f"{context}.evidence")
                entry = LedgerEntry(
                    sequence=raw["sequence"],
                    previous_hash=raw["previous_hash"],
                    evidence=evidence,
                    entry_hash=raw["entry_hash"],
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid {context}: {error}") from error
            ledger._entries.append(entry)
        if not ledger.verify(
            expected_head=expected_head,
            expected_count=expected_count,
        ):
            raise ValueError("evidence ledger integrity check failed")
        return ledger
