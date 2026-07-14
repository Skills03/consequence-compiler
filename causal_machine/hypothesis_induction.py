"""Intervention-aware structural hypothesis induction.

The ontology deliberately reports state transitions without assigning causal
direction.  This module turns those transitions into a conservative version
space of structural explanations.  Observations can rank explanations, but a
hypothesis is only compiled to :mod:`causal_machine.process_dsl` when suitable
interventions identify its directed edges.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Hashable, Iterable, Mapping, Sequence

from .ontology import Event, OntologySnapshot, StateTransitionPattern
from .process_dsl import (
    AllOf,
    Compare,
    CompareOp,
    DelayedEffect,
    Process,
    ProcessProgram,
    Ref,
    SetEffect,
    ValueType,
    Variable,
)


__all__ = [
    "ContextCondition",
    "HypothesisInducer",
    "HypothesisInductionConfig",
    "HypothesisKind",
    "HypothesisScore",
    "HypothesisStatus",
    "HypothesisType",
    "HypothesisVersionSpace",
    "InterventionEvidence",
    "StructuralHypothesis",
    "UnidentifiableHypothesisError",
    "compile_hypothesis",
    "generate_hypotheses",
    "generate_structural_hypotheses",
    "induce_hypotheses",
    "induce_structural_hypotheses",
]


_IDENTIFIER_PART = re.compile(r"[^A-Za-z0-9_.-]+")


class HypothesisType(str, Enum):
    """Closed set of structural explanations considered by the inducer."""

    DIRECT = "direct"
    MEDIATED = "mediated"
    DELAYED = "delayed"
    CONTEXT_DEPENDENT = "context_dependent"
    LATENT_COMMON_CAUSE = "latent_common_cause"
    LATENT_CONFOUNDER = "latent_common_cause"


HypothesisKind = HypothesisType


class HypothesisStatus(str, Enum):
    """Ranking and identification state within one endpoint version space."""

    SUPPORTED = "supported"
    PLAUSIBLE = "plausible"
    UNIDENTIFIABLE = "unidentifiable"
    REJECTED = "rejected"


class UnidentifiableHypothesisError(RuntimeError):
    """Raised when an observational or latent explanation is compiled."""


def _validate_probability(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be finite and between zero and one")
    return normalized


def _freeze_values(
    values: Mapping[str, Hashable] | None,
    label: str,
) -> Mapping[str, Hashable]:
    result: dict[str, Hashable] = {}
    for raw_name, value in (values or {}).items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{label} keys must be non-empty strings")
        name = raw_name.strip()
        try:
            hash(value)
        except TypeError as error:
            raise TypeError(f"{label}[{name!r}] must be hashable") from error
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{label}[{name!r}] must be finite")
        result[name] = value
    return MappingProxyType(dict(sorted(result.items())))


@dataclass(frozen=True, slots=True)
class ContextCondition:
    """One observed context stratum in which an edge is active."""

    variable: str
    value: Hashable

    def __post_init__(self) -> None:
        if not isinstance(self.variable, str) or not self.variable.strip():
            raise ValueError("context variable must be a non-empty string")
        try:
            hash(self.value)
        except TypeError as error:
            raise TypeError("context value must be hashable") from error
        object.__setattr__(self, "variable", self.variable.strip())


@dataclass(frozen=True, slots=True)
class InterventionEvidence:
    """A finite observed state under an optional perfect intervention.

    ``values`` may omit the intervened variables; their assigned values are
    merged automatically.  ``context`` is also merged into the observed state
    but remains available separately to make context-specific tests explicit.
    ``delay`` is discrete elapsed time from intervention to observation.
    """

    intervention: Mapping[str, Hashable] = field(default_factory=dict)
    values: Mapping[str, Hashable] = field(default_factory=dict)
    environment: str = "experimental"
    weight: float = 1.0
    delay: int | None = None
    context: Mapping[str, Hashable] = field(default_factory=dict)

    def __post_init__(self) -> None:
        intervention = _freeze_values(self.intervention, "intervention")
        context = _freeze_values(self.context, "context")
        merged = dict(_freeze_values(self.values, "values"))
        for name, value in intervention.items():
            if name in merged and merged[name] != value:
                raise ValueError(
                    f"values[{name!r}] disagrees with its intervention assignment"
                )
            merged[name] = value
        for name, value in context.items():
            if name in merged and merged[name] != value:
                raise ValueError(f"values[{name!r}] disagrees with context")
            merged[name] = value
        if not isinstance(self.environment, str) or not self.environment.strip():
            raise ValueError("environment must be a non-empty string")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise TypeError("weight must be a real number")
        weight = float(self.weight)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("weight must be finite and positive")
        if self.delay is not None and (type(self.delay) is not int or self.delay < 0):
            raise ValueError("delay must be a non-negative integer or None")
        object.__setattr__(self, "intervention", intervention)
        object.__setattr__(self, "values", MappingProxyType(dict(sorted(merged.items()))))
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "environment", self.environment.strip())
        object.__setattr__(self, "weight", weight)

    @property
    def is_interventional(self) -> bool:
        return bool(self.intervention)

    @property
    def interventions(self) -> Mapping[str, Hashable]:
        return self.intervention

    @property
    def outcomes(self) -> Mapping[str, Hashable]:
        return self.values

    @classmethod
    def observed(
        cls,
        values: Mapping[str, Hashable],
        *,
        environment: str = "observational",
        weight: float = 1.0,
        context: Mapping[str, Hashable] | None = None,
    ) -> "InterventionEvidence":
        return cls(
            values=values,
            environment=environment,
            weight=weight,
            context=context or {},
        )

    @classmethod
    def do(
        cls,
        variable: str,
        value: Hashable,
        outcomes: Mapping[str, Hashable],
        *,
        environment: str = "experimental",
        weight: float = 1.0,
        delay: int | None = None,
        context: Mapping[str, Hashable] | None = None,
    ) -> "InterventionEvidence":
        return cls(
            intervention={variable: value},
            values=outcomes,
            environment=environment,
            weight=weight,
            delay=delay,
            context=context or {},
        )


@dataclass(frozen=True, slots=True)
class HypothesisInductionConfig:
    """Conservative generation and ranking controls."""

    max_delay: int = 8
    min_pair_support: int = 1
    score_tolerance: float = 0.06
    minimum_supported_score: float = 0.50
    minimum_intervention_fit: float = 0.70
    minimum_effect_strength: float = 0.40
    mdl_weight: float = 0.008
    max_candidates: int = 512

    def __post_init__(self) -> None:
        if type(self.max_delay) is not int or self.max_delay < 1:
            raise ValueError("max_delay must be a positive integer")
        if type(self.min_pair_support) is not int or self.min_pair_support < 1:
            raise ValueError("min_pair_support must be a positive integer")
        if type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")
        for name in (
            "score_tolerance",
            "minimum_supported_score",
            "minimum_intervention_fit",
            "minimum_effect_strength",
        ):
            value = getattr(self, name)
            if name == "score_tolerance":
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("score_tolerance must be finite and non-negative")
            else:
                object.__setattr__(self, name, _validate_probability(name, value))
        if (
            isinstance(self.mdl_weight, bool)
            or not isinstance(self.mdl_weight, (int, float))
            or not math.isfinite(self.mdl_weight)
            or self.mdl_weight < 0.0
        ):
            raise ValueError("mdl_weight must be finite and non-negative")
        object.__setattr__(self, "score_tolerance", float(self.score_tolerance))
        object.__setattr__(self, "mdl_weight", float(self.mdl_weight))


@dataclass(frozen=True, slots=True)
class HypothesisScore:
    """Auditable components of a structural-hypothesis score."""

    likelihood: float
    contradictions: float
    contradiction_rate: float
    intervention_fit: float
    intervention_tests: int
    invariance: float
    mdl: float
    mdl_penalty: float
    support: float
    total: float

    @property
    def mdl_bits(self) -> float:
        return self.mdl

    @property
    def description_length_bits(self) -> float:
        return self.mdl

    @property
    def log_likelihood(self) -> float:
        return math.log(max(1e-12, self.likelihood))


@dataclass(frozen=True, slots=True)
class StructuralHypothesis:
    """One typed explanation, including its evidence and executable status."""

    id: str
    kind: HypothesisType
    source: StateTransitionPattern
    target: StateTransitionPattern
    score: HypothesisScore
    mediators: tuple[StateTransitionPattern, ...] = ()
    delay: int = 0
    edge_delays: tuple[int, ...] = ()
    context: ContextCondition | None = None
    supporting_event_ids: tuple[str, ...] = ()
    contradicting_event_ids: tuple[str, ...] = ()
    identifiable: bool = False
    identifiability_reason: str = ""
    status: HypothesisStatus = HypothesisStatus.PLAUSIBLE
    program: ProcessProgram | None = field(default=None, compare=False)
    variable_domains: tuple[tuple[str, tuple[Hashable, ...]], ...] = field(
        default=(), repr=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "mediators", tuple(self.mediators))
        object.__setattr__(self, "edge_delays", tuple(self.edge_delays))
        object.__setattr__(self, "supporting_event_ids", tuple(self.supporting_event_ids))
        object.__setattr__(
            self, "contradicting_event_ids", tuple(self.contradicting_event_ids)
        )
        if not isinstance(self.kind, HypothesisType):
            object.__setattr__(self, "kind", HypothesisType(self.kind))
        if not isinstance(self.status, HypothesisStatus):
            object.__setattr__(self, "status", HypothesisStatus(self.status))
        if type(self.delay) is not int or self.delay < 0:
            raise ValueError("hypothesis delay must be a non-negative integer")
        if any(type(value) is not int or value < 0 for value in self.edge_delays):
            raise ValueError("edge delays must be non-negative integers")
        if self.kind is HypothesisType.MEDIATED and not self.mediators:
            raise ValueError("mediated hypotheses require at least one mediator")
        if self.kind is HypothesisType.CONTEXT_DEPENDENT and self.context is None:
            raise ValueError("context-dependent hypotheses require a context")
        if self.kind is HypothesisType.LATENT_COMMON_CAUSE and self.identifiable:
            raise ValueError("a latent-common-cause explanation cannot be identifiable")
        if self.program is not None and not self.identifiable:
            raise ValueError("unidentifiable hypotheses cannot carry a process program")

    @property
    def type(self) -> HypothesisType:
        return self.kind

    @property
    def hypothesis_type(self) -> HypothesisType:
        return self.kind

    @property
    def cause(self) -> StateTransitionPattern:
        return self.source

    @property
    def effect(self) -> StateTransitionPattern:
        return self.target

    @property
    def source_variable(self) -> str:
        return self.source.state_variable_id

    @property
    def target_variable(self) -> str:
        return self.target.state_variable_id

    @property
    def is_delayed(self) -> bool:
        return self.delay > 0

    @property
    def is_unidentifiable(self) -> bool:
        return not self.identifiable

    @property
    def compiled(self) -> bool:
        return self.program is not None

    @property
    def process_program(self) -> ProcessProgram | None:
        return self.program

    @property
    def mechanism_types(self) -> tuple[HypothesisType, ...]:
        result = [self.kind]
        if self.delay > 0 and self.kind is not HypothesisType.DELAYED:
            result.append(HypothesisType.DELAYED)
        return tuple(result)

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        if self.kind is HypothesisType.LATENT_COMMON_CAUSE:
            return ()
        nodes = (self.source, *self.mediators, self.target)
        return tuple(
            (left.state_variable_id, right.state_variable_id)
            for left, right in zip(nodes, nodes[1:])
        )

    def compile(self) -> ProcessProgram:
        if self.program is None:
            raise UnidentifiableHypothesisError(
                self.identifiability_reason
                or f"hypothesis {self.id!r} is not supported and identifiable"
            )
        return self.program


@dataclass(frozen=True, slots=True)
class _EvidenceRow:
    intervention: Mapping[str, Hashable]
    values: Mapping[str, Hashable]
    environment: str
    weight: float
    delay: int | None


@dataclass(frozen=True, slots=True)
class _Candidate:
    kind: HypothesisType
    source: StateTransitionPattern
    target: StateTransitionPattern
    mediators: tuple[StateTransitionPattern, ...] = ()
    delay: int = 0
    edge_delays: tuple[int, ...] = ()
    context: ContextCondition | None = None

    @property
    def nodes(self) -> tuple[StateTransitionPattern, ...]:
        return (self.source, *self.mediators, self.target)

    @property
    def edges(self) -> tuple[tuple[StateTransitionPattern, StateTransitionPattern], ...]:
        if self.kind is HypothesisType.LATENT_COMMON_CAUSE:
            return ()
        return tuple(zip(self.nodes, self.nodes[1:]))


@dataclass(frozen=True, slots=True)
class _Occurrence:
    event: Event
    event_index: int
    pattern: StateTransitionPattern


@dataclass(frozen=True, slots=True)
class _Fit:
    correct: float = 0.0
    total: float = 0.0
    supporting_ids: tuple[str, ...] = ()
    contradicting_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _DirectionalTest:
    fit: float
    strength: float
    rows: float
    informative: bool
    contradictions: float


@dataclass(frozen=True, slots=True)
class HypothesisVersionSpace:
    """Ranked hypotheses while retaining both active and rejected alternatives."""

    hypotheses: tuple[StructuralHypothesis, ...]
    score_tolerance: float
    revision: int = 0
    query: tuple[str, str] | None = None
    _events: tuple[Event, ...] = field(default=(), repr=False, compare=False)
    _patterns: tuple[StateTransitionPattern, ...] = field(
        default=(), repr=False, compare=False
    )
    _rows: tuple[_EvidenceRow, ...] = field(default=(), repr=False, compare=False)
    _config: HypothesisInductionConfig = field(
        default_factory=HypothesisInductionConfig, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        hypotheses = tuple(
            sorted(self.hypotheses, key=lambda item: (-item.score.total, item.id))
        )
        if not hypotheses:
            raise ValueError("a hypothesis version space cannot be empty")
        if self.score_tolerance < 0.0 or not math.isfinite(self.score_tolerance):
            raise ValueError("score_tolerance must be finite and non-negative")
        object.__setattr__(self, "hypotheses", hypotheses)

    @property
    def candidates(self) -> tuple[StructuralHypothesis, ...]:
        return self.hypotheses

    @property
    def candidate_hypotheses(self) -> tuple[StructuralHypothesis, ...]:
        return self.hypotheses

    @property
    def best(self) -> StructuralHypothesis:
        return self.hypotheses[0]

    @property
    def plausible(self) -> tuple[StructuralHypothesis, ...]:
        return tuple(
            item for item in self.hypotheses if item.status is not HypothesisStatus.REJECTED
        )

    @property
    def plausible_hypotheses(self) -> tuple[StructuralHypothesis, ...]:
        return self.plausible

    @property
    def active(self) -> tuple[StructuralHypothesis, ...]:
        return self.plausible

    @property
    def supported(self) -> tuple[StructuralHypothesis, ...]:
        return tuple(
            item for item in self.hypotheses if item.status is HypothesisStatus.SUPPORTED
        )

    @property
    def rejected(self) -> tuple[StructuralHypothesis, ...]:
        return tuple(
            item for item in self.hypotheses if item.status is HypothesisStatus.REJECTED
        )

    @property
    def unidentifiable(self) -> tuple[StructuralHypothesis, ...]:
        return tuple(item for item in self.hypotheses if not item.identifiable)

    @property
    def compiled_programs(self) -> tuple[ProcessProgram, ...]:
        return tuple(item.program for item in self.supported if item.program is not None)

    @property
    def evidence_count(self) -> int:
        return len(self._rows)

    def explanations(
        self,
        source: str,
        target: str,
        *,
        include_rejected: bool = True,
    ) -> tuple[StructuralHypothesis, ...]:
        endpoint_set = {source, target}
        pool = self.hypotheses if include_rejected else self.plausible
        return tuple(
            item
            for item in pool
            if {item.source_variable, item.target_variable} == endpoint_set
        )

    def best_for(self, source: str, target: str) -> StructuralHypothesis:
        candidates = self.explanations(source, target)
        if not candidates:
            raise KeyError((source, target))
        return candidates[0]

    def identifies_edge(self, source: str, target: str) -> bool:
        candidates = self.explanations(source, target, include_rejected=False)
        return bool(candidates) and all(
            item.identifiable and (source, target) in item.edges for item in candidates
        )

    def update(self, intervention_evidence: Any) -> "HypothesisVersionSpace":
        """Return a cumulative revision using the configuration that created this one."""

        return HypothesisInducer(self._config).update(self, intervention_evidence)


class _AliasResolver:
    def __init__(self, patterns: Sequence[StateTransitionPattern]) -> None:
        exact = {item.state_variable_id for item in patterns}
        candidates: dict[str, set[str]] = defaultdict(set)
        for item in patterns:
            candidates[item.attribute].add(item.state_variable_id)
            candidates[f"{item.entity_id}.{item.attribute}"].add(item.state_variable_id)
        aliases = {
            alias: next(iter(values))
            for alias, values in candidates.items()
            if len(values) == 1
        }
        self._exact = exact
        self._aliases = aliases

    def resolve(self, name: str) -> str:
        if name in self._exact:
            return name
        return self._aliases.get(name, name)

    def is_known(self, name: str) -> bool:
        return name in self._exact

    def mapping(self, values: Mapping[str, Hashable]) -> Mapping[str, Hashable]:
        result: dict[str, Hashable] = {}
        for name, value in values.items():
            canonical = self.resolve(name)
            if canonical in result and result[canonical] != value:
                raise ValueError(f"conflicting evidence aliases for {canonical!r}")
            result[canonical] = value
        return MappingProxyType(dict(sorted(result.items())))


def _pattern_key(item: StateTransitionPattern) -> tuple[str, str, str, str, str]:
    return (
        item.state_variable_id,
        item.entity_id,
        item.attribute,
        str(item.before),
        str(item.after),
    )


def _pattern_from_change(change: Any) -> StateTransitionPattern:
    return StateTransitionPattern(
        state_variable_id=change.state_variable_id,
        entity_id=change.entity_id,
        attribute=change.attribute,
        before=change.before,
        after=change.after,
    )


def _coerce_events_and_patterns(
    events: OntologySnapshot | Iterable[Event] | Iterable[StateTransitionPattern],
    patterns: Iterable[StateTransitionPattern] | None,
) -> tuple[tuple[Event, ...], tuple[StateTransitionPattern, ...]]:
    if isinstance(events, OntologySnapshot):
        event_tuple = tuple(events.events)
        supplied_patterns = tuple(patterns or ())
        if not supplied_patterns:
            supplied_patterns = tuple(
                transition
                for process in events.processes
                for transition in process.transitions
            )
    else:
        materialized = tuple(events)
        if materialized and all(isinstance(item, StateTransitionPattern) for item in materialized):
            if patterns is not None:
                raise ValueError("patterns were supplied twice")
            event_tuple = ()
            supplied_patterns = materialized
        else:
            if any(not isinstance(item, Event) for item in materialized):
                raise TypeError("events must contain ontology Event values")
            event_tuple = materialized
            supplied_patterns = tuple(patterns or ())
    if any(not isinstance(item, StateTransitionPattern) for item in supplied_patterns):
        raise TypeError("patterns must contain StateTransitionPattern values")
    derived = tuple(
        _pattern_from_change(change)
        for event in event_tuple
        for change in event.changes
    )
    unique = {item: item for item in (*supplied_patterns, *derived)}
    pattern_tuple = tuple(sorted(unique.values(), key=_pattern_key))
    if len({item.state_variable_id for item in pattern_tuple}) < 2:
        raise ValueError("hypothesis induction requires at least two state variables")
    return event_tuple, pattern_tuple


def _special_evidence_mapping(item: Mapping[str, Any]) -> bool:
    return bool(
        {"intervention", "interventions", "values", "outcomes", "observed", "context"}
        & set(item)
    )


def _mapping_row(item: Mapping[str, Any]) -> InterventionEvidence:
    if not _special_evidence_mapping(item):
        return InterventionEvidence.observed(item)
    intervention = item.get("intervention", item.get("interventions", {}))
    values = item.get("values", item.get("outcomes", item.get("observed", {})))
    if not isinstance(intervention, Mapping) or not isinstance(values, Mapping):
        raise TypeError("mapped evidence intervention and values must be mappings")
    context = item.get("context", {})
    if not isinstance(context, Mapping):
        raise TypeError("mapped evidence context must be a mapping")
    return InterventionEvidence(
        intervention=intervention,
        values=values,
        environment=item.get("environment", "experimental" if intervention else "observational"),
        weight=item.get("weight", 1.0),
        delay=item.get("delay"),
        context=context,
    )


def _contract_evidence(item: Any, resolver: _AliasResolver) -> InterventionEvidence:
    consequence = item.consequence
    changes = tuple(getattr(consequence, "state_changes", ()))
    values: dict[str, Hashable] = {}
    before_values: dict[str, Hashable] = {}
    for change in changes:
        raw_name = getattr(change, "variable", getattr(change, "state_variable_id", ""))
        entity = getattr(change, "entity_id", "")
        name = resolver.resolve(raw_name)
        if name == raw_name and entity:
            name = resolver.resolve(f"{entity}.{raw_name}")
        values[name] = change.after
        before_values[name] = change.before
    intervention_object = item.intervention
    arguments = dict(getattr(intervention_object, "arguments", ()))
    interventions: dict[str, Hashable] = {}
    for name, value in arguments.items():
        canonical = resolver.resolve(name)
        if canonical != name or canonical in values:
            interventions[canonical] = value
    operator = resolver.resolve(getattr(intervention_object, "operator", ""))
    if operator:
        assigned = arguments.get("value", arguments.get("after"))
        if assigned is None and operator in values:
            assigned = values[operator]
        if assigned is not None and resolver.is_known(operator):
            interventions[operator] = assigned
    del before_values
    return InterventionEvidence(
        intervention=interventions,
        values=values,
        environment=getattr(item, "environment", "experimental"),
    )


def _as_evidence_items(evidence: Any) -> tuple[Any, ...]:
    if evidence is None:
        return ()
    if isinstance(evidence, (_EvidenceRow, InterventionEvidence)):
        return (evidence,)
    if isinstance(evidence, Mapping):
        return (evidence,)
    samples = getattr(evidence, "samples", None)
    if samples is not None and not hasattr(evidence, "intervention"):
        return tuple(samples)
    if hasattr(evidence, "consequence") and hasattr(evidence, "intervention"):
        return (evidence,)
    try:
        return tuple(evidence)
    except TypeError as error:
        raise TypeError("intervention_evidence must be evidence or an iterable") from error


def _normalize_evidence(evidence: Any, resolver: _AliasResolver) -> tuple[_EvidenceRow, ...]:
    rows: list[_EvidenceRow] = []
    for item in _as_evidence_items(evidence):
        if isinstance(item, _EvidenceRow):
            rows.append(item)
            continue
        if isinstance(item, InterventionEvidence):
            normalized = item
        elif isinstance(item, Mapping):
            normalized = _mapping_row(item)
        elif hasattr(item, "consequence") and hasattr(item, "intervention"):
            normalized = _contract_evidence(item, resolver)
        elif hasattr(item, "values") and hasattr(item, "intervention"):
            normalized = InterventionEvidence(
                intervention=getattr(item, "intervention"),
                values=getattr(item, "values"),
                environment=getattr(item, "environment", "experimental"),
                weight=getattr(item, "weight", 1.0),
                delay=getattr(item, "delay", None),
                context=getattr(item, "context", {}),
            )
        else:
            raise TypeError(f"unsupported intervention evidence: {type(item).__name__}")
        rows.append(
            _EvidenceRow(
                intervention=resolver.mapping(normalized.intervention),
                values=resolver.mapping(normalized.values),
                environment=normalized.environment,
                weight=normalized.weight,
                delay=normalized.delay,
            )
        )
    return tuple(rows)


def _event_sort_key(event: Event) -> tuple[float, int, int, str]:
    timestamp = event.timestamp if event.timestamp is not None else float(event.end_observation)
    return (float(timestamp), event.end_observation, event.start_observation, event.id)


def _occurrences(events: Sequence[Event]) -> tuple[_Occurrence, ...]:
    result: list[_Occurrence] = []
    for event_index, event in enumerate(sorted(events, key=_event_sort_key)):
        result.extend(
            _Occurrence(event, event_index, _pattern_from_change(change))
            for change in event.changes
        )
    return tuple(result)


def _lag(left: _Occurrence, right: _Occurrence) -> int:
    if left.event.id == right.event.id:
        return 0
    if left.event.timestamp is not None and right.event.timestamp is not None:
        delta = right.event.timestamp - left.event.timestamp
        if delta > 0.0 and math.isfinite(delta):
            return max(1, int(round(delta)))
    observation_delta = right.event.end_observation - left.event.end_observation
    if observation_delta > 0:
        return observation_delta
    return max(1, right.event_index - left.event_index)


def _nearest_after(
    source: _Occurrence,
    target: StateTransitionPattern,
    occurrences: Sequence[_Occurrence],
    max_delay: int,
) -> tuple[_Occurrence, int] | None:
    candidates: list[tuple[_Occurrence, int]] = []
    for occurrence in occurrences:
        if occurrence.pattern != target:
            continue
        if occurrence.event_index < source.event_index:
            continue
        if occurrence.event_index == source.event_index and occurrence.event.id != source.event.id:
            continue
        lag = _lag(source, occurrence)
        if lag <= max_delay:
            candidates.append((occurrence, lag))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[1], item[0].event_index, item[0].event.id))


def _pair_lags(
    source: StateTransitionPattern,
    target: StateTransitionPattern,
    occurrences: Sequence[_Occurrence],
    max_delay: int,
) -> Counter[int]:
    counts: Counter[int] = Counter()
    for occurrence in occurrences:
        if occurrence.pattern != source:
            continue
        match = _nearest_after(occurrence, target, occurrences, max_delay)
        if match is not None:
            counts[match[1]] += 1
    return counts


def _dominant_positive_lag(counts: Counter[int]) -> int | None:
    positive = [(count, -lag, lag) for lag, count in counts.items() if lag > 0]
    return max(positive)[2] if positive else None


def _row_has_pair(rows: Sequence[_EvidenceRow], left: str, right: str) -> bool:
    return any(left in row.values and right in row.values for row in rows)


def _candidate_signature(candidate: _Candidate) -> tuple[Any, ...]:
    context = (
        (candidate.context.variable, repr(candidate.context.value))
        if candidate.context is not None
        else None
    )
    return (
        candidate.kind.value,
        _pattern_key(candidate.source),
        _pattern_key(candidate.target),
        tuple(_pattern_key(item) for item in candidate.mediators),
        candidate.delay,
        candidate.edge_delays,
        context,
    )


def _candidate_id(candidate: _Candidate) -> str:
    digest = hashlib.sha256(repr(_candidate_signature(candidate)).encode("utf-8")).hexdigest()[:12]
    return f"hyp_{candidate.kind.value}_{digest}"


def _candidate_group(candidate: _Candidate) -> tuple[str, str]:
    return tuple(sorted((candidate.source.state_variable_id, candidate.target.state_variable_id)))


def _matches_query(candidate: _Candidate, query: tuple[str, str] | None) -> bool:
    return query is None or set(_candidate_group(candidate)) == set(query)


def _generate_candidates(
    patterns: Sequence[StateTransitionPattern],
    occurrences: Sequence[_Occurrence],
    rows: Sequence[_EvidenceRow],
    config: HypothesisInductionConfig,
    query: tuple[str, str] | None,
) -> tuple[_Candidate, ...]:
    generated: dict[tuple[Any, ...], _Candidate] = {}
    pair_lags: dict[tuple[StateTransitionPattern, StateTransitionPattern], Counter[int]] = {}

    def lags(left: StateTransitionPattern, right: StateTransitionPattern) -> Counter[int]:
        key = (left, right)
        if key not in pair_lags:
            pair_lags[key] = _pair_lags(left, right, occurrences, config.max_delay)
        return pair_lags[key]

    def add(candidate: _Candidate) -> None:
        if _matches_query(candidate, query):
            generated.setdefault(_candidate_signature(candidate), candidate)

    for left_index, left in enumerate(patterns):
        for right in patterns[left_index + 1 :]:
            if left.state_variable_id == right.state_variable_id:
                continue
            left_lags = lags(left, right)
            right_lags = lags(right, left)
            support = sum(left_lags.values()) + sum(right_lags.values())
            related = (
                support >= config.min_pair_support
                or _row_has_pair(rows, left.state_variable_id, right.state_variable_id)
                or (not occurrences and not rows)
            )
            if not related:
                continue
            add(_Candidate(HypothesisType.DIRECT, left, right))
            add(_Candidate(HypothesisType.DIRECT, right, left))
            for source, target, counts in (
                (left, right, left_lags),
                (right, left, right_lags),
            ):
                delay = _dominant_positive_lag(counts)
                if delay is not None:
                    add(
                        _Candidate(
                            HypothesisType.DELAYED,
                            source,
                            target,
                            delay=delay,
                            edge_delays=(delay,),
                        )
                    )
            latent_left, latent_right = sorted((left, right), key=_pattern_key)
            add(
                _Candidate(
                    HypothesisType.LATENT_COMMON_CAUSE,
                    latent_left,
                    latent_right,
                )
            )

    links: list[tuple[StateTransitionPattern, StateTransitionPattern, int]] = []
    for source in patterns:
        for target in patterns:
            if source.state_variable_id == target.state_variable_id:
                continue
            delay = _dominant_positive_lag(lags(source, target))
            if delay is not None:
                links.append((source, target, delay))
    for source, mediator, first_delay in links:
        for second_source, target, second_delay in links:
            if second_source != mediator:
                continue
            if len(
                {
                    source.state_variable_id,
                    mediator.state_variable_id,
                    target.state_variable_id,
                }
            ) != 3:
                continue
            if not _chain_exists(
                source,
                mediator,
                target,
                (first_delay, second_delay),
                occurrences,
                config.max_delay,
            ):
                continue
            add(
                _Candidate(
                    HypothesisType.MEDIATED,
                    source,
                    target,
                    mediators=(mediator,),
                    delay=first_delay + second_delay,
                    edge_delays=(first_delay, second_delay),
                )
            )

    base_candidates = tuple(generated.values())
    row_domains: dict[str, set[Hashable]] = defaultdict(set)
    for row in rows:
        for variable, value in row.values.items():
            row_domains[variable].add(value)
    for base in base_candidates:
        if base.kind not in (HypothesisType.DIRECT, HypothesisType.DELAYED):
            continue
        involved = {base.source.state_variable_id, base.target.state_variable_id}
        for variable, values in sorted(row_domains.items()):
            if variable in involved or len(values) < 2:
                continue
            if not any(base.source.state_variable_id in row.intervention for row in rows):
                continue
            for value in sorted(values, key=lambda item: (type(item).__name__, repr(item))):
                add(
                    _Candidate(
                        HypothesisType.CONTEXT_DEPENDENT,
                        base.source,
                        base.target,
                        delay=base.delay,
                        edge_delays=base.edge_delays,
                        context=ContextCondition(variable, value),
                    )
                )

    ordered = tuple(
        sorted(generated.values(), key=lambda item: _candidate_signature(item))
    )
    if not ordered:
        raise ValueError("no structurally related transition pairs were found")
    return ordered[: config.max_candidates]


def _chain_exists(
    source: StateTransitionPattern,
    mediator: StateTransitionPattern,
    target: StateTransitionPattern,
    delays: tuple[int, int],
    occurrences: Sequence[_Occurrence],
    max_delay: int,
) -> bool:
    for occurrence in occurrences:
        if occurrence.pattern != source:
            continue
        middle = _nearest_after(occurrence, mediator, occurrences, max_delay)
        if middle is None or middle[1] != delays[0]:
            continue
        end = _nearest_after(middle[0], target, occurrences, max_delay)
        if end is not None and end[1] == delays[1]:
            return True
    return False


def _event_fit(
    candidate: _Candidate,
    occurrences: Sequence[_Occurrence],
    max_delay: int,
) -> _Fit:
    source_occurrences = [item for item in occurrences if item.pattern == candidate.source]
    if not source_occurrences:
        return _Fit()
    correct = 0.0
    support: list[str] = []
    contradictions: list[str] = []
    for source in source_occurrences:
        matched_ids: tuple[str, ...] | None = None
        if candidate.kind is HypothesisType.MEDIATED:
            cursor = source
            ids = [source.event.id]
            matched = True
            for pattern, expected_delay in zip(
                (*candidate.mediators, candidate.target), candidate.edge_delays
            ):
                found = _nearest_after(cursor, pattern, occurrences, max_delay)
                if found is None or found[1] != expected_delay:
                    matched = False
                    break
                cursor = found[0]
                ids.append(cursor.event.id)
            if matched:
                matched_ids = tuple(ids)
        elif candidate.kind is HypothesisType.LATENT_COMMON_CAUSE:
            nearby = [
                item
                for item in occurrences
                if item.pattern == candidate.target
                and abs(item.event_index - source.event_index) <= max_delay
                and (
                    item.event.id == source.event.id
                    or abs(item.event.end_observation - source.event.end_observation)
                    <= max_delay
                )
            ]
            if nearby:
                match = min(
                    nearby,
                    key=lambda item: (abs(item.event_index - source.event_index), item.event.id),
                )
                matched_ids = (source.event.id, match.event.id)
        else:
            expected_delay = candidate.delay
            found = _nearest_after(source, candidate.target, occurrences, max_delay)
            if found is not None and found[1] == expected_delay:
                matched_ids = (source.event.id, found[0].event.id)
        if matched_ids is None:
            contradictions.append(source.event.id)
        else:
            correct += 1.0
            support.extend(matched_ids)
    return _Fit(
        correct=correct,
        total=float(len(source_occurrences)),
        supporting_ids=tuple(dict.fromkeys(support)),
        contradicting_ids=tuple(dict.fromkeys(contradictions)),
    )


def _value_alignment(
    row: _EvidenceRow,
    source: StateTransitionPattern,
    target: StateTransitionPattern,
) -> bool | None:
    source_name = source.state_variable_id
    target_name = target.state_variable_id
    if source_name not in row.values or target_name not in row.values:
        return None
    source_value = row.values[source_name]
    target_value = row.values[target_name]
    if source_value == source.after:
        return target_value == target.after
    if source_value == source.before:
        return target_value == target.before
    return None


def _observational_row_fit(candidate: _Candidate, rows: Sequence[_EvidenceRow]) -> _Fit:
    correct = 0.0
    total = 0.0
    for row in rows:
        if row.intervention:
            continue
        if candidate.context is not None and row.values.get(candidate.context.variable) != candidate.context.value:
            continue
        edges = candidate.edges or ((candidate.source, candidate.target),)
        for source, target in edges:
            aligned = _value_alignment(row, source, target)
            if aligned is None:
                continue
            total += row.weight
            if aligned:
                correct += row.weight
    return _Fit(correct=correct, total=total)


def _context_matches(
    row: _EvidenceRow,
    context: ContextCondition | None,
    invert: bool,
) -> bool:
    if context is None:
        return True
    matches = row.values.get(context.variable) == context.value
    return not matches if invert else matches


def _directional_test(
    rows: Sequence[_EvidenceRow],
    source: StateTransitionPattern,
    target: StateTransitionPattern,
    *,
    context: ContextCondition | None = None,
    invert_context: bool = False,
    expected_delay: int | None = None,
) -> _DirectionalTest:
    arm_totals: dict[Hashable, float] = defaultdict(float)
    arm_after: dict[Hashable, float] = defaultdict(float)
    correct = 0.0
    total = 0.0
    contradictions = 0.0
    source_name = source.state_variable_id
    target_name = target.state_variable_id
    allowed_source_values = {source.before, source.after}
    for row in rows:
        if source_name not in row.intervention or target_name in row.intervention:
            continue
        if not _context_matches(row, context, invert_context):
            continue
        assigned = row.intervention[source_name]
        if assigned not in allowed_source_values or target_name not in row.values:
            continue
        observed = row.values[target_name]
        expected = target.after if assigned == source.after else target.before
        row_fit = 1.0 if observed == expected else 0.0
        if (
            row_fit
            and expected_delay is not None
            and row.delay is not None
            and assigned == source.after
        ):
            row_fit *= math.exp(-abs(row.delay - expected_delay))
        correct += row.weight * row_fit
        total += row.weight
        contradictions += row.weight * (1.0 - row_fit)
        arm_totals[assigned] += row.weight
        if observed == target.after:
            arm_after[assigned] += row.weight
    informative = arm_totals[source.before] > 0.0 and arm_totals[source.after] > 0.0
    if informative:
        before_probability = arm_after[source.before] / arm_totals[source.before]
        after_probability = arm_after[source.after] / arm_totals[source.after]
        strength = max(0.0, after_probability - before_probability)
    else:
        strength = 0.0
    if total > 0.0:
        accuracy = correct / total
        fit = accuracy if informative else 0.5 + 0.5 * (accuracy - 0.5)
    else:
        fit = 0.5
    return _DirectionalTest(
        fit=max(0.0, min(1.0, fit)),
        strength=max(0.0, min(1.0, strength)),
        rows=total,
        informative=informative,
        contradictions=contradictions,
    )


def _strong_mediator(
    candidate: _Candidate,
    patterns: Sequence[StateTransitionPattern],
    occurrences: Sequence[_Occurrence],
    rows: Sequence[_EvidenceRow],
    config: HypothesisInductionConfig,
) -> bool:
    if candidate.kind not in (HypothesisType.DIRECT, HypothesisType.DELAYED):
        return False
    for mediator in patterns:
        if mediator.state_variable_id in {
            candidate.source.state_variable_id,
            candidate.target.state_variable_id,
        }:
            continue
        first_lag = _dominant_positive_lag(
            _pair_lags(candidate.source, mediator, occurrences, config.max_delay)
        )
        second_lag = _dominant_positive_lag(
            _pair_lags(mediator, candidate.target, occurrences, config.max_delay)
        )
        if first_lag is None or second_lag is None:
            continue
        first = _directional_test(rows, candidate.source, mediator)
        second = _directional_test(rows, mediator, candidate.target)
        if (
            first.informative
            and second.informative
            and first.strength >= config.minimum_effect_strength
            and second.strength >= config.minimum_effect_strength
        ):
            return True
    return False


def _intervention_score(
    candidate: _Candidate,
    patterns: Sequence[StateTransitionPattern],
    occurrences: Sequence[_Occurrence],
    rows: Sequence[_EvidenceRow],
    config: HypothesisInductionConfig,
) -> tuple[float, int, float, bool, str]:
    tested_fits: list[float] = []
    contradictions = 0.0
    identifying_tests: list[_DirectionalTest] = []

    if candidate.kind is HypothesisType.LATENT_COMMON_CAUSE:
        for source, target in (
            (candidate.source, candidate.target),
            (candidate.target, candidate.source),
        ):
            test = _directional_test(rows, source, target)
            if test.informative:
                tested_fits.append(1.0 - test.strength)
                contradictions += test.strength * test.rows
        fit = sum(tested_fits) / len(tested_fits) if tested_fits else 0.5
        return (
            fit,
            len(tested_fits),
            contradictions,
            False,
            "A latent common cause is not identifiable or executable from observed variables alone.",
        )

    if candidate.kind is HypothesisType.CONTEXT_DEPENDENT:
        edge_delay = candidate.edge_delays[0] if candidate.edge_delays else candidate.delay
        inside = _directional_test(
            rows,
            candidate.source,
            candidate.target,
            context=candidate.context,
            expected_delay=edge_delay or None,
        )
        outside = _directional_test(
            rows,
            candidate.source,
            candidate.target,
            context=candidate.context,
            invert_context=True,
        )
        if inside.rows:
            tested_fits.append(inside.fit)
            contradictions += inside.contradictions
        if outside.informative:
            tested_fits.append(1.0 - outside.strength)
            contradictions += outside.strength * outside.rows
        identifiable = (
            inside.informative
            and outside.informative
            and inside.fit >= config.minimum_intervention_fit
            and inside.strength >= config.minimum_effect_strength
            and outside.strength < config.minimum_effect_strength
        )
        fit = sum(tested_fits) / len(tested_fits) if tested_fits else 0.5
        reason = (
            "Interventions identify an effect in the stated context and no effect outside it."
            if identifiable
            else "Context-specific causal variation was not identified in both intervention strata."
        )
        return fit, int(inside.informative) + int(outside.informative), contradictions, identifiable, reason

    for edge_index, (source, target) in enumerate(candidate.edges):
        expected_delay = (
            candidate.edge_delays[edge_index]
            if edge_index < len(candidate.edge_delays)
            else None
        )
        directed = _directional_test(
            rows, source, target, expected_delay=expected_delay or None
        )
        reverse = _directional_test(rows, target, source)
        if directed.rows:
            tested_fits.append(directed.fit)
            contradictions += directed.contradictions
        if reverse.informative:
            tested_fits.append(1.0 - reverse.strength)
            contradictions += reverse.strength * reverse.rows
        identifying_tests.append(directed)

    if candidate.kind is HypothesisType.MEDIATED:
        total_path = _directional_test(rows, candidate.source, candidate.target)
        if total_path.rows:
            tested_fits.append(total_path.fit)
            contradictions += total_path.contradictions

    fit = sum(tested_fits) / len(tested_fits) if tested_fits else 0.5
    if _strong_mediator(candidate, patterns, occurrences, rows, config):
        fit *= 0.45
        contradictions += 1.0

    identifiable = bool(identifying_tests) and all(
        test.informative
        and test.fit >= config.minimum_intervention_fit
        and test.strength >= config.minimum_effect_strength
        for test in identifying_tests
    )
    if identifiable:
        if candidate.kind is HypothesisType.MEDIATED:
            reason = "Separate interventions identify every edge of the mediated pathway."
        elif candidate.kind is HypothesisType.DELAYED:
            reason = "Perfect interventions identify the direction; event timing identifies the delay."
        else:
            reason = "Perfect interventions identify the directed effect."
    elif not any(row.intervention for row in rows):
        reason = (
            "Observational association cannot distinguish direction, mediation, or latent confounding."
        )
    else:
        reason = "Available interventions do not support every directed edge in this explanation."
    return max(0.0, min(1.0, fit)), sum(test.informative for test in identifying_tests), contradictions, identifiable, reason


def _edge_invariance(
    rows: Sequence[_EvidenceRow],
    source: StateTransitionPattern,
    target: StateTransitionPattern,
    context: ContextCondition | None = None,
) -> float:
    by_environment: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if target.state_variable_id in row.intervention:
            continue
        if context is not None and row.values.get(context.variable) != context.value:
            continue
        aligned = _value_alignment(row, source, target)
        if aligned is not None:
            by_environment[row.environment].append((1.0 if aligned else 0.0, row.weight))
    rates = []
    for values in by_environment.values():
        total = sum(weight for _, weight in values)
        rates.append(sum(value * weight for value, weight in values) / total)
    if len(rates) < 2:
        return 0.5
    return max(0.0, 1.0 - (max(rates) - min(rates)))


def _invariance(candidate: _Candidate, rows: Sequence[_EvidenceRow]) -> float:
    edges = candidate.edges or ((candidate.source, candidate.target),)
    values = [
        _edge_invariance(rows, source, target, candidate.context)
        for source, target in edges
    ]
    return sum(values) / len(values) if values else 0.5


def _identifier_bits(value: str) -> float:
    return math.log2(max(2, len(value) + 1))


def _mdl_bits(candidate: _Candidate) -> float:
    variables = {item.state_variable_id for item in candidate.nodes}
    bits = 3.0 + sum(0.35 * _identifier_bits(item) for item in variables)
    edge_count = max(1, len(candidate.edges))
    bits += 3.0 * edge_count
    if candidate.kind is HypothesisType.LATENT_COMMON_CAUSE:
        bits += 2.5
    if candidate.kind is HypothesisType.MEDIATED:
        bits += 2.0 + len(candidate.mediators)
    if candidate.delay:
        bits += 1.0 + math.log2(candidate.delay + 1)
    if candidate.context is not None:
        bits += 4.0 + _identifier_bits(candidate.context.variable)
    return bits


def _domains(
    patterns: Sequence[StateTransitionPattern], rows: Sequence[_EvidenceRow]
) -> dict[str, tuple[Hashable, ...]]:
    values: dict[str, set[Hashable]] = defaultdict(set)
    for pattern in patterns:
        values[pattern.state_variable_id].update((pattern.before, pattern.after))
    for row in rows:
        for variable, value in row.values.items():
            values[variable].add(value)
    return {
        variable: tuple(sorted(domain, key=lambda item: (type(item).__name__, repr(item))))
        for variable, domain in values.items()
    }


def _score_candidate(
    candidate: _Candidate,
    patterns: Sequence[StateTransitionPattern],
    occurrences: Sequence[_Occurrence],
    rows: Sequence[_EvidenceRow],
    domains: Mapping[str, tuple[Hashable, ...]],
    config: HypothesisInductionConfig,
) -> StructuralHypothesis:
    event_fit = _event_fit(candidate, occurrences, config.max_delay)
    row_fit = _observational_row_fit(candidate, rows)
    correct = event_fit.correct + row_fit.correct
    total = event_fit.total + row_fit.total
    likelihood = (correct + 1.0) / (total + 2.0) if total else 0.5
    observational_contradictions = max(0.0, total - correct)
    intervention_fit, intervention_tests, intervention_contradictions, identifiable, reason = (
        _intervention_score(candidate, patterns, occurrences, rows, config)
    )
    contradictions = observational_contradictions + intervention_contradictions
    contradiction_denominator = total + sum(
        row.weight for row in rows if row.intervention
    )
    contradiction_rate = (
        min(1.0, contradictions / contradiction_denominator)
        if contradiction_denominator > 0.0
        else 0.0
    )
    invariance = _invariance(candidate, rows)
    mdl = _mdl_bits(candidate)
    mdl_penalty = config.mdl_weight * mdl
    support = event_fit.correct + row_fit.correct
    support_confidence = min(1.0, math.log2(support + 1.0) / 3.0) if support else 0.0
    total_score = (
        0.40 * likelihood
        + 0.18 * (1.0 - contradiction_rate)
        + 0.28 * intervention_fit
        + 0.10 * invariance
        + 0.04 * support_confidence
        - mdl_penalty
    )
    score = HypothesisScore(
        likelihood=likelihood,
        contradictions=contradictions,
        contradiction_rate=contradiction_rate,
        intervention_fit=intervention_fit,
        intervention_tests=intervention_tests,
        invariance=invariance,
        mdl=mdl,
        mdl_penalty=mdl_penalty,
        support=support,
        total=total_score,
    )
    relevant_variables = {
        item.state_variable_id for item in candidate.nodes
    } | ({candidate.context.variable} if candidate.context is not None else set())
    variable_domains = tuple(
        (name, domains[name]) for name in sorted(relevant_variables) if name in domains
    )
    return StructuralHypothesis(
        id=_candidate_id(candidate),
        kind=candidate.kind,
        source=candidate.source,
        target=candidate.target,
        mediators=candidate.mediators,
        delay=candidate.delay,
        edge_delays=candidate.edge_delays,
        context=candidate.context,
        score=score,
        supporting_event_ids=event_fit.supporting_ids,
        contradicting_event_ids=event_fit.contradicting_ids,
        identifiable=identifiable,
        identifiability_reason=reason,
        variable_domains=variable_domains,
    )


def _safe_identifier(value: str, prefix: str) -> str:
    normalized = _IDENTIFIER_PART.sub("_", value).strip("_")
    if not normalized:
        normalized = prefix
    if not (normalized[0].isalpha() or normalized[0] == "_"):
        normalized = f"{prefix}_{normalized}"
    return normalized


def _dsl_variable(
    name: str,
    dsl_name: str,
    domain: Sequence[Hashable],
    default: Hashable,
) -> Variable:
    values = tuple(dict.fromkeys(domain))
    if all(type(value) is bool for value in values):
        return Variable(dsl_name, ValueType.BOOL, bool(default))
    if all(type(value) is int for value in values):
        numeric_default = default if type(default) is int else values[0]
        return Variable(
            dsl_name,
            ValueType.INT,
            numeric_default,
            minimum=min(values),
            maximum=max(values),
        )
    if all(type(value) in (int, float) for value in values):
        numeric = tuple(float(value) for value in values)
        numeric_default = float(default) if type(default) in (int, float) else numeric[0]
        return Variable(
            dsl_name,
            ValueType.FLOAT,
            numeric_default,
            minimum=min(numeric),
            maximum=max(numeric),
        )
    if not all(isinstance(value, str) for value in values):
        raise TypeError(f"variable {name!r} has a mixed domain that the process DSL cannot encode")
    string_default = default if isinstance(default, str) and default in values else values[0]
    return Variable(dsl_name, ValueType.DISCRETE, string_default, tuple(values))


def _compile_hypothesis(hypothesis: StructuralHypothesis) -> ProcessProgram:
    if hypothesis.kind is HypothesisType.LATENT_COMMON_CAUSE:
        raise UnidentifiableHypothesisError(
            "latent common causes cannot be compiled as observed-variable processes"
        )
    domains = dict(hypothesis.variable_domains)
    patterns = (hypothesis.source, *hypothesis.mediators, hypothesis.target)
    defaults: dict[str, Hashable] = {
        item.state_variable_id: item.before for item in patterns
    }
    if hypothesis.context is not None:
        context_domain = domains.get(hypothesis.context.variable, (hypothesis.context.value,))
        defaults.setdefault(hypothesis.context.variable, context_domain[0])
    names: dict[str, str] = {}
    used: set[str] = set()
    for variable in sorted(defaults):
        base = _safe_identifier(variable, "state")
        name = base
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        names[variable] = name
        used.add(name)
    variables = tuple(
        _dsl_variable(
            variable,
            names[variable],
            domains.get(variable, (defaults[variable],)),
            defaults[variable],
        )
        for variable in sorted(defaults)
    )

    def condition_for(pattern: StateTransitionPattern, include_context: bool = False) -> Any:
        conditions = [
            Compare(Ref(names[pattern.state_variable_id]), CompareOp.EQ, pattern.after)
        ]
        if include_context and hypothesis.context is not None:
            conditions.append(
                Compare(
                    Ref(names[hypothesis.context.variable]),
                    CompareOp.EQ,
                    hypothesis.context.value,
                )
            )
        return conditions[0] if len(conditions) == 1 else AllOf(tuple(conditions))

    processes: list[Process] = []
    process_prefix = _safe_identifier(hypothesis.id, "hypothesis")
    if hypothesis.kind is HypothesisType.MEDIATED:
        nodes = patterns
        for index, (source, target) in enumerate(zip(nodes, nodes[1:]), start=1):
            effect: Any = SetEffect(Ref(names[target.state_variable_id]), target.after)
            edge_delay = hypothesis.edge_delays[index - 1]
            effects = (
                (DelayedEffect(edge_delay, (effect,)),)
                if edge_delay > 0
                else (effect,)
            )
            processes.append(
                Process(
                    f"{process_prefix}_step_{index}",
                    condition=condition_for(source),
                    effects=effects,
                )
            )
    else:
        effect = SetEffect(
            Ref(names[hypothesis.target.state_variable_id]), hypothesis.target.after
        )
        effects = (
            (DelayedEffect(hypothesis.delay, (effect,)),)
            if hypothesis.delay > 0
            else (effect,)
        )
        processes.append(
            Process(
                process_prefix,
                condition=condition_for(
                    hypothesis.source,
                    include_context=hypothesis.kind is HypothesisType.CONTEXT_DEPENDENT,
                ),
                effects=effects,
            )
        )
    return ProcessProgram(
        variables=variables,
        processes=tuple(processes),
        name=process_prefix,
        entrypoint=processes[0].name,
    )


def _rank_and_compile(
    hypotheses: Sequence[StructuralHypothesis],
    config: HypothesisInductionConfig,
) -> tuple[StructuralHypothesis, ...]:
    groups: dict[tuple[str, str], list[StructuralHypothesis]] = defaultdict(list)
    for hypothesis in hypotheses:
        groups[tuple(sorted((hypothesis.source_variable, hypothesis.target_variable)))].append(hypothesis)
    result: list[StructuralHypothesis] = []
    for group in groups.values():
        best_score = max(item.score.total for item in group)
        threshold = best_score - config.score_tolerance
        for hypothesis in group:
            if hypothesis.score.total < threshold:
                status = HypothesisStatus.REJECTED
            elif not hypothesis.identifiable:
                status = HypothesisStatus.UNIDENTIFIABLE
            elif hypothesis.score.total >= config.minimum_supported_score:
                status = HypothesisStatus.SUPPORTED
            else:
                status = HypothesisStatus.PLAUSIBLE
            program = None
            reason = hypothesis.identifiability_reason
            identifiable = hypothesis.identifiable
            if status is HypothesisStatus.SUPPORTED:
                try:
                    program = _compile_hypothesis(hypothesis)
                except (TypeError, ValueError) as error:
                    identifiable = False
                    status = HypothesisStatus.UNIDENTIFIABLE
                    reason = f"Identified structure is not compilable: {error}"
            result.append(
                replace(
                    hypothesis,
                    status=status,
                    program=program,
                    identifiable=identifiable,
                    identifiability_reason=reason,
                )
            )
    return tuple(sorted(result, key=lambda item: (-item.score.total, item.id)))


class HypothesisInducer:
    """Generate and cumulatively update structural hypothesis version spaces."""

    def __init__(
        self,
        config: HypothesisInductionConfig | None = None,
        **config_overrides: Any,
    ) -> None:
        if config is not None and config_overrides:
            config = replace(config, **config_overrides)
        elif config is None:
            config = HypothesisInductionConfig(**config_overrides)
        if not isinstance(config, HypothesisInductionConfig):
            raise TypeError("config must be a HypothesisInductionConfig")
        self.config = config

    def induce(
        self,
        events: OntologySnapshot | Iterable[Event] | Iterable[StateTransitionPattern],
        patterns: Iterable[StateTransitionPattern] | None = None,
        intervention_evidence: Any = (),
        *,
        transition_patterns: Iterable[StateTransitionPattern] | None = None,
        source: str | None = None,
        target: str | None = None,
        cause: str | None = None,
        outcome: str | None = None,
    ) -> HypothesisVersionSpace:
        if transition_patterns is not None:
            if patterns is not None:
                raise ValueError("use patterns or transition_patterns, not both")
            patterns = transition_patterns
        source = source if source is not None else cause
        target = target if target is not None else outcome
        if (source is None) != (target is None):
            raise ValueError("source and target must be supplied together")
        event_tuple, pattern_tuple = _coerce_events_and_patterns(events, patterns)
        resolver = _AliasResolver(pattern_tuple)
        rows = _normalize_evidence(intervention_evidence, resolver)
        query = (
            (resolver.resolve(source), resolver.resolve(target))
            if source is not None and target is not None
            else None
        )
        return self._induce_normalized(
            event_tuple, pattern_tuple, rows, query=query, revision=0
        )

    fit = induce
    generate = induce

    def update(
        self,
        version_space: HypothesisVersionSpace,
        intervention_evidence: Any,
    ) -> HypothesisVersionSpace:
        if not isinstance(version_space, HypothesisVersionSpace):
            raise TypeError("version_space must be a HypothesisVersionSpace")
        resolver = _AliasResolver(version_space._patterns)
        new_rows = _normalize_evidence(intervention_evidence, resolver)
        if not new_rows:
            raise ValueError("an update requires at least one new evidence row")
        return self._induce_normalized(
            version_space._events,
            version_space._patterns,
            version_space._rows + new_rows,
            query=version_space.query,
            revision=version_space.revision + 1,
        )

    def _induce_normalized(
        self,
        events: tuple[Event, ...],
        patterns: tuple[StateTransitionPattern, ...],
        rows: tuple[_EvidenceRow, ...],
        *,
        query: tuple[str, str] | None,
        revision: int,
    ) -> HypothesisVersionSpace:
        occurrences = _occurrences(events)
        candidates = _generate_candidates(
            patterns, occurrences, rows, self.config, query
        )
        domains = _domains(patterns, rows)
        scored = tuple(
            _score_candidate(
                candidate,
                patterns,
                occurrences,
                rows,
                domains,
                self.config,
            )
            for candidate in candidates
        )
        hypotheses = _rank_and_compile(scored, self.config)
        return HypothesisVersionSpace(
            hypotheses=hypotheses,
            score_tolerance=self.config.score_tolerance,
            revision=revision,
            query=query,
            _events=events,
            _patterns=patterns,
            _rows=rows,
            _config=self.config,
        )


def induce_hypotheses(
    events: OntologySnapshot | Iterable[Event] | Iterable[StateTransitionPattern],
    patterns: Iterable[StateTransitionPattern] | None = None,
    intervention_evidence: Any = (),
    *,
    config: HypothesisInductionConfig | None = None,
    source: str | None = None,
    target: str | None = None,
    cause: str | None = None,
    outcome: str | None = None,
) -> HypothesisVersionSpace:
    """Convenience function for one-shot structural induction."""

    return HypothesisInducer(config).induce(
        events,
        patterns,
        intervention_evidence,
        source=source,
        target=target,
        cause=cause,
        outcome=outcome,
    )


generate_hypotheses = induce_hypotheses
generate_structural_hypotheses = induce_hypotheses
induce_structural_hypotheses = induce_hypotheses


def compile_hypothesis(hypothesis: StructuralHypothesis) -> ProcessProgram:
    """Return the validated program attached to a supported identified hypothesis."""

    if not isinstance(hypothesis, StructuralHypothesis):
        raise TypeError("hypothesis must be a StructuralHypothesis")
    return hypothesis.compile()
