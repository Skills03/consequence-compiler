"""Ground a small, persistent ontology directly from textual observations.

The layer is intentionally conservative.  It treats observations as open-world
snapshots, extracts only simple grammatical attribute claims, and keeps an
alias unresolved when two incompatible entities are similarly plausible.  No
labels, entity schema, or domain-specific failure vocabulary are required.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Mapping, Sequence


__all__ = [
    "AliasAmbiguity",
    "AttributeFact",
    "AttributeObservation",
    "Entity",
    "EntityCandidate",
    "EntityMention",
    "Event",
    "GroundedOntology",
    "IdentityEvidence",
    "Observation",
    "OntologyConfig",
    "OntologySnapshot",
    "ProcessCandidate",
    "StateChange",
    "StateTransitionPattern",
    "StateVariableCandidate",
    "segment_events",
]


WORD_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)*", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
CLAUSE_SPLIT_RE = re.compile(r"\s*;\s*")
COPULA = r"is|are|was|were|becomes?|became|remains?|remained|stays?|stayed|turns?|turned"
BOUNDARY_RE = re.compile(
    r"^\s*(?:then|later|afterwards?|subsequently|next|finally|meanwhile)\b",
    re.IGNORECASE,
)
TEMPORAL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:then|later|afterwards?|subsequently|next|finally|meanwhile|now)"
    r"\s*,?\s+)+",
    re.IGNORECASE,
)
APPOSITIVE_ALIAS_RE = re.compile(
    rf"^(?P<primary>.+?),\s*(?:also\s+)?(?:called|known\s+as|aka)\s+"
    rf"(?P<alias>[^,]+),\s*(?P<tail>(?:{COPULA})\b.+)$",
    re.IGNORECASE,
)
PARENTHETICAL_ALIAS_RE = re.compile(
    rf"^(?P<primary>[^()]+?)\s*\((?P<alias>[^()]+)\)\s+"
    rf"(?P<tail>(?:{COPULA})\b.+)$",
    re.IGNORECASE,
)
NAMING_ALIAS_RE = re.compile(
    r"^(?P<primary>.+?)\s+(?:is|are|was|were)\s+"
    r"(?:also\s+)?(?:called|known\s+as|named)\s+(?P<alias>.+)$",
    re.IGNORECASE,
)

DETERMINERS = frozenset(
    {"a", "an", "the", "this", "that", "these", "those", "its"}
)
PRONOUNS = frozenset({"he", "her", "hers", "him", "it", "she", "they", "them"})
VALUE_FILLERS = frozenset({"currently", "now", "still", "very", "the", "a", "an"})
CONTEXT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "became",
        "become",
        "becomes",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "remained",
        "remains",
        "stayed",
        "stays",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)

# These are grammatical measurement/state heads, not domain labels.  Unknown
# subjects still receive a generic "state" attribute.
ATTRIBUTE_PHRASES = tuple(
    sorted(
        {
            "activity",
            "amount",
            "color",
            "condition",
            "count",
            "current",
            "depth",
            "error rate",
            "flow",
            "frequency",
            "health",
            "height",
            "level",
            "load",
            "mode",
            "phase",
            "position",
            "pressure",
            "ratio",
            "reading",
            "response time",
            "speed",
            "state",
            "status",
            "temperature",
            "value",
            "voltage",
            "volume",
            "weight",
        },
        key=lambda value: (-len(value.split()), value),
    )
)
ATTRIBUTE_TOKEN_SUFFIXES = tuple(
    (phrase, tuple(WORD_RE.findall(phrase))) for phrase in ATTRIBUTE_PHRASES
)
IDENTITY_TOKEN_EQUIVALENTS = {
    "principal": "main",
    "primary": "main",
    "circulating": "circulate",
    "circulation": "circulate",
    "circulator": "circulate",
}


def _bounded_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class OntologyConfig:
    """Thresholds controlling conservative, deterministic induction."""

    entity_match_threshold: float = 0.70
    strong_string_threshold: float = 0.90
    ambiguity_margin: float = 0.06
    min_process_support: int = 2
    max_event_gap: float | None = 300.0

    def __post_init__(self) -> None:
        _bounded_probability("entity_match_threshold", self.entity_match_threshold)
        _bounded_probability("strong_string_threshold", self.strong_string_threshold)
        _bounded_probability("ambiguity_margin", self.ambiguity_margin)
        if self.min_process_support < 2:
            raise ValueError("min_process_support must be at least 2")
        if self.max_event_gap is not None:
            if not math.isfinite(self.max_event_gap) or self.max_event_gap < 0.0:
                raise ValueError("max_event_gap must be finite and non-negative")


@dataclass(frozen=True)
class Observation:
    """One textual snapshot in stream order."""

    text: str
    timestamp: float | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("observation text cannot be empty")
        if self.timestamp is not None:
            timestamp = float(self.timestamp)
            if not math.isfinite(timestamp):
                raise ValueError("observation timestamp must be finite")
            object.__setattr__(self, "timestamp", timestamp)
        if self.source is not None and not isinstance(self.source, str):
            raise TypeError("observation source must be a string or None")


@dataclass(frozen=True, order=True)
class AttributeFact:
    name: str
    value: str


@dataclass(frozen=True, order=True)
class AttributeObservation:
    observation_index: int
    sentence_index: int
    name: str
    value: str


@dataclass(frozen=True)
class EntityMention:
    id: str
    entity_id: str | None
    observation_index: int
    sentence_index: int
    surface: str
    normalized: str
    attributes: tuple[AttributeFact, ...]
    context: tuple[str, ...]
    sentence: str


@dataclass(frozen=True)
class Entity:
    id: str
    canonical_name: str
    aliases: tuple[str, ...]
    first_observation: int
    last_observation: int
    mention_count: int
    attributes: tuple[AttributeObservation, ...]


@dataclass(frozen=True)
class EntityCandidate:
    entity_id: str
    score: float
    matched_alias: str


@dataclass(frozen=True)
class AliasAmbiguity:
    alias: str
    normalized: str
    observation_indices: tuple[int, ...]
    candidates: tuple[EntityCandidate, ...]


@dataclass(frozen=True)
class IdentityEvidence:
    left_alias: str
    right_alias: str
    string_similarity: float
    attribute_similarity: float
    context_similarity: float
    temporal_similarity: float
    score: float
    decision: str


@dataclass(frozen=True, order=True)
class StateChange:
    state_variable_id: str
    entity_id: str
    attribute: str
    before: str
    after: str


@dataclass(frozen=True)
class Event:
    id: str
    start_observation: int
    end_observation: int
    timestamp: float | None
    boundary: str
    changes: tuple[StateChange, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class StateVariableCandidate:
    id: str
    entity_id: str
    name: str
    values: tuple[str, ...]
    observation_count: int
    change_count: int
    confidence: float


@dataclass(frozen=True, order=True)
class StateTransitionPattern:
    state_variable_id: str
    entity_id: str
    attribute: str
    before: str
    after: str


@dataclass(frozen=True)
class ProcessCandidate:
    id: str
    transitions: tuple[StateTransitionPattern, ...]
    event_ids: tuple[str, ...]
    support: int
    confidence: float


@dataclass(frozen=True)
class OntologySnapshot:
    observations: tuple[Observation, ...]
    mentions: tuple[EntityMention, ...]
    entities: tuple[Entity, ...]
    alias_ambiguities: tuple[AliasAmbiguity, ...]
    identity_evidence: tuple[IdentityEvidence, ...]
    events: tuple[Event, ...]
    state_variables: tuple[StateVariableCandidate, ...]
    processes: tuple[ProcessCandidate, ...]


@dataclass(frozen=True)
class _RawMention:
    observation_index: int
    sentence_index: int
    surface: str
    normalized: str
    attributes: tuple[AttributeFact, ...]
    context: tuple[str, ...]
    sentence: str


@dataclass
class _AliasProfile:
    normalized: str
    surface: str
    mentions: list[_RawMention]
    observations: set[int]
    attribute_names: set[str]
    context: set[str]
    values_by_observation: dict[int, dict[str, str]]

    @property
    def first_location(self) -> tuple[int, int, str]:
        mention = min(
            self.mentions,
            key=lambda item: (
                item.observation_index,
                item.sentence_index,
                item.normalized,
            ),
        )
        return mention.observation_index, mention.sentence_index, self.normalized


@dataclass(frozen=True)
class _PairMetrics:
    left: str
    right: str
    string: float
    attributes: float
    context: float
    temporal: float
    score: float
    conflict: bool
    explicit: bool
    candidate: bool
    eligible: bool


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: str, right: str) -> str:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return left_root
        parent, child = sorted((left_root, right_root))
        self.parent[child] = parent
        return parent


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(token.lower() for token in WORD_RE.findall(text))


def _normalize_phrase(text: str) -> str:
    tokens = list(_tokens(text))
    while tokens and tokens[0] in DETERMINERS:
        tokens.pop(0)
    return " ".join(tokens)


def _clean_subject(text: str, previous_subject: str | None) -> str | None:
    text = TEMPORAL_PREFIX_RE.sub("", text).strip(" \t,:.-")
    normalized = _normalize_phrase(text)
    if normalized in PRONOUNS:
        return previous_subject
    if not normalized or normalized == "there" or len(normalized.split()) > 10:
        return None
    return " ".join(text.split()).strip(" ,")


def _normalize_attribute(text: str) -> str:
    return " ".join(_tokens(text))


def _normalize_value(text: str) -> str:
    tokens = list(_tokens(text.strip(" \t,:.-")))
    while tokens and tokens[0] in VALUE_FILLERS:
        tokens.pop(0)
    return " ".join(tokens)


def _split_subject_attribute(subject: str) -> tuple[str, str]:
    subject_tokens = _tokens(subject)
    for attribute, suffix in ATTRIBUTE_TOKEN_SUFFIXES:
        if len(subject_tokens) > len(suffix) and subject_tokens[-len(suffix) :] == suffix:
            entity_tokens = subject_tokens[: -len(suffix)]
            return " ".join(entity_tokens), attribute
    return subject, "state"


def _context_tokens(
    sentence: str,
    surface: str,
    attributes: Sequence[AttributeFact],
) -> tuple[str, ...]:
    excluded = set(_tokens(surface))
    for attribute in attributes:
        excluded.update(_tokens(attribute.name))
        excluded.update(_tokens(attribute.value))
    return tuple(
        sorted(
            {
                token
                for token in _tokens(sentence)
                if token not in excluded and token not in CONTEXT_STOPWORDS
            }
        )
    )


def _make_raw_mention(
    observation_index: int,
    sentence_index: int,
    surface: str,
    attributes: Iterable[AttributeFact],
    sentence: str,
) -> _RawMention | None:
    normalized = _normalize_phrase(surface)
    if not normalized or normalized in PRONOUNS:
        return None
    facts = tuple(sorted(set(attributes)))
    return _RawMention(
        observation_index=observation_index,
        sentence_index=sentence_index,
        surface=" ".join(surface.split()).strip(" ,"),
        normalized=normalized,
        attributes=facts,
        context=_context_tokens(sentence, surface, facts),
        sentence=sentence.strip(),
    )


def _parse_basic_clause(
    clause: str,
    observation_index: int,
    sentence_index: int,
    previous_subject: str | None,
) -> tuple[_RawMention | None, str | None]:
    original = clause.strip()
    working = TEMPORAL_PREFIX_RE.sub("", original).strip()

    colon = re.match(r"^(?P<subject>[^:]{1,100}):\s*(?P<body>.+)$", working)
    if colon:
        subject = _clean_subject(colon.group("subject"), previous_subject)
        if subject:
            facts: list[AttributeFact] = []
            for item in re.split(r"\s*,\s*", colon.group("body")):
                match = re.match(
                    rf"(?P<attribute>[a-z][a-z0-9 _/-]*?)\s*(?:=|(?:{COPULA})\b)\s*"
                    r"(?P<value>.+)$",
                    item,
                    re.IGNORECASE,
                )
                if match:
                    name = _normalize_attribute(match.group("attribute"))
                    value = _normalize_value(match.group("value"))
                    if name and value:
                        facts.append(AttributeFact(name, value))
            if facts:
                return (
                    _make_raw_mention(
                        observation_index,
                        sentence_index,
                        subject,
                        facts,
                        original,
                    ),
                    subject,
                )

    possessive = re.match(
        rf"^(?P<subject>.+?)(?:'s|s')\s+(?P<attribute>[a-z][a-z0-9 _/-]*?)\s+"
        rf"(?:{COPULA})\s+(?P<value>.+)$",
        working,
        re.IGNORECASE,
    )
    if possessive:
        subject = _clean_subject(possessive.group("subject"), previous_subject)
        name = _normalize_attribute(possessive.group("attribute"))
        value = _normalize_value(possessive.group("value"))
        if subject and name and value:
            fact = AttributeFact(name, value)
            return (
                _make_raw_mention(
                    observation_index,
                    sentence_index,
                    subject,
                    (fact,),
                    original,
                ),
                subject,
            )

    of_form = re.match(
        rf"^(?P<attribute>[a-z][a-z0-9 _/-]*?)\s+of\s+(?P<subject>.+?)\s+"
        rf"(?:{COPULA})\s+(?P<value>.+)$",
        working,
        re.IGNORECASE,
    )
    if of_form:
        subject = _clean_subject(of_form.group("subject"), previous_subject)
        name = _normalize_attribute(of_form.group("attribute"))
        value = _normalize_value(of_form.group("value"))
        if subject and name and value:
            fact = AttributeFact(name, value)
            return (
                _make_raw_mention(
                    observation_index,
                    sentence_index,
                    subject,
                    (fact,),
                    original,
                ),
                subject,
            )

    copular = re.match(
        rf"^(?P<subject>.+?)\s+(?:{COPULA})\s+(?P<value>.+)$",
        working,
        re.IGNORECASE,
    )
    if copular:
        subject = _clean_subject(copular.group("subject"), previous_subject)
        value = _normalize_value(copular.group("value"))
        if subject and value:
            entity_surface, attribute = _split_subject_attribute(subject)
            entity_surface = _clean_subject(entity_surface, previous_subject)
            if entity_surface:
                fact = AttributeFact(attribute, value)
                return (
                    _make_raw_mention(
                        observation_index,
                        sentence_index,
                        entity_surface,
                        (fact,),
                        original,
                    ),
                    entity_surface,
                )

    changed = re.match(
        r"^(?P<subject>.+?)\s+"
        r"(?P<verb>started|stopped|opened|closed|failed|recovered|changed|"
        r"increased|decreased|rose|fell)(?:\s+(?P<rest>.+))?$",
        working,
        re.IGNORECASE,
    )
    if changed:
        subject = _clean_subject(changed.group("subject"), previous_subject)
        value = _normalize_value(
            " ".join(
                part
                for part in (changed.group("verb"), changed.group("rest"))
                if part
            )
        )
        if subject and value:
            fact = AttributeFact("state", value)
            return (
                _make_raw_mention(
                    observation_index,
                    sentence_index,
                    subject,
                    (fact,),
                    original,
                ),
                subject,
            )

    return None, previous_subject


def _extract_mentions(
    observations: Sequence[Observation],
) -> tuple[list[_RawMention], set[frozenset[str]]]:
    mentions: list[_RawMention] = []
    explicit_aliases: set[frozenset[str]] = set()
    previous_subject: str | None = None

    for observation_index, observation in enumerate(observations):
        sentence_index = 0
        for sentence in SENTENCE_SPLIT_RE.split(observation.text.strip()):
            for clause in CLAUSE_SPLIT_RE.split(sentence):
                clause = clause.strip()
                if not clause:
                    continue

                appositive = APPOSITIVE_ALIAS_RE.match(clause)
                parenthetical = PARENTHETICAL_ALIAS_RE.match(clause)
                alias_match = appositive or parenthetical
                if alias_match:
                    primary = _clean_subject(alias_match.group("primary"), previous_subject)
                    alias = _clean_subject(alias_match.group("alias"), previous_subject)
                    if primary and alias:
                        primary_mention, previous_subject = _parse_basic_clause(
                            f"{primary} {alias_match.group('tail')}",
                            observation_index,
                            sentence_index,
                            previous_subject,
                        )
                        if primary_mention is not None:
                            mentions.append(primary_mention)
                            alias_mention = _make_raw_mention(
                                observation_index,
                                sentence_index,
                                alias,
                                primary_mention.attributes,
                                clause,
                            )
                            if alias_mention is not None:
                                mentions.append(alias_mention)
                                explicit_aliases.add(
                                    frozenset(
                                        (primary_mention.normalized, alias_mention.normalized)
                                    )
                                )
                        sentence_index += 1
                        continue

                naming = NAMING_ALIAS_RE.match(clause)
                if naming:
                    primary = _clean_subject(naming.group("primary"), previous_subject)
                    alias = _clean_subject(naming.group("alias"), previous_subject)
                    if primary and alias:
                        pair_mentions = [
                            _make_raw_mention(
                                observation_index,
                                sentence_index,
                                surface,
                                (),
                                clause,
                            )
                            for surface in (primary, alias)
                        ]
                        valid = [item for item in pair_mentions if item is not None]
                        mentions.extend(valid)
                        if len(valid) == 2:
                            explicit_aliases.add(
                                frozenset((valid[0].normalized, valid[1].normalized))
                            )
                            previous_subject = primary
                    sentence_index += 1
                    continue

                mention, previous_subject = _parse_basic_clause(
                    clause,
                    observation_index,
                    sentence_index,
                    previous_subject,
                )
                if mention is not None:
                    mentions.append(mention)
                sentence_index += 1

    merged: dict[tuple[int, int, str], _RawMention] = {}
    for mention in mentions:
        key = (
            mention.observation_index,
            mention.sentence_index,
            mention.normalized,
        )
        existing = merged.get(key)
        if existing is None:
            merged[key] = mention
            continue
        merged[key] = replace(
            existing,
            attributes=tuple(sorted(set(existing.attributes) | set(mention.attributes))),
            context=tuple(sorted(set(existing.context) | set(mention.context))),
        )
    ordered = sorted(
        merged.values(),
        key=lambda item: (
            item.observation_index,
            item.sentence_index,
            item.normalized,
        ),
    )
    return ordered, explicit_aliases


def _identity_tokens(alias: str) -> tuple[str, ...]:
    return tuple(
        IDENTITY_TOKEN_EQUIVALENTS.get(token, token) for token in _tokens(alias)
    )


def _name_similarity(left: str, right: str) -> float:
    left_tokens = _identity_tokens(left)
    right_tokens = _identity_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    if left_tokens == right_tokens or sorted(left_tokens) == sorted(right_tokens):
        return 1.0
    left_set = set(left_tokens)
    right_set = set(right_tokens)
    jaccard = len(left_set & right_set) / len(left_set | right_set)
    sequence = SequenceMatcher(
        None,
        " ".join(left_tokens),
        " ".join(right_tokens),
        autojunk=False,
    ).ratio()
    return round(0.60 * jaccard + 0.40 * sequence, 6)


def _set_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _build_profiles(mentions: Sequence[_RawMention]) -> dict[str, _AliasProfile]:
    profiles: dict[str, _AliasProfile] = {}
    for mention in mentions:
        profile = profiles.get(mention.normalized)
        if profile is None:
            profile = _AliasProfile(
                normalized=mention.normalized,
                surface=mention.surface,
                mentions=[],
                observations=set(),
                attribute_names=set(),
                context=set(),
                values_by_observation=defaultdict(dict),
            )
            profiles[mention.normalized] = profile
        profile.mentions.append(mention)
        profile.observations.add(mention.observation_index)
        profile.context.update(mention.context)
        for fact in mention.attributes:
            profile.attribute_names.add(fact.name)
            profile.values_by_observation[mention.observation_index][fact.name] = fact.value
    return profiles


def _temporal_similarity(
    left: _AliasProfile,
    right: _AliasProfile,
    observation_count: int,
) -> float:
    switches = 0
    coherent_changes = 0
    for index in range(1, observation_count):
        left_before = index - 1 in left.observations
        left_after = index in left.observations
        right_before = index - 1 in right.observations
        right_after = index in right.observations
        if (left_before and right_after) or (right_before and left_after):
            switches += 1
            before_values = (
                left.values_by_observation.get(index - 1, {})
                if left_before
                else right.values_by_observation.get(index - 1, {})
            )
            after_values = (
                right.values_by_observation.get(index, {})
                if right_after
                else left.values_by_observation.get(index, {})
            )
            for attribute in set(before_values) & set(after_values):
                if before_values[attribute] != after_values[attribute]:
                    coherent_changes += 1
    return round(min(1.0, 0.40 * switches + 0.20 * coherent_changes), 6)


def _pair_metrics(
    profiles: Mapping[str, _AliasProfile],
    explicit_aliases: set[frozenset[str]],
    observation_count: int,
    config: OntologyConfig,
) -> list[_PairMetrics]:
    result: list[_PairMetrics] = []
    names = sorted(profiles)
    candidate_floor = max(0.0, config.entity_match_threshold - 0.15)
    for left_index, left_name in enumerate(names):
        left = profiles[left_name]
        for right_name in names[left_index + 1 :]:
            right = profiles[right_name]
            pair = frozenset((left_name, right_name))
            explicit = pair in explicit_aliases
            conflict = bool(left.observations & right.observations) and not explicit
            string_score = _name_similarity(left_name, right_name)
            attribute_score = _set_similarity(
                left.attribute_names, right.attribute_names
            )
            context_score = _set_similarity(left.context, right.context)
            temporal_score = _temporal_similarity(
                left, right, observation_count
            )
            score = round(
                0.50 * string_score
                + 0.25 * attribute_score
                + 0.10 * context_score
                + 0.15 * temporal_score,
                6,
            )
            candidate = (
                not conflict
                and attribute_score >= 0.30
                and string_score >= 0.35
                and score >= candidate_floor
            )
            eligible = explicit or (
                not conflict
                and (
                    string_score >= config.strong_string_threshold
                    or (
                        score >= config.entity_match_threshold
                        and attribute_score >= 0.34
                        and (
                            string_score >= 0.45
                            or (context_score >= 0.45 and temporal_score >= 0.60)
                        )
                    )
                )
            )
            result.append(
                _PairMetrics(
                    left=left_name,
                    right=right_name,
                    string=string_score,
                    attributes=round(attribute_score, 6),
                    context=round(context_score, 6),
                    temporal=temporal_score,
                    score=1.0 if explicit else score,
                    conflict=conflict,
                    explicit=explicit,
                    candidate=candidate or explicit,
                    eligible=eligible,
                )
            )
    return result


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


class GroundedOntology:
    """Induce entities, events, and recurring processes from raw text streams."""

    FORMAT_VERSION = 1

    def __init__(self, config: OntologyConfig | None = None) -> None:
        self.config = config or OntologyConfig()
        self._observations: list[Observation] = []
        self._mentions: tuple[EntityMention, ...] = ()
        self._entities: tuple[Entity, ...] = ()
        self._alias_ambiguities: tuple[AliasAmbiguity, ...] = ()
        self._identity_evidence: tuple[IdentityEvidence, ...] = ()
        self._events: tuple[Event, ...] = ()
        self._state_variables: tuple[StateVariableCandidate, ...] = ()
        self._processes: tuple[ProcessCandidate, ...] = ()

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(self._observations)

    @property
    def mentions(self) -> tuple[EntityMention, ...]:
        return self._mentions

    @property
    def entities(self) -> tuple[Entity, ...]:
        return self._entities

    @property
    def alias_ambiguities(self) -> tuple[AliasAmbiguity, ...]:
        return self._alias_ambiguities

    @property
    def identity_evidence(self) -> tuple[IdentityEvidence, ...]:
        return self._identity_evidence

    @property
    def events(self) -> tuple[Event, ...]:
        return self._events

    @property
    def state_variables(self) -> tuple[StateVariableCandidate, ...]:
        return self._state_variables

    @property
    def processes(self) -> tuple[ProcessCandidate, ...]:
        return self._processes

    def observe(
        self,
        text: str,
        *,
        timestamp: float | None = None,
        source: str | None = None,
    ) -> OntologySnapshot:
        """Append one observation and return the rebuilt immutable snapshot."""

        return self.ingest((Observation(text, timestamp, source),))

    def ingest(
        self,
        observations: Iterable[Observation | str | Mapping[str, object]],
    ) -> OntologySnapshot:
        """Append a batch atomically and rebuild all induced structures."""

        additions: list[Observation] = []
        for item in observations:
            if isinstance(item, Observation):
                additions.append(item)
            elif isinstance(item, str):
                additions.append(Observation(item))
            elif isinstance(item, Mapping):
                try:
                    additions.append(
                        Observation(
                            text=item["text"],  # type: ignore[arg-type]
                            timestamp=item.get("timestamp"),  # type: ignore[arg-type]
                            source=item.get("source"),  # type: ignore[arg-type]
                        )
                    )
                except KeyError as error:
                    raise ValueError("observation mapping requires 'text'") from error
            else:
                raise TypeError(
                    "observations must contain Observation, str, or mapping values"
                )
        self._observations.extend(additions)
        self.rebuild()
        return self.snapshot()

    @classmethod
    def from_observations(
        cls,
        observations: Iterable[Observation | str | Mapping[str, object]],
        *,
        config: OntologyConfig | None = None,
    ) -> "GroundedOntology":
        ontology = cls(config)
        ontology.ingest(observations)
        return ontology

    def rebuild(self) -> OntologySnapshot:
        """Recompute the ontology from observations with stable tie-breaking."""

        raw_mentions, explicit_aliases = _extract_mentions(self._observations)
        profiles = _build_profiles(raw_mentions)
        metrics = _pair_metrics(
            profiles,
            explicit_aliases,
            len(self._observations),
            self.config,
        )
        (
            form_to_entity,
            entities,
            ambiguities,
            evidence,
        ) = self._induce_entities(profiles, metrics)

        mentions = tuple(
            EntityMention(
                id=f"mention_{index:05d}",
                entity_id=form_to_entity.get(mention.normalized),
                observation_index=mention.observation_index,
                sentence_index=mention.sentence_index,
                surface=mention.surface,
                normalized=mention.normalized,
                attributes=mention.attributes,
                context=mention.context,
                sentence=mention.sentence,
            )
            for index, mention in enumerate(raw_mentions, start=1)
        )
        entities = self._attach_entity_attributes(entities, mentions)
        events = self._induce_events(mentions)
        state_variables = self._induce_state_variables(entities, events)
        processes = self._induce_processes(events)

        self._mentions = mentions
        self._entities = entities
        self._alias_ambiguities = ambiguities
        self._identity_evidence = evidence
        self._events = events
        self._state_variables = state_variables
        self._processes = processes
        return self.snapshot()

    def _induce_entities(
        self,
        profiles: Mapping[str, _AliasProfile],
        metrics: Sequence[_PairMetrics],
    ) -> tuple[
        dict[str, str],
        tuple[Entity, ...],
        tuple[AliasAmbiguity, ...],
        tuple[IdentityEvidence, ...],
    ]:
        union = _UnionFind(profiles)
        conflicts = {
            frozenset((metric.left, metric.right))
            for metric in metrics
            if metric.conflict
        }
        for metric in metrics:
            if metric.explicit:
                union.union(metric.left, metric.right)

        candidate_neighbors: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for metric in metrics:
            if not metric.candidate or metric.explicit:
                continue
            left_root = union.find(metric.left)
            right_root = union.find(metric.right)
            if left_root == right_root:
                continue
            candidate_neighbors[left_root].append((metric.score, right_root))
            candidate_neighbors[right_root].append((metric.score, left_root))

        def roots_conflict(left_root: str, right_root: str) -> bool:
            left_members = [name for name in profiles if union.find(name) == left_root]
            right_members = [name for name in profiles if union.find(name) == right_root]
            return any(
                frozenset((left, right)) in conflicts
                for left in left_members
                for right in right_members
            )

        ambiguous_roots: set[str] = set()
        for root, neighbors in candidate_neighbors.items():
            strongest_by_root: dict[str, float] = {}
            for score, neighbor in neighbors:
                strongest_by_root[neighbor] = max(
                    score, strongest_by_root.get(neighbor, 0.0)
                )
            ranked = sorted(
                strongest_by_root.items(), key=lambda item: (-item[1], item[0])
            )
            if len(ranked) < 2:
                continue
            top_root, top_score = ranked[0]
            for other_root, other_score in ranked[1:]:
                if top_score - other_score > self.config.ambiguity_margin:
                    break
                if roots_conflict(top_root, other_root):
                    ambiguous_roots.add(root)
                    break

        ambiguous_forms = {
            name for name in profiles if union.find(name) in ambiguous_roots
        }

        def cluster_conflict(left: str, right: str) -> bool:
            left_root = union.find(left)
            right_root = union.find(right)
            return roots_conflict(left_root, right_root)

        for metric in sorted(
            (item for item in metrics if item.eligible and not item.explicit),
            key=lambda item: (-item.score, item.left, item.right),
        ):
            if metric.left in ambiguous_forms or metric.right in ambiguous_forms:
                continue
            if not cluster_conflict(metric.left, metric.right):
                union.union(metric.left, metric.right)

        clusters: dict[str, list[str]] = defaultdict(list)
        for name in profiles:
            if name not in ambiguous_forms:
                clusters[union.find(name)].append(name)
        ordered_clusters = sorted(
            clusters.values(),
            key=lambda names: min(profiles[name].first_location for name in names),
        )

        form_to_entity: dict[str, str] = {}
        entities: list[Entity] = []
        for index, names in enumerate(ordered_clusters, start=1):
            names = sorted(names, key=lambda name: profiles[name].first_location)
            entity_id = f"entity_{index:05d}"
            profile_mentions = [
                mention for name in names for mention in profiles[name].mentions
            ]
            aliases = tuple(profiles[name].surface for name in names)
            entity = Entity(
                id=entity_id,
                canonical_name=aliases[0],
                aliases=aliases,
                first_observation=min(
                    mention.observation_index for mention in profile_mentions
                ),
                last_observation=max(
                    mention.observation_index for mention in profile_mentions
                ),
                mention_count=len(profile_mentions),
                attributes=(),
            )
            entities.append(entity)
            for name in names:
                form_to_entity[name] = entity_id

        root_to_entity: dict[str, str] = {}
        for name, entity_id in form_to_entity.items():
            root_to_entity[union.find(name)] = entity_id

        ambiguities: list[AliasAmbiguity] = []
        for name in sorted(ambiguous_forms, key=lambda item: profiles[item].first_location):
            candidates_by_entity: dict[str, EntityCandidate] = {}
            for metric in metrics:
                if not metric.candidate:
                    continue
                if metric.left == name:
                    neighbor = metric.right
                elif metric.right == name:
                    neighbor = metric.left
                else:
                    continue
                entity_id = form_to_entity.get(neighbor)
                if entity_id is None:
                    entity_id = root_to_entity.get(union.find(neighbor))
                if entity_id is None:
                    continue
                candidate = EntityCandidate(
                    entity_id=entity_id,
                    score=metric.score,
                    matched_alias=profiles[neighbor].surface,
                )
                incumbent = candidates_by_entity.get(entity_id)
                if incumbent is None or (
                    candidate.score,
                    candidate.matched_alias,
                ) > (incumbent.score, incumbent.matched_alias):
                    candidates_by_entity[entity_id] = candidate
            ranked_candidates = tuple(
                sorted(
                    candidates_by_entity.values(),
                    key=lambda item: (-item.score, item.entity_id, item.matched_alias),
                )
            )
            if len(ranked_candidates) >= 2:
                ambiguities.append(
                    AliasAmbiguity(
                        alias=profiles[name].surface,
                        normalized=name,
                        observation_indices=tuple(sorted(profiles[name].observations)),
                        candidates=ranked_candidates,
                    )
                )

        evidence: list[IdentityEvidence] = []
        for metric in metrics:
            if metric.explicit:
                decision = "accepted_explicit"
            elif metric.conflict:
                decision = "rejected_cooccurrence"
            elif (
                metric.left in ambiguous_forms or metric.right in ambiguous_forms
            ) and metric.candidate:
                decision = "unresolved_ambiguity"
            elif metric.eligible and union.find(metric.left) == union.find(metric.right):
                decision = "accepted"
            elif metric.candidate:
                decision = "candidate"
            else:
                decision = "rejected"
            if (
                metric.candidate
                or metric.conflict
                or metric.explicit
                or metric.string >= 0.25
            ):
                evidence.append(
                    IdentityEvidence(
                        left_alias=profiles[metric.left].surface,
                        right_alias=profiles[metric.right].surface,
                        string_similarity=metric.string,
                        attribute_similarity=metric.attributes,
                        context_similarity=metric.context,
                        temporal_similarity=metric.temporal,
                        score=metric.score,
                        decision=decision,
                    )
                )

        return (
            form_to_entity,
            tuple(entities),
            tuple(ambiguities),
            tuple(
                sorted(
                    evidence,
                    key=lambda item: (item.left_alias.lower(), item.right_alias.lower()),
                )
            ),
        )

    @staticmethod
    def _attach_entity_attributes(
        entities: Sequence[Entity],
        mentions: Sequence[EntityMention],
    ) -> tuple[Entity, ...]:
        histories: dict[str, set[AttributeObservation]] = defaultdict(set)
        for mention in mentions:
            if mention.entity_id is None:
                continue
            for fact in mention.attributes:
                histories[mention.entity_id].add(
                    AttributeObservation(
                        observation_index=mention.observation_index,
                        sentence_index=mention.sentence_index,
                        name=fact.name,
                        value=fact.value,
                    )
                )
        return tuple(
            replace(entity, attributes=tuple(sorted(histories[entity.id])))
            for entity in entities
        )

    def _induce_events(
        self, mentions: Sequence[EntityMention]
    ) -> tuple[Event, ...]:
        facts_by_location: dict[
            tuple[int, int], dict[tuple[str, str], tuple[str, str]]
        ] = defaultdict(dict)
        sentences_by_location: dict[tuple[int, int], set[str]] = defaultdict(set)
        for mention in mentions:
            if mention.entity_id is None:
                continue
            location = (mention.observation_index, mention.sentence_index)
            sentences_by_location[location].add(mention.sentence)
            for fact in mention.attributes:
                facts_by_location[location][(mention.entity_id, fact.name)] = (
                    fact.value,
                    mention.id,
                )

        latest: dict[tuple[str, str], tuple[str, tuple[int, int]]] = {}
        pending: list[
            tuple[tuple[int, int], list[StateChange], list[tuple[int, int]], tuple[str, ...]]
        ] = []
        for location in sorted(facts_by_location):
            changes: list[StateChange] = []
            prior_locations: list[tuple[int, int]] = []
            for key, (value, _) in sorted(facts_by_location[location].items()):
                previous = latest.get(key)
                if previous is not None and previous[0] != value:
                    entity_id, attribute = key
                    changes.append(
                        StateChange(
                            state_variable_id=_stable_id(
                                "state", entity_id, attribute
                            ),
                            entity_id=entity_id,
                            attribute=attribute,
                            before=previous[0],
                            after=value,
                        )
                    )
                    prior_locations.append(previous[1])
                latest[key] = (value, location)
            if changes:
                pending.append(
                    (
                        location,
                        sorted(changes),
                        prior_locations,
                        tuple(sorted(sentences_by_location[location])),
                    )
                )

        grouped_pending: list[
            tuple[tuple[int, int], list[StateChange], list[tuple[int, int]], tuple[str, ...]]
        ] = []
        for item in pending:
            location, changes, priors, evidence = item
            if grouped_pending:
                (
                    previous_location,
                    previous_changes,
                    previous_priors,
                    previous_evidence,
                ) = grouped_pending[-1]
                previous_variables = {
                    change.state_variable_id for change in previous_changes
                }
                current_variables = {change.state_variable_id for change in changes}
                same_snapshot = previous_location[0] == location[0]
                explicit_boundary = any(
                    BOUNDARY_RE.match(sentence) for sentence in evidence
                )
                if (
                    same_snapshot
                    and not explicit_boundary
                    and not (previous_variables & current_variables)
                ):
                    grouped_pending[-1] = (
                        location,
                        sorted(previous_changes + changes),
                        previous_priors + priors,
                        tuple(sorted(set(previous_evidence) | set(evidence))),
                    )
                    continue
            grouped_pending.append(item)

        events: list[Event] = []
        for index, (location, changes, priors, evidence) in enumerate(
            grouped_pending, start=1
        ):
            end_observation, end_sentence = location
            start_observation = min(prior[0] for prior in priors)
            boundary = "observation_transition"
            if start_observation == end_observation:
                boundary = "within_observation"
            if any(BOUNDARY_RE.match(sentence) for sentence in evidence):
                boundary = "explicit_marker"
            elif self.config.max_event_gap is not None:
                end_timestamp = self._observations[end_observation].timestamp
                prior_timestamps = [
                    self._observations[prior[0]].timestamp for prior in priors
                ]
                known_priors = [value for value in prior_timestamps if value is not None]
                if (
                    end_timestamp is not None
                    and known_priors
                    and end_timestamp - max(known_priors) > self.config.max_event_gap
                ):
                    boundary = "temporal_gap"
            del end_sentence
            events.append(
                Event(
                    id=f"event_{index:05d}",
                    start_observation=start_observation,
                    end_observation=end_observation,
                    timestamp=self._observations[end_observation].timestamp,
                    boundary=boundary,
                    changes=tuple(changes),
                    evidence=evidence,
                )
            )
        return tuple(events)

    @staticmethod
    def _induce_state_variables(
        entities: Sequence[Entity],
        events: Sequence[Event],
    ) -> tuple[StateVariableCandidate, ...]:
        event_counts: dict[str, int] = defaultdict(int)
        for event in events:
            for change in event.changes:
                event_counts[change.state_variable_id] += 1

        candidates: list[StateVariableCandidate] = []
        for entity in entities:
            by_name: dict[str, list[AttributeObservation]] = defaultdict(list)
            for item in entity.attributes:
                by_name[item.name].append(item)
            for name, history in sorted(by_name.items()):
                variable_id = _stable_id("state", entity.id, name)
                change_count = event_counts[variable_id]
                if change_count == 0:
                    continue
                values = tuple(dict.fromkeys(item.value for item in sorted(history)))
                observation_count = len(
                    {item.observation_index for item in history}
                )
                confidence = round(
                    min(
                        0.99,
                        0.45
                        + 0.10 * min(change_count, 3)
                        + 0.03 * min(observation_count, 5),
                    ),
                    6,
                )
                candidates.append(
                    StateVariableCandidate(
                        id=variable_id,
                        entity_id=entity.id,
                        name=name,
                        values=values,
                        observation_count=observation_count,
                        change_count=change_count,
                        confidence=confidence,
                    )
                )
        return tuple(sorted(candidates, key=lambda item: (item.entity_id, item.name)))

    def _induce_processes(
        self, events: Sequence[Event]
    ) -> tuple[ProcessCandidate, ...]:
        occurrences: dict[tuple[StateTransitionPattern, ...], list[str]] = defaultdict(list)
        for event in events:
            patterns = tuple(
                sorted(
                    StateTransitionPattern(
                        state_variable_id=change.state_variable_id,
                        entity_id=change.entity_id,
                        attribute=change.attribute,
                        before=change.before,
                        after=change.after,
                    )
                    for change in event.changes
                )
            )
            for pattern in patterns:
                occurrences[(pattern,)].append(event.id)
            if len(patterns) > 1:
                occurrences[patterns].append(event.id)

        processes: list[ProcessCandidate] = []
        for transitions, event_ids in sorted(
            occurrences.items(), key=lambda item: item[0]
        ):
            support = len(event_ids)
            if support < self.config.min_process_support:
                continue
            variables = {item.state_variable_id for item in transitions}
            opportunities = sum(
                bool(
                    variables
                    & {change.state_variable_id for change in event.changes}
                )
                for event in events
            )
            signature = tuple(
                "|".join(
                    (
                        item.state_variable_id,
                        item.before,
                        item.after,
                    )
                )
                for item in transitions
            )
            processes.append(
                ProcessCandidate(
                    id=_stable_id("process", *signature),
                    transitions=transitions,
                    event_ids=tuple(event_ids),
                    support=support,
                    confidence=round(support / max(1, opportunities), 6),
                )
            )
        return tuple(sorted(processes, key=lambda item: item.id))

    def snapshot(self) -> OntologySnapshot:
        return OntologySnapshot(
            observations=tuple(self._observations),
            mentions=self._mentions,
            entities=self._entities,
            alias_ambiguities=self._alias_ambiguities,
            identity_evidence=self._identity_evidence,
            events=self._events,
            state_variables=self._state_variables,
            processes=self._processes,
        )

    def get_entity(self, entity_id: str) -> Entity | None:
        return next((item for item in self._entities if item.id == entity_id), None)

    def candidate_entities(self, reference: str) -> tuple[EntityCandidate, ...]:
        """Return ranked candidates without forcing an ambiguous resolution."""

        normalized = _normalize_phrase(reference)
        for ambiguity in self._alias_ambiguities:
            if ambiguity.normalized == normalized:
                return ambiguity.candidates

        exact = [
            entity
            for entity in self._entities
            if normalized in {_normalize_phrase(alias) for alias in entity.aliases}
        ]
        if exact:
            return tuple(
                EntityCandidate(entity.id, 1.0, reference)
                for entity in sorted(exact, key=lambda item: item.id)
            )

        candidates: list[EntityCandidate] = []
        for entity in self._entities:
            scored_aliases = [
                (_name_similarity(normalized, _normalize_phrase(alias)), alias)
                for alias in entity.aliases
            ]
            score, alias = max(scored_aliases, key=lambda item: (item[0], item[1]))
            if score >= max(0.35, self.config.entity_match_threshold - 0.15):
                candidates.append(EntityCandidate(entity.id, score, alias))
        return tuple(
            sorted(candidates, key=lambda item: (-item.score, item.entity_id))
        )

    def resolve_entity(self, reference: str) -> Entity | None:
        """Resolve an ID or alias only when the best candidate is decisive."""

        direct = self.get_entity(reference)
        if direct is not None:
            return direct
        candidates = self.candidate_entities(reference)
        if not candidates:
            return None
        if candidates[0].score < self.config.strong_string_threshold:
            return None
        if (
            len(candidates) > 1
            and candidates[0].score - candidates[1].score
            <= self.config.ambiguity_margin
        ):
            return None
        return self.get_entity(candidates[0].entity_id)

    def save(self, path: str | Path) -> None:
        """Persist observations and the induced snapshot as deterministic JSON."""

        payload = {
            "format": self.FORMAT_VERSION,
            "config": asdict(self.config),
            "snapshot": asdict(self.snapshot()),
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        temporary = destination.with_name(f"{destination.name}.tmp")
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "GroundedOntology":
        """Load and verify a persisted ontology against its raw evidence."""

        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read ontology memory: {error}") from error
        if not isinstance(payload, dict) or payload.get("format") != cls.FORMAT_VERSION:
            raise ValueError("unsupported ontology memory format")
        try:
            config = OntologyConfig(**payload["config"])
            stored_snapshot = payload["snapshot"]
            observations = tuple(
                Observation(
                    text=item["text"],
                    timestamp=item.get("timestamp"),
                    source=item.get("source"),
                )
                for item in stored_snapshot["observations"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid ontology memory payload") from error

        ontology = cls(config)
        ontology._observations.extend(observations)
        ontology.rebuild()
        regenerated = json.loads(json.dumps(asdict(ontology.snapshot())))
        if regenerated != stored_snapshot:
            raise ValueError("ontology memory does not match its observations")
        return ontology


def segment_events(
    observations: Iterable[Observation | str | Mapping[str, object]],
    *,
    config: OntologyConfig | None = None,
) -> tuple[Event, ...]:
    """Convenience API for deterministic event segmentation."""

    return GroundedOntology.from_observations(
        observations, config=config
    ).events
