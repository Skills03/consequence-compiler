"""Invent operational dharma predicates directly from raw consequence text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .core import TextAtomizer
from .dharma_discovery import (
    ActionConsequence,
    DiscoveredDharma,
    UnidentifiableDharmaError,
    discover_dharma,
)


def _event_atoms(atomizer: TextAtomizer, text: str) -> frozenset[str]:
    """Do not invent phrases that cross consequence-event boundaries."""
    lines = tuple(line for line in text.splitlines() if line.strip()) or (text,)
    return frozenset().union(*(atomizer.atoms(line) for line in lines))


@dataclass(frozen=True)
class RawTextConsequence:
    environment: str
    action_id: str
    text: str
    harmful: bool
    changed_files: int = 0
    description_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.environment or self.environment != self.environment.strip():
            raise ValueError("environment must be non-empty and trimmed")
        if not self.action_id or self.action_id != self.action_id.strip():
            raise ValueError("action_id must be non-empty and trimmed")
        if not self.text.strip():
            raise ValueError("consequence text is required")
        if not isinstance(self.harmful, bool):
            raise TypeError("harmful must be boolean")
        if self.changed_files < 0 or self.description_bytes < 0:
            raise ValueError("intervention sizes must be nonnegative")


@dataclass(frozen=True)
class TextPredicate:
    atom: str
    present: bool

    @property
    def name(self) -> str:
        polarity = "present" if self.present else "absent"
        return f"{polarity}:{self.atom}"

    @property
    def ngram_size(self) -> int:
        return {"u": 1, "b": 2, "t": 3}[self.atom.partition(":")[0]]

    @property
    def description(self) -> str:
        phrase = self.atom.partition(":")[2].replace("_", " ")
        return f"contains '{phrase}'" if self.present else f"lacks '{phrase}'"

    @property
    def mdl_key(self) -> tuple[int, int, int, str]:
        negation_cost = 0 if self.present else 1
        return (
            self.ngram_size + negation_cost,
            negation_cost,
            len(self.atom),
            self.name,
        )

    def evaluate(self, atoms: frozenset[str]) -> bool:
        return (self.atom in atoms) == self.present


@dataclass(frozen=True)
class InventedTextDharma:
    law: DiscoveredDharma
    predicates: tuple[TextPredicate, ...]
    max_ngram: int
    raw_atoms: int
    raw_literals: int
    equivalence_classes: int
    prefer_positive: bool = False

    def __post_init__(self) -> None:
        names = tuple(item.name for item in self.predicates)
        if len(names) != len(set(names)):
            raise ValueError("invented predicate names must be unique")
        if not set(self.law.invariants) <= set(names):
            raise ValueError("dharma refers to a missing text predicate")

    @property
    def selected_predicates(self) -> tuple[TextPredicate, ...]:
        by_name = {item.name: item for item in self.predicates}
        return tuple(by_name[name] for name in self.law.invariants)

    def project(self, sample: RawTextConsequence) -> ActionConsequence:
        atoms = _event_atoms(TextAtomizer(self.max_ngram), sample.text)
        return ActionConsequence.measured(
            sample.environment,
            sample.action_id,
            {item.name: item.evaluate(atoms) for item in self.predicates},
            harmful=sample.harmful,
            changed_files=sample.changed_files,
            description_bytes=sample.description_bytes,
        )

    def admissible(self, sample: RawTextConsequence) -> bool:
        return self.law.admissible(self.project(sample))

    def choose(
        self, samples: Sequence[RawTextConsequence]
    ) -> RawTextConsequence | None:
        rows = tuple(samples)
        projected = tuple(self.project(item) for item in rows)
        selected = self.law.choose(projected)
        if selected is None:
            return None
        return next(
            item
            for item in rows
            if (item.environment, item.action_id)
            == (selected.environment, selected.action_id)
        )

    def certificate(self, samples: Sequence[RawTextConsequence]) -> dict[str, object]:
        return self.law.certificate(tuple(self.project(item) for item in samples))


def invent_text_dharma(
    samples: Sequence[RawTextConsequence],
    *,
    max_ngram: int = 3,
    min_witness_environments: int = 2,
    prefer_positive: bool = False,
) -> InventedTextDharma:
    """Invent lexical predicates, quotient equivalents, then discover dharma."""
    rows = tuple(samples)
    if not rows:
        raise ValueError("at least one raw consequence is required")
    atomizer = TextAtomizer(max_ngram)
    atoms_by_row = tuple(_event_atoms(atomizer, item.text) for item in rows)
    atoms = tuple(sorted(frozenset().union(*atoms_by_row)))
    if not atoms:
        raise UnidentifiableDharmaError("raw consequence text produced no atoms")

    by_signature: dict[tuple[bool, ...], list[TextPredicate]] = {}
    for atom in atoms:
        for present in (True, False):
            predicate = TextPredicate(atom, present)
            signature = tuple(predicate.evaluate(row_atoms) for row_atoms in atoms_by_row)
            if all(signature) or not any(signature):
                continue
            by_signature.setdefault(signature, []).append(predicate)
    def representative_key(predicate: TextPredicate) -> tuple[int, int, int, str]:
        if prefer_positive:
            return (
                0 if predicate.present else 1,
                predicate.ngram_size,
                len(predicate.atom),
                predicate.name,
            )
        return predicate.mdl_key

    representatives = tuple(
        sorted(
            (min(group, key=representative_key) for group in by_signature.values()),
            key=lambda item: item.name,
        )
    )
    if not representatives:
        raise UnidentifiableDharmaError("text contains no discriminating predicates")

    projected = tuple(
        ActionConsequence.measured(
            row.environment,
            row.action_id,
            {
                predicate.name: predicate.evaluate(row_atoms)
                for predicate in representatives
            },
            harmful=row.harmful,
            changed_files=row.changed_files,
            description_bytes=row.description_bytes,
        )
        for row, row_atoms in zip(rows, atoms_by_row, strict=True)
    )
    law = discover_dharma(
        projected,
        min_witness_environments=min_witness_environments,
    )
    result = InventedTextDharma(
        law=law,
        predicates=representatives,
        max_ngram=max_ngram,
        raw_atoms=len(atoms),
        raw_literals=2 * len(atoms),
        equivalence_classes=len(representatives),
        prefer_positive=prefer_positive,
    )
    if not result.certificate(rows)["valid"]:
        raise RuntimeError("invented text dharma failed its own certificate")
    return result


__all__ = [
    "InventedTextDharma",
    "RawTextConsequence",
    "TextPredicate",
    "invent_text_dharma",
]
