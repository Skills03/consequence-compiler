"""Ground unknown consequence language through reversible action probes."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Protocol, Sequence

from .core import STOPWORDS, TOKEN_RE
from .text_dharma import InventedTextDharma, RawTextConsequence, TextPredicate


def _tokens(line: str) -> tuple[str, ...]:
    return tuple(
        token for token in TOKEN_RE.findall(line.lower()) if token not in STOPWORDS
    )


@dataclass(frozen=True)
class SemanticProbeRequest:
    predicate_id: str
    role: tuple[str, ...]
    observed: str
    canonical: str

    @property
    def alias_key(self) -> tuple[tuple[str, ...], str, str]:
        return self.role, self.observed, self.canonical


@dataclass(frozen=True)
class SemanticProbeOutcome:
    satisfied: bool
    rollback_restored: bool
    source_preserved: bool
    evidence: str = ""
    instrument_preserved: bool = True

    @property
    def trusted(self) -> bool:
        return (
            self.instrument_preserved
            and self.rollback_restored
            and self.source_preserved
        )


class SemanticProbe(Protocol):
    def __call__(
        self, request: SemanticProbeRequest, sample: RawTextConsequence
    ) -> SemanticProbeOutcome: ...


@dataclass(frozen=True)
class SemanticAlias:
    role: tuple[str, ...]
    observed: str
    canonical: str
    support_environments: tuple[str, ...]


@dataclass(frozen=True)
class SemanticGroundingResult:
    admissible_before_probe: bool
    admissible_after_probe: bool
    requests: tuple[SemanticProbeRequest, ...]
    outcomes: tuple[SemanticProbeOutcome, ...]
    newly_promoted: tuple[SemanticAlias, ...]
    canonical_text: str


class ActiveSemanticGrounder:
    """Promote role-scoped aliases only after repeated trusted interventions."""

    def __init__(
        self,
        dharma: InventedTextDharma,
        *,
        min_support_environments: int = 2,
    ) -> None:
        if min_support_environments < 1:
            raise ValueError("min_support_environments must be positive")
        if any(not item.present for item in dharma.selected_predicates):
            raise ValueError("active grounding requires affirmative dharma predicates")
        self.dharma = dharma
        self.min_support_environments = min_support_environments
        self._support: dict[
            tuple[tuple[str, ...], str, str], set[str]
        ] = {}
        self._promoted: set[tuple[tuple[str, ...], str, str]] = set()

    @property
    def aliases(self) -> tuple[SemanticAlias, ...]:
        return tuple(
            SemanticAlias(role, observed, canonical, tuple(sorted(self._support[key])))
            for key in sorted(self._promoted)
            for role, observed, canonical in (key,)
        )

    def _apply_aliases(self, text: str) -> str:
        lines = []
        for line in text.splitlines():
            line_tokens = _tokens(line)
            updated = line
            for role, observed, canonical in sorted(self._promoted):
                if line_tokens == (*role, observed):
                    updated = re.sub(
                        r"[A-Za-z0-9]+(?=\s*$)",
                        canonical,
                        line,
                    )
                    break
            lines.append(updated)
        suffix = "\n" if text.endswith("\n") else ""
        return "\n".join(lines) + suffix

    @staticmethod
    def _request_for(
        predicate: TextPredicate, text: str
    ) -> tuple[SemanticProbeRequest, ...]:
        terms = tuple(predicate.atom.partition(":")[2].split("_"))
        if not predicate.present or len(terms) < 2:
            return ()
        role = terms[:-1]
        canonical = terms[-1]
        requests = []
        for line in text.splitlines():
            line_tokens = _tokens(line)
            if (
                len(line_tokens) == len(terms)
                and line_tokens[:-1] == role
                and line_tokens[-1] != canonical
            ):
                requests.append(
                    SemanticProbeRequest(
                        predicate.name,
                        role,
                        line_tokens[-1],
                        canonical,
                    )
                )
        return tuple(requests)

    def requests(self, sample: RawTextConsequence) -> tuple[SemanticProbeRequest, ...]:
        canonical = replace(sample, text=self._apply_aliases(sample.text))
        projected = self.dharma.project(canonical)
        requests = {
            request
            for predicate in self.dharma.selected_predicates
            if not projected.value(predicate.name)
            for request in self._request_for(predicate, canonical.text)
        }
        return tuple(
            sorted(
                requests,
                key=lambda item: (
                    item.role,
                    item.observed,
                    item.canonical,
                    item.predicate_id,
                ),
            )
        )

    def ground(
        self,
        sample: RawTextConsequence,
        probe: SemanticProbe,
    ) -> SemanticGroundingResult:
        before_text = self._apply_aliases(sample.text)
        before = replace(sample, text=before_text)
        admissible_before = self.dharma.admissible(before)
        if admissible_before:
            return SemanticGroundingResult(True, True, (), (), (), before_text)

        requests = self.requests(before)
        outcomes: list[SemanticProbeOutcome] = []
        promoted: list[SemanticAlias] = []
        for request in requests:
            outcome = probe(request, sample)
            if not isinstance(outcome, SemanticProbeOutcome):
                raise TypeError("semantic probe returned an invalid outcome")
            outcomes.append(outcome)
            if not outcome.trusted or not outcome.satisfied:
                continue
            support = self._support.setdefault(request.alias_key, set())
            support.add(sample.environment)
            if (
                len(support) >= self.min_support_environments
                and request.alias_key not in self._promoted
            ):
                self._promoted.add(request.alias_key)
                promoted.append(
                    SemanticAlias(
                        request.role,
                        request.observed,
                        request.canonical,
                        tuple(sorted(support)),
                    )
                )

        after_text = self._apply_aliases(sample.text)
        after = replace(sample, text=after_text)
        return SemanticGroundingResult(
            admissible_before,
            self.dharma.admissible(after),
            requests,
            tuple(outcomes),
            tuple(promoted),
            after_text,
        )


__all__: Sequence[str] = (
    "ActiveSemanticGrounder",
    "SemanticAlias",
    "SemanticGroundingResult",
    "SemanticProbe",
    "SemanticProbeOutcome",
    "SemanticProbeRequest",
)
