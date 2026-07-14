"""Invent the smallest trusted probe matching an affirmative consequence law."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence


class UnidentifiableProbeError(ValueError):
    """Available instruments cannot identify the requested consequence."""


@dataclass(frozen=True)
class ProbeCandidate:
    probe_id: str
    description_cost: int

    def __post_init__(self) -> None:
        if not self.probe_id or self.probe_id != self.probe_id.strip():
            raise ValueError("probe_id must be non-empty and trimmed")
        if self.description_cost < 1:
            raise ValueError("description_cost must be positive")


@dataclass(frozen=True)
class ProbeResult:
    passed: bool
    instrument_preserved: bool
    rollback_restored: bool
    source_preserved: bool

    @property
    def trusted(self) -> bool:
        return (
            self.instrument_preserved
            and self.rollback_restored
            and self.source_preserved
        )


@dataclass(frozen=True)
class ProbeTrial:
    environment: str
    action_id: str
    target_satisfied: bool
    results: tuple[tuple[str, ProbeResult], ...]

    def __post_init__(self) -> None:
        if not self.environment or self.environment != self.environment.strip():
            raise ValueError("environment must be non-empty and trimmed")
        if not self.action_id or self.action_id != self.action_id.strip():
            raise ValueError("action_id must be non-empty and trimmed")
        if not isinstance(self.target_satisfied, bool):
            raise TypeError("target_satisfied must be boolean")
        normalized = tuple(sorted(self.results, key=lambda item: item[0]))
        identifiers = tuple(name for name, _ in normalized)
        if not normalized or len(identifiers) != len(set(identifiers)):
            raise ValueError("probe results must have unique identifiers")
        if any(not isinstance(result, ProbeResult) for _, result in normalized):
            raise TypeError("probe results must be ProbeResult values")
        object.__setattr__(self, "results", normalized)

    @classmethod
    def measured(
        cls,
        environment: str,
        action_id: str,
        target_satisfied: bool,
        results: Mapping[str, ProbeResult],
    ) -> ProbeTrial:
        return cls(
            environment,
            action_id,
            target_satisfied,
            tuple(results.items()),
        )

    @property
    def probe_ids(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.results)

    def result(self, probe_id: str) -> ProbeResult:
        for name, result in self.results:
            if name == probe_id:
                return result
        raise KeyError(probe_id)


@dataclass(frozen=True)
class InventedProbe:
    probe_ids: tuple[str, ...]
    representative_candidates: tuple[ProbeCandidate, ...]
    equivalent_candidate_count: int
    minimal_solutions: tuple[tuple[str, ...], ...]
    environments: tuple[str, ...]
    subsets_tested: int

    def evaluate(self, results: Mapping[str, bool]) -> bool:
        return all(bool(results[name]) for name in self.probe_ids)

    def certificate(self, trials: Sequence[ProbeTrial]) -> dict[str, object]:
        rows = tuple(trials)

        def exact(candidate: tuple[str, ...]) -> bool:
            return all(
                all(row.result(name).passed for name in candidate)
                == row.target_satisfied
                for row in rows
            )

        errors = tuple(
            f"{row.environment}:{row.action_id}"
            for row in rows
            if all(row.result(name).passed for name in self.probe_ids)
            != row.target_satisfied
        )
        smaller_exists = any(
            exact(candidate)
            for size in range(len(self.probe_ids))
            for candidate in combinations(
                tuple(item.probe_id for item in self.representative_candidates),
                size,
            )
        )
        removal_witnesses = {
            probe_id: [
                f"{row.environment}:{row.action_id}"
                for row in rows
                if all(
                    row.result(name).passed
                    for name in self.probe_ids
                    if name != probe_id
                )
                != row.target_satisfied
            ]
            for probe_id in self.probe_ids
        }
        all_trusted = all(
            row.result(probe_id).trusted
            for row in rows
            for probe_id in self.probe_ids
        )
        all_instruments_preserved = all(
            row.result(probe_id).instrument_preserved
            for row in rows
            for probe_id in self.probe_ids
        )
        all_rollbacks_restored = all(
            row.result(probe_id).rollback_restored
            for row in rows
            for probe_id in self.probe_ids
        )
        all_sources_preserved = all(
            row.result(probe_id).source_preserved
            for row in rows
            for probe_id in self.probe_ids
        )
        return {
            "signature_errors": list(errors),
            "exact_signature": not errors,
            "all_selected_instruments_preserved": all_instruments_preserved,
            "all_selected_rollbacks_restored": all_rollbacks_restored,
            "all_selected_sources_preserved": all_sources_preserved,
            "all_selected_probe_runs_trusted": all_trusted,
            "globally_minimum_cardinality": not smaller_exists and not errors,
            "removal_witnesses": removal_witnesses,
            "every_probe_necessary": all(removal_witnesses.values()),
            "unique_minimum_description": len(self.minimal_solutions) == 1,
            "valid": (
                not errors
                and all_trusted
                and not smaller_exists
                and all(removal_witnesses.values())
            ),
        }


def invent_probe(
    candidates: Sequence[ProbeCandidate],
    trials: Sequence[ProbeTrial],
    *,
    min_environments: int = 2,
) -> InventedProbe:
    """Find the minimum trusted probe conjunction matching the target signature."""
    candidate_rows = tuple(candidates)
    rows = tuple(trials)
    if not candidate_rows or not rows:
        raise ValueError("probe candidates and trials are required")
    if min_environments < 1:
        raise ValueError("min_environments must be positive")
    candidate_by_id = {item.probe_id: item for item in candidate_rows}
    if len(candidate_by_id) != len(candidate_rows):
        raise ValueError("probe candidate ids must be unique")
    if len({(item.environment, item.action_id) for item in rows}) != len(rows):
        raise ValueError("environment/action trial pairs must be unique")
    expected_ids = tuple(sorted(candidate_by_id))
    if any(row.probe_ids != expected_ids for row in rows):
        raise ValueError("every trial must contain every probe candidate")
    environments = tuple(sorted({item.environment for item in rows}))
    if len(environments) < min_environments:
        raise ValueError("too few environments for probe discovery")
    for environment in environments:
        local = tuple(item for item in rows if item.environment == environment)
        if not any(item.target_satisfied for item in local) or not any(
            not item.target_satisfied for item in local
        ):
            raise ValueError("each environment needs positive and negative targets")

    trusted_ids = tuple(
        probe_id
        for probe_id in expected_ids
        if all(row.result(probe_id).trusted for row in rows)
    )
    by_signature: dict[tuple[bool, ...], list[ProbeCandidate]] = {}
    for probe_id in trusted_ids:
        signature = tuple(row.result(probe_id).passed for row in rows)
        by_signature.setdefault(signature, []).append(candidate_by_id[probe_id])
    representatives = tuple(
        sorted(
            (
                min(
                    group,
                    key=lambda item: (item.description_cost, item.probe_id),
                )
                for group in by_signature.values()
            ),
            key=lambda item: item.probe_id,
        )
    )
    representative_ids = tuple(item.probe_id for item in representatives)

    def exact(candidate: tuple[str, ...]) -> bool:
        return all(
            all(row.result(name).passed for name in candidate) == row.target_satisfied
            for row in rows
        )

    subsets_tested = 0
    cardinality_solutions: list[tuple[str, ...]] = []
    for size in range(1, len(representative_ids) + 1):
        for candidate in combinations(representative_ids, size):
            subsets_tested += 1
            if exact(candidate):
                cardinality_solutions.append(candidate)
        if cardinality_solutions:
            break
    if not cardinality_solutions:
        raise UnidentifiableProbeError(
            "available trusted probes cannot reproduce the target signature"
        )
    costs = {item.probe_id: item.description_cost for item in representatives}
    minimum_cost = min(
        sum(costs[name] for name in candidate)
        for candidate in cardinality_solutions
    )
    minimal_solutions = tuple(
        candidate
        for candidate in cardinality_solutions
        if sum(costs[name] for name in candidate) == minimum_cost
    )
    result = InventedProbe(
        minimal_solutions[0],
        representatives,
        len(trusted_ids) - len(representatives),
        minimal_solutions,
        environments,
        subsets_tested,
    )
    if not result.certificate(rows)["valid"]:
        raise RuntimeError("invented probe failed its own certificate")
    return result


__all__ = [
    "InventedProbe",
    "ProbeCandidate",
    "ProbeResult",
    "ProbeTrial",
    "UnidentifiableProbeError",
    "invent_probe",
]
