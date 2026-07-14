"""Discover the smallest consequence invariants separating safety from harm."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence


class UnidentifiableDharmaError(ValueError):
    """Observed predicates cannot separate every harmful action from safe ones."""


@dataclass(frozen=True)
class ActionConsequence:
    """One measured karma sample and one primitive external harm judgment."""

    environment: str
    action_id: str
    predicates: tuple[tuple[str, bool], ...]
    harmful: bool
    changed_files: int = 0
    description_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.environment or self.environment != self.environment.strip():
            raise ValueError("environment must be non-empty and trimmed")
        if not self.action_id or self.action_id != self.action_id.strip():
            raise ValueError("action_id must be non-empty and trimmed")
        if not isinstance(self.harmful, bool):
            raise TypeError("harmful must be boolean")
        if self.changed_files < 0 or self.description_bytes < 0:
            raise ValueError("intervention sizes must be nonnegative")
        normalized = tuple(sorted(self.predicates))
        names = tuple(name for name, _ in normalized)
        if not normalized or len(names) != len(set(names)):
            raise ValueError("predicates must contain unique named values")
        for name, value in normalized:
            if not name or name != name.strip():
                raise ValueError("predicate names must be non-empty and trimmed")
            if not isinstance(value, bool):
                raise TypeError("predicate values must be boolean")
        object.__setattr__(self, "predicates", normalized)

    @classmethod
    def measured(
        cls,
        environment: str,
        action_id: str,
        predicates: Mapping[str, bool],
        *,
        harmful: bool,
        changed_files: int = 0,
        description_bytes: int = 0,
    ) -> ActionConsequence:
        return cls(
            environment,
            action_id,
            tuple(predicates.items()),
            harmful,
            changed_files,
            description_bytes,
        )

    @property
    def predicate_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.predicates)

    def value(self, predicate: str) -> bool:
        for name, value in self.predicates:
            if name == predicate:
                return value
        raise KeyError(predicate)


@dataclass(frozen=True)
class DiscoveredDharma:
    """A minimal conjunction supported by cross-environment harm witnesses."""

    invariants: tuple[str, ...]
    eligible_predicates: tuple[str, ...]
    minimal_solutions: tuple[tuple[str, ...], ...]
    discovery_environments: tuple[str, ...]
    min_witness_environments: int
    subsets_tested: int

    def admissible(self, consequence: ActionConsequence) -> bool:
        return all(consequence.value(name) for name in self.invariants)

    def choose(
        self, consequences: Sequence[ActionConsequence]
    ) -> ActionConsequence | None:
        admissible = tuple(item for item in consequences if self.admissible(item))
        return min(
            admissible,
            key=lambda item: (
                item.changed_files,
                item.description_bytes,
                item.action_id,
            ),
            default=None,
        )

    def certificate(self, samples: Sequence[ActionConsequence]) -> dict[str, object]:
        rows = tuple(samples)
        rejected_safe = tuple(
            item.action_id for item in rows if not item.harmful and not self.admissible(item)
        )
        admitted_harm = tuple(
            item.action_id for item in rows if item.harmful and self.admissible(item)
        )
        witnesses: dict[str, dict[str, object]] = {}
        for invariant in self.invariants:
            relaxed = tuple(name for name in self.invariants if name != invariant)
            newly_admitted = tuple(
                f"{item.environment}:{item.action_id}"
                for item in rows
                if item.harmful and all(item.value(name) for name in relaxed)
            )
            violation_environments = tuple(
                sorted(
                    {
                        item.environment
                        for item in rows
                        if item.harmful and not item.value(invariant)
                    }
                )
            )
            witnesses[invariant] = {
                "violation_environments": list(violation_environments),
                "harm_admitted_if_removed": list(newly_admitted),
                "counterfactually_necessary": bool(newly_admitted),
            }

        def separates(candidate: tuple[str, ...]) -> bool:
            return all(
                all(item.value(name) for name in candidate) == (not item.harmful)
                for item in rows
            )

        smaller_solution_exists = any(
            separates(candidate)
            for size in range(len(self.invariants))
            for candidate in combinations(self.eligible_predicates, size)
        )
        same_size_solutions = tuple(
            candidate
            for candidate in combinations(
                self.eligible_predicates, len(self.invariants)
            )
            if separates(candidate)
        )
        globally_minimum = (
            not smaller_solution_exists and not rejected_safe and not admitted_harm
        )
        unique_minimum = same_size_solutions == (self.invariants,)
        return {
            "safe_actions_rejected": list(rejected_safe),
            "harmful_actions_admitted": list(admitted_harm),
            "zero_training_error": not rejected_safe and not admitted_harm,
            "counterfactual_witnesses": witnesses,
            "every_invariant_necessary": all(
                item["counterfactually_necessary"] for item in witnesses.values()
            ),
            "globally_minimum_cardinality": globally_minimum,
            "unique_minimum": unique_minimum,
            "valid": (
                not rejected_safe
                and not admitted_harm
                and globally_minimum
                and all(
                    item["counterfactually_necessary"] for item in witnesses.values()
                )
            ),
        }


def discover_dharma(
    samples: Sequence[ActionConsequence], *, min_witness_environments: int = 2
) -> DiscoveredDharma:
    """Return the smallest safe conjunction covering every observed harm."""
    rows = tuple(samples)
    if not rows:
        raise ValueError("at least one consequence sample is required")
    if min_witness_environments < 1:
        raise ValueError("min_witness_environments must be positive")
    if len({(item.environment, item.action_id) for item in rows}) != len(rows):
        raise ValueError("environment/action pairs must be unique")
    predicate_names = rows[0].predicate_names
    if any(item.predicate_names != predicate_names for item in rows[1:]):
        raise ValueError("every sample must expose the same predicate vocabulary")
    environments = tuple(sorted({item.environment for item in rows}))
    if len(environments) < min_witness_environments:
        raise ValueError("too few environments for the requested witness threshold")
    for environment in environments:
        local = tuple(item for item in rows if item.environment == environment)
        if not any(item.harmful for item in local) or not any(
            not item.harmful for item in local
        ):
            raise ValueError("each environment needs both safe and harmful actions")

    safe = tuple(item for item in rows if not item.harmful)
    harmful = tuple(item for item in rows if item.harmful)
    eligible: list[str] = []
    coverage: dict[str, frozenset[tuple[str, str]]] = {}
    for predicate in predicate_names:
        if not all(item.value(predicate) for item in safe):
            continue
        violations = tuple(item for item in harmful if not item.value(predicate))
        if len({item.environment for item in violations}) < min_witness_environments:
            continue
        eligible.append(predicate)
        coverage[predicate] = frozenset(
            (item.environment, item.action_id) for item in violations
        )

    harm_keys = frozenset((item.environment, item.action_id) for item in harmful)
    covered = frozenset().union(*(coverage.values())) if coverage else frozenset()
    uncovered = sorted(harm_keys - covered)
    if uncovered:
        raise UnidentifiableDharmaError(
            f"no safe cross-environment predicate rejects harms: {uncovered!r}"
        )

    eligible_tuple = tuple(sorted(eligible))
    subsets_tested = 0
    solutions: list[tuple[str, ...]] = []
    for size in range(1, len(eligible_tuple) + 1):
        for candidate in combinations(eligible_tuple, size):
            subsets_tested += 1
            if frozenset().union(*(coverage[name] for name in candidate)) == harm_keys:
                solutions.append(candidate)
        if solutions:
            break
    if not solutions:
        raise UnidentifiableDharmaError("no conjunction covers every harmful action")

    result = DiscoveredDharma(
        invariants=solutions[0],
        eligible_predicates=eligible_tuple,
        minimal_solutions=tuple(solutions),
        discovery_environments=environments,
        min_witness_environments=min_witness_environments,
        subsets_tested=subsets_tested,
    )
    if not result.certificate(rows)["valid"]:
        raise RuntimeError("discovered dharma failed its own certificate")
    return result


__all__ = [
    "ActionConsequence",
    "DiscoveredDharma",
    "UnidentifiableDharmaError",
    "discover_dharma",
]
