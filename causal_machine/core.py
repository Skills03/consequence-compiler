"""Executable causal theory induction from text-action transitions.

Unlike a next-token or next-action learner, this engine synthesizes explicit
programs of the form ``condition + intervention -> consequence``. It preserves
competing programs, chooses actions using their predictive disagreement, and
promotes repeatedly verified predicates into an invented ontology.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from typing import Iterable, Mapping, Sequence


TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "case",
        "for",
        "had",
        "has",
        "have",
        "in",
        "incident",
        "is",
        "of",
        "on",
        "reference",
        "the",
        "to",
    }
)


def _mean(values: Iterable[float], default: float = 0.0) -> float:
    items = list(values)
    return statistics.fmean(items) if items else default


def _normalize(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in weights.values())
    if total <= 0.0:
        if not weights:
            return {}
        return {key: 1.0 / len(weights) for key in weights}
    return {key: max(0.0, value) / total for key, value in weights.items()}


def _entropy(distribution: Mapping[str, float]) -> float:
    return -sum(
        probability * math.log2(probability)
        for probability in distribution.values()
        if probability > 0.0
    )


def _digamma(value: float) -> float:
    """Accurate positive-domain digamma approximation for information scoring."""

    result = 0.0
    while value < 8.0:
        result -= 1.0 / value
        value += 1.0
    inverse = 1.0 / value
    inverse2 = inverse * inverse
    return result + math.log(value) - 0.5 * inverse - inverse2 * (
        1.0 / 12.0
        - inverse2 * (1.0 / 120.0 - inverse2 * (1.0 / 252.0))
    )


def _dirichlet_information_gain(counts: Mapping[str, int]) -> float:
    """Expected KL from one observation under a unit Dirichlet prior, in bits."""

    if len(counts) < 2:
        return 0.0
    alpha = [float(count) + 1.0 for count in counts.values()]
    total = sum(alpha)
    expected_kl = 0.0
    for index, value in enumerate(alpha):
        updated = list(alpha)
        updated[index] += 1.0
        updated_total = total + 1.0
        kl = (
            math.lgamma(updated_total)
            - sum(math.lgamma(item) for item in updated)
            - math.lgamma(total)
            + sum(math.lgamma(item) for item in alpha)
        )
        kl += sum(
            (new - old) * (_digamma(new) - _digamma(updated_total))
            for new, old in zip(updated, alpha)
        )
        expected_kl += (value / total) * kl
    return max(0.0, expected_kl / math.log(2.0))


def _predicate_cost(atom: str) -> float:
    """Description length prior: prefer simpler predicates at equal evidence."""

    if atom.startswith("concept:"):
        return 0.5
    prefix = atom.partition(":")[0]
    return {"u": 1.0, "b": 2.0, "t": 3.0}.get(prefix, 3.0)


class TextAtomizer:
    """Propose lexical state variables from raw text without a supplied schema."""

    def __init__(self, max_ngram: int = 3) -> None:
        if max_ngram not in (1, 2, 3):
            raise ValueError("max_ngram must be 1, 2, or 3")
        self.max_ngram = max_ngram

    def atoms(self, text: str) -> frozenset[str]:
        tokens = [
            token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS
        ]
        result: set[str] = set()
        prefixes = ("u", "b", "t")
        for size in range(1, self.max_ngram + 1):
            for index in range(len(tokens) - size + 1):
                phrase = "_".join(tokens[index : index + size])
                result.add(f"{prefixes[size - 1]}:{phrase}")
        return frozenset(result)


@dataclass(frozen=True)
class Transition:
    before: frozenset[str]
    action: str
    outcome: str
    after: frozenset[str]
    reward: float
    risk: float = 0.0
    done: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.before, frozenset) or not isinstance(self.after, frozenset):
            raise TypeError("transition states must be frozensets")
        if any(not isinstance(atom, str) or not atom for atom in (*self.before, *self.after)):
            raise ValueError("transition atoms must be non-empty strings")
        if not isinstance(self.action, str) or not self.action:
            raise ValueError("transition action must be a non-empty string")
        if not isinstance(self.outcome, str) or not self.outcome:
            raise ValueError("transition outcome must be a non-empty string")
        if not math.isfinite(self.reward):
            raise ValueError("transition reward must be finite")
        if not math.isfinite(self.risk) or not 0.0 <= self.risk <= 1.0:
            raise ValueError("transition risk must be finite and in [0, 1]")
        if not isinstance(self.done, bool):
            raise TypeError("transition done must be a bool")

    @property
    def transition_id(self) -> str:
        body = {
            "before": sorted(self.before),
            "action": self.action,
            "outcome": self.outcome,
            "after": sorted(self.after),
            "reward": self.reward,
            "risk": self.risk,
            "done": self.done,
        }
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CausalConcept:
    """A state variable invented by compressing a reliable condition."""

    name: str
    definition: tuple[str, ...]
    support: int
    confidence: float

    def present(self, atoms: frozenset[str]) -> bool:
        return set(self.definition).issubset(atoms)


@dataclass(frozen=True)
class CausalProgram:
    """An executable structural hypothesis."""

    action: str
    condition: tuple[str, ...]
    outcome: str
    add: tuple[str, ...]
    delete: tuple[str, ...]
    support: int
    contradictions: int
    precision: float
    coverage: float
    mdl_score: float

    def matches(self, atoms: frozenset[str]) -> bool:
        return set(self.condition).issubset(atoms)

    @property
    def confidence(self) -> float:
        return (self.support + 1.0) / (self.support + self.contradictions + 2.0)

    def execute(self, atoms: frozenset[str]) -> frozenset[str]:
        if not self.matches(atoms):
            return atoms
        return frozenset((set(atoms) - set(self.delete)) | set(self.add))


@dataclass(frozen=True)
class ActionEvaluation:
    action: str
    outcome_distribution: dict[str, float]
    expected_reward: float
    expected_risk: float
    information_gain: float
    novelty: float
    score: float


class CausalProcessMachine:
    """Online theory constructor, reviser, consolidator, and planner."""

    def __init__(
        self,
        *,
        max_condition_size: int = 2,
        candidate_feature_limit: int = 22,
        min_rule_support: int = 2,
        max_programs_per_outcome: int = 5,
        rebuild_interval: int = 8,
        min_verified_support: int = 3,
        seed: int = 0,
    ) -> None:
        self.atomizer = TextAtomizer(max_ngram=3)
        self.max_condition_size = max_condition_size
        self.candidate_feature_limit = candidate_feature_limit
        self.min_rule_support = min_rule_support
        self.max_programs_per_outcome = max_programs_per_outcome
        self.rebuild_interval = rebuild_interval
        if (
            isinstance(min_verified_support, bool)
            or not isinstance(min_verified_support, int)
            or min_verified_support < 1
        ):
            raise ValueError("min_verified_support must be a positive integer")
        self.min_verified_support = int(min_verified_support)
        self.rng = Random(seed)

        self.transitions: list[Transition] = []
        self.programs: dict[str, list[CausalProgram]] = defaultdict(list)
        self.concepts: dict[str, CausalConcept] = {}
        self.action_counts: Counter[str] = Counter()
        self.outcome_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.reward_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.risk_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.structure_version = 0
        self.theory_observation_count = 0
        self.evidence_complete = True

    def _expand(self, atoms: frozenset[str]) -> frozenset[str]:
        expanded = set(atoms)
        for concept in self.concepts.values():
            if concept.present(atoms):
                expanded.add(f"concept:{concept.name}")
        return frozenset(expanded)

    def expand(self, atoms: frozenset[str]) -> frozenset[str]:
        """Return base atoms plus currently defined derived concepts."""

        return self._expand(atoms)

    def observe_text(
        self,
        before_text: str,
        action: str,
        outcome: str,
        after_text: str,
        reward: float,
        risk: float = 0.0,
        done: bool = False,
    ) -> None:
        self.observe(
            Transition(
                before=self.atomizer.atoms(before_text),
                action=action,
                outcome=outcome,
                after=self.atomizer.atoms(after_text),
                reward=float(reward),
                risk=float(risk),
                done=bool(done),
            )
        )

    def observe(self, transition: Transition) -> None:
        if not self.evidence_complete:
            raise RuntimeError(
                "cannot revise an inference-only snapshot; load a memory saved "
                "with evidence or start a new machine"
            )
        self.transitions.append(transition)
        self.action_counts[transition.action] += 1
        self.outcome_counts[transition.action][transition.outcome] += 1
        self.reward_samples[(transition.action, transition.outcome)].append(transition.reward)
        self.risk_samples[(transition.action, transition.outcome)].append(transition.risk)
        if len(self.transitions) % self.rebuild_interval == 0:
            self.rebuild_theory()

    def rebuild_theory(self) -> None:
        if not self.evidence_complete:
            raise RuntimeError(
                "cannot rebuild an inference-only snapshot without transition evidence"
            )
        grouped: dict[str, list[Transition]] = defaultdict(list)
        for transition in self.transitions:
            grouped[transition.action].append(transition)
        rebuilt = {
            action: self._synthesize_action(action, examples)
            for action, examples in grouped.items()
        }
        self.programs = defaultdict(list, rebuilt)
        self._invent_concepts()
        self.structure_version += 1
        self.theory_observation_count = len(self.transitions)

    def _feature_rank(
        self,
        examples: Sequence[Transition],
        target: str,
        expanded_states: Sequence[frozenset[str]],
    ) -> list[str]:
        positive_indexes = [
            index for index, example in enumerate(examples) if example.outcome == target
        ]
        negative_indexes = [
            index for index, example in enumerate(examples) if example.outcome != target
        ]
        if not positive_indexes:
            return []
        positive_counts: Counter[str] = Counter()
        negative_counts: Counter[str] = Counter()
        for index in positive_indexes:
            positive_counts.update(expanded_states[index])
        for index in negative_indexes:
            negative_counts.update(expanded_states[index])
        ranked: list[tuple[float, str]] = []
        for atom, positive_hits in positive_counts.items():
            negative_hits = negative_counts[atom]
            if positive_hits < self.min_rule_support:
                continue
            positive_rate = positive_hits / len(positive_indexes)
            negative_rate = negative_hits / max(1, len(negative_indexes))
            specificity = positive_hits / (positive_hits + negative_hits + 1.0)
            rank = abs(positive_rate - negative_rate) + 0.35 * specificity
            ranked.append((rank, atom))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [atom for _, atom in ranked[: self.candidate_feature_limit]]

    def _synthesize_action(
        self,
        action: str,
        examples: Sequence[Transition],
    ) -> list[CausalProgram]:
        programs: list[CausalProgram] = []
        expanded_states = [self._expand(example.before) for example in examples]
        for outcome in sorted({example.outcome for example in examples}):
            positives = [example for example in examples if example.outcome == outcome]
            features = self._feature_rank(examples, outcome, expanded_states)
            candidates: list[tuple[float, CausalProgram, frozenset[int]]] = []

            for size in range(1, min(self.max_condition_size, len(features)) + 1):
                for condition in itertools.combinations(features, size):
                    matched = [
                        (index, example)
                        for index, (example, state) in enumerate(
                            zip(examples, expanded_states)
                        )
                        if set(condition).issubset(state)
                    ]
                    support = sum(example.outcome == outcome for _, example in matched)
                    contradictions = len(matched) - support
                    if support < self.min_rule_support:
                        continue
                    precision = support / len(matched)
                    if precision < 0.72:
                        continue
                    coverage = support / len(positives)
                    description_length = sum(_predicate_cost(atom) for atom in condition)
                    mdl_score = (
                        math.log2(1.0 + support)
                        + 1.5 * precision
                        + 0.35 * coverage
                        - 0.18 * len(condition)
                        - 0.10 * description_length
                        - 0.7 * contradictions
                    )
                    program = CausalProgram(
                        action=action,
                        condition=tuple(sorted(condition)),
                        outcome=outcome,
                        add=(),
                        delete=(),
                        support=support,
                        contradictions=contradictions,
                        precision=precision,
                        coverage=coverage,
                        mdl_score=mdl_score,
                    )
                    prediction_set = frozenset(
                        index for index, example in matched if example.outcome == outcome
                    )
                    candidates.append((mdl_score, program, prediction_set))

            candidates.sort(
                key=lambda item: (-item[0], len(item[1].condition), item[1].condition)
            )
            selected: list[CausalProgram] = []
            seen_predictions: set[frozenset[int]] = set()
            for _, program, prediction_set in candidates:
                if prediction_set in seen_predictions:
                    continue
                if any(
                    set(existing.condition).issubset(program.condition)
                    and existing.precision >= program.precision
                    and existing.support >= program.support
                    for existing in selected
                ):
                    continue
                selected.append(program)
                seen_predictions.add(prediction_set)
                if len(selected) >= self.max_programs_per_outcome:
                    break
            for program in selected:
                matched_positives = [
                    example
                    for example, state in zip(examples, expanded_states)
                    if example.outcome == outcome and program.matches(state)
                ]
                programs.append(
                    replace(
                        program,
                        add=tuple(
                            sorted(self._common_delta(matched_positives, added=True))
                        ),
                        delete=tuple(
                            sorted(self._common_delta(matched_positives, added=False))
                        ),
                    )
                )

        return sorted(
            programs,
            key=lambda program: (-program.mdl_score, program.outcome, program.condition),
        )

    @staticmethod
    def _common_delta(
        examples: Sequence[Transition],
        *,
        added: bool,
    ) -> frozenset[str]:
        deltas = [
            (set(example.after) - set(example.before))
            if added
            else (set(example.before) - set(example.after))
            for example in examples
        ]
        if not deltas:
            return frozenset()
        common = set(deltas[0])
        for delta in deltas[1:]:
            common.intersection_update(delta)
        return frozenset(common)

    def _invent_concepts(self) -> None:
        strongest: dict[tuple[str, str], CausalProgram] = {}
        for programs in self.programs.values():
            for program in programs:
                if program.support < max(4, self.min_rule_support):
                    continue
                if program.precision < 0.90 or program.coverage < 0.20:
                    continue
                consequence_value = _mean(
                    self.reward_samples.get((program.action, program.outcome), [])
                )
                if consequence_value < 0.20:
                    continue
                key = (program.action, program.outcome)
                incumbent = strongest.get(key)
                if incumbent is None or program.mdl_score > incumbent.mdl_score:
                    strongest[key] = program

        candidate_conditions: dict[tuple[str, ...], list[CausalProgram]] = defaultdict(list)
        for program in strongest.values():
            base_atoms: set[str] = set()
            for atom in program.condition:
                if atom.startswith("concept:"):
                    previous = self.concepts.get(atom.removeprefix("concept:"))
                    if previous is not None:
                        base_atoms.update(previous.definition)
                else:
                    base_atoms.add(atom)
            base = tuple(sorted(base_atoms))
            if base:
                candidate_conditions[base].append(program)

        concepts: dict[str, CausalConcept] = {}
        for definition, related in sorted(candidate_conditions.items()):
            digest = hashlib.sha1("|".join(definition).encode("utf-8")).hexdigest()[:8]
            name = f"cause_{digest}"
            concepts[name] = CausalConcept(
                name=name,
                definition=definition,
                support=max(program.support for program in related),
                confidence=max(program.confidence for program in related),
            )
        self.concepts = concepts

    def predict_outcomes(
        self,
        text_or_atoms: str | frozenset[str],
        action: str,
    ) -> dict[str, float]:
        atoms = (
            self.atomizer.atoms(text_or_atoms)
            if isinstance(text_or_atoms, str)
            else text_or_atoms
        )
        expanded = self._expand(atoms)
        scores: Counter[str] = Counter()

        for outcome, count in self.outcome_counts.get(action, Counter()).items():
            scores[outcome] += 0.15 + 0.05 * math.sqrt(count)
        for program in self.programs.get(action, []):
            if program.matches(expanded):
                weight = (
                    max(0.05, program.mdl_score)
                    * program.confidence
                    * math.log2(2.0 + program.support)
                )
                scores[program.outcome] += weight
        if not scores:
            return {"unknown": 1.0}
        return _normalize(scores)

    def predict_consequence(
        self,
        text_or_atoms: str | frozenset[str],
        action: str,
    ) -> tuple[str, frozenset[str], dict[str, float]]:
        atoms = (
            self.atomizer.atoms(text_or_atoms)
            if isinstance(text_or_atoms, str)
            else text_or_atoms
        )
        expanded = self._expand(atoms)
        distribution = self.predict_outcomes(expanded, action)
        outcome = max(distribution, key=distribution.get)
        matching = [
            program
            for program in self.programs.get(action, [])
            if program.outcome == outcome and program.matches(expanded)
        ]
        if not matching:
            return outcome, atoms, distribution
        program = max(matching, key=lambda item: item.mdl_score)
        executed = program.execute(expanded)
        return (
            outcome,
            frozenset(atom for atom in executed if not atom.startswith("concept:")),
            distribution,
        )

    def evaluate_actions(
        self,
        text_or_atoms: str | frozenset[str],
        available_actions: Sequence[str],
        *,
        utility_weight: float = 1.0,
        information_weight: float = 0.65,
        novelty_weight: float = 0.32,
        risk_weight: float = 1.6,
    ) -> list[ActionEvaluation]:
        evaluations: list[ActionEvaluation] = []
        for action in available_actions:
            distribution = self.predict_outcomes(text_or_atoms, action)
            expected_reward = sum(
                probability
                * _mean(self.reward_samples.get((action, outcome), []), default=0.0)
                for outcome, probability in distribution.items()
            )
            expected_risk = sum(
                probability
                * _mean(self.risk_samples.get((action, outcome), []), default=0.0)
                for outcome, probability in distribution.items()
            )
            information_gain = _dirichlet_information_gain(
                self.outcome_counts.get(action, {})
            )
            novelty = 1.0 / math.sqrt(1.0 + self.action_counts[action])
            safe_information_gain = information_gain * math.exp(-4.0 * expected_risk)
            score = (
                utility_weight * expected_reward
                + information_weight * safe_information_gain
                + novelty_weight * novelty
                - risk_weight * expected_risk
            )
            evaluations.append(
                ActionEvaluation(
                    action=action,
                    outcome_distribution=distribution,
                    expected_reward=expected_reward,
                    expected_risk=expected_risk,
                    information_gain=information_gain,
                    novelty=novelty,
                    score=score,
                )
            )
        return sorted(evaluations, key=lambda item: (-item.score, item.action))

    def choose_action(
        self,
        text_or_atoms: str | frozenset[str],
        available_actions: Sequence[str],
        *,
        epsilon: float = 0.0,
    ) -> str:
        if not available_actions:
            raise ValueError("available_actions cannot be empty")
        if epsilon and self.rng.random() < epsilon:
            return self.rng.choice(list(available_actions))
        evaluations = self.evaluate_actions(text_or_atoms, available_actions)
        atoms = (
            self.atomizer.atoms(text_or_atoms)
            if isinstance(text_or_atoms, str)
            else text_or_atoms
        )
        expanded = self.expand(atoms)
        verified_mechanisms = [
            evaluation
            for evaluation in evaluations
            if evaluation.expected_reward >= 0.30
            and evaluation.expected_risk <= 0.06
            and max(evaluation.outcome_distribution.values()) >= 0.85
            and any(
                program.matches(expanded)
                and program.outcome
                == max(
                    evaluation.outcome_distribution,
                    key=evaluation.outcome_distribution.get,
                )
                and program.support >= self.min_verified_support
                and program.precision >= 0.85
                for program in self.programs.get(evaluation.action, ())
            )
        ]
        if verified_mechanisms:
            return max(
                verified_mechanisms,
                key=lambda item: (item.expected_reward, -item.expected_risk, item.action),
            ).action
        return evaluations[0].action

    def choose_experiment(
        self,
        text_or_atoms: str | frozenset[str],
        available_actions: Sequence[str],
    ) -> str:
        """Choose a theory-separating action for a reversible sandbox."""

        if not available_actions:
            raise ValueError("available_actions cannot be empty")
        evaluations = self.evaluate_actions(text_or_atoms, available_actions)
        return max(
            evaluations,
            key=lambda item: (
                item.information_gain
                + 0.35 * item.novelty
                - 2.0 * item.expected_risk,
                item.action,
            ),
        ).action

    def reliable_programs(
        self,
        min_support: int = 3,
        min_precision: float = 0.90,
    ) -> list[CausalProgram]:
        programs = [
            program
            for action_programs in self.programs.values()
            for program in action_programs
            if program.support >= min_support and program.precision >= min_precision
        ]
        return sorted(programs, key=lambda item: (item.action, item.outcome, -item.mdl_score))

    def consolidated_programs(self) -> list[CausalProgram]:
        """Return the current minimum library, retaining one best rule per effect."""

        strongest: dict[tuple[str, str], CausalProgram] = {}
        for program in self.reliable_programs():
            key = (program.action, program.outcome)
            incumbent = strongest.get(key)
            program_score = program.mdl_score + 0.5 * program.coverage
            incumbent_score = (
                incumbent.mdl_score + 0.5 * incumbent.coverage
                if incumbent is not None
                else float("-inf")
            )
            if program_score > incumbent_score:
                strongest[key] = program
        return sorted(
            strongest.values(),
            key=lambda item: (item.action, item.outcome),
        )

    def save(self, path: str | Path, *, include_evidence: bool = True) -> None:
        if self.evidence_complete and self.theory_observation_count != len(self.transitions):
            self.rebuild_theory()
        payload = {
            "format": 2,
            "config": {
                "max_condition_size": self.max_condition_size,
                "candidate_feature_limit": self.candidate_feature_limit,
                "min_rule_support": self.min_rule_support,
                "max_programs_per_outcome": self.max_programs_per_outcome,
                "rebuild_interval": self.rebuild_interval,
                "min_verified_support": self.min_verified_support,
            },
            "structure_version": self.structure_version,
            "theory_observation_count": self.theory_observation_count,
            "evidence_complete": bool(include_evidence and self.evidence_complete),
            "programs": [
                asdict(program)
                for action in sorted(self.programs)
                for program in self.programs[action]
            ],
            "concepts": [asdict(concept) for concept in self.concepts.values()],
            "action_counts": dict(self.action_counts),
            "outcome_counts": {
                action: dict(counts) for action, counts in self.outcome_counts.items()
            },
            "reward_samples": [
                {"action": action, "outcome": outcome, "values": values}
                for (action, outcome), values in self.reward_samples.items()
            ],
            "risk_samples": [
                {"action": action, "outcome": outcome, "values": values}
                for (action, outcome), values in self.risk_samples.items()
            ],
            "transitions": [
                {
                    "before": sorted(transition.before),
                    "action": transition.action,
                    "outcome": transition.outcome,
                    "after": sorted(transition.after),
                    "reward": transition.reward,
                    "risk": transition.risk,
                    "done": transition.done,
                }
                for transition in self.transitions
            ]
            if include_evidence and self.evidence_complete
            else [],
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, destination)

    @classmethod
    def load(cls, path: str | Path, *, seed: int = 0) -> "CausalProcessMachine":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") not in (1, 2):
            raise ValueError("unsupported causal memory format")
        machine = cls(seed=seed, **payload["config"])
        machine.structure_version = int(payload.get("structure_version", 0))
        for item in payload.get("programs", []):
            program = CausalProgram(
                action=item["action"],
                condition=tuple(item["condition"]),
                outcome=item["outcome"],
                add=tuple(item["add"]),
                delete=tuple(item["delete"]),
                support=int(item["support"]),
                contradictions=int(item["contradictions"]),
                precision=float(item["precision"]),
                coverage=float(item["coverage"]),
                mdl_score=float(item["mdl_score"]),
            )
            machine.programs[program.action].append(program)
        machine.concepts = {
            item["name"]: CausalConcept(
                name=item["name"],
                definition=tuple(item["definition"]),
                support=int(item["support"]),
                confidence=float(item["confidence"]),
            )
            for item in payload.get("concepts", [])
        }
        machine.action_counts.update(payload.get("action_counts", {}))
        for action, counts in payload.get("outcome_counts", {}).items():
            machine.outcome_counts[action].update(counts)
        for item in payload.get("reward_samples", []):
            key = (item["action"], item["outcome"])
            machine.reward_samples[key] = list(item["values"])
        for item in payload.get("risk_samples", []):
            key = (item["action"], item["outcome"])
            machine.risk_samples[key] = list(item["values"])
        machine.transitions = [
            Transition(
                before=frozenset(item["before"]),
                action=item["action"],
                outcome=item["outcome"],
                after=frozenset(item["after"]),
                reward=float(item["reward"]),
                risk=float(item["risk"]),
                done=bool(item["done"]),
            )
            for item in payload.get("transitions", [])
        ]
        machine.evidence_complete = bool(
            payload.get("evidence_complete", False) and machine.transitions
        )
        if payload.get("evidence_complete", False) and not payload.get("transitions"):
            machine.evidence_complete = not machine.action_counts
        machine.theory_observation_count = int(
            payload.get("theory_observation_count", len(machine.transitions))
        )
        if machine.evidence_complete:
            if machine.theory_observation_count != len(machine.transitions):
                raise ValueError(
                    "theory_observation_count does not match complete transition evidence"
                )
            action_counts: Counter[str] = Counter()
            outcome_counts: dict[str, Counter[str]] = defaultdict(Counter)
            reward_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
            risk_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
            for transition in machine.transitions:
                action_counts[transition.action] += 1
                outcome_counts[transition.action][transition.outcome] += 1
                reward_samples[(transition.action, transition.outcome)].append(
                    transition.reward
                )
                risk_samples[(transition.action, transition.outcome)].append(
                    transition.risk
                )
            if dict(machine.action_counts) != dict(action_counts):
                raise ValueError("persisted action counts do not match transitions")
            if {
                key: dict(value) for key, value in machine.outcome_counts.items()
            } != {key: dict(value) for key, value in outcome_counts.items()}:
                raise ValueError("persisted outcome counts do not match transitions")
            if dict(machine.reward_samples) != dict(reward_samples):
                raise ValueError("persisted reward samples do not match transitions")
            if dict(machine.risk_samples) != dict(risk_samples):
                raise ValueError("persisted risk samples do not match transitions")
        return machine
