"""A small, executable prototype of autonomous causal theory formation.

The machine in this file does not train a next-token or next-action model.  It
constructs symbolic programs from transitions, keeps contradictory programs
alive while evidence is ambiguous, selects interventions that separate their
predictions, and consolidates repeatedly verified programs into reusable
mechanisms.

The included text incident laboratory is deliberately small enough to inspect.
Its purpose is to make the architectural claim falsifiable, not to claim that a
toy benchmark is general intelligence.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence


TOKEN_RE = re.compile(r"[a-z0-9]+")


def entropy(distribution: Mapping[str, float]) -> float:
    """Shannon entropy in bits for an already normalized distribution."""

    return -sum(value * math.log2(value) for value in distribution.values() if value > 0.0)


def normalize(weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in weights.values())
    if total <= 0.0:
        if not weights:
            return {}
        uniform = 1.0 / len(weights)
        return {key: uniform for key in weights}
    return {key: max(0.0, value) / total for key, value in weights.items()}


def mean(values: Iterable[float], default: float = 0.0) -> float:
    items = list(values)
    return statistics.fmean(items) if items else default


class TextAtomizer:
    """Turns raw text into candidate predicates without a supplied schema.

    Unigrams, bigrams, and trigrams are proposed as possible state variables.
    The program synthesizer later retains only predicates that compress and
    predict intervention results.  This is intentionally lexical: a production
    version would place learned perceptual predicates behind the same interface.
    """

    def __init__(self, max_ngram: int = 3) -> None:
        if max_ngram < 1:
            raise ValueError("max_ngram must be positive")
        self.max_ngram = max_ngram

    def atoms(self, text: str) -> frozenset[str]:
        tokens = TOKEN_RE.findall(text.lower())
        result: set[str] = set()
        for size in range(1, self.max_ngram + 1):
            prefix = ("u", "b", "t")[min(size - 1, 2)]
            for index in range(0, len(tokens) - size + 1):
                result.add(f"{prefix}:{'_'.join(tokens[index:index + size])}")
        return frozenset(result)


@dataclass(frozen=True)
class Transition:
    before: frozenset[str]
    action: str
    outcome: str
    after: frozenset[str]
    reward: float
    risk: float
    done: bool


@dataclass(frozen=True)
class CausalConcept:
    """A state variable invented as a reusable compression of raw predicates."""

    name: str
    definition: tuple[str, ...]
    support: int
    confidence: float

    def present(self, atoms: frozenset[str]) -> bool:
        return set(self.definition).issubset(atoms)


@dataclass(frozen=True)
class CausalProgram:
    """An executable hypothesis: condition + intervention -> consequence."""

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
    """Online structural causal learner and intervention planner.

    Structure is rebuilt from evidence.  There is no fixed output head for each
    domain variable: new predicates, conditions, outcomes, and mechanisms are
    created as they become useful.
    """

    def __init__(
        self,
        *,
        max_condition_size: int = 2,
        candidate_feature_limit: int = 22,
        min_rule_support: int = 2,
        max_programs_per_outcome: int = 5,
        rebuild_interval: int = 8,
        seed: int = 0,
    ) -> None:
        self.atomizer = TextAtomizer(max_ngram=3)
        self.max_condition_size = max_condition_size
        self.candidate_feature_limit = candidate_feature_limit
        self.min_rule_support = min_rule_support
        self.max_programs_per_outcome = max_programs_per_outcome
        self.rebuild_interval = rebuild_interval
        self.rng = random.Random(seed)

        self.transitions: list[Transition] = []
        self.programs: dict[str, list[CausalProgram]] = defaultdict(list)
        self.concepts: dict[str, CausalConcept] = {}
        self.action_counts: Counter[str] = Counter()
        self.outcome_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.reward_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.risk_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.structure_version = 0

    def _expand(self, atoms: frozenset[str]) -> frozenset[str]:
        expanded = set(atoms)
        for concept in self.concepts.values():
            if concept.present(atoms):
                expanded.add(f"concept:{concept.name}")
        return frozenset(expanded)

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
        self.transitions.append(transition)
        self.action_counts[transition.action] += 1
        self.outcome_counts[transition.action][transition.outcome] += 1
        self.reward_samples[(transition.action, transition.outcome)].append(transition.reward)
        self.risk_samples[(transition.action, transition.outcome)].append(transition.risk)
        if len(self.transitions) % self.rebuild_interval == 0:
            self.rebuild_theory()

    def rebuild_theory(self) -> None:
        grouped: dict[str, list[Transition]] = defaultdict(list)
        for transition in self.transitions:
            grouped[transition.action].append(transition)

        rebuilt: dict[str, list[CausalProgram]] = {}
        for action, examples in grouped.items():
            rebuilt[action] = self._synthesize_action(action, examples)
        self.programs = defaultdict(list, rebuilt)
        self._invent_concepts()
        self.structure_version += 1

    def _feature_rank(
        self,
        examples: Sequence[Transition],
        target_outcome: str,
    ) -> list[str]:
        positives = [example for example in examples if example.outcome == target_outcome]
        negatives = [example for example in examples if example.outcome != target_outcome]
        if not positives:
            return []

        union = set().union(*(self._expand(example.before) for example in positives))
        ranked: list[tuple[float, str]] = []
        for atom in union:
            positive_hits = sum(atom in self._expand(example.before) for example in positives)
            negative_hits = sum(atom in self._expand(example.before) for example in negatives)
            if positive_hits < self.min_rule_support:
                continue
            positive_rate = positive_hits / len(positives)
            negative_rate = negative_hits / max(1, len(negatives))
            specificity = positive_hits / (positive_hits + negative_hits + 1.0)
            score = abs(positive_rate - negative_rate) + 0.35 * specificity
            ranked.append((score, atom))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [atom for _, atom in ranked[: self.candidate_feature_limit]]

    def _synthesize_action(
        self,
        action: str,
        examples: Sequence[Transition],
    ) -> list[CausalProgram]:
        programs: list[CausalProgram] = []
        outcomes = sorted({example.outcome for example in examples})

        for outcome in outcomes:
            positives = [example for example in examples if example.outcome == outcome]
            features = self._feature_rank(examples, outcome)
            candidates: list[tuple[float, CausalProgram, frozenset[int]]] = []

            for size in range(1, min(self.max_condition_size, len(features)) + 1):
                for condition in itertools.combinations(features, size):
                    matched = [
                        (index, example)
                        for index, example in enumerate(examples)
                        if set(condition).issubset(self._expand(example.before))
                    ]
                    support = sum(example.outcome == outcome for _, example in matched)
                    contradictions = len(matched) - support
                    if support < self.min_rule_support:
                        continue

                    raw_precision = support / len(matched)
                    if raw_precision < 0.72:
                        continue
                    coverage = support / len(positives)
                    complexity = len(condition)
                    mdl_score = (
                        math.log2(1.0 + support)
                        + 1.5 * raw_precision
                        + 0.35 * coverage
                        - 0.18 * complexity
                        - 0.7 * contradictions
                    )

                    matched_positives = [
                        example
                        for _, example in matched
                        if example.outcome == outcome
                    ]
                    additions = self._common_delta(matched_positives, added=True)
                    deletions = self._common_delta(matched_positives, added=False)
                    program = CausalProgram(
                        action=action,
                        condition=tuple(sorted(condition)),
                        outcome=outcome,
                        add=tuple(sorted(additions)),
                        delete=tuple(sorted(deletions)),
                        support=support,
                        contradictions=contradictions,
                        precision=raw_precision,
                        coverage=coverage,
                        mdl_score=mdl_score,
                    )
                    prediction_set = frozenset(
                        index
                        for index, example in matched
                        if example.outcome == outcome
                    )
                    candidates.append((mdl_score, program, prediction_set))

            candidates.sort(
                key=lambda item: (
                    -item[0],
                    len(item[1].condition),
                    item[1].condition,
                )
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
            programs.extend(selected)

        programs.sort(key=lambda program: (-program.mdl_score, program.outcome, program.condition))
        return programs

    @staticmethod
    def _common_delta(examples: Sequence[Transition], *, added: bool) -> frozenset[str]:
        deltas: list[set[str]] = []
        for example in examples:
            if added:
                deltas.append(set(example.after) - set(example.before))
            else:
                deltas.append(set(example.before) - set(example.after))
        if not deltas:
            return frozenset()
        common = set(deltas[0])
        for delta in deltas[1:]:
            common.intersection_update(delta)
        return frozenset(common)

    def _invent_concepts(self) -> None:
        candidates: dict[tuple[str, ...], list[CausalProgram]] = defaultdict(list)
        for action_programs in self.programs.values():
            for program in action_programs:
                if program.support < max(3, self.min_rule_support):
                    continue
                if program.precision < 0.90:
                    continue
                base_definition = tuple(
                    atom for atom in program.condition if not atom.startswith("concept:")
                )
                if base_definition:
                    candidates[base_definition].append(program)

        concepts: dict[str, CausalConcept] = {}
        for definition, related in sorted(candidates.items()):
            digest = hashlib.sha1("|".join(definition).encode("utf-8")).hexdigest()[:8]
            name = f"cause_{digest}"
            concepts[name] = CausalConcept(
                name=name,
                definition=definition,
                support=max(program.support for program in related),
                confidence=max(program.confidence for program in related),
            )
        self.concepts = concepts

    def predict_outcomes(self, text_or_atoms: str | frozenset[str], action: str) -> dict[str, float]:
        atoms = (
            self.atomizer.atoms(text_or_atoms)
            if isinstance(text_or_atoms, str)
            else text_or_atoms
        )
        atoms = self._expand(atoms)
        scores: Counter[str] = Counter()

        empirical = self.outcome_counts.get(action, Counter())
        for outcome, count in empirical.items():
            scores[outcome] += 0.15 + 0.05 * math.sqrt(count)

        for program in self.programs.get(action, []):
            if program.matches(atoms):
                weight = (
                    max(0.05, program.mdl_score)
                    * program.confidence
                    * math.log2(2.0 + program.support)
                )
                scores[program.outcome] += weight

        if not scores:
            return {"unknown": 1.0}
        return normalize(scores)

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
        return outcome, program.execute(atoms), distribution

    def evaluate_actions(
        self,
        text_or_atoms: str | frozenset[str],
        available_actions: Sequence[str],
        *,
        utility_weight: float = 1.0,
        information_weight: float = 0.55,
        novelty_weight: float = 0.32,
        risk_weight: float = 0.8,
    ) -> list[ActionEvaluation]:
        evaluations: list[ActionEvaluation] = []
        for action in available_actions:
            distribution = self.predict_outcomes(text_or_atoms, action)
            expected_reward = 0.0
            expected_risk = 0.0
            for outcome, probability in distribution.items():
                expected_reward += probability * mean(
                    self.reward_samples.get((action, outcome), []),
                    default=0.0,
                )
                expected_risk += probability * mean(
                    self.risk_samples.get((action, outcome), []),
                    default=0.0,
                )
            information_gain = entropy(distribution)
            novelty = 1.0 / math.sqrt(1.0 + self.action_counts[action])
            score = (
                utility_weight * expected_reward
                + information_weight * information_gain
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
        evaluations.sort(key=lambda item: (-item.score, item.action))
        return evaluations

    def choose_action(
        self,
        text_or_atoms: str | frozenset[str],
        available_actions: Sequence[str],
        *,
        epsilon: float = 0.0,
    ) -> str:
        if not available_actions:
            raise ValueError("available_actions cannot be empty")
        if epsilon > 0.0 and self.rng.random() < epsilon:
            return self.rng.choice(list(available_actions))
        return self.evaluate_actions(text_or_atoms, available_actions)[0].action

    def reliable_programs(self, min_support: int = 3, min_precision: float = 0.9) -> list[CausalProgram]:
        result = [
            program
            for action_programs in self.programs.values()
            for program in action_programs
            if program.support >= min_support and program.precision >= min_precision
        ]
        return sorted(result, key=lambda item: (item.action, item.outcome, -item.mdl_score))

    def save(self, path: str | Path) -> None:
        if self.transitions and len(self.transitions) % self.rebuild_interval:
            self.rebuild_theory()
        payload = {
            "format": 1,
            "config": {
                "max_condition_size": self.max_condition_size,
                "candidate_feature_limit": self.candidate_feature_limit,
                "min_rule_support": self.min_rule_support,
                "max_programs_per_outcome": self.max_programs_per_outcome,
                "rebuild_interval": self.rebuild_interval,
            },
            "structure_version": self.structure_version,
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
                {"action": key[0], "outcome": key[1], "values": values}
                for key, values in self.reward_samples.items()
            ],
            "risk_samples": [
                {"action": key[0], "outcome": key[1], "values": values}
                for key, values in self.risk_samples.items()
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, seed: int = 0) -> "CausalProcessMachine":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != 1:
            raise ValueError("unsupported causal memory format")
        machine = cls(seed=seed, **payload["config"])
        machine.structure_version = int(payload.get("structure_version", 0))
        for item in payload.get("programs", []):
            program = CausalProgram(**item)
            machine.programs[program.action].append(program)
        machine.concepts = {
            item["name"]: CausalConcept(**item) for item in payload.get("concepts", [])
        }
        machine.action_counts.update(payload.get("action_counts", {}))
        for action, counts in payload.get("outcome_counts", {}).items():
            machine.outcome_counts[action].update(counts)
        for item in payload.get("reward_samples", []):
            machine.reward_samples[(item["action"], item["outcome"])] = list(item["values"])
        for item in payload.get("risk_samples", []):
            machine.risk_samples[(item["action"], item["outcome"])] = list(item["values"])
        return machine


@dataclass(frozen=True)
class FaultSpec:
    name: str
    symptoms: tuple[str, ...]
    bad_finding: str
    good_finding: str
    inspect_action: str
    repair_action: str


FAULTS: tuple[FaultSpec, ...] = (
    FaultSpec(
        name="cache",
        symptoms=("Responses are slow.", "Backend load is elevated."),
        bad_finding="The miss ratio is abnormal.",
        good_finding="The miss ratio is normal.",
        inspect_action="inspect_cache",
        repair_action="flush_cache",
    ),
    FaultSpec(
        name="auth",
        symptoms=("Requests are rejected.", "Error volume is elevated."),
        bad_finding="The signing token age is abnormal.",
        good_finding="The signing token age is normal.",
        inspect_action="inspect_auth",
        repair_action="rotate_signing_keys",
    ),
    FaultSpec(
        name="queue",
        symptoms=("Responses are slow.", "Workers are delayed."),
        bad_finding="The pending job depth is abnormal.",
        good_finding="The pending job depth is normal.",
        inspect_action="inspect_queue",
        repair_action="drain_queue",
    ),
    FaultSpec(
        name="schema",
        symptoms=("Writes are rejected.", "Error volume is elevated."),
        bad_finding="The schema revision is abnormal.",
        good_finding="The schema revision is normal.",
        inspect_action="inspect_schema",
        repair_action="apply_migration",
    ),
)

FAULT_BY_NAME = {spec.name: spec for spec in FAULTS}
SPEC_BY_INSPECT = {spec.inspect_action: spec for spec in FAULTS}
SPEC_BY_REPAIR = {spec.repair_action: spec for spec in FAULTS}
ALL_ACTIONS = tuple(
    [spec.inspect_action for spec in FAULTS]
    + [spec.repair_action for spec in FAULTS]
    + ["verify_recovery"]
)


@dataclass(frozen=True)
class StepResult:
    before: str
    action: str
    outcome: str
    after: str
    reward: float
    risk: float
    done: bool


class TextIncidentWorld:
    """Composable hidden mechanisms exposed only through text and interventions."""

    def __init__(self, faults: Sequence[str], *, episode_id: int = 0) -> None:
        unknown = set(faults) - set(FAULT_BY_NAME)
        if unknown:
            raise ValueError(f"unknown faults: {sorted(unknown)}")
        if not faults:
            raise ValueError("an incident needs at least one fault")
        self.active_faults = set(faults)
        self.inspected: set[str] = set()
        self.attempted_repairs: set[str] = set()
        self.episode_id = episode_id
        self.steps = 0
        self.done = False

    def observation(self) -> str:
        clauses = [f"Incident reference case {self.episode_id}."]
        if self.active_faults:
            clauses.append("The production service is failing.")
        else:
            clauses.append("The production service has recovered and is healthy.")

        symptoms = sorted(
            {
                symptom
                for name in self.active_faults
                for symptom in FAULT_BY_NAME[name].symptoms
            }
        )
        clauses.extend(symptoms)
        for name in sorted(self.inspected):
            spec = FAULT_BY_NAME[name]
            clauses.append(
                spec.bad_finding if name in self.active_faults else spec.good_finding
            )
        return " ".join(clauses)

    def available_actions(self) -> tuple[str, ...]:
        if self.done:
            return ()
        actions: list[str] = []
        for spec in FAULTS:
            if spec.name not in self.inspected:
                actions.append(spec.inspect_action)
        for spec in FAULTS:
            if spec.name not in self.attempted_repairs:
                actions.append(spec.repair_action)
        actions.append("verify_recovery")
        return tuple(actions)

    def step(self, action: str) -> StepResult:
        if self.done:
            raise RuntimeError("episode is already complete")
        if action not in self.available_actions():
            raise ValueError(f"action is not available: {action}")

        before = self.observation()
        self.steps += 1
        reward = 0.0
        risk = 0.0
        done = False

        if action in SPEC_BY_INSPECT:
            spec = SPEC_BY_INSPECT[action]
            self.inspected.add(spec.name)
            if spec.name in self.active_faults:
                outcome = "abnormal_finding"
            else:
                outcome = "normal_finding"
            reward = -0.04
        elif action in SPEC_BY_REPAIR:
            spec = SPEC_BY_REPAIR[action]
            self.attempted_repairs.add(spec.name)
            if spec.name in self.active_faults:
                self.active_faults.remove(spec.name)
                outcome = "mechanism_changed"
                reward = 0.45
            else:
                outcome = "no_effect"
                reward = -0.35
                risk = 0.35
        elif action == "verify_recovery":
            if not self.active_faults:
                outcome = "goal_reached"
                reward = 2.0
                done = True
                self.done = True
            else:
                outcome = "still_failing"
                reward = -0.5
                risk = 0.1
        else:
            raise ValueError(f"unknown action: {action}")

        return StepResult(
            before=before,
            action=action,
            outcome=outcome,
            after=self.observation(),
            reward=reward,
            risk=risk,
            done=done,
        )


class TraceImitator:
    """Flat next-action baseline using nearest observed textual state."""

    def __init__(self, atomizer: TextAtomizer) -> None:
        self.atomizer = atomizer
        self.examples: list[tuple[frozenset[str], str]] = []

    def observe(self, text: str, action: str) -> None:
        self.examples.append((self.atomizer.atoms(text), action))

    def choose_action(self, text: str, available_actions: Sequence[str]) -> str:
        atoms = self.atomizer.atoms(text)
        available = set(available_actions)
        candidates: list[tuple[float, int, str]] = []
        frequencies = Counter(action for _, action in self.examples)
        for known, action in self.examples:
            if action not in available:
                continue
            union = len(atoms | known)
            similarity = len(atoms & known) / union if union else 1.0
            candidates.append((similarity, frequencies[action], action))
        if not candidates:
            return sorted(available_actions)[0]
        return max(candidates, key=lambda item: (item[0], item[1], item[2]))[2]


def oracle_actions(faults: Sequence[str]) -> list[str]:
    actions: list[str] = []
    for name in sorted(faults):
        spec = FAULT_BY_NAME[name]
        actions.extend((spec.inspect_action, spec.repair_action))
    actions.append("verify_recovery")
    return actions


@dataclass
class EpisodeMetrics:
    success: bool
    steps: int
    reward: float
    risky_actions: int
    inspections: int


@dataclass
class AggregateMetrics:
    episodes: int
    success_rate: float
    mean_steps: float
    mean_reward: float
    mean_risky_actions: float
    mean_inspections: float


def aggregate(metrics: Sequence[EpisodeMetrics]) -> AggregateMetrics:
    return AggregateMetrics(
        episodes=len(metrics),
        success_rate=mean(item.success for item in metrics),
        mean_steps=mean(item.steps for item in metrics),
        mean_reward=mean(item.reward for item in metrics),
        mean_risky_actions=mean(item.risky_actions for item in metrics),
        mean_inspections=mean(item.inspections for item in metrics),
    )


def run_machine_episode(
    machine: CausalProcessMachine,
    faults: Sequence[str],
    *,
    episode_id: int,
    learn: bool,
    epsilon: float = 0.0,
    max_steps: int = 10,
) -> EpisodeMetrics:
    world = TextIncidentWorld(faults, episode_id=episode_id)
    total_reward = 0.0
    risky_actions = 0
    inspections = 0
    success = False

    for _ in range(max_steps):
        action = machine.choose_action(
            world.observation(),
            world.available_actions(),
            epsilon=epsilon,
        )
        result = world.step(action)
        total_reward += result.reward
        risky_actions += result.risk > 0.0
        inspections += action.startswith("inspect_")
        if learn:
            machine.observe_text(
                result.before,
                result.action,
                result.outcome,
                result.after,
                result.reward,
                result.risk,
                result.done,
            )
        if result.done:
            success = True
            break
        if not world.available_actions():
            break

    return EpisodeMetrics(
        success=success,
        steps=world.steps,
        reward=total_reward,
        risky_actions=risky_actions,
        inspections=inspections,
    )


def run_imitation_episode(
    imitator: TraceImitator,
    faults: Sequence[str],
    *,
    episode_id: int,
    max_steps: int = 10,
) -> EpisodeMetrics:
    world = TextIncidentWorld(faults, episode_id=episode_id)
    total_reward = 0.0
    risky_actions = 0
    inspections = 0
    success = False
    for _ in range(max_steps):
        action = imitator.choose_action(world.observation(), world.available_actions())
        result = world.step(action)
        total_reward += result.reward
        risky_actions += result.risk > 0.0
        inspections += action.startswith("inspect_")
        if result.done:
            success = True
            break
    return EpisodeMetrics(success, world.steps, total_reward, risky_actions, inspections)


def run_random_episode(
    faults: Sequence[str],
    *,
    episode_id: int,
    rng: random.Random,
    max_steps: int = 10,
) -> EpisodeMetrics:
    world = TextIncidentWorld(faults, episode_id=episode_id)
    total_reward = 0.0
    risky_actions = 0
    inspections = 0
    success = False
    for _ in range(max_steps):
        action = rng.choice(world.available_actions())
        result = world.step(action)
        total_reward += result.reward
        risky_actions += result.risk > 0.0
        inspections += action.startswith("inspect_")
        if result.done:
            success = True
            break
    return EpisodeMetrics(success, world.steps, total_reward, risky_actions, inspections)


TRAIN_FAULT_SETS: tuple[tuple[str, ...], ...] = (
    ("cache",),
    ("auth",),
    ("queue",),
    ("schema",),
    ("cache", "auth"),
    ("queue", "schema"),
)

HELD_OUT_FAULT_SETS: tuple[tuple[str, ...], ...] = (
    ("cache", "schema"),
    ("auth", "queue"),
    ("cache", "queue", "schema"),
    ("cache", "auth", "queue"),
)


def build_imitation_baseline(repetitions: int = 12) -> TraceImitator:
    imitator = TraceImitator(TextAtomizer(max_ngram=3))
    episode_id = 100_000
    for _ in range(repetitions):
        for fault_set in TRAIN_FAULT_SETS:
            world = TextIncidentWorld(fault_set, episode_id=episode_id)
            episode_id += 1
            for action in oracle_actions(fault_set):
                imitator.observe(world.observation(), action)
                world.step(action)
    return imitator


def train_machine(
    machine: CausalProcessMachine,
    *,
    episodes: int,
    seed: int,
) -> AggregateMetrics:
    rng = random.Random(seed)
    results: list[EpisodeMetrics] = []
    for episode in range(episodes):
        faults = rng.choice(TRAIN_FAULT_SETS)
        epsilon = max(0.10, 0.42 * (1.0 - episode / max(1, episodes)))
        results.append(
            run_machine_episode(
                machine,
                faults,
                episode_id=episode,
                learn=True,
                epsilon=epsilon,
            )
        )
    machine.rebuild_theory()
    return aggregate(results)


def evaluate_held_out(
    machine: CausalProcessMachine,
    *,
    episodes_per_case: int,
    seed: int,
) -> dict[str, AggregateMetrics]:
    rng = random.Random(seed)
    imitator = build_imitation_baseline()
    machine_results: list[EpisodeMetrics] = []
    imitation_results: list[EpisodeMetrics] = []
    random_results: list[EpisodeMetrics] = []

    episode_id = 200_000
    for _ in range(episodes_per_case):
        cases = list(HELD_OUT_FAULT_SETS)
        rng.shuffle(cases)
        for fault_set in cases:
            machine_results.append(
                run_machine_episode(
                    machine,
                    fault_set,
                    episode_id=episode_id,
                    learn=False,
                )
            )
            imitation_results.append(
                run_imitation_episode(
                    imitator,
                    fault_set,
                    episode_id=episode_id,
                )
            )
            random_results.append(
                run_random_episode(
                    fault_set,
                    episode_id=episode_id,
                    rng=rng,
                )
            )
            episode_id += 1
    return {
        "random": aggregate(random_results),
        "next_action_imitation": aggregate(imitation_results),
        "causal_process_machine": aggregate(machine_results),
    }


def readable_atom(atom: str) -> str:
    if atom.startswith("concept:"):
        return atom
    _, _, value = atom.partition(":")
    return value.replace("_", " ")


def print_audit(machine: CausalProcessMachine, limit: int = 16) -> None:
    programs = machine.reliable_programs()
    print("\nInvented executable mechanisms")
    if not programs:
        print("  none reached the reliability threshold")
        return
    for program in programs[:limit]:
        condition = " AND ".join(readable_atom(atom) for atom in program.condition)
        print(
            f"  IF [{condition}] DO [{program.action}] -> {program.outcome} "
            f"(support={program.support}, precision={program.precision:.3f})"
        )
    print(f"  reliable programs: {len(programs)}")
    print(f"  invented concepts: {len(machine.concepts)}")


def print_metrics(name: str, metrics: AggregateMetrics) -> None:
    print(
        f"  {name:24s} success={metrics.success_rate:6.3f} "
        f"steps={metrics.mean_steps:5.2f} reward={metrics.mean_reward:6.3f} "
        f"risky={metrics.mean_risky_actions:5.2f} inspect={metrics.mean_inspections:5.2f}"
    )


def run_self_test() -> None:
    machine = CausalProcessMachine(rebuild_interval=100, seed=7)
    positive = "Service failing. The cobalt lamp is bright. The relay is warm."
    negative = "Service failing. The cobalt lamp is dim. The relay is warm."
    healthy = "Service recovered and healthy."
    for index in range(8):
        machine.observe_text(
            positive + f" Case {index}.",
            "reset_relay",
            "goal_reached",
            healthy + f" Case {index}.",
            1.0,
            done=True,
        )
        machine.observe_text(
            negative + f" Case {index + 20}.",
            "reset_relay",
            "no_effect",
            negative + f" Case {index + 20}.",
            -1.0,
            risk=0.5,
        )
    machine.rebuild_theory()
    positive_prediction = machine.predict_outcomes(positive, "reset_relay")
    negative_prediction = machine.predict_outcomes(negative, "reset_relay")
    assert positive_prediction["goal_reached"] > positive_prediction["no_effect"]
    assert negative_prediction["no_effect"] > negative_prediction["goal_reached"]
    assert machine.reliable_programs(), "no causal program was synthesized"

    temporary = Path("causal_process_machine.selftest.json")
    machine.save(temporary)
    restored = CausalProcessMachine.load(temporary)
    restored_prediction = restored.predict_outcomes(positive, "reset_relay")
    temporary.unlink(missing_ok=True)
    assert max(restored_prediction, key=restored_prediction.get) == "goal_reached"
    print("self-test: passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=420)
    parser.add_argument("--eval-repetitions", type=int, default=30)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--memory",
        type=Path,
        default=Path("data/causal_process_memory.json"),
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    machine = CausalProcessMachine(seed=args.seed)
    training = train_machine(machine, episodes=args.train_episodes, seed=args.seed)
    evaluation = evaluate_held_out(
        machine,
        episodes_per_case=args.eval_repetitions,
        seed=args.seed + 1,
    )

    args.memory.parent.mkdir(parents=True, exist_ok=True)
    machine.save(args.memory)

    print("Autonomous causal theory formation")
    print(f"  observations: {len(machine.transitions)}")
    print(f"  structural rewrites: {machine.structure_version}")
    print(f"  memory: {args.memory}")
    print("\nOnline discovery curriculum")
    print_metrics("causal_process_machine", training)
    print("\nHeld-out mechanism compositions")
    for name, metrics in evaluation.items():
        print_metrics(name, metrics)
    print_audit(machine)


if __name__ == "__main__":
    main()
