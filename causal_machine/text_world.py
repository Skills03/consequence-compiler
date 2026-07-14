"""Text-only laboratory with composable hidden causal mechanisms."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Protocol, Sequence

from .core import CausalProcessMachine, TextAtomizer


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
        "cache",
        ("Responses are slow.", "Resource pressure is elevated."),
        "The miss ratio is abnormal.",
        "The miss ratio is normal.",
        "inspect_cache",
        "flush_cache",
    ),
    FaultSpec(
        "auth",
        ("Requests are rejected.", "Change failures are elevated."),
        "The signing token age is abnormal.",
        "The signing token age is normal.",
        "inspect_auth",
        "rotate_signing_keys",
    ),
    FaultSpec(
        "queue",
        ("Responses are slow.", "Resource pressure is elevated."),
        "The pending job depth is abnormal.",
        "The pending job depth is normal.",
        "inspect_queue",
        "drain_queue",
    ),
    FaultSpec(
        "schema",
        ("Requests are rejected.", "Change failures are elevated."),
        "The schema revision is abnormal.",
        "The schema revision is normal.",
        "inspect_schema",
        "apply_migration",
    ),
)

FAULT_BY_NAME = {spec.name: spec for spec in FAULTS}
SPEC_BY_INSPECT = {spec.inspect_action: spec for spec in FAULTS}
SPEC_BY_REPAIR = {spec.repair_action: spec for spec in FAULTS}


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
    """A hidden process whose observations and interventions are textual."""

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
        self.last_verified_faults: frozenset[str] | None = None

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
            finding = spec.bad_finding if name in self.active_faults else spec.good_finding
            clauses.append(finding)
        return " ".join(clauses)

    def available_actions(self) -> tuple[str, ...]:
        if self.done:
            return ()
        actions = [
            spec.inspect_action for spec in FAULTS if spec.name not in self.inspected
        ]
        actions.extend(
            spec.repair_action
            for spec in FAULTS
            if spec.name not in self.attempted_repairs
        )
        if self.last_verified_faults != frozenset(self.active_faults):
            actions.append("verify_recovery")
        return tuple(actions)

    def step(self, action: str) -> StepResult:
        if self.done:
            raise RuntimeError("episode is already complete")
        if action not in self.available_actions():
            raise ValueError(f"action is not available: {action}")
        before = self.observation()
        self.steps += 1
        risk = 0.0
        done = False

        if action in SPEC_BY_INSPECT:
            spec = SPEC_BY_INSPECT[action]
            self.inspected.add(spec.name)
            outcome = (
                "abnormal_finding" if spec.name in self.active_faults else "normal_finding"
            )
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
            self.last_verified_faults = frozenset(self.active_faults)
            if self.active_faults:
                outcome = "still_failing"
                reward = -0.5
                risk = 0.1
            else:
                outcome = "goal_reached"
                reward = 2.0
                done = True
                self.done = True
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


class ActionPolicy(Protocol):
    def choose_action(self, text: str, available_actions: Sequence[str]) -> str: ...


class TraceImitator:
    """A flat next-action baseline using nearest textual state."""

    def __init__(self, atomizer: TextAtomizer | None = None) -> None:
        self.atomizer = atomizer or TextAtomizer()
        self.examples: list[tuple[frozenset[str], str]] = []

    def observe(self, text: str, action: str) -> None:
        self.examples.append((self.atomizer.atoms(text), action))

    def choose_action(self, text: str, available_actions: Sequence[str]) -> str:
        atoms = self.atomizer.atoms(text)
        available = set(available_actions)
        frequencies: dict[str, int] = {}
        for _, action in self.examples:
            frequencies[action] = frequencies.get(action, 0) + 1
        candidates: list[tuple[float, int, str]] = []
        for known, action in self.examples:
            if action not in available:
                continue
            union = len(atoms | known)
            similarity = len(atoms & known) / union if union else 1.0
            candidates.append((similarity, frequencies[action], action))
        if not candidates:
            return sorted(available_actions)[0]
        return max(candidates, key=lambda item: (item[0], item[1], item[2]))[2]


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        self.rng = Random(seed)

    def choose_action(self, text: str, available_actions: Sequence[str]) -> str:
        del text
        return self.rng.choice(list(available_actions))


class MachinePolicy:
    def __init__(self, machine: CausalProcessMachine, epsilon: float = 0.0) -> None:
        self.machine = machine
        self.epsilon = epsilon

    def choose_action(self, text: str, available_actions: Sequence[str]) -> str:
        return self.machine.choose_action(text, available_actions, epsilon=self.epsilon)


def oracle_actions(faults: Sequence[str]) -> list[str]:
    actions: list[str] = []
    for name in sorted(faults):
        spec = FAULT_BY_NAME[name]
        actions.extend((spec.inspect_action, spec.repair_action))
    actions.append("verify_recovery")
    return actions
