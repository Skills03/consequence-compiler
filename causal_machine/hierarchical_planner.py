"""Risk-bounded hierarchical planning over verified causal mechanisms."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


Value = bool | int | float | str | None
FrozenState = tuple[tuple[str, Value], ...]


def freeze_state(state: Mapping[str, Value]) -> FrozenState:
    return tuple(sorted(state.items()))


def state_hash(state: Mapping[str, Value] | FrozenState) -> str:
    frozen = freeze_state(state) if isinstance(state, Mapping) else state
    encoded = json.dumps(frozen, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Skill:
    name: str
    preconditions: FrozenState = ()
    effects: FrozenState = ()
    cost: float = 1.0
    risk: float = 0.0
    confidence: float = 1.0
    subskills: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("skill name is required")
        if self.cost < 0.0 or not math.isfinite(self.cost):
            raise ValueError("skill cost must be finite and non-negative")
        if not 0.0 <= self.risk <= 1.0:
            raise ValueError("skill risk must be between zero and one")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("skill confidence must be in (0, 1]")

    def applicable(self, state: Mapping[str, Value]) -> bool:
        return all(state.get(key) == value for key, value in self.preconditions)

    def apply(self, state: Mapping[str, Value]) -> dict[str, Value]:
        if not self.applicable(state):
            raise ValueError(f"preconditions do not hold for skill {self.name}")
        result = dict(state)
        result.update(self.effects)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "preconditions": [list(item) for item in self.preconditions],
            "effects": [list(item) for item in self.effects],
            "cost": self.cost,
            "risk": self.risk,
            "confidence": self.confidence,
            "subskills": list(self.subskills),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Skill":
        return cls(
            name=str(value["name"]),
            preconditions=tuple((str(key), item) for key, item in value.get("preconditions", ())),
            effects=tuple((str(key), item) for key, item in value.get("effects", ())),
            cost=float(value.get("cost", 1.0)),
            risk=float(value.get("risk", 0.0)),
            confidence=float(value.get("confidence", 1.0)),
            subskills=tuple(str(item) for item in value.get("subskills", ())),
        )


@dataclass(frozen=True)
class PlanStep:
    skill: str
    expected_before_hash: str
    expected_after: FrozenState
    cumulative_cost: float
    cumulative_risk: float


@dataclass(frozen=True)
class Plan:
    steps: tuple[PlanStep, ...]
    goal: FrozenState
    total_cost: float
    total_risk: float
    expanded_nodes: int

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(step.skill for step in self.steps)


@dataclass(frozen=True)
class ReplanResult:
    matched_steps: int
    divergence_variables: tuple[str, ...]
    replacement: Plan


class HierarchicalPlanner:
    FORMAT_VERSION = 1

    def __init__(self, skills: Iterable[Skill] = ()) -> None:
        self.skills: dict[str, Skill] = {}
        for skill in skills:
            self.register(skill)

    def register(self, skill: Skill) -> None:
        if skill.name in self.skills and self.skills[skill.name] != skill:
            raise ValueError(f"skill already registered with different definition: {skill.name}")
        self.skills[skill.name] = skill

    def upsert(self, skill: Skill) -> None:
        if not isinstance(skill, Skill):
            raise TypeError("skill must be a Skill")
        prior = self.skills.get(skill.name)
        self.skills[skill.name] = skill
        try:
            self.validate()
        except Exception:
            if prior is None:
                self.skills.pop(skill.name, None)
            else:
                self.skills[skill.name] = prior
            raise

    def remove(self, name: str) -> Skill:
        if name not in self.skills:
            raise KeyError(name)
        dependents = sorted(
            skill.name
            for skill in self.skills.values()
            if skill.name != name and name in skill.subskills
        )
        if dependents:
            raise ValueError(f"skill {name} is referenced by: {dependents}")
        return self.skills.pop(name)

    def to_dict(self) -> dict[str, Any]:
        body = {
            "format": self.FORMAT_VERSION,
            "skills": [self.skills[name].to_dict() for name in sorted(self.skills)],
        }
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return {**body, "checksum": hashlib.sha256(encoded.encode("utf-8")).hexdigest()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "HierarchicalPlanner":
        if value.get("format") != cls.FORMAT_VERSION:
            raise ValueError("unsupported planner snapshot format")
        body = {key: item for key, item in value.items() if key != "checksum"}
        encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        expected = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if value.get("checksum") != expected:
            raise ValueError("planner snapshot checksum mismatch")
        planner = cls(Skill.from_dict(item) for item in value.get("skills", ()))
        planner.validate()
        return planner

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)

    @classmethod
    def load(cls, path: str | Path) -> "HierarchicalPlanner":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise TypeError("planner snapshot root must be an object")
        return cls.from_dict(value)

    def validate(self) -> None:
        for skill in self.skills.values():
            missing = set(skill.subskills) - set(self.skills)
            if missing:
                raise ValueError(f"skill {skill.name} references missing subskills: {sorted(missing)}")
            self._flatten_names(skill.name, stack=())

    def _flatten_names(self, name: str, stack: tuple[str, ...]) -> tuple[str, ...]:
        if name in stack:
            raise ValueError(f"cyclic skill hierarchy: {' -> '.join(stack + (name,))}")
        skill = self.skills[name]
        if not skill.subskills:
            return (name,)
        result: list[str] = []
        for child in skill.subskills:
            result.extend(self._flatten_names(child, stack + (name,)))
        return tuple(result)

    def _execute_skill(
        self,
        skill: Skill,
        state: Mapping[str, Value],
    ) -> tuple[dict[str, Value], tuple[str, ...], float, float]:
        if not skill.subskills:
            next_state = skill.apply(state)
            return next_state, (skill.name,), skill.cost, skill.risk
        if not skill.applicable(state):
            raise ValueError(f"preconditions do not hold for macro {skill.name}")
        current = dict(state)
        primitive_names: list[str] = []
        total_cost = 0.0
        survival = 1.0
        for name in self._flatten_names(skill.name, stack=()):
            primitive = self.skills[name]
            current = primitive.apply(current)
            primitive_names.append(name)
            total_cost += primitive.cost
            survival *= 1.0 - primitive.risk
        if skill.effects:
            expected = dict(current)
            expected.update(skill.effects)
            current = expected
        return current, tuple(primitive_names), total_cost, 1.0 - survival

    @staticmethod
    def _goal_reached(state: Mapping[str, Value], goal: FrozenState) -> bool:
        return all(state.get(key) == value for key, value in goal)

    @staticmethod
    def _heuristic(state: Mapping[str, Value], goal: FrozenState) -> float:
        return float(sum(state.get(key) != value for key, value in goal))

    def plan(
        self,
        initial_state: Mapping[str, Value],
        goal: Mapping[str, Value],
        *,
        risk_budget: float = 1.0,
        max_expansions: int = 100_000,
    ) -> Plan:
        if not 0.0 <= risk_budget <= 1.0:
            raise ValueError("risk_budget must be between zero and one")
        self.validate()
        frozen_goal = freeze_state(goal)
        initial = freeze_state(initial_state)
        queue: list[tuple[float, float, int, FrozenState, tuple[str, ...], float]] = []
        serial = 0
        heapq.heappush(
            queue,
            (self._heuristic(dict(initial), frozen_goal), 0.0, serial, initial, (), 0.0),
        )
        best_cost: dict[tuple[FrozenState, int], float] = {(initial, 0): 0.0}
        expanded = 0

        while queue and expanded < max_expansions:
            _, cost, _, frozen, macro_path, cumulative_risk = heapq.heappop(queue)
            state = dict(frozen)
            if self._goal_reached(state, frozen_goal):
                return self._materialize_plan(
                    initial_state,
                    macro_path,
                    frozen_goal,
                    expanded,
                )
            expanded += 1
            for skill in sorted(self.skills.values(), key=lambda item: item.name):
                if not skill.applicable(state):
                    continue
                try:
                    next_state, _, step_cost, step_risk = self._execute_skill(skill, state)
                except ValueError:
                    continue
                next_risk = 1.0 - (1.0 - cumulative_risk) * (1.0 - step_risk)
                if next_risk > risk_budget + 1e-12:
                    continue
                next_frozen = freeze_state(next_state)
                next_cost = cost + step_cost - math.log(max(skill.confidence, 1e-12))
                risk_bucket = round(next_risk * 10_000)
                key = (next_frozen, risk_bucket)
                if next_cost >= best_cost.get(key, float("inf")):
                    continue
                best_cost[key] = next_cost
                serial += 1
                priority = next_cost + self._heuristic(next_state, frozen_goal)
                heapq.heappush(
                    queue,
                    (
                        priority,
                        next_cost,
                        serial,
                        next_frozen,
                        macro_path + (skill.name,),
                        next_risk,
                    ),
                )
        raise LookupError("no plan found within the expansion and risk limits")

    def _materialize_plan(
        self,
        initial_state: Mapping[str, Value],
        macro_path: tuple[str, ...],
        goal: FrozenState,
        expanded: int,
    ) -> Plan:
        current = dict(initial_state)
        steps: list[PlanStep] = []
        total_cost = 0.0
        survival = 1.0
        for macro_name in macro_path:
            for primitive_name in self._flatten_names(macro_name, stack=()):
                skill = self.skills[primitive_name]
                before_hash = state_hash(current)
                current = skill.apply(current)
                total_cost += skill.cost
                survival *= 1.0 - skill.risk
                steps.append(
                    PlanStep(
                        skill=primitive_name,
                        expected_before_hash=before_hash,
                        expected_after=freeze_state(current),
                        cumulative_cost=total_cost,
                        cumulative_risk=1.0 - survival,
                    )
                )
        return Plan(tuple(steps), goal, total_cost, 1.0 - survival, expanded)

    def replan(
        self,
        observed_state: Mapping[str, Value],
        previous: Plan,
        *,
        completed_steps: int,
        risk_budget: float = 1.0,
    ) -> ReplanResult:
        if not 0 <= completed_steps <= len(previous.steps):
            raise ValueError("completed_steps is outside the previous plan")
        if completed_steps == 0:
            expected: dict[str, Value] = {}
        else:
            expected = dict(previous.steps[completed_steps - 1].expected_after)
        divergence = tuple(
            sorted(
                key
                for key in set(expected) | set(observed_state)
                if expected.get(key) != observed_state.get(key)
            )
        )
        replacement = self.plan(
            observed_state,
            dict(previous.goal),
            risk_budget=risk_budget,
        )
        return ReplanResult(completed_steps, divergence, replacement)
