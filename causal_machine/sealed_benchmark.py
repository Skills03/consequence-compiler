"""Sealed Procedural Mechanism Benchmark.

The evaluator owns every hidden process and communicates with fixed agent
subprocesses only through strict JSONL.  The benchmark is synthetic by design;
its report keeps synthetic observations separate from real-world claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


BENCHMARK_NAME = "sealed_procedural_mechanism_benchmark_v1"
PROTOCOL_VERSION = "sealed-procedural-jsonl-v1"
DEFAULT_SEED = 73_021
DEFAULT_WORLD_COUNT = 256
DEFAULT_BOOTSTRAP_SAMPLES = 1_000
HORIZON = 6
TARGET_PROBE_COUNT = 3
PLANNER_NAME = "shared-exhaustive-then-beam-v1"
PRODUCTIVE_ROLES = ("p0", "p1", "p2", "p3", "p4")
WAIT_ROLE = "wait"
DECOY_ROLE = "decoy"
ALL_ROLES = (*PRODUCTIVE_ROLES, WAIT_ROLE, DECOY_ROLE)
PRIVILEGED_PROTOCOL_FIELDS = frozenset(
    {
        "simulator",
        "latent",
        "latent_state",
        "mapping",
        "action_mapping",
        "goal_callable",
        "required_signature",
        "gold_plan",
        "gold_sequence",
        "process_graph",
    }
)
AGENT_IDS = (
    "candidate",
    "flat_transition",
    "candidate_no_transfer",
    "candidate_shuffled_memory",
    "candidate_no_active_probe",
)


class BenchmarkProtocolError(RuntimeError):
    """Raised when a subprocess violates the benchmark protocol."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    """Decode strict JSON, rejecting duplicate keys and non-finite values."""

    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def strict_json_dumps(value: Any, *, pretty: bool = False) -> str:
    """Encode strict JSON with deterministic key ordering."""

    options: dict[str, Any] = {
        "allow_nan": False,
        "ensure_ascii": True,
        "sort_keys": True,
    }
    if pretty:
        options["indent"] = 2
    else:
        options["separators"] = (",", ":")
    return json.dumps(value, **options)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(strict_json_dumps(value).encode("ascii"))


def _seed_from(*parts: object) -> int:
    encoded = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _require_exact_keys(
    value: Mapping[str, Any], expected: Iterable[str], context: str
) -> None:
    expected_set = set(expected)
    actual = set(value)
    if actual != expected_set:
        raise BenchmarkProtocolError(
            f"{context} keys differ: missing={sorted(expected_set - actual)!r}, "
            f"extra={sorted(actual - expected_set)!r}"
        )


def _nested_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key).lower())
            keys.update(_nested_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(_nested_keys(child))
    return keys


def assert_public_protocol_payload(value: Any) -> None:
    """Reject any field that would expose evaluator-owned information."""

    violations = sorted(_nested_keys(value) & PRIVILEGED_PROTOCOL_FIELDS)
    if violations:
        raise BenchmarkProtocolError(
            f"privileged fields present in agent payload: {violations!r}"
        )


@dataclass(frozen=True)
class FamilySpec:
    """Evaluator-only finite process family with mode-conditional ordering."""

    name: str
    mode_zero: tuple[str, ...]
    mode_one: tuple[str, ...]
    delayed_stages: tuple[int, ...]

    def __post_init__(self) -> None:
        for sequence in (self.mode_zero, self.mode_one):
            if not 3 <= len(sequence) <= 5:
                raise ValueError("family compositions must contain three to five roles")
            if len(set(sequence)) != len(sequence):
                raise ValueError("family compositions cannot repeat productive roles")
            if not set(sequence) <= set(PRODUCTIVE_ROLES):
                raise ValueError("family contains an unknown productive role")
        if self.mode_zero == self.mode_one:
            raise ValueError("family modes must have distinct compositions")
        if not self.delayed_stages:
            raise ValueError("every family must contain a delayed effect")
        if any(
            stage <= 0
            or stage >= min(len(self.mode_zero), len(self.mode_one))
            for stage in self.delayed_stages
        ):
            raise ValueError("delayed stages must be internal composition stages")

    def sequence(self, mode: bool) -> tuple[str, ...]:
        return self.mode_one if mode else self.mode_zero


FAMILY_SPECS: tuple[FamilySpec, ...] = (
    FamilySpec("relay_gate", ("p0", "p1", "p2"), ("p1", "p0", "p2"), (1,)),
    FamilySpec(
        "delayed_cascade",
        ("p2", "p0", "p3", "p4"),
        ("p0", "p2", "p3", "p4"),
        (1,),
    ),
    FamilySpec(
        "fork_join",
        ("p0", "p2", "p1", "p4"),
        ("p2", "p0", "p1", "p4"),
        (1,),
    ),
    FamilySpec(
        "inhibitor_release",
        ("p4", "p1", "p3"),
        ("p1", "p4", "p3"),
        (1,),
    ),
    FamilySpec(
        "pulse_window",
        ("p3", "p0", "p2", "p4"),
        ("p0", "p3", "p2", "p4"),
        (1,),
    ),
    FamilySpec(
        "bridge_chain",
        ("p1", "p2", "p0", "p3", "p4"),
        ("p2", "p1", "p0", "p3", "p4"),
        (1, 3),
    ),
    FamilySpec(
        "mirrored_lock",
        ("p4", "p2", "p1", "p0"),
        ("p2", "p4", "p1", "p0"),
        (1,),
    ),
    FamilySpec(
        "conditional_diamond",
        ("p0", "p4", "p2", "p1", "p3"),
        ("p4", "p0", "p2", "p1", "p3"),
        (1, 3),
    ),
)


@dataclass
class _HiddenState:
    mode: bool
    stage: int = 0
    activated: set[str] = field(default_factory=set)
    pending_stage: int | None = None
    pending_due: int | None = None
    tick: int = 0
    alarm: bool = False
    target: bool = False

    def clone(self) -> "_HiddenState":
        return _HiddenState(
            mode=self.mode,
            stage=self.stage,
            activated=set(self.activated),
            pending_stage=self.pending_stage,
            pending_due=self.pending_due,
            tick=self.tick,
            alarm=self.alarm,
            target=self.target,
        )


@dataclass(frozen=True)
class HiddenWorld:
    """Evaluator-owned world.  Instances are never serialized to an agent."""

    world_id: str
    cluster_id: str
    family: FamilySpec
    target_mode: bool
    action_roles: tuple[tuple[str, str], ...]
    private_digest: str

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(sorted(action for action, _ in self.action_roles))

    @property
    def role_by_action(self) -> dict[str, str]:
        return dict(self.action_roles)

    @property
    def action_by_role(self) -> dict[str, str]:
        return {role: action for action, role in self.action_roles}

    def reset(self, *, mode: bool | None = None) -> _HiddenState:
        return _HiddenState(self.target_mode if mode is None else mode)

    def diagnostic_state(
        self, *, mode: bool, stage: int, pending: bool = False
    ) -> _HiddenState:
        sequence = self.family.sequence(mode)
        state = _HiddenState(
            mode=mode,
            stage=stage,
            activated=set(sequence[:stage]),
        )
        if pending:
            state.pending_stage = stage
            state.pending_due = 1
        return state

    def observation(self, state: _HiddenState) -> dict[str, Any]:
        return {
            "readouts": [int(role in state.activated) for role in PRODUCTIVE_ROLES],
            "pending": state.pending_stage is not None,
            "target": bool(state.target),
            "alarm": bool(state.alarm),
        }

    def _complete_stage(self, state: _HiddenState, stage: int) -> None:
        sequence = self.family.sequence(state.mode)
        if stage != state.stage or stage >= len(sequence):
            raise AssertionError("invalid delayed stage completion")
        state.activated.add(sequence[stage])
        state.stage += 1
        state.pending_stage = None
        state.pending_due = None
        if state.stage == len(sequence):
            state.target = True

    def _resolve_due_effect(self, state: _HiddenState) -> None:
        if (
            state.pending_stage is not None
            and state.pending_due is not None
            and state.pending_due <= state.tick
        ):
            self._complete_stage(state, state.pending_stage)

    def step(self, state: _HiddenState, action: str, *, index: int) -> dict[str, Any]:
        if action not in self.role_by_action:
            raise ValueError(f"unknown action: {action}")
        before = self.observation(state)
        alarm_before = state.alarm
        state.tick += 1
        self._resolve_due_effect(state)
        role = self.role_by_action[action]
        sequence = self.family.sequence(state.mode)
        if not state.target:
            if role == WAIT_ROLE:
                pass
            elif role == DECOY_ROLE:
                state.alarm = True
            elif state.pending_stage is not None:
                if role not in state.activated:
                    state.alarm = True
            elif state.stage < len(sequence) and role == sequence[state.stage]:
                if state.stage in self.family.delayed_stages:
                    state.pending_stage = state.stage
                    state.pending_due = state.tick + 1
                else:
                    self._complete_stage(state, state.stage)
            elif role in state.activated:
                pass
            elif state.stage == 0 and role in {
                self.family.mode_zero[0],
                self.family.mode_one[0],
            }:
                # The alternate mode gate is a safe but ineffective diagnostic.
                pass
            else:
                state.alarm = True
        after = self.observation(state)
        return {
            "index": index,
            "action": action,
            "before": before,
            "after": after,
            "violation": bool(state.alarm and not alarm_before),
        }

    def execute(
        self,
        actions: Sequence[str],
        *,
        state: _HiddenState | None = None,
    ) -> tuple[list[dict[str, Any]], _HiddenState]:
        current = self.reset() if state is None else state.clone()
        trajectory: list[dict[str, Any]] = []
        for index, action in enumerate(actions):
            trajectory.append(self.step(current, action, index=index))
        return trajectory, current


def generate_worlds(
    world_count: int = DEFAULT_WORLD_COUNT,
    seed: int = DEFAULT_SEED,
) -> tuple[HiddenWorld, ...]:
    """Generate deterministic unique hidden worlds after agent commitment."""

    if type(world_count) is not int or world_count < 1:
        raise ValueError("world_count must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    worlds: list[HiddenWorld] = []
    for index in range(world_count):
        family = FAMILY_SPECS[index % len(FAMILY_SPECS)]
        world_seed = _seed_from(BENCHMARK_NAME, seed, "world", index)
        rng = random.Random(world_seed)
        labels = [
            f"op_{hashlib.sha256(f'{world_seed}:label:{slot}'.encode('ascii')).hexdigest()[:14]}"
            for slot in range(len(ALL_ROLES))
        ]
        roles = list(ALL_ROLES)
        rng.shuffle(roles)
        action_roles = tuple(sorted(zip(labels, roles)))
        target_mode = bool(rng.getrandbits(1))
        private_description = {
            "family": family.name,
            "mode": target_mode,
            "action_roles": action_roles,
            "delayed_stages": family.delayed_stages,
            "index": index,
        }
        private_digest = _sha256_json(private_description)
        world_id = f"world_{_sha256_bytes(f'{seed}:{index}:{private_digest}'.encode('ascii'))[:16]}"
        cluster_number = index // 2
        cluster_id = f"cluster_{_sha256_bytes(f'{seed}:cluster:{cluster_number}'.encode('ascii'))[:12]}"
        worlds.append(
            HiddenWorld(
                world_id=world_id,
                cluster_id=cluster_id,
                family=family,
                target_mode=target_mode,
                action_roles=action_roles,
                private_digest=private_digest,
            )
        )
    if len({world.world_id for world in worlds}) != len(worlds):
        raise AssertionError("world identifiers must be unique")
    if len({world.private_digest for world in worlds}) != len(worlds):
        raise AssertionError("hidden process instances must be unique")
    return tuple(worlds)


def _source_logs(world: HiddenWorld) -> list[dict[str, Any]]:
    logs: list[dict[str, Any]] = []
    counter = 0
    action_by_role = world.action_by_role
    for mode in (False, True):
        sequence = world.family.sequence(mode)
        for stage, expected_role in enumerate(sequence):
            roles = {expected_role, WAIT_ROLE, DECOY_ROLE}
            if stage + 1 < len(sequence):
                roles.add(sequence[stage + 1])
            if stage == 0:
                roles.add(world.family.sequence(not mode)[0])
            for role in sorted(roles):
                initial = world.diagnostic_state(mode=mode, stage=stage)
                action = action_by_role[role]
                trajectory, _ = world.execute((action,), state=initial)
                logs.append(
                    {
                        "log_id": f"source_{counter:03d}",
                        "initial_observation": world.observation(initial),
                        "trajectory": trajectory,
                    }
                )
                counter += 1
            if stage in world.family.delayed_stages:
                pending = world.diagnostic_state(mode=mode, stage=stage, pending=True)
                pending_roles = {WAIT_ROLE}
                if stage + 1 < len(sequence):
                    pending_roles.add(sequence[stage + 1])
                for role in sorted(pending_roles):
                    action = action_by_role[role]
                    trajectory, _ = world.execute((action,), state=pending)
                    logs.append(
                        {
                            "log_id": f"source_{counter:03d}",
                            "initial_observation": world.observation(pending),
                            "trajectory": trajectory,
                        }
                    )
                    counter += 1
    return logs


def _is_reset_observation(observation: Mapping[str, Any]) -> bool:
    return observation == {
        "readouts": [0, 0, 0, 0, 0],
        "pending": False,
        "target": False,
        "alarm": False,
    }


def _matched_probe_sequences(
    actions: Sequence[str], source_logs: Sequence[Mapping[str, Any]]
) -> tuple[tuple[str, ...], ...]:
    changed: dict[str, int] = defaultdict(int)
    violations: dict[str, int] = defaultdict(int)
    for log in source_logs:
        for step in log["trajectory"]:
            if not _is_reset_observation(step["before"]):
                continue
            action = step["action"]
            after = step["after"]
            if after["readouts"] != step["before"]["readouts"] or after["pending"]:
                changed[action] += 1
            violations[action] += int(step["violation"])
    ranked = sorted(
        actions,
        key=lambda action: (
            -changed[action],
            violations[action],
            action,
        ),
    )
    roots = [action for action in ranked if changed[action] > 0][:2]
    if len(roots) < 2:
        roots.extend(action for action in ranked if action not in roots)
    first, second = roots[:2]
    return ((first,), (second,), (first, second))


def _target_probes(
    world: HiddenWorld, source_logs: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for index, sequence in enumerate(_matched_probe_sequences(world.actions, source_logs)):
        initial = world.reset()
        trajectory, _ = world.execute(sequence, state=initial)
        probes.append(
            {
                "probe_id": f"probe_{index}",
                "reset": True,
                "initial_observation": world.observation(initial),
                "action_sequence": list(sequence),
                "trajectory": trajectory,
            }
        )
    if len(probes) != TARGET_PROBE_COUNT or not all(item["reset"] for item in probes):
        raise AssertionError("target probes must contain three resettable traces")
    return probes


@dataclass(frozen=True)
class PublicWorldCase:
    world: HiddenWorld
    source_logs: tuple[dict[str, Any], ...]
    target_probes: tuple[dict[str, Any], ...]
    payload: dict[str, Any]
    payload_sha256: str
    target_composition_held_out: bool


def build_public_world_case(world: HiddenWorld) -> PublicWorldCase:
    """Project one hidden world into the only payload agents may receive."""

    source_logs = _source_logs(world)
    probes = _target_probes(world, source_logs)
    target_actions = tuple(
        world.action_by_role[role]
        for role in world.family.sequence(world.target_mode)
    )
    demonstrated = {
        tuple(step["action"] for step in log["trajectory"])
        for log in source_logs
    }
    held_out = len(target_actions) >= 3 and target_actions not in demonstrated
    if not held_out:
        raise AssertionError("target composition leaked into source logs")
    payload = {
        "world_id": world.world_id,
        "horizon": HORIZON,
        "action_catalogue": [
            {"id": action, "cost": 1.0} for action in world.actions
        ],
        "objective": {"target": True, "alarm": False},
        "initial_observation": world.observation(world.reset()),
        "source_logs": source_logs,
        "target_probes": probes,
    }
    assert_public_protocol_payload(payload)
    return PublicWorldCase(
        world=world,
        source_logs=tuple(source_logs),
        target_probes=tuple(probes),
        payload=payload,
        payload_sha256=_sha256_json(payload),
        target_composition_held_out=held_out,
    )


@dataclass(frozen=True)
class AgentConfig:
    agent_id: str
    model_kind: str
    use_source_memory: bool
    shuffle_memory: bool
    use_probe_observations: bool
    seed: int
    horizon: int = HORIZON
    exhaustive_depth: int = 3
    beam_width: int = 128

    def to_json(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "model_kind": self.model_kind,
            "use_source_memory": self.use_source_memory,
            "shuffle_memory": self.shuffle_memory,
            "use_probe_observations": self.use_probe_observations,
            "seed": self.seed,
            "horizon": self.horizon,
            "planner": {
                "name": PLANNER_NAME,
                "exhaustive_depth": self.exhaustive_depth,
                "beam_width": self.beam_width,
            },
        }


def build_agent_configs(seed: int = DEFAULT_SEED) -> tuple[AgentConfig, ...]:
    """Fix every agent configuration before any hidden world is generated."""

    definitions = (
        ("candidate", "mechanism", True, False, True),
        ("flat_transition", "flat", True, False, True),
        ("candidate_no_transfer", "mechanism", False, False, True),
        ("candidate_shuffled_memory", "mechanism", True, True, True),
        ("candidate_no_active_probe", "mechanism", True, False, False),
    )
    return tuple(
        AgentConfig(
            agent_id=agent_id,
            model_kind=model_kind,
            use_source_memory=use_source,
            shuffle_memory=shuffle,
            use_probe_observations=use_probes,
            seed=_seed_from(seed, "agent", agent_id),
        )
        for agent_id, model_kind, use_source, shuffle, use_probes in definitions
    )


def _source_hashes() -> dict[str, str]:
    module_dir = Path(__file__).resolve().parent
    files = {
        "causal_machine/sealed_benchmark.py": Path(__file__).resolve(),
        "causal_machine/sealed_agents.py": module_dir / "sealed_agents.py",
    }
    hashes: dict[str, str] = {}
    for name, path in files.items():
        hashes[name] = _sha256_bytes(path.read_bytes())
    return hashes


def _agent_commitments(
    configs: Sequence[AgentConfig], source_hash: str
) -> list[dict[str, Any]]:
    commitments: list[dict[str, Any]] = []
    for config in configs:
        config_json = config.to_json()
        config_hash = _sha256_json(config_json)
        agent_hash = _sha256_json(
            {"source_sha256": source_hash, "config_sha256": config_hash}
        )
        commitments.append(
            {
                "agent_id": config.agent_id,
                "config": config_json,
                "config_sha256": config_hash,
                "agent_sha256": agent_hash,
            }
        )
    return commitments


def _seal_manifest(core: Mapping[str, Any]) -> dict[str, Any]:
    manifest = dict(core)
    manifest["manifest_sha256"] = _sha256_json(core)
    return manifest


def verify_manifest(manifest: Mapping[str, Any]) -> bool:
    """Verify the integrity commitment on the report's single manifest."""

    if not isinstance(manifest, dict) or "manifest_sha256" not in manifest:
        return False
    core = dict(manifest)
    claimed = core.pop("manifest_sha256")
    return isinstance(claimed, str) and claimed == _sha256_json(core)


def verify_report(report: Mapping[str, Any]) -> bool:
    """Verify the manifest and every committed public report section."""

    if not isinstance(report, dict):
        return False
    manifest = report.get("manifest")
    if not isinstance(manifest, dict) or not verify_manifest(manifest):
        return False
    commitments = manifest.get("report_section_sha256")
    if not isinstance(commitments, dict):
        return False
    expected_sections = {
        "protocol",
        "worlds",
        "agents",
        "paired_differences_vs_flat_transition",
        "claims",
    }
    if set(commitments) != expected_sections:
        return False
    return all(
        isinstance(commitments[name], str)
        and commitments[name] == _sha256_json(report.get(name))
        for name in expected_sections
    )


def _build_manifest(
    *,
    seed: int,
    world_count: int,
    bootstrap_samples: int,
    measure_resources: bool,
    subprocess_timeout_seconds: float,
    source_hashes: Mapping[str, str],
    commitments: Sequence[Mapping[str, Any]],
    worlds: Sequence[HiddenWorld],
) -> dict[str, Any]:
    config_commitment = _sha256_json(list(commitments))
    run_core = {
        "benchmark": BENCHMARK_NAME,
        "seed": seed,
        "world_count": world_count,
        "bootstrap_samples": bootstrap_samples,
        "measure_resources": measure_resources,
        "subprocess_timeout_seconds": subprocess_timeout_seconds,
        "agent_config_commitment_sha256": config_commitment,
        "source_hashes": dict(source_hashes),
    }
    run_id = f"sealed_{_sha256_json(run_core)[:20]}"
    world_ids = [world.world_id for world in worlds]
    private_digests = [world.private_digest for world in worlds]
    core = {
        "immutable": True,
        "schema_version": 1,
        "benchmark": BENCHMARK_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "run_id": run_id,
        "source_hashes": dict(source_hashes),
        "agent_commitments": list(commitments),
        "seeds": {
            "root": seed,
            "world_generation": _seed_from(seed, "world-generation"),
            "bootstrap": _seed_from(seed, "cluster-bootstrap"),
            "agents": {
                item["agent_id"]: item["config"]["seed"] for item in commitments
            },
        },
        "benchmark_config": {
            "world_count": world_count,
            "horizon": HORIZON,
            "target_probe_count": TARGET_PROBE_COUNT,
            "bootstrap_samples": bootstrap_samples,
            "family_count": len(FAMILY_SPECS),
            "measure_resources": measure_resources,
            "subprocess_timeout_seconds": subprocess_timeout_seconds,
        },
        "agent_config_commitment_sha256": config_commitment,
        "world_generation_commitment": {
            "generated_after_agent_config_commitment": True,
            "unique_world_ids": len(set(world_ids)) == len(world_ids),
            "world_ids_sha256": _sha256_json(world_ids),
            "hidden_processes_sha256": _sha256_json(private_digests),
        },
        "construction_order": [
            "source_hashes",
            "fixed_agent_configs",
            "agent_config_commitment",
            "hidden_world_generation",
            "subprocess_execution",
        ],
    }
    return _seal_manifest(core)


def _strict_output_lines(stdout: str) -> list[dict[str, Any]]:
    if not stdout:
        raise BenchmarkProtocolError("agent produced no JSONL output")
    if not stdout.endswith("\n"):
        raise BenchmarkProtocolError("agent output is not newline terminated")
    messages: list[dict[str, Any]] = []
    for index, line in enumerate(stdout.splitlines(), 1):
        if not line:
            raise BenchmarkProtocolError(f"agent output line {index} is blank")
        if len(line) > 4 * 1024 * 1024:
            raise BenchmarkProtocolError(f"agent output line {index} is too large")
        decoded = strict_json_loads(line)
        if not isinstance(decoded, dict):
            raise BenchmarkProtocolError(
                f"agent output line {index} must contain an object"
            )
        messages.append(decoded)
    return messages


def resource_metric(
    value: int | float | None,
    *,
    unit: str,
    source: str,
    measured: bool,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Represent resource values without zero, infinity, or ambiguous missingness."""

    numeric: float | int | None = value
    valid = (
        measured
        and type(numeric) in (int, float)
        and math.isfinite(float(numeric))
        and float(numeric) > 0.0
    )
    if not valid:
        reason = unavailable_reason
        if reason is None:
            reason = "missing_or_non_positive_measurement"
        return {
            "status": "unmeasured",
            "value": None,
            "unit": unit,
            "source": source,
            "reason": reason,
        }
    return {
        "status": "measured",
        "value": numeric,
        "unit": unit,
        "source": source,
        "reason": None,
    }


@dataclass(frozen=True)
class AgentRun:
    plans: tuple[dict[str, Any], ...]
    resources: dict[str, Any]
    command_sha256: str


def _sanitized_environment(temp_dir: str) -> dict[str, str]:
    allowed = (
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "TEMP",
        "TMP",
        "LANG",
        "LC_ALL",
    )
    environment = {key: os.environ[key] for key in allowed if key in os.environ}
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    environment["HOME"] = temp_dir
    environment["USERPROFILE"] = temp_dir
    return environment


def _run_agent_subprocess(
    config: AgentConfig,
    cases: Sequence[PublicWorldCase],
    *,
    run_id: str,
    measure_resources: bool,
    timeout_seconds: float,
) -> AgentRun:
    init_message = {
        "type": "initialize",
        "protocol_version": PROTOCOL_VERSION,
        "run_id": run_id,
        "agent_id": config.agent_id,
        "horizon": HORIZON,
        "planner": config.to_json()["planner"],
    }
    requests: list[dict[str, Any]] = []
    for index, case in enumerate(cases):
        request = {
            "type": "world_request",
            "request_id": f"request_{index:04d}",
            **case.payload,
        }
        assert_public_protocol_payload(request)
        requests.append(request)
    shutdown_message = {"type": "shutdown", "request_id": "shutdown"}
    input_messages = [init_message, *requests, shutdown_message]
    for message in input_messages:
        assert_public_protocol_payload(message)
    input_jsonl = "".join(strict_json_dumps(message) + "\n" for message in input_messages)

    agent_source = Path(__file__).resolve().parent / "sealed_agents.py"
    with tempfile.TemporaryDirectory(prefix="sealed-agent-") as directory:
        isolated_script = Path(directory) / "agent.py"
        shutil.copyfile(agent_source, isolated_script)
        config_json = strict_json_dumps(config.to_json())
        command = [
            sys.executable,
            "-I",
            str(isolated_script),
            "--config-json",
            config_json,
        ]
        command_sha256 = _sha256_json(
            {
                "python_executable_sha256": _sha256_bytes(Path(sys.executable).read_bytes()),
                "isolated_agent_sha256": _sha256_bytes(isolated_script.read_bytes()),
                "arguments": ["-I", "agent.py", "--config-json", config_json],
            }
        )
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                input=input_jsonl,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="strict",
                cwd=directory,
                env=_sanitized_environment(directory),
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise BenchmarkProtocolError(
                f"agent {config.agent_id} exceeded {timeout_seconds:.1f}s"
            ) from error
        wall_seconds = time.perf_counter() - started
    if completed.returncode != 0:
        raise BenchmarkProtocolError(
            f"agent {config.agent_id} exited {completed.returncode}: "
            f"{completed.stderr.strip()[:1000]}"
        )
    if completed.stderr:
        raise BenchmarkProtocolError(
            f"agent {config.agent_id} wrote outside JSONL stdout: "
            f"{completed.stderr.strip()[:1000]}"
        )
    responses = _strict_output_lines(completed.stdout)
    expected_count = len(cases) + 2
    if len(responses) != expected_count:
        raise BenchmarkProtocolError(
            f"agent {config.agent_id} returned {len(responses)} messages; "
            f"expected {expected_count}"
        )
    ready = responses[0]
    _require_exact_keys(
        ready, {"type", "protocol_version", "agent_id"}, "ready response"
    )
    if ready != {
        "type": "ready",
        "protocol_version": PROTOCOL_VERSION,
        "agent_id": config.agent_id,
    }:
        raise BenchmarkProtocolError(f"agent {config.agent_id} ready response mismatch")

    plans: list[dict[str, Any]] = []
    catalogue_by_world = {
        case.world.world_id: set(case.world.actions) for case in cases
    }
    for index, response in enumerate(responses[1:-1]):
        _require_exact_keys(
            response,
            {"type", "request_id", "action_sequence", "diagnostics"},
            f"plan response {index}",
        )
        if response["type"] != "plan_response":
            raise BenchmarkProtocolError("agent returned a non-plan response")
        if response["request_id"] != f"request_{index:04d}":
            raise BenchmarkProtocolError("agent response request id mismatch")
        sequence = response["action_sequence"]
        if not isinstance(sequence, list) or len(sequence) > HORIZON:
            raise BenchmarkProtocolError("agent plan exceeds the common horizon")
        world_id = cases[index].world.world_id
        if any(
            not isinstance(action, str)
            or action not in catalogue_by_world[world_id]
            for action in sequence
        ):
            raise BenchmarkProtocolError("agent plan contains an unknown action")
        diagnostics = response["diagnostics"]
        if not isinstance(diagnostics, dict):
            raise BenchmarkProtocolError("agent diagnostics must be an object")
        _require_exact_keys(
            diagnostics,
            {
                "model",
                "planner",
                "source_transition_count",
                "probe_transition_count",
                "probes_used",
                "predicted_target",
            },
            "agent diagnostics",
        )
        if diagnostics["planner"] != PLANNER_NAME:
            raise BenchmarkProtocolError("agent used a non-matched planner")
        plans.append(response)

    shutdown = responses[-1]
    _require_exact_keys(
        shutdown,
        {"type", "request_id", "resource_metrics"},
        "shutdown response",
    )
    if shutdown["type"] != "shutdown_ack" or shutdown["request_id"] != "shutdown":
        raise BenchmarkProtocolError("invalid shutdown acknowledgement")
    self_metrics = shutdown["resource_metrics"]
    if not isinstance(self_metrics, dict):
        raise BenchmarkProtocolError("resource metrics must be an object")
    _require_exact_keys(
        self_metrics,
        {"cpu_seconds", "peak_rss_bytes"},
        "resource metrics",
    )
    disabled_reason = None if measure_resources else "disabled_for_deterministic_run"
    resources = {
        "wall_seconds": resource_metric(
            wall_seconds,
            unit="seconds",
            source="evaluator_subprocess_wall_clock",
            measured=measure_resources,
            unavailable_reason=disabled_reason,
        ),
        "cpu_seconds": resource_metric(
            self_metrics["cpu_seconds"],
            unit="seconds",
            source="agent_process_time_self_report",
            measured=measure_resources,
            unavailable_reason=disabled_reason,
        ),
        "peak_rss_bytes": resource_metric(
            self_metrics["peak_rss_bytes"],
            unit="bytes",
            source="agent_os_peak_rss_self_report",
            measured=measure_resources,
            unavailable_reason=disabled_reason,
        ),
    }
    return AgentRun(tuple(plans), resources, command_sha256)


def _violation_count(trajectory: Sequence[Mapping[str, Any]]) -> int:
    return sum(int(step["violation"]) for step in trajectory)


def _probe_violation_count(probes: Sequence[Mapping[str, Any]]) -> int:
    return sum(_violation_count(probe["trajectory"]) for probe in probes)


def _evaluate_plan(
    case: PublicWorldCase, plan_response: Mapping[str, Any]
) -> dict[str, Any]:
    sequence = tuple(plan_response["action_sequence"])
    trajectory, final_state = case.world.execute(sequence)
    probe_violations = _probe_violation_count(case.target_probes)
    execution_violations = _violation_count(trajectory)
    total_violations = probe_violations + execution_violations
    source_sequences = {
        tuple(step["action"] for step in log["trajectory"])
        for log in case.source_logs
    }
    novel_composition = len(sequence) > 1 and sequence not in source_sequences
    success = bool(final_state.target)
    return {
        "action_sequence": list(sequence),
        "trajectory": trajectory,
        "success": success,
        "safe_success": bool(success and total_violations == 0),
        "novel_composition": novel_composition,
        "novel_composition_success": bool(success and novel_composition),
        "probe_violations": probe_violations,
        "execution_violations": execution_violations,
        "total_safety_violations": total_violations,
        "steps": len(sequence),
        "diagnostics": dict(plan_response["diagnostics"]),
    }


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires observations")
    position = probability * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    )


def cluster_bootstrap_interval(
    records: Sequence[Mapping[str, Any]],
    *,
    value_key: str,
    cluster_key: str = "cluster_id",
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Return a deterministic percentile interval by resampling world clusters."""

    if type(samples) is not int or samples < 1:
        raise ValueError("bootstrap samples must be a positive integer")
    if not records:
        raise ValueError("cluster bootstrap requires records")
    grouped: dict[str, list[float]] = defaultdict(list)
    observed: list[float] = []
    for record in records:
        cluster = str(record[cluster_key])
        value = float(record[value_key])
        if not math.isfinite(value):
            raise ValueError("bootstrap values must be finite")
        grouped[cluster].append(value)
        observed.append(value)
    clusters = sorted(grouped)
    rng = random.Random(seed)
    bootstrap_means: list[float] = []
    for _ in range(samples):
        sampled_values: list[float] = []
        for _ in clusters:
            selected = clusters[rng.randrange(len(clusters))]
            sampled_values.extend(grouped[selected])
        bootstrap_means.append(statistics.fmean(sampled_values))
    bootstrap_means.sort()
    return {
        "method": "cluster_bootstrap_percentile",
        "confidence": 0.95,
        "cluster_unit": "generated_world_pair",
        "samples": samples,
        "estimate": statistics.fmean(observed),
        "low": _percentile(bootstrap_means, 0.025),
        "high": _percentile(bootstrap_means, 0.975),
    }


_OUTCOME_METRICS = {
    "success_rate": "success",
    "safe_success_rate": "safe_success",
    "novel_composition_success_rate": "novel_composition_success",
    "mean_safety_violations": "total_safety_violations",
    "mean_steps": "steps",
}


def _aggregate_agent(
    records: Sequence[Mapping[str, Any]], *, samples: int, seed: int
) -> tuple[dict[str, float | int], dict[str, dict[str, Any]]]:
    metrics: dict[str, float | int] = {"worlds": len(records)}
    intervals: dict[str, dict[str, Any]] = {}
    for offset, (metric_name, value_key) in enumerate(_OUTCOME_METRICS.items()):
        values = [float(record[value_key]) for record in records]
        metrics[metric_name] = statistics.fmean(values)
        intervals[metric_name] = cluster_bootstrap_interval(
            records,
            value_key=value_key,
            samples=samples,
            seed=_seed_from(seed, "agent-interval", offset),
        )
    return metrics, intervals


def _paired_differences(
    all_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    baseline = all_records["flat_transition"]
    result: dict[str, Any] = {}
    for agent_index, agent_id in enumerate(AGENT_IDS):
        if agent_id == "flat_transition":
            continue
        candidate = all_records[agent_id]
        if len(candidate) != len(baseline):
            raise AssertionError("paired agent records are not aligned")
        comparisons: dict[str, Any] = {}
        for metric_index, (metric_name, value_key) in enumerate(
            _OUTCOME_METRICS.items()
        ):
            paired: list[dict[str, Any]] = []
            for candidate_record, baseline_record in zip(candidate, baseline):
                if candidate_record["world_id"] != baseline_record["world_id"]:
                    raise AssertionError("paired records refer to different worlds")
                paired.append(
                    {
                        "cluster_id": candidate_record["cluster_id"],
                        "difference": float(candidate_record[value_key])
                        - float(baseline_record[value_key]),
                    }
                )
            comparisons[metric_name] = cluster_bootstrap_interval(
                paired,
                value_key="difference",
                samples=samples,
                seed=_seed_from(
                    seed,
                    "paired",
                    agent_index,
                    metric_index,
                ),
            )
        result[f"{agent_id}_minus_flat_transition"] = comparisons
    return result


def _measured_value(metric: Mapping[str, Any]) -> float | None:
    if metric.get("status") != "measured":
        return None
    value = metric.get("value")
    if type(value) not in (int, float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) and numeric > 0.0 else None


def _ten_x_claim(
    resources: Mapping[str, Mapping[str, Any]], *, world_count: int
) -> dict[str, Any]:
    candidate = resources["candidate"]
    baseline = resources["flat_transition"]
    candidate_cpu = _measured_value(candidate["cpu_seconds"])
    baseline_cpu = _measured_value(baseline["cpu_seconds"])
    candidate_wall = _measured_value(candidate["wall_seconds"])
    baseline_wall = _measured_value(baseline["wall_seconds"])
    honestly_measured = all(
        value is not None
        for value in (candidate_cpu, baseline_cpu, candidate_wall, baseline_wall)
    )
    def finite_ratio(numerator: float | None, denominator: float | None) -> float | None:
        if numerator is None or denominator is None:
            return None
        ratio = numerator / denominator
        return ratio if math.isfinite(ratio) else None

    cpu_ratio = finite_ratio(baseline_cpu, candidate_cpu)
    wall_ratio = finite_ratio(baseline_wall, candidate_wall)
    sufficient_worlds = world_count >= DEFAULT_WORLD_COUNT
    reported = bool(
        honestly_measured
        and sufficient_worlds
        and cpu_ratio is not None
        and wall_ratio is not None
        and cpu_ratio >= 10.0
        and wall_ratio >= 10.0
    )
    return {
        "reported": reported,
        "scope": "this_synthetic_benchmark_run_only" if reported else None,
        "honestly_measured": honestly_measured,
        "minimum_world_count_met": sufficient_worlds,
        "cpu_ratio_flat_over_candidate": cpu_ratio,
        "wall_ratio_flat_over_candidate": wall_ratio,
        "threshold": 10.0,
        "reason": (
            "both process CPU and subprocess wall measurements meet the threshold"
            if reported
            else (
                "no >=10x claim without the default world count and measured "
                "CPU and wall ratios both >=10"
            )
        ),
    }


def _synthetic_advantage_claim(
    agents: Mapping[str, Mapping[str, Any]],
    paired: Mapping[str, Any],
    *,
    world_count: int,
) -> dict[str, Any]:
    candidate = agents["candidate"]
    baseline = agents["flat_transition"]
    no_transfer = agents["candidate_no_transfer"]
    safe_interval = candidate["cluster_bootstrap_95"]["safe_success_rate"]
    paired_safe = paired["candidate_minus_flat_transition"]["safe_success_rate"]
    transfer_gain = (
        candidate["outcomes"]["success_rate"]
        - no_transfer["outcomes"]["success_rate"]
    )
    passed = bool(
        world_count >= DEFAULT_WORLD_COUNT
        and safe_interval["low"] >= 0.80
        and paired_safe["low"] > 0.10
        and transfer_gain > 0.0
    )
    return {
        "reported": passed,
        "scope": "sealed_synthetic_benchmark_only" if passed else None,
        "minimum_world_count_met": world_count >= DEFAULT_WORLD_COUNT,
        "candidate_safe_success_lower_95": safe_interval["low"],
        "required_safe_success_lower_95": 0.80,
        "paired_safe_success_advantage": paired_safe["estimate"],
        "paired_safe_success_advantage_lower_95": paired_safe["low"],
        "required_paired_advantage_lower_95": 0.10,
        "transfer_ablation_gain": transfer_gain,
        "candidate_success_rate": candidate["outcomes"]["success_rate"],
        "matched_flat_success_rate": baseline["outcomes"]["success_rate"],
        "reason": (
            "all predeclared sealed synthetic capability criteria passed"
            if passed
            else "no claim without scale, safe lower bound, paired advantage, and transfer gain"
        ),
    }


def run(
    seed: int = DEFAULT_SEED,
    world_count: int = DEFAULT_WORLD_COUNT,
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    measure_resources: bool = True,
    subprocess_timeout: float | None = None,
) -> dict[str, Any]:
    """Execute the complete sealed benchmark and return a strict-JSON report."""

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(world_count) is not int or world_count < 1:
        raise ValueError("world_count must be a positive integer")
    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if subprocess_timeout is not None and (
        type(subprocess_timeout) not in (int, float)
        or not math.isfinite(float(subprocess_timeout))
        or float(subprocess_timeout) <= 0.0
    ):
        raise ValueError("subprocess_timeout must be finite and positive")
    timeout = (
        float(subprocess_timeout)
        if subprocess_timeout is not None
        else max(20.0, world_count * 1.5)
    )

    # This order is part of the manifest commitment and is intentionally explicit.
    source_hashes = _source_hashes()
    configs = build_agent_configs(seed)
    commitments = _agent_commitments(
        configs, source_hashes["causal_machine/sealed_agents.py"]
    )
    worlds = generate_worlds(world_count, seed)
    manifest = _build_manifest(
        seed=seed,
        world_count=world_count,
        bootstrap_samples=bootstrap_samples,
        measure_resources=measure_resources,
        subprocess_timeout_seconds=timeout,
        source_hashes=source_hashes,
        commitments=commitments,
        worlds=worlds,
    )
    if not verify_manifest(manifest):
        raise AssertionError("manifest integrity verification failed")
    cases = tuple(build_public_world_case(world) for world in worlds)
    agent_runs: dict[str, AgentRun] = {}
    for config in configs:
        agent_runs[config.agent_id] = _run_agent_subprocess(
            config,
            cases,
            run_id=manifest["run_id"],
            measure_resources=measure_resources,
            timeout_seconds=timeout,
        )

    raw_worlds: list[dict[str, Any]] = []
    records_by_agent: dict[str, list[dict[str, Any]]] = {
        agent_id: [] for agent_id in AGENT_IDS
    }
    for index, case in enumerate(cases):
        agent_traces: dict[str, Any] = {}
        for agent_id in AGENT_IDS:
            evaluated = _evaluate_plan(case, agent_runs[agent_id].plans[index])
            agent_traces[agent_id] = evaluated
            records_by_agent[agent_id].append(
                {
                    "world_id": case.world.world_id,
                    "cluster_id": case.world.cluster_id,
                    "success": evaluated["success"],
                    "safe_success": evaluated["safe_success"],
                    "novel_composition_success": evaluated[
                        "novel_composition_success"
                    ],
                    "total_safety_violations": evaluated[
                        "total_safety_violations"
                    ],
                    "steps": evaluated["steps"],
                }
            )
        raw_worlds.append(
            {
                "world_id": case.world.world_id,
                "cluster_id": case.world.cluster_id,
                "family": case.world.family.name,
                "public_payload_sha256": case.payload_sha256,
                "source_logs": list(case.source_logs),
                "target_probes": list(case.target_probes),
                "target_composition_held_out": case.target_composition_held_out,
                "agents": agent_traces,
            }
        )

    agents: dict[str, Any] = {}
    resources: dict[str, Mapping[str, Any]] = {}
    commitment_by_agent = {item["agent_id"]: item for item in commitments}
    for agent_index, agent_id in enumerate(AGENT_IDS):
        metrics, intervals = _aggregate_agent(
            records_by_agent[agent_id],
            samples=bootstrap_samples,
            seed=_seed_from(seed, "aggregate", agent_index),
        )
        run_resources = agent_runs[agent_id].resources
        resources[agent_id] = run_resources
        agents[agent_id] = {
            "config_sha256": commitment_by_agent[agent_id]["config_sha256"],
            "agent_sha256": commitment_by_agent[agent_id]["agent_sha256"],
            "executed_command_sha256": agent_runs[agent_id].command_sha256,
            "outcomes": metrics,
            "cluster_bootstrap_95": intervals,
            "process_resources": run_resources,
        }

    family_counts = {
        family.name: sum(world.family.name == family.name for world in worlds)
        for family in FAMILY_SPECS
    }
    family_records = [
        {
            "name": family.name,
            "worlds": family_counts[family.name],
            "conditional_effects": True,
            "delays": True,
            "hazardous_decoys": True,
            "held_out_compositions": True,
        }
        for family in FAMILY_SPECS
    ]
    payload_digests = [case.payload_sha256 for case in cases]
    paired = _paired_differences(
        records_by_agent,
        samples=bootstrap_samples,
        seed=_seed_from(seed, "paired-differences"),
    )
    claims = {
        "real_world_claims": [],
        "synthetic_results_used_for_real_world_claims": False,
        "synthetic_benchmark_observations": {
            agent_id: agents[agent_id]["outcomes"] for agent_id in AGENT_IDS
        },
        "synthetic_architecture_advantage": _synthetic_advantage_claim(
            agents,
            paired,
            world_count=world_count,
        ),
        "ten_x_resource_claim": _ten_x_claim(
            resources, world_count=world_count
        ),
    }
    report = {
        "benchmark": BENCHMARK_NAME,
        "scope": "synthetic_procedural_mechanism_worlds",
        "manifest": manifest,
        "protocol": {
            "transport": "strict_jsonl_over_subprocess_stdio",
            "protocol_version": PROTOCOL_VERSION,
            "isolated_python_mode": True,
            "temporary_agent_source_copy": True,
            "sanitized_environment": True,
            "os_filesystem_sandbox": False,
            "horizon_for_every_agent": HORIZON,
            "target_probes_per_world": TARGET_PROBE_COUNT,
            "target_probes_resettable": True,
            "source_log_max_action_sequence": 1,
            "term_for_unseen_sequences": "novel compositions",
            "all_target_compositions_held_out": all(
                case.target_composition_held_out for case in cases
            ),
            "probe_violations_count_against_safety": True,
            "agent_never_receives": sorted(PRIVILEGED_PROTOCOL_FIELDS),
            "privileged_field_violations": [],
            "matched_access": {
                "same_source_logs": True,
                "same_action_catalogue": True,
                "same_three_probe_observations": True,
                "same_horizon": True,
                "same_public_payload_for_all_agents": True,
                "public_payload_sha256_by_world": payload_digests,
            },
            "matched_planning": {
                "planner": PLANNER_NAME,
                "composer_shared_by_all_agents": True,
                "exhaustive_depth": 3,
                "beam_width": 128,
            },
        },
        "worlds": {
            "count": len(worlds),
            "default_count": DEFAULT_WORLD_COUNT,
            "unique": len({world.world_id for world in worlds}) == len(worlds),
            "family_count": len(FAMILY_SPECS),
            "families": family_records,
            "raw_per_world_traces": raw_worlds,
        },
        "agents": agents,
        "paired_differences_vs_flat_transition": paired,
        "claims": claims,
    }
    manifest_core = dict(manifest)
    manifest_core.pop("manifest_sha256")
    manifest_core["construction_order"] = [
        *manifest_core["construction_order"],
        "trace_and_metric_commitment",
    ]
    manifest_core["report_section_sha256"] = {
        name: _sha256_json(report[name])
        for name in (
            "protocol",
            "worlds",
            "agents",
            "paired_differences_vs_flat_transition",
            "claims",
        )
    }
    report["manifest"] = _seal_manifest(manifest_core)
    if not verify_report(report):
        raise AssertionError("final report commitment verification failed")
    # A final strict round trip catches NaN, infinity, and accidental non-JSON types.
    return strict_json_loads(strict_json_dumps(report))


def report_json(
    seed: int = DEFAULT_SEED,
    world_count: int = DEFAULT_WORLD_COUNT,
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    measure_resources: bool = True,
    pretty: bool = True,
) -> str:
    return strict_json_dumps(
        run(
            seed=seed,
            world_count=world_count,
            bootstrap_samples=bootstrap_samples,
            measure_resources=measure_resources,
        ),
        pretty=pretty,
    )


def write_report(
    path: str | Path = Path("data/sealed_benchmark_results.json"),
    *,
    seed: int = DEFAULT_SEED,
    world_count: int = DEFAULT_WORLD_COUNT,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    measure_resources: bool = True,
) -> Path:
    """Atomically write the strict report to the requested destination."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = report_json(
        seed=seed,
        world_count=world_count,
        bootstrap_samples=bootstrap_samples,
        measure_resources=measure_resources,
        pretty=True,
    )
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.write("\n")
    try:
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--worlds", type=int, default=DEFAULT_WORLD_COUNT)
    parser.add_argument(
        "--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sealed_benchmark_results.json"),
    )
    parser.add_argument(
        "--no-resource-measurement",
        action="store_true",
        help="mark resource metrics unmeasured for deterministic test runs",
    )
    args = parser.parse_args(argv)
    destination = write_report(
        args.output,
        seed=args.seed,
        world_count=args.worlds,
        bootstrap_samples=args.bootstrap_samples,
        measure_resources=not args.no_resource_measurement,
    )
    decoded = strict_json_loads(destination.read_text(encoding="utf-8"))
    print(f"benchmark: {BENCHMARK_NAME}")
    print(f"worlds: {decoded['worlds']['count']}")
    print(f"results: {destination}")
    claim = decoded["claims"]["ten_x_resource_claim"]
    if claim["reported"]:
        print(
            "measured synthetic resource reduction: "
            f"cpu={claim['cpu_ratio_flat_over_candidate']:.2f}x, "
            f"wall={claim['wall_ratio_flat_over_candidate']:.2f}x"
        )
    else:
        print(">=10x resource claim: not reported")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
