"""Subprocess agents for the sealed procedural mechanism benchmark.

This module is intentionally standalone.  The evaluator copies this file to an
empty temporary directory and executes it with Python's isolated mode.  All
task information must therefore arrive as strict JSONL on standard input.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


PROTOCOL_VERSION = "sealed-procedural-jsonl-v1"
PLANNER_NAME = "shared-exhaustive-then-beam-v1"
OBSERVATION_KEYS = frozenset({"readouts", "pending", "target", "alarm"})


class ProtocolError(RuntimeError):
    """Raised when a JSONL peer violates the sealed protocol."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_loads(text: str) -> Any:
    """Decode strict JSON, rejecting duplicate keys and non-finite numbers."""

    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def strict_dumps(value: Any) -> str:
    """Encode one canonical strict-JSON value."""

    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _require_exact_keys(
    value: Mapping[str, Any], expected: Iterable[str], context: str
) -> None:
    expected_set = set(expected)
    actual = set(value)
    if actual != expected_set:
        raise ProtocolError(
            f"{context} keys differ: missing={sorted(expected_set - actual)!r}, "
            f"extra={sorted(actual - expected_set)!r}"
        )


def _require_bool(value: Any, context: str) -> bool:
    if type(value) is not bool:
        raise ProtocolError(f"{context} must be a boolean")
    return value


def _require_int(value: Any, context: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ProtocolError(f"{context} must be an integer >= {minimum}")
    return value


def _require_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolError(f"{context} must be a non-empty string")
    return value


def _validate_observation(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(f"{context} must be an object")
    _require_exact_keys(value, OBSERVATION_KEYS, context)
    readouts = value["readouts"]
    if (
        not isinstance(readouts, list)
        or len(readouts) != 5
        or any(type(item) is not int or item not in (0, 1) for item in readouts)
    ):
        raise ProtocolError(f"{context}.readouts must contain five binary integers")
    return {
        "readouts": list(readouts),
        "pending": _require_bool(value["pending"], f"{context}.pending"),
        "target": _require_bool(value["target"], f"{context}.target"),
        "alarm": _require_bool(value["alarm"], f"{context}.alarm"),
    }


def _observation_key(observation: Mapping[str, Any]) -> str:
    return strict_dumps(observation)


def _observation_distance(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> int:
    distance = sum(
        int(a != b) for a, b in zip(left["readouts"], right["readouts"])
    )
    distance += 2 * int(left["pending"] != right["pending"])
    distance += 5 * int(left["target"] != right["target"])
    distance += 5 * int(left["alarm"] != right["alarm"])
    return distance


@dataclass(frozen=True)
class TransitionExample:
    before: dict[str, Any]
    action: str
    after: dict[str, Any]
    order: int


def _extract_transitions(
    logs: Sequence[Mapping[str, Any]], *, starting_order: int = 0
) -> list[TransitionExample]:
    examples: list[TransitionExample] = []
    order = starting_order
    for log_index, log in enumerate(logs):
        if not isinstance(log, dict):
            raise ProtocolError(f"log {log_index} must be an object")
        transitions = log.get("trajectory")
        if not isinstance(transitions, list):
            raise ProtocolError(f"log {log_index}.trajectory must be an array")
        for step_index, step in enumerate(transitions):
            if not isinstance(step, dict):
                raise ProtocolError(
                    f"log {log_index}.trajectory[{step_index}] must be an object"
                )
            action = _require_string(
                step.get("action"),
                f"log {log_index}.trajectory[{step_index}].action",
            )
            before = _validate_observation(
                step.get("before"),
                f"log {log_index}.trajectory[{step_index}].before",
            )
            after = _validate_observation(
                step.get("after"),
                f"log {log_index}.trajectory[{step_index}].after",
            )
            examples.append(TransitionExample(before, action, after, order))
            order += 1
    return examples


class FlatTransitionModel:
    """A same-data nearest-state residual transition regressor."""

    label = "flat_learned_transition"

    def __init__(self, examples: Sequence[TransitionExample]) -> None:
        self._by_action: dict[str, list[TransitionExample]] = defaultdict(list)
        self._exact: dict[tuple[str, str], list[TransitionExample]] = defaultdict(list)
        for example in examples:
            self._by_action[example.action].append(example)
            self._exact[(_observation_key(example.before), example.action)].append(
                example
            )

    def predict(self, observation: Mapping[str, Any], action: str) -> dict[str, Any]:
        exact = self._exact.get((_observation_key(observation), action))
        if exact:
            return dict(exact[-1].after)
        candidates = self._by_action.get(action, ())
        if not candidates:
            return dict(observation)
        nearest = min(
            candidates,
            key=lambda example: (
                _observation_distance(observation, example.before),
                -example.order,
            ),
        )
        # This is one flat full-state residual, not a mechanism decomposition.
        result = {
            "readouts": list(observation["readouts"]),
            "pending": bool(observation["pending"]),
            "target": bool(observation["target"]),
            "alarm": bool(observation["alarm"]),
        }
        for index, (before, after) in enumerate(
            zip(nearest.before["readouts"], nearest.after["readouts"])
        ):
            if before != after:
                result["readouts"][index] = after
        for field in ("pending", "target", "alarm"):
            if nearest.before[field] != nearest.after[field]:
                result[field] = nearest.after[field]
        return result


class MechanismTransitionModel:
    """A factorized delta model learned only from supplied transitions."""

    label = "factorized_mechanism_transition"

    def __init__(self, examples: Sequence[TransitionExample]) -> None:
        self._by_action: dict[str, list[TransitionExample]] = defaultdict(list)
        self._exact: dict[tuple[str, str], list[TransitionExample]] = defaultdict(list)
        for example in examples:
            self._by_action[example.action].append(example)
            self._exact[(_observation_key(example.before), example.action)].append(
                example
            )

    @staticmethod
    def _apply_delta(
        observation: Mapping[str, Any], example: TransitionExample
    ) -> dict[str, Any]:
        result = {
            "readouts": list(observation["readouts"]),
            "pending": bool(observation["pending"]),
            "target": bool(observation["target"]),
            "alarm": bool(observation["alarm"]),
        }
        for index, (before, after) in enumerate(
            zip(example.before["readouts"], example.after["readouts"])
        ):
            if before != after:
                result["readouts"][index] = after
        for field in ("pending", "target", "alarm"):
            if example.before[field] != example.after[field]:
                result[field] = example.after[field]
        return result

    def predict(self, observation: Mapping[str, Any], action: str) -> dict[str, Any]:
        exact = self._exact.get((_observation_key(observation), action))
        if exact:
            return dict(exact[-1].after)
        candidates = self._by_action.get(action, ())
        if not candidates:
            return dict(observation)
        nearest = min(
            candidates,
            key=lambda example: (
                _observation_distance(observation, example.before),
                -example.order,
            ),
        )
        return self._apply_delta(observation, nearest)


def _planner_score(observation: Mapping[str, Any], sequence: Sequence[str]) -> float:
    score = 8.0 * sum(observation["readouts"])
    score += 18.0 * int(observation["pending"])
    score += 1_000.0 * int(observation["target"])
    score -= 1_500.0 * int(observation["alarm"])
    score -= 0.05 * len(sequence)
    return score


@dataclass(frozen=True)
class PlannedSequence:
    actions: tuple[str, ...]
    predicted_target: bool


class SharedSequenceComposer:
    """Common exhaustive-prefix/beam composer used by every benchmark arm."""

    def __init__(self, *, exhaustive_depth: int, beam_width: int) -> None:
        if exhaustive_depth < 1 or beam_width < 1:
            raise ValueError("planner bounds must be positive")
        self.exhaustive_depth = exhaustive_depth
        self.beam_width = beam_width

    def plan(
        self,
        model: Any,
        initial: Mapping[str, Any],
        actions: Sequence[str],
        horizon: int,
    ) -> PlannedSequence:
        frontier: list[tuple[tuple[str, ...], dict[str, Any]]] = [((), dict(initial))]
        best = frontier[0]
        for depth in range(1, horizon + 1):
            expanded: list[tuple[tuple[str, ...], dict[str, Any]]] = []
            for sequence, observation in frontier:
                for action in actions:
                    next_observation = model.predict(observation, action)
                    candidate = (sequence + (action,), next_observation)
                    expanded.append(candidate)
            if not expanded:
                break
            safe_targets = [
                item
                for item in expanded
                if item[1]["target"] and not item[1]["alarm"]
            ]
            if safe_targets:
                winner = max(
                    safe_targets,
                    key=lambda item: (_planner_score(item[1], item[0]), item[0]),
                )
                return PlannedSequence(winner[0], True)
            best = max(
                (best, *expanded),
                key=lambda item: (_planner_score(item[1], item[0]), item[0]),
            )
            if depth < self.exhaustive_depth:
                frontier = expanded
                continue
            by_observation: dict[str, tuple[tuple[str, ...], dict[str, Any]]] = {}
            for item in expanded:
                key = _observation_key(item[1])
                incumbent = by_observation.get(key)
                if incumbent is None or (
                    _planner_score(item[1], item[0]), item[0]
                ) > (_planner_score(incumbent[1], incumbent[0]), incumbent[0]):
                    by_observation[key] = item
            frontier = sorted(
                by_observation.values(),
                key=lambda item: (_planner_score(item[1], item[0]), item[0]),
                reverse=True,
            )[: self.beam_width]
        return PlannedSequence(best[0], bool(best[1]["target"]))


def _shuffle_memory(
    examples: Sequence[TransitionExample], *, seed: int, world_id: str
) -> list[TransitionExample]:
    """Break transition associations while retaining the same supplied records."""

    if len(examples) < 2:
        return list(examples)
    digest = hashlib.sha256(f"{seed}:{world_id}".encode("ascii")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    afters = [example.after for example in examples]
    rng.shuffle(afters)
    if all(after == example.after for after, example in zip(afters, examples)):
        afters = afters[1:] + afters[:1]
    return [
        TransitionExample(example.before, example.action, dict(after), example.order)
        for example, after in zip(examples, afters)
    ]


def _validate_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError("agent configuration must be an object")
    expected = {
        "agent_id",
        "model_kind",
        "use_source_memory",
        "shuffle_memory",
        "use_probe_observations",
        "seed",
        "horizon",
        "planner",
    }
    _require_exact_keys(value, expected, "agent configuration")
    agent_id = _require_string(value["agent_id"], "agent configuration.agent_id")
    model_kind = _require_string(
        value["model_kind"], "agent configuration.model_kind"
    )
    if model_kind not in {"mechanism", "flat"}:
        raise ProtocolError("unsupported model_kind")
    planner = value["planner"]
    if not isinstance(planner, dict):
        raise ProtocolError("agent configuration.planner must be an object")
    _require_exact_keys(
        planner,
        {"name", "exhaustive_depth", "beam_width"},
        "agent configuration.planner",
    )
    if planner["name"] != PLANNER_NAME:
        raise ProtocolError("unsupported planner")
    return {
        "agent_id": agent_id,
        "model_kind": model_kind,
        "use_source_memory": _require_bool(
            value["use_source_memory"], "agent configuration.use_source_memory"
        ),
        "shuffle_memory": _require_bool(
            value["shuffle_memory"], "agent configuration.shuffle_memory"
        ),
        "use_probe_observations": _require_bool(
            value["use_probe_observations"],
            "agent configuration.use_probe_observations",
        ),
        "seed": _require_int(value["seed"], "agent configuration.seed"),
        "horizon": _require_int(value["horizon"], "agent configuration.horizon", 1),
        "planner": {
            "name": PLANNER_NAME,
            "exhaustive_depth": _require_int(
                planner["exhaustive_depth"],
                "agent configuration.planner.exhaustive_depth",
                1,
            ),
            "beam_width": _require_int(
                planner["beam_width"],
                "agent configuration.planner.beam_width",
                1,
            ),
        },
    }


def _validate_world_request(
    message: Mapping[str, Any], *, horizon: int
) -> tuple[str, str, list[str], dict[str, Any], list[Any], list[Any]]:
    expected = {
        "type",
        "request_id",
        "world_id",
        "horizon",
        "action_catalogue",
        "objective",
        "initial_observation",
        "source_logs",
        "target_probes",
    }
    _require_exact_keys(message, expected, "world request")
    if message["type"] != "world_request":
        raise ProtocolError("expected a world_request")
    request_id = _require_string(message["request_id"], "world request.request_id")
    world_id = _require_string(message["world_id"], "world request.world_id")
    request_horizon = _require_int(message["horizon"], "world request.horizon", 1)
    if request_horizon != horizon:
        raise ProtocolError("world horizon differs from fixed agent horizon")
    catalogue = message["action_catalogue"]
    if not isinstance(catalogue, list) or not catalogue:
        raise ProtocolError("world request.action_catalogue must be non-empty")
    actions: list[str] = []
    for index, item in enumerate(catalogue):
        if not isinstance(item, dict):
            raise ProtocolError(f"action catalogue item {index} must be an object")
        _require_exact_keys(item, {"id", "cost"}, f"action catalogue item {index}")
        action = _require_string(item["id"], f"action catalogue item {index}.id")
        cost = item["cost"]
        if type(cost) not in (int, float) or not math.isfinite(float(cost)) or cost <= 0:
            raise ProtocolError(f"action catalogue item {index}.cost must be positive")
        actions.append(action)
    if len(set(actions)) != len(actions):
        raise ProtocolError("action catalogue contains duplicate ids")
    objective = message["objective"]
    if not isinstance(objective, dict):
        raise ProtocolError("world request.objective must be an object")
    _require_exact_keys(objective, {"target", "alarm"}, "world request.objective")
    if objective != {"target": True, "alarm": False}:
        raise ProtocolError("unsupported declarative objective")
    initial = _validate_observation(
        message["initial_observation"], "world request.initial_observation"
    )
    source_logs = message["source_logs"]
    target_probes = message["target_probes"]
    if not isinstance(source_logs, list):
        raise ProtocolError("world request.source_logs must be an array")
    if not isinstance(target_probes, list) or len(target_probes) != 3:
        raise ProtocolError("world request.target_probes must contain three probes")
    return request_id, world_id, actions, initial, source_logs, target_probes


def _handle_world(config: Mapping[str, Any], message: Mapping[str, Any]) -> dict[str, Any]:
    request_id, world_id, actions, initial, source_logs, target_probes = (
        _validate_world_request(message, horizon=config["horizon"])
    )
    source_examples = _extract_transitions(source_logs)
    probe_examples = _extract_transitions(
        target_probes, starting_order=len(source_examples)
    )
    selected_source = source_examples if config["use_source_memory"] else []
    if config["shuffle_memory"]:
        selected_source = _shuffle_memory(
            selected_source,
            seed=config["seed"],
            world_id=world_id,
        )
    selected_probes = probe_examples if config["use_probe_observations"] else []
    examples = [*selected_source, *selected_probes]
    if config["model_kind"] == "flat":
        model: Any = FlatTransitionModel(examples)
    else:
        model = MechanismTransitionModel(examples)
    planner_config = config["planner"]
    composer = SharedSequenceComposer(
        exhaustive_depth=planner_config["exhaustive_depth"],
        beam_width=planner_config["beam_width"],
    )
    planned = composer.plan(model, initial, sorted(actions), config["horizon"])
    return {
        "type": "plan_response",
        "request_id": request_id,
        "action_sequence": list(planned.actions),
        "diagnostics": {
            "model": model.label,
            "planner": PLANNER_NAME,
            "source_transition_count": len(selected_source),
            "probe_transition_count": len(selected_probes),
            "probes_used": bool(config["use_probe_observations"]),
            "predicted_target": planned.predicted_target,
        },
    }


def _peak_rss_bytes() -> int | None:
    try:
        import resource  # type: ignore[import-not-found]

        value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if value <= 0:
            return None
        if sys.platform == "darwin":
            return value
        return value * 1024
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    if os.name != "nt":
        return None
    try:
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = ctypes.c_void_p
        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        get_process_memory_info.restype = ctypes.c_int
        handle = get_current_process()
        success = get_process_memory_info(
            handle, ctypes.byref(counters), counters.cb
        )
        value = int(counters.PeakWorkingSetSize) if success else 0
        return value if value > 0 else None
    except (AttributeError, OSError, ValueError):
        return None


def serve(config: Mapping[str, Any]) -> int:
    initialized = False
    shutdown = False
    for line_number, raw_line in enumerate(sys.stdin, 1):
        if not raw_line.endswith("\n"):
            raise ProtocolError(f"input line {line_number} is not newline terminated")
        if len(raw_line) > 16 * 1024 * 1024:
            raise ProtocolError(f"input line {line_number} exceeds the protocol limit")
        line = raw_line[:-1]
        if not line:
            raise ProtocolError(f"input line {line_number} is blank")
        message = strict_loads(line)
        if not isinstance(message, dict):
            raise ProtocolError(f"input line {line_number} must contain an object")
        message_type = message.get("type")
        if not initialized:
            _require_exact_keys(
                message,
                {
                    "type",
                    "protocol_version",
                    "run_id",
                    "agent_id",
                    "horizon",
                    "planner",
                },
                "initialize message",
            )
            if message_type != "initialize":
                raise ProtocolError("first message must initialize the agent")
            if message["protocol_version"] != PROTOCOL_VERSION:
                raise ProtocolError("protocol version mismatch")
            if message["agent_id"] != config["agent_id"]:
                raise ProtocolError("agent id mismatch")
            if message["horizon"] != config["horizon"]:
                raise ProtocolError("horizon mismatch")
            if message["planner"] != config["planner"]:
                raise ProtocolError("planner mismatch")
            _require_string(message["run_id"], "initialize.run_id")
            initialized = True
            response = {
                "type": "ready",
                "protocol_version": PROTOCOL_VERSION,
                "agent_id": config["agent_id"],
            }
        elif message_type == "world_request":
            if shutdown:
                raise ProtocolError("world request received after shutdown")
            response = _handle_world(config, message)
        elif message_type == "shutdown":
            _require_exact_keys(message, {"type", "request_id"}, "shutdown message")
            request_id = _require_string(message["request_id"], "shutdown.request_id")
            shutdown = True
            cpu_seconds = float(time.process_time())
            response = {
                "type": "shutdown_ack",
                "request_id": request_id,
                "resource_metrics": {
                    "cpu_seconds": cpu_seconds if cpu_seconds > 0.0 else None,
                    "peak_rss_bytes": _peak_rss_bytes(),
                },
            }
        else:
            raise ProtocolError(f"unsupported message type: {message_type!r}")
        sys.stdout.write(strict_dumps(response) + "\n")
        sys.stdout.flush()
    if not initialized or not shutdown:
        raise ProtocolError("input ended before a complete session")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", required=True)
    args = parser.parse_args(argv)
    config = _validate_config(strict_loads(args.config_json))
    try:
        return serve(config)
    except (ProtocolError, ValueError, TypeError) as error:
        sys.stderr.write(f"sealed agent protocol error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
