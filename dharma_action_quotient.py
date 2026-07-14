"""Minimal discrimination sufficient for invariant action."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
import torch

from causal_context_tree import CausalContextTree, ContextNode


IntArray = NDArray[np.integer]


@dataclass(frozen=True)
class ActionMachine:
    """A deterministic event-action machine: karma ``delta`` and dharma ``label``."""

    transitions: IntArray
    labels: IntArray

    def __post_init__(self) -> None:
        transitions = np.asarray(self.transitions, dtype=np.int64)
        labels = np.asarray(self.labels, dtype=np.int64)
        if transitions.ndim != 2 or transitions.shape[0] == 0 or transitions.shape[1] == 0:
            raise ValueError("transitions must have shape [states, events]")
        if labels.shape != (transitions.shape[0],):
            raise ValueError("labels must contain one action per state")
        if np.any(transitions < 0) or np.any(transitions >= transitions.shape[0]):
            raise ValueError("transition targets must be valid state indices")
        object.__setattr__(self, "transitions", transitions.copy())
        object.__setattr__(self, "labels", labels.copy())

    @property
    def state_count(self) -> int:
        return self.transitions.shape[0]

    @property
    def event_count(self) -> int:
        return self.transitions.shape[1]

    def advance(self, state: int, event: int) -> int:
        if not 0 <= state < self.state_count:
            raise IndexError("state is outside the machine")
        if not 0 <= event < self.event_count:
            raise IndexError("event is outside the alphabet")
        return int(self.transitions[state, event])

    def action(self, state: int) -> int:
        if not 0 <= state < self.state_count:
            raise IndexError("state is outside the machine")
        return int(self.labels[state])

    def act_after(self, state: int, events: Sequence[int]) -> int:
        for event in events:
            state = self.advance(state, int(event))
        return self.action(state)


@dataclass(frozen=True)
class DharmaQuotient:
    """The coarsest right congruence preserving every future action."""

    machine: ActionMachine
    source_to_state: IntArray
    refinement_state_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        source_to_state = np.asarray(self.source_to_state, dtype=np.int64)
        if source_to_state.ndim != 1 or source_to_state.size == 0:
            raise ValueError("source_to_state must be a non-empty vector")
        if np.any(source_to_state < 0) or np.any(source_to_state >= self.machine.state_count):
            raise ValueError("source mapping refers outside the quotient")
        object.__setattr__(self, "source_to_state", source_to_state.copy())

    @property
    def source_state_count(self) -> int:
        return self.source_to_state.size

    @property
    def state_count(self) -> int:
        return self.machine.state_count

    @property
    def compression_ratio(self) -> float:
        return self.source_state_count / self.state_count

    def certificate(self, source: ActionMachine) -> dict[str, object]:
        if source.state_count != self.source_state_count:
            raise ValueError("source machine does not match the quotient mapping")
        mapped_labels = self.machine.labels[self.source_to_state]
        label_residual = int(np.count_nonzero(mapped_labels != source.labels))
        mapped_targets = self.source_to_state[source.transitions]
        quotient_targets = self.machine.transitions[self.source_to_state]
        transition_residual = int(np.count_nonzero(mapped_targets != quotient_targets))
        signatures = np.column_stack((self.machine.labels, self.machine.transitions))
        unique_signatures = np.unique(signatures, axis=0).shape[0]
        return {
            "action_mismatches": label_residual,
            "transition_mismatches": transition_residual,
            "right_congruent": transition_residual == 0,
            "action_preserving": label_residual == 0,
            "distinct_final_signatures": unique_signatures,
            "quotient_states": self.state_count,
            "fixed_point_minimal": unique_signatures == self.state_count,
            "valid": (
                label_residual == 0
                and transition_residual == 0
                and unique_signatures == self.state_count
            ),
        }


@dataclass(frozen=True)
class ActionCutTree:
    """Only contexts at which dharmic action changes from its suffix parent."""

    decisions: dict[tuple[int, int], int]
    max_depth: int

    def __post_init__(self) -> None:
        if (0, 0) not in self.decisions:
            raise ValueError("the root action is required")
        if self.max_depth < 0:
            raise ValueError("max_depth must be nonnegative")
        for (depth, code), action in self.decisions.items():
            if not 0 <= depth <= self.max_depth or code < 0 or action < 0:
                raise ValueError("decision entries must be nonnegative and in range")

    @property
    def rule_count(self) -> int:
        return len(self.decisions)

    @property
    def stored_words(self) -> int:
        # Root action and max depth use two words. Each other rule stores a
        # 64-bit context plus one packed depth/action word.
        return 2 + 3 * (self.rule_count - 1)

    def action_code(self, code: int, available_depth: int) -> int:
        depth = min(max(available_depth, 0), self.max_depth)
        for candidate_depth in range(depth, 0, -1):
            mask = (1 << (8 * candidate_depth)) - 1
            action = self.decisions.get((candidate_depth, code & mask))
            if action is not None:
                return action
        return self.decisions[(0, 0)]

    def action(self, context: Sequence[int]) -> int:
        code = 0
        for symbol in context[-self.max_depth :]:
            code = (code << 8) | int(symbol)
        return self.action_code(code, min(len(context), self.max_depth))

    def advance(self, code: int, available_depth: int, event: int) -> tuple[int, int]:
        if not 0 <= event < 256:
            raise IndexError("event must be a byte")
        mask = (1 << (8 * self.max_depth)) - 1
        return ((code << 8) | event) & mask, min(available_depth + 1, self.max_depth)

    def certificate(
        self, source: ActionMachine, keys: Sequence[tuple[int, int]]
    ) -> dict[str, object]:
        mismatches = sum(
            self.action_code(code, depth) != source.action(state)
            for state, (depth, code) in enumerate(keys)
        )
        return {
            "source_state_action_mismatches": mismatches,
            "action_preserving_for_every_context_class": mismatches == 0,
            "future_action_preserving_under_shift": mismatches == 0,
            "valid": mismatches == 0,
        }


def minimize_for_action(machine: ActionMachine) -> DharmaQuotient:
    """Compute the unique minimal Moore machine preserving future labels."""
    _, blocks = np.unique(machine.labels, return_inverse=True)
    blocks = blocks.astype(np.int64)
    counts = [int(blocks.max()) + 1]
    while True:
        signatures = np.column_stack((blocks, blocks[machine.transitions]))
        _, refined = np.unique(signatures, axis=0, return_inverse=True)
        refined = refined.astype(np.int64)
        refined_count = int(refined.max()) + 1
        counts.append(refined_count)
        blocks = refined
        if counts[-1] == counts[-2]:
            break

    state_count = counts[-1]
    representatives = np.full(state_count, -1, dtype=np.int64)
    for source_state, block in enumerate(blocks):
        if representatives[block] < 0:
            representatives[block] = source_state
    quotient = ActionMachine(
        transitions=blocks[machine.transitions[representatives]],
        labels=machine.labels[representatives],
    )
    result = DharmaQuotient(quotient, blocks, tuple(counts))
    if not result.certificate(machine)["valid"]:
        raise RuntimeError("partition refinement did not reach a valid quotient")
    return result


def _decode_context(code: int, depth: int) -> tuple[int, ...]:
    result = [0] * depth
    for index in range(depth - 1, -1, -1):
        result[index] = code & 255
        code >>= 8
    return tuple(result)


def context_tree_action_machine(
    tree: CausalContextTree,
) -> tuple[ActionMachine, tuple[tuple[int, int], ...], NDArray[np.floating]]:
    """Compile a suffix-closed probability tree into its greedy action machine."""
    keys = tuple(sorted(tree.nodes))
    index = {key: position for position, key in enumerate(keys)}
    transitions = np.empty((len(keys), 256), dtype=np.int64)
    labels = np.empty(len(keys), dtype=np.int64)
    margins = np.empty(len(keys), dtype=np.float64)
    masks = tuple((1 << (8 * depth)) - 1 for depth in range(tree.max_depth + 1))

    for state, (depth, code) in enumerate(keys):
        distribution = tree.distribution(_decode_context(code, depth))
        order = np.argpartition(distribution, -2)[-2:]
        order = order[np.argsort(distribution[order])[::-1]]
        labels[state] = int(order[0])
        margins[state] = float(distribution[order[0]] - distribution[order[1]])
        for event in range(256):
            extended = (code << 8) | event
            target = 0
            maximum_depth = min(tree.max_depth, depth + 1)
            for target_depth in range(maximum_depth, 0, -1):
                candidate = (target_depth, extended & masks[target_depth])
                if candidate in index:
                    target = index[candidate]
                    break
            transitions[state, event] = target
    return ActionMachine(transitions, labels), keys, margins


def cut_context_tree_for_action(
    source: ActionMachine, keys: Sequence[tuple[int, int]], max_depth: int
) -> ActionCutTree:
    if source.state_count != len(keys):
        raise ValueError("keys must identify every source state")
    index = {key: state for state, key in enumerate(keys)}
    decisions: dict[tuple[int, int], int] = {(0, 0): source.action(index[(0, 0)])}
    for state, (depth, code) in enumerate(keys):
        if depth == 0:
            continue
        parent_mask = (1 << (8 * (depth - 1))) - 1 if depth > 1 else 0
        parent = (depth - 1, code & parent_mask)
        if parent not in index:
            raise ValueError("source contexts must be suffix closed")
        if source.action(state) != source.action(index[parent]):
            decisions[(depth, code)] = source.action(state)
    result = ActionCutTree(decisions, max_depth)
    if not result.certificate(source, keys)["valid"]:
        raise RuntimeError("action cut did not preserve source decisions")
    return result


def _packed_sparse_words(machine: ActionMachine) -> tuple[int, int]:
    """Count label/default/count plus two words per non-default transition."""
    exceptions = 0
    for row in machine.transitions:
        _, counts = np.unique(row, return_counts=True)
        exceptions += machine.event_count - int(counts.max())
    return 3 * machine.state_count + 2 * exceptions, exceptions


def load_context_tree(path: Path) -> CausalContextTree:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    nodes = payload["nodes"]
    if not all(isinstance(node, ContextNode) for node in nodes.values()):
        raise TypeError("checkpoint does not contain context nodes")
    return CausalContextTree(nodes, payload["max_depth"], payload["strength"])


def run_text_quotient(
    checkpoint: Path, *, cut_checkpoint: Path | None = None
) -> dict[str, object]:
    tree = load_context_tree(checkpoint)
    source, keys, margins = context_tree_action_machine(tree)
    quotient = minimize_for_action(source)
    action_cut = cut_context_tree_for_action(source, keys, tree.max_depth)
    packed_words, exceptions = _packed_sparse_words(quotient.machine)
    certificate = quotient.certificate(source)
    cut_certificate = action_cut.certificate(source, keys)
    if cut_checkpoint is not None:
        cut_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "decisions": action_cut.decisions,
                "max_depth": action_cut.max_depth,
            },
            cut_checkpoint,
        )
    return {
        "experiment": "dharma-constrained-text-action-quotient-v1",
        "axiom": "retain a distinction iff some future event word changes right action",
        "source": {
            "predictive_states": source.state_count,
            "distinct_greedy_actions": int(np.unique(source.labels).size),
            "minimum_action_margin": float(margins.min()),
            "median_action_margin": float(np.median(margins)),
            "context_tree_stored_words": tree.stored_words,
            "checkpoint": str(checkpoint),
        },
        "buddhi_quotient": {
            "action_states": quotient.state_count,
            "state_compression_ratio": quotient.compression_ratio,
            "state_reduction_fraction": 1.0 - 1.0 / quotient.compression_ratio,
            "refinement_state_counts": list(quotient.refinement_state_counts),
            "dense_transition_words": quotient.state_count * source.event_count,
            "packed_sparse_words": packed_words,
            "nondefault_transitions": exceptions,
            "certificate": certificate,
        },
        "minimal_action_cut": {
            "decision_rules": action_cut.rule_count,
            "packed_words": action_cut.stored_words,
            "runtime_context_bytes": tree.max_depth,
            "description_reduction_vs_probability_tree": (
                1.0 - action_cut.stored_words / tree.stored_words
            ),
            "checkpoint": str(cut_checkpoint) if cut_checkpoint is not None else None,
            "certificate": cut_certificate,
        },
        "probability_law_preserved": False,
        "greedy_action_for_every_possible_future_event_word_preserved": (
            certificate["valid"] and cut_certificate["valid"]
        ),
        "general_intelligence_complete": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/causal_context_confirmation.pt"),
    )
    parser.add_argument(
        "--cut-checkpoint",
        type=Path,
        default=Path("data/dharma_action_cut.pt"),
    )
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    payload = run_text_quotient(
        arguments.checkpoint, cut_checkpoint=arguments.cut_checkpoint
    )
    serialized = json.dumps(payload, indent=2)
    if arguments.report is not None:
        arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = (
    "ActionMachine",
    "ActionCutTree",
    "DharmaQuotient",
    "context_tree_action_machine",
    "cut_context_tree_for_action",
    "minimize_for_action",
    "run_text_quotient",
)
