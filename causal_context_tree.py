"""A budgeted discrete causal quotient for raw byte text."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from geometric_instrument_text import (
    BYTE_VOCABULARY,
    GRUByteLM,
    TransformerByteLM,
    load_wikitext,
)
from spectral_tensor_text import evaluate_bits


@dataclass(frozen=True)
class ContextNode:
    total: int
    symbols: tuple[int, ...]
    counts: tuple[int, ...]

    @property
    def stored_words(self) -> int:
        return 2 + 2 * len(self.symbols)

    def count(self, symbol: int) -> int:
        index = bisect_left(self.symbols, symbol)
        return self.counts[index] if index < len(self.symbols) and self.symbols[index] == symbol else 0


@dataclass(frozen=True)
class _Candidate:
    depth: int
    code: int
    node: ContextNode
    gain_nats: float

    @property
    def key(self) -> tuple[int, int]:
        return self.depth, self.code

    @property
    def priority(self) -> float:
        return max(self.gain_nats, 0.0) / self.node.stored_words


class CausalContextTree:
    """A suffix-closed predictive state graph with hierarchical smoothing."""

    def __init__(
        self,
        nodes: dict[tuple[int, int], ContextNode],
        max_depth: int,
        strength: float,
    ) -> None:
        if (0, 0) not in nodes:
            raise ValueError("the root context is required")
        if max_depth < 0 or strength <= 0.0:
            raise ValueError("max_depth must be nonnegative and strength positive")
        self.nodes = dict(nodes)
        self.max_depth = max_depth
        self.strength = float(strength)
        self._masks = tuple((1 << (8 * depth)) - 1 for depth in range(max_depth + 1))

    @property
    def stored_words(self) -> int:
        return 1 + sum(node.stored_words for node in self.nodes.values())

    def _suffix_nodes(self, context_code: int):
        yield self.nodes[(0, 0)]
        for depth in range(1, self.max_depth + 1):
            node = self.nodes.get((depth, context_code & self._masks[depth]))
            if node is not None:
                yield node

    def probability(self, context_code: int, symbol: int) -> float:
        probability = 1.0 / BYTE_VOCABULARY
        for node in self._suffix_nodes(context_code):
            probability = (
                node.count(symbol) + self.strength * probability
            ) / (node.total + self.strength)
        return probability

    def distribution(self, context: tuple[int, ...]) -> np.ndarray:
        code = 0
        for symbol in context[-self.max_depth :]:
            code = (code << 8) | int(symbol)
        return np.array(
            [self.probability(code, symbol) for symbol in range(BYTE_VOCABULARY)],
            dtype=np.float64,
        )

    def bits_per_byte(self, windows: np.ndarray) -> float:
        if windows.ndim != 2 or windows.shape[1] < 2:
            raise ValueError("windows must have shape [batch, length >= 2]")
        surprise = 0.0
        predictions = 0
        mask = self._masks[self.max_depth]
        for window in windows:
            context_code = int(window[0]) & mask
            for raw_symbol in window[1:]:
                symbol = int(raw_symbol)
                surprise -= math.log2(max(self.probability(context_code, symbol), 1e-300))
                context_code = ((context_code << 8) | symbol) & mask
                predictions += 1
        return surprise / predictions

    def certificate(self) -> dict[str, float | int | bool]:
        maximum_residual = 0.0
        for depth, code in self.nodes:
            distribution = self.distribution(_decode_context(code, depth))
            maximum_residual = max(maximum_residual, abs(float(distribution.sum()) - 1.0))
        suffix_closed = all(
            depth == 0
            or (depth - 1, code & self._masks[depth - 1]) in self.nodes
            for depth, code in self.nodes
        )
        return {
            "node_count": len(self.nodes),
            "normalization_residual": maximum_residual,
            "suffix_closed": suffix_closed,
            "valid": suffix_closed and maximum_residual < 1e-10,
        }


@dataclass(frozen=True)
class ContextTreeConfig:
    seed: int = 31415
    training_steps: int = 300
    training_batch_size: int = 32
    sequence_length: int = 64
    max_depth: int = 7
    minimum_context_count: int = 4
    storage_budget_words: int = 33_308
    selection_windows: int = 128
    validation_windows: int = 1024
    dataset: str = "wikitext-2-raw-v1"


def _decode_context(code: int, depth: int) -> tuple[int, ...]:
    result = [0] * depth
    for index in range(depth - 1, -1, -1):
        result[index] = code & 255
        code >>= 8
    return tuple(result)


def _pair_counts(windows: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
    pieces: list[np.ndarray] = []
    first_position = max(1, depth)
    for position in range(first_position, windows.shape[1]):
        context = np.zeros(windows.shape[0], dtype=np.uint64)
        for source in range(position - depth, position):
            context = (context << np.uint64(8)) | windows[:, source].astype(np.uint64)
        pair = (context << np.uint64(8)) | windows[:, position].astype(np.uint64)
        pieces.append(pair)
    return np.unique(np.concatenate(pieces), return_counts=True)


def _context_groups(pair_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    contexts = pair_codes >> np.uint64(8)
    starts = np.flatnonzero(np.r_[True, contexts[1:] != contexts[:-1]])
    ends = np.r_[starts[1:], contexts.size]
    return contexts[starts], starts, ends


def _candidate_level(
    pair_codes: np.ndarray,
    pair_counts: np.ndarray,
    parent_pair_codes: np.ndarray,
    parent_pair_counts: np.ndarray,
    parent_context_codes: np.ndarray,
    parent_context_totals: np.ndarray,
    depth: int,
    minimum_count: int,
) -> list[_Candidate]:
    context_codes, starts, ends = _context_groups(pair_codes)
    totals = np.add.reduceat(pair_counts, starts)
    pair_contexts = pair_codes >> np.uint64(8)
    if depth == 1:
        parent_context_for_pair = np.zeros_like(pair_contexts)
    else:
        parent_mask = np.uint64((1 << (8 * (depth - 1))) - 1)
        parent_context_for_pair = pair_contexts & parent_mask
    parent_pairs = (parent_context_for_pair << np.uint64(8)) | (
        pair_codes & np.uint64(255)
    )
    pair_locations = np.searchsorted(parent_pair_codes, parent_pairs)
    parent_counts = parent_pair_counts[pair_locations]
    context_locations = np.searchsorted(parent_context_codes, parent_context_for_pair)
    parent_totals = parent_context_totals[context_locations]
    child_totals = np.repeat(totals, ends - starts)
    gain_terms = pair_counts * np.log(
        (pair_counts / child_totals) / (parent_counts / parent_totals)
    )
    gains = np.add.reduceat(gain_terms, starts)

    candidates: list[_Candidate] = []
    for context, start, end, total, gain in zip(
        context_codes, starts, ends, totals, gains
    ):
        if int(total) < minimum_count:
            continue
        symbols = tuple(int(value) for value in (pair_codes[start:end] & np.uint64(255)))
        counts = tuple(int(value) for value in pair_counts[start:end])
        complexity_penalty = 0.5 * max(len(symbols) - 1, 0) * math.log(max(int(total), 2))
        structure_penalty = depth * math.log(2.0)
        candidates.append(
            _Candidate(
                depth,
                int(context),
                ContextNode(int(total), symbols, counts),
                float(gain) - complexity_penalty - structure_penalty,
            )
        )
    return candidates


def fit_context_tree(
    windows: np.ndarray,
    config: ContextTreeConfig,
    *,
    strength: float,
) -> CausalContextTree:
    if config.max_depth >= windows.shape[1]:
        raise ValueError("max_depth must be below the window length")
    if windows.dtype != np.uint8:
        windows = windows.astype(np.uint8)
    levels: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    all_candidates: dict[tuple[int, int], _Candidate] = {}
    for depth in range(config.max_depth + 1):
        pair_codes, pair_counts = _pair_counts(windows, depth)
        context_codes, starts, _ = _context_groups(pair_codes)
        context_totals = np.add.reduceat(pair_counts, starts)
        levels.append((pair_codes, pair_counts, context_codes, context_totals))
        if depth == 0:
            continue
        parent = levels[depth - 1]
        for candidate in _candidate_level(
            pair_codes,
            pair_counts,
            parent[0],
            parent[1],
            parent[2],
            parent[3],
            depth,
            config.minimum_context_count,
        ):
            all_candidates[candidate.key] = candidate

    root_pairs, root_counts, _, _ = levels[0]
    root = ContextNode(
        int(root_counts.sum()),
        tuple(int(value) for value in (root_pairs & np.uint64(255))),
        tuple(int(value) for value in root_counts),
    )
    if 1 + root.stored_words > config.storage_budget_words:
        raise ValueError("storage budget cannot hold the root distribution")
    selected: dict[tuple[int, int], ContextNode] = {(0, 0): root}
    words = 1 + root.stored_words
    ordered = sorted(all_candidates.values(), key=lambda item: item.priority, reverse=True)
    for candidate in ordered:
        if candidate.gain_nats <= 0.0 or candidate.key in selected:
            continue
        chain: list[_Candidate] = []
        depth, code = candidate.key
        while depth > 0 and (depth, code) not in selected:
            ancestor = all_candidates.get((depth, code))
            if ancestor is None:
                chain = []
                break
            chain.append(ancestor)
            depth -= 1
            code &= (1 << (8 * depth)) - 1 if depth else 0
        added_words = sum(item.node.stored_words for item in chain)
        if chain and words + added_words <= config.storage_budget_words:
            for item in reversed(chain):
                selected[item.key] = item.node
            words += added_words
    return CausalContextTree(selected, config.max_depth, strength)


def _sample_windows(data: torch.Tensor, starts: torch.Tensor, length: int) -> np.ndarray:
    positions = starts[:, None] + torch.arange(length + 1)
    return data[positions].numpy().astype(np.uint8, copy=False)


def run_development(
    config: ContextTreeConfig,
    *,
    output_directory: Path,
) -> dict[str, object]:
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    generator = torch.Generator().manual_seed(config.seed)
    schedule = torch.randint(
        0,
        data["train"].numel() - config.sequence_length - 1,
        (config.training_steps, config.training_batch_size),
        generator=generator,
    )
    training_windows = _sample_windows(
        data["train"], schedule.flatten(), config.sequence_length
    )
    selection_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.selection_windows,
    ).long()
    validation_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.validation_windows,
    ).long()
    selection_windows = _sample_windows(
        data["validation"], selection_starts, config.sequence_length
    )
    validation_windows = _sample_windows(
        data["validation"], validation_starts, config.sequence_length
    )

    started = time.perf_counter()
    base_tree = fit_context_tree(training_windows, config, strength=1.0)
    candidates: dict[float, CausalContextTree] = {}
    selection_scores: dict[str, float] = {}
    for strength in (1.0, 4.0, 16.0, 64.0):
        tree = CausalContextTree(base_tree.nodes, base_tree.max_depth, strength)
        candidates[strength] = tree
        selection_scores[str(strength)] = tree.bits_per_byte(selection_windows)
    strength = min(candidates, key=lambda value: selection_scores[str(value)])
    tree = candidates[strength]
    fit_seconds = time.perf_counter() - started
    score = tree.bits_per_byte(validation_windows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controls = {
        "gru": GRUByteLM(),
        "transformer": TransformerByteLM(maximum_length=config.sequence_length),
    }
    checkpoint_names = {
        "gru": "raw_text_gru_development.pt",
        "transformer": "raw_text_transformer_development.pt",
    }
    control_scores: dict[str, float] = {}
    for name, model in controls.items():
        checkpoint = output_directory / checkpoint_names[name]
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        control_scores[name] = evaluate_bits(
            model.to(device),
            data["validation"],
            validation_starts,
            config.sequence_length,
            16,
            device,
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoint = output_directory / "causal_context_tree_development.pt"
    torch.save(
        {
            "max_depth": tree.max_depth,
            "strength": tree.strength,
            "nodes": tree.nodes,
        },
        checkpoint,
    )
    scores = {"causal_context_tree": score, **control_scores}
    best_control = min(control_scores.values())
    return {
        "experiment": "budgeted-discrete-causal-quotient-development-v1",
        "config": asdict(config),
        "dataset_hashes": hashes,
        "training_prediction_bytes": (
            config.training_steps
            * config.training_batch_size
            * config.sequence_length
        ),
        "model": {
            "law": "retain a suffix state iff its future law pays for the split",
            "stored_numeric_words": tree.stored_words,
            "estimated_model_bytes": tree.stored_words * 4,
            "node_count": len(tree.nodes),
            "selected_strength": strength,
            "selection_bits_per_byte": selection_scores,
            "fit_seconds_including_strength_selection": fit_seconds,
            "checkpoint": str(checkpoint),
            "certificate": tree.certificate(),
        },
        "validation_bits_per_byte": scores,
        "validation_gate": {
            "beats_gru": score < control_scores["gru"],
            "beats_transformer": score < control_scores["transformer"],
            "relative_advantage_over_best_control": (best_control - score) / best_control,
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = ContextTreeConfig()
    parser = argparse.ArgumentParser()
    for name in (
        "seed",
        "training_steps",
        "training_batch_size",
        "sequence_length",
        "max_depth",
        "minimum_context_count",
        "storage_budget_words",
        "selection_windows",
        "validation_windows",
    ):
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name)
        )
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    output_directory = arguments.pop("output_directory")
    report = arguments.pop("report")
    payload = run_development(
        ContextTreeConfig(**arguments), output_directory=output_directory
    )
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "CausalContextTree",
    "ContextNode",
    "ContextTreeConfig",
    "fit_context_tree",
    "run_development",
]
