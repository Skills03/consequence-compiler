"""Frozen fresh-seed confirmation for the discrete causal context tree."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from causal_context_tree import ContextTreeConfig, fit_context_tree
from geometric_instrument_text import (
    ExperimentConfig,
    GRUByteLM,
    TransformerByteLM,
    load_wikitext,
    train_one,
)
from spectral_tensor_text import evaluate_bits


@dataclass(frozen=True)
class ConfirmationProtocol:
    protocol: str
    frozen_before_confirmation: bool
    training_seed: int
    selection_seed: int
    validation_seed: int
    test_seed: int
    training_steps: int
    training_batch_size: int
    sequence_length: int
    max_depth: int
    minimum_context_count: int
    storage_budget_words: int
    smoothing_strength: float
    selection_windows: int
    confirmation_windows: int
    evaluation_batch_size: int
    control_evaluation_interval: int
    control_learning_rate: float
    required_relative_margin: float
    dataset: str
    gate: str


def _load_protocol(path: Path) -> ConfirmationProtocol:
    payload = json.loads(path.read_text(encoding="utf-8"))
    protocol = ConfirmationProtocol(**payload)
    if not protocol.frozen_before_confirmation:
        raise ValueError("confirmation protocol must be frozen")
    if not 0.0 < protocol.required_relative_margin < 1.0:
        raise ValueError("required margin must be between zero and one")
    return protocol


def _windows(data: torch.Tensor, starts: torch.Tensor, length: int) -> np.ndarray:
    positions = starts[:, None] + torch.arange(length + 1)
    return data[positions].numpy().astype(np.uint8, copy=False)


def _random_starts(
    data: torch.Tensor,
    length: int,
    count: int,
    seed: int,
    excluded: torch.Tensor | None = None,
) -> torch.Tensor:
    maximum = data.numel() - length - 1
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(maximum, generator=generator)
    if excluded is not None:
        allowed = torch.ones(maximum, dtype=torch.bool)
        allowed[excluded] = False
        order = order[allowed[order]]
    if order.numel() < count:
        raise ValueError("not enough distinct evaluation starts")
    return order[:count]


def _score_controls(
    models: dict[str, nn.Module],
    data: torch.Tensor,
    starts: torch.Tensor,
    protocol: ConfirmationProtocol,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, float]]:
    scores: dict[str, float] = {}
    seconds: dict[str, float] = {}
    for name, model in models.items():
        started = time.perf_counter()
        scores[name] = evaluate_bits(
            model,
            data,
            starts,
            protocol.sequence_length,
            protocol.evaluation_batch_size,
            device,
        )
        seconds[name] = time.perf_counter() - started
    return scores, seconds


def run_confirmation(
    protocol: ConfirmationProtocol,
    *,
    output_directory: Path,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(protocol.dataset, ("train", "validation"))
    training_generator = torch.Generator().manual_seed(protocol.training_seed)
    schedule = torch.randint(
        0,
        data["train"].numel() - protocol.sequence_length - 1,
        (protocol.training_steps, protocol.training_batch_size),
        generator=training_generator,
    )
    training_windows = _windows(
        data["train"], schedule.flatten(), protocol.sequence_length
    )
    selection_starts = _random_starts(
        data["validation"],
        protocol.sequence_length,
        protocol.selection_windows,
        protocol.selection_seed,
    )
    confirmation_starts = _random_starts(
        data["validation"],
        protocol.sequence_length,
        protocol.confirmation_windows,
        protocol.validation_seed,
        excluded=selection_starts,
    )

    tree_config = ContextTreeConfig(
        seed=protocol.training_seed,
        training_steps=protocol.training_steps,
        training_batch_size=protocol.training_batch_size,
        sequence_length=protocol.sequence_length,
        max_depth=protocol.max_depth,
        minimum_context_count=protocol.minimum_context_count,
        storage_budget_words=protocol.storage_budget_words,
        selection_windows=protocol.selection_windows,
        validation_windows=protocol.confirmation_windows,
        dataset=protocol.dataset,
    )
    started = time.perf_counter()
    tree = fit_context_tree(
        training_windows, tree_config, strength=protocol.smoothing_strength
    )
    tree_fit_seconds = time.perf_counter() - started

    control_config = ExperimentConfig(
        seed=protocol.training_seed,
        steps=protocol.training_steps,
        batch_size=protocol.training_batch_size,
        sequence_length=protocol.sequence_length,
        validation_windows=protocol.selection_windows,
        evaluation_batch_size=protocol.evaluation_batch_size,
        evaluation_interval=protocol.control_evaluation_interval,
        learning_rate=protocol.control_learning_rate,
        dataset=protocol.dataset,
    )
    controls: dict[str, nn.Module] = {}
    control_fit: dict[str, dict[str, object]] = {}
    factories = {
        "gru": GRUByteLM,
        "transformer": lambda: TransformerByteLM(
            maximum_length=protocol.sequence_length
        ),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    for offset, (name, factory) in enumerate(factories.items(), start=1):
        torch.manual_seed(protocol.training_seed + offset)
        model = factory()
        fit = train_one(
            model,
            data["train"],
            data["validation"],
            schedule,
            selection_starts,
            control_config,
            device,
        )
        state = fit.pop("state_dict")
        checkpoint = output_directory / f"causal_context_confirmation_{name}.pt"
        torch.save(state, checkpoint)
        fit["checkpoint"] = str(checkpoint)
        control_fit[name] = fit
        controls[name] = model

    confirmation_windows = _windows(
        data["validation"], confirmation_starts, protocol.sequence_length
    )
    started = time.perf_counter()
    candidate_confirmation = tree.bits_per_byte(confirmation_windows)
    candidate_confirmation_seconds = time.perf_counter() - started
    control_confirmation, control_confirmation_seconds = _score_controls(
        controls, data["validation"], confirmation_starts, protocol, device
    )
    best_control = min(control_confirmation.values())
    advantage = (best_control - candidate_confirmation) / best_control
    passed = advantage >= protocol.required_relative_margin

    tree_checkpoint = output_directory / "causal_context_confirmation.pt"
    torch.save(
        {
            "max_depth": tree.max_depth,
            "strength": tree.strength,
            "nodes": tree.nodes,
        },
        tree_checkpoint,
    )
    test_scores: dict[str, float] | None = None
    test_seconds: dict[str, float] | None = None
    if passed:
        test_data, test_hash = load_wikitext(protocol.dataset, ("test",))
        hashes.update(test_hash)
        test_starts = _random_starts(
            test_data["test"],
            protocol.sequence_length,
            protocol.confirmation_windows,
            protocol.test_seed,
        )
        test_windows = _windows(
            test_data["test"], test_starts, protocol.sequence_length
        )
        started = time.perf_counter()
        candidate_test = tree.bits_per_byte(test_windows)
        candidate_test_seconds = time.perf_counter() - started
        control_test, control_test_seconds = _score_controls(
            controls, test_data["test"], test_starts, protocol, device
        )
        test_scores = {"causal_context_tree": candidate_test, **control_test}
        test_seconds = {
            "causal_context_tree": candidate_test_seconds,
            **control_test_seconds,
        }

    return {
        "experiment": protocol.protocol,
        "protocol": asdict(protocol),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "matched_training_prediction_bytes_per_model": (
            protocol.training_steps
            * protocol.training_batch_size
            * protocol.sequence_length
        ),
        "context_tree": {
            "stored_numeric_words": tree.stored_words,
            "estimated_packed_model_bytes": tree.stored_words * 4,
            "actual_python_checkpoint_bytes": tree_checkpoint.stat().st_size,
            "fit_seconds": tree_fit_seconds,
            "checkpoint": str(tree_checkpoint),
            "certificate": tree.certificate(),
        },
        "control_fit": control_fit,
        "confirmation_validation_bits_per_byte": {
            "causal_context_tree": candidate_confirmation,
            **control_confirmation,
        },
        "confirmation_evaluation_seconds": {
            "causal_context_tree": candidate_confirmation_seconds,
            **control_confirmation_seconds,
        },
        "confirmation_gate": {
            "required_relative_margin": protocol.required_relative_margin,
            "candidate_relative_advantage_over_best_control": advantage,
            "passed": passed,
        },
        "sealed_test_bits_per_byte": test_scores,
        "sealed_test_evaluation_seconds": test_seconds,
        "test_split_loaded_or_evaluated": passed,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("data/causal_context_confirmation_protocol.json"),
    )
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    payload = run_confirmation(
        _load_protocol(arguments.protocol), output_directory=arguments.output_directory
    )
    serialized = json.dumps(payload, indent=2)
    if arguments.report is not None:
        arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = ["ConfirmationProtocol", "run_confirmation"]
