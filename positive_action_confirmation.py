"""Predeclared fresh-seed confirmation for the positive action tensor."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import torch
from torch import Tensor, nn

from geometric_instrument_text import (
    ExperimentConfig,
    GRUByteLM,
    TransformerByteLM,
    load_wikitext,
    train_one,
)
from positive_action_tensor_text import (
    PositiveActionConfig,
    fit_positive_action_tensor,
)
from spectral_tensor_text import evaluate_bits, training_windows


@dataclass(frozen=True)
class ConfirmationConfig:
    training_seed: int = 271828
    validation_seed: int = 161803
    test_seed: int = 141421
    training_steps: int = 300
    training_batch_size: int = 32
    sequence_length: int = 64
    selection_windows: int = 128
    confirmation_windows: int = 4096
    evaluation_batch_size: int = 16
    control_evaluation_interval: int = 50
    control_learning_rate: float = 3e-3
    required_relative_margin: float = 0.01
    dataset: str = "wikitext-2-raw-v1"


def random_starts(
    data_length: int,
    sequence_length: int,
    count: int,
    seed: int,
    *,
    excluded: Tensor | None = None,
) -> Tensor:
    maximum = data_length - sequence_length - 1
    if maximum < count:
        raise ValueError("not enough distinct evaluation starts")
    generator = torch.Generator().manual_seed(seed)
    candidates = torch.randperm(maximum, generator=generator)
    if excluded is not None:
        candidates = candidates[~torch.isin(candidates, excluded)]
    if candidates.numel() < count:
        raise ValueError("exclusions leave too few evaluation starts")
    return candidates[:count]


def _evaluate_candidates(
    candidates: dict[str, nn.Module],
    data: Tensor,
    starts: Tensor,
    config: ConfirmationConfig,
    device: torch.device,
) -> dict[str, float]:
    return {
        name: evaluate_bits(
            model,
            data,
            starts,
            config.sequence_length,
            config.evaluation_batch_size,
            device,
        )
        for name, model in candidates.items()
    }


def run_confirmation(
    config: ConfirmationConfig,
    *,
    output_directory: Path,
) -> dict[str, object]:
    if not 0.0 < config.required_relative_margin < 1.0:
        raise ValueError("required relative margin must lie in (0, 1)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    action_config = PositiveActionConfig(
        seed=config.training_seed,
        training_steps=config.training_steps,
        training_batch_size=config.training_batch_size,
        sequence_length=config.sequence_length,
        dataset=config.dataset,
    )
    windows = training_windows(data["train"], action_config)
    started = time.perf_counter()
    action_model, action_fit = fit_positive_action_tensor(
        windows,
        vocabulary=256,
        config=action_config,
        device=device,
    )
    action_fit["seconds"] = time.perf_counter() - started

    generator = torch.Generator().manual_seed(config.training_seed)
    schedule = torch.randint(
        0,
        data["train"].numel() - config.sequence_length - 1,
        (config.training_steps, config.training_batch_size),
        generator=generator,
    )
    selection_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.selection_windows,
    ).long()
    control_config = ExperimentConfig(
        seed=config.training_seed,
        steps=config.training_steps,
        batch_size=config.training_batch_size,
        sequence_length=config.sequence_length,
        validation_windows=config.selection_windows,
        evaluation_batch_size=config.evaluation_batch_size,
        evaluation_interval=config.control_evaluation_interval,
        learning_rate=config.control_learning_rate,
        dataset=config.dataset,
    )
    factories = {
        "gru": GRUByteLM,
        "transformer": lambda: TransformerByteLM(
            maximum_length=config.sequence_length
        ),
    }
    controls: dict[str, nn.Module] = {}
    control_fit: dict[str, dict[str, object]] = {}
    output_directory.mkdir(parents=True, exist_ok=True)
    for offset, (name, factory) in enumerate(factories.items(), start=1):
        torch.manual_seed(config.training_seed + offset)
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
        checkpoint = output_directory / f"positive_action_confirmation_{name}.pt"
        torch.save(state, checkpoint)
        fit["checkpoint"] = str(checkpoint)
        control_fit[name] = fit
        controls[name] = model

    action_checkpoint = output_directory / "positive_action_confirmation.pt"
    torch.save(action_model.state_dict(), action_checkpoint)
    candidates: dict[str, nn.Module] = {
        "positive_action_tensor": action_model.to(device),
        **controls,
    }
    confirmation_starts = random_starts(
        data["validation"].numel(),
        config.sequence_length,
        config.confirmation_windows,
        config.validation_seed,
        excluded=selection_starts,
    )
    validation_scores = _evaluate_candidates(
        candidates,
        data["validation"],
        confirmation_starts,
        config,
        device,
    )
    candidate_score = validation_scores["positive_action_tensor"]
    best_control = min(validation_scores["gru"], validation_scores["transformer"])
    confirmation_passed = candidate_score <= (
        1.0 - config.required_relative_margin
    ) * best_control

    test_scores: dict[str, float] | None = None
    if confirmation_passed:
        test_data, test_hash = load_wikitext(config.dataset, ("test",))
        hashes.update(test_hash)
        test_starts = random_starts(
            test_data["test"].numel(),
            config.sequence_length,
            config.confirmation_windows,
            config.test_seed,
        )
        test_scores = _evaluate_candidates(
            candidates,
            test_data["test"],
            test_starts,
            config,
            device,
        )

    return {
        "experiment": "positive-action-tensor-fresh-seed-confirmation-v1",
        "config": asdict(config),
        "action_config": asdict(action_config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "matched_training_prediction_bytes_per_model": (
            config.training_steps
            * config.training_batch_size
            * config.sequence_length
        ),
        "action_model": {
            "stored_scalars": action_model.stored_scalars,
            "checkpoint": str(action_checkpoint),
            "fit": action_fit,
            "certificate": action_model.certificate(),
        },
        "control_fit": control_fit,
        "confirmation_validation_bits_per_byte": validation_scores,
        "confirmation_gate": {
            "required_relative_margin": config.required_relative_margin,
            "candidate_relative_advantage_over_best_control": (
                best_control - candidate_score
            )
            / best_control,
            "passed": confirmation_passed,
        },
        "sealed_test_bits_per_byte": test_scores,
        "test_split_loaded_or_evaluated": confirmation_passed,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = ConfirmationConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-seed", type=int, default=defaults.training_seed)
    parser.add_argument("--validation-seed", type=int, default=defaults.validation_seed)
    parser.add_argument("--test-seed", type=int, default=defaults.test_seed)
    parser.add_argument("--training-steps", type=int, default=defaults.training_steps)
    parser.add_argument(
        "--training-batch-size", type=int, default=defaults.training_batch_size
    )
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument("--selection-windows", type=int, default=defaults.selection_windows)
    parser.add_argument(
        "--confirmation-windows", type=int, default=defaults.confirmation_windows
    )
    parser.add_argument(
        "--evaluation-batch-size", type=int, default=defaults.evaluation_batch_size
    )
    parser.add_argument(
        "--control-evaluation-interval",
        type=int,
        default=defaults.control_evaluation_interval,
    )
    parser.add_argument(
        "--control-learning-rate", type=float, default=defaults.control_learning_rate
    )
    parser.add_argument(
        "--required-relative-margin",
        type=float,
        default=defaults.required_relative_margin,
    )
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    output_directory = arguments.pop("output_directory")
    report = arguments.pop("report")
    payload = run_confirmation(
        ConfirmationConfig(**arguments), output_directory=output_directory
    )
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = ["ConfirmationConfig", "random_starts", "run_confirmation"]
