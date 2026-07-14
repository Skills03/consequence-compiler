"""Minimal mixed-state byte process with an exactly complete instrument."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import Tensor, nn

from geometric_instrument_text import (
    BYTE_VOCABULARY,
    ExperimentConfig,
    GRUByteLM,
    TransformerByteLM,
    load_wikitext,
    train_one,
)
from spectral_tensor_text import evaluate_bits


class MixedInstrumentLM(nn.Module):
    """A density state acted on by a complete multi-Kraus byte instrument."""

    def __init__(
        self,
        dimension: int = 8,
        channels: int = 2,
        vocabulary: int = BYTE_VOCABULARY,
    ) -> None:
        super().__init__()
        if dimension < 2 or channels < 2 or vocabulary < 2:
            raise ValueError("dimension, channels, and vocabulary must be at least two")
        self.dimension = dimension
        self.channels = channels
        self.vocabulary = vocabulary
        operators = torch.randn(vocabulary, channels, dimension, dimension) * 0.005
        identity = torch.eye(dimension) / math.sqrt(vocabulary)
        operators[:, 0] += identity
        self.raw_operators = nn.Parameter(operators)

    @property
    def operators(self) -> Tensor:
        stacked = self.raw_operators.reshape(
            self.vocabulary * self.channels * self.dimension,
            self.dimension,
        )
        orthonormal, _ = torch.linalg.qr(stacked, mode="reduced")
        return orthonormal.reshape(
            self.vocabulary,
            self.channels,
            self.dimension,
            self.dimension,
        )

    def start(self, batch_size: int) -> Tensor:
        state = torch.eye(
            self.dimension,
            dtype=self.raw_operators.dtype,
            device=self.raw_operators.device,
        ) / float(self.dimension)
        return state.expand(batch_size, -1, -1)

    def apply_instrument(
        self, state: Tensor, symbol: Tensor, operators: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        operators = self.operators if operators is None else operators
        selected = operators[symbol]
        transformed = selected @ state[:, None] @ selected.transpose(-1, -2)
        unnormalized = transformed.sum(dim=1)
        probability = unnormalized.diagonal(dim1=-2, dim2=-1).sum(dim=1)
        updated = unnormalized / probability.clamp_min(1e-12)[:, None, None]
        return (updated + updated.transpose(-1, -2)) * 0.5, probability

    def distribution(self, state: Tensor, operators: Tensor | None = None) -> Tensor:
        operators = self.operators if operators is None else operators
        effects = torch.einsum("vkij,vkil->vjl", operators, operators)
        probabilities = torch.einsum("vjl,blj->bv", effects, state)
        return probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("tokens must have shape [batch, length >= 2]")
        operators = self.operators
        state = self.start(tokens.shape[0])
        state, _ = self.apply_instrument(state, tokens[:, 0], operators)
        total = state.new_zeros(())
        for index in range(1, tokens.shape[1]):
            state, probability = self.apply_instrument(
                state, tokens[:, index], operators
            )
            total = total - probability.clamp_min(1e-12).log().sum()
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))

    def predict(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, length >= 1]")
        operators = self.operators
        state = self.start(context.shape[0])
        for index in range(context.shape[1]):
            state, _ = self.apply_instrument(state, context[:, index], operators)
        return self.distribution(state, operators)

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        stacked = self.operators.reshape(
            self.vocabulary * self.channels * self.dimension,
            self.dimension,
        )
        identity = torch.eye(
            self.dimension, device=stacked.device, dtype=stacked.dtype
        )
        residual = float((stacked.T @ stacked - identity).abs().max())
        initial = self.start(1)[0]
        trace_residual = abs(float(initial.trace()) - 1.0)
        minimum_eigenvalue = float(torch.linalg.eigvalsh(initial).min())
        return {
            "operator_completeness_residual": residual,
            "initial_trace_residual": trace_residual,
            "initial_minimum_eigenvalue": minimum_eigenvalue,
            "valid": (
                residual < 1e-6
                and trace_residual < 1e-6
                and minimum_eigenvalue >= -1e-7
            ),
        }


@dataclass(frozen=True)
class MixedExperimentConfig:
    seed: int = 31415
    steps: int = 300
    batch_size: int = 32
    sequence_length: int = 64
    checkpoint_validation_windows: int = 128
    formal_validation_windows: int = 1024
    evaluation_batch_size: int = 16
    evaluation_interval: int = 50
    learning_rate: float = 3e-3
    dimension: int = 8
    channels: int = 2
    dataset: str = "wikitext-2-raw-v1"


def _load_control(
    model: nn.Module, checkpoint: Path, device: torch.device
) -> nn.Module:
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def run_development(
    config: MixedExperimentConfig,
    *,
    checkpoint: Path,
    gru_checkpoint: Path,
    transformer_checkpoint: Path,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    generator = torch.Generator().manual_seed(config.seed)
    schedule = torch.randint(
        0,
        data["train"].numel() - config.sequence_length - 1,
        (config.steps, config.batch_size),
        generator=generator,
    )
    checkpoint_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.checkpoint_validation_windows,
    ).long()
    training_config = ExperimentConfig(
        seed=config.seed,
        steps=config.steps,
        batch_size=config.batch_size,
        sequence_length=config.sequence_length,
        validation_windows=config.checkpoint_validation_windows,
        evaluation_batch_size=config.evaluation_batch_size,
        evaluation_interval=config.evaluation_interval,
        learning_rate=config.learning_rate,
        dataset=config.dataset,
    )
    torch.manual_seed(config.seed)
    model = MixedInstrumentLM(config.dimension, config.channels)
    training = train_one(
        model,
        data["train"],
        data["validation"],
        schedule,
        checkpoint_starts,
        training_config,
        device,
    )
    state = training.pop("state_dict")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, checkpoint)
    training.update(
        {
            "checkpoint": str(checkpoint),
            "certificate": model.certificate(),
            "state_geometry": "positive_density_matrix",
            "action_geometry": "two_kraus_complete_stiefel_instrument",
            "persistent_state_bytes_per_stream": config.dimension**2 * 4,
            "constant_state_with_context_length": True,
        }
    )

    formal_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.formal_validation_windows,
    ).long()
    candidates = {
        "mixed_instrument": model,
        "gru": _load_control(GRUByteLM(), gru_checkpoint, device),
        "transformer": _load_control(
            TransformerByteLM(maximum_length=config.sequence_length),
            transformer_checkpoint,
            device,
        ),
    }
    scores = {
        name: evaluate_bits(
            candidate,
            data["validation"],
            formal_starts,
            config.sequence_length,
            config.evaluation_batch_size,
            device,
        )
        for name, candidate in candidates.items()
    }
    mixed = scores["mixed_instrument"]
    return {
        "experiment": "mixed-instrument-raw-text-development-v1",
        "hypothesis": "mixed predictive geometry removes the pure-state rank penalty",
        "config": asdict(config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "fit": training,
        "formal_validation_bits_per_byte": scores,
        "validation_gate": {
            "beats_gru": mixed < scores["gru"],
            "beats_transformer": mixed < scores["transformer"],
            "sealed_test_earned": mixed < min(scores["gru"], scores["transformer"]),
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = MixedExperimentConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument(
        "--checkpoint-validation-windows",
        type=int,
        default=defaults.checkpoint_validation_windows,
    )
    parser.add_argument(
        "--formal-validation-windows",
        type=int,
        default=defaults.formal_validation_windows,
    )
    parser.add_argument(
        "--evaluation-batch-size", type=int, default=defaults.evaluation_batch_size
    )
    parser.add_argument(
        "--evaluation-interval", type=int, default=defaults.evaluation_interval
    )
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--dimension", type=int, default=defaults.dimension)
    parser.add_argument("--channels", type=int, default=defaults.channels)
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gru-checkpoint", type=Path, required=True)
    parser.add_argument("--transformer-checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    checkpoint = arguments.pop("checkpoint")
    gru_checkpoint = arguments.pop("gru_checkpoint")
    transformer_checkpoint = arguments.pop("transformer_checkpoint")
    report = arguments.pop("report")
    payload = run_development(
        MixedExperimentConfig(**arguments),
        checkpoint=checkpoint,
        gru_checkpoint=gru_checkpoint,
        transformer_checkpoint=transformer_checkpoint,
    )
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = ["MixedExperimentConfig", "MixedInstrumentLM", "run_development"]
