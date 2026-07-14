"""Closed-form byte prediction from square-root joint tensor geometry."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import torch
from torch import Tensor, nn

from geometric_instrument_text import (
    GRUByteLM,
    TransformerByteLM,
    load_wikitext,
)


BYTE_VOCABULARY = 256


class SpectralTensorLM(nn.Module):
    """A length-three joint amplitude conditioned autoregressively."""

    def __init__(self, first: Tensor, middle: Tensor, final: Tensor) -> None:
        super().__init__()
        if first.ndim != 2 or middle.ndim != 3 or final.ndim != 2:
            raise ValueError("tensor-train cores must have ranks 2, 3, and 2")
        if first.shape[1] != middle.shape[0] or middle.shape[2] != final.shape[0]:
            raise ValueError("adjacent tensor-train ranks must match")
        if first.shape[0] != middle.shape[1] or middle.shape[1] != final.shape[1]:
            raise ValueError("all physical vocabulary dimensions must match")
        self.vocabulary = first.shape[0]
        self.register_buffer("first", first.detach().float().clone())
        self.register_buffer("middle", middle.detach().float().clone())
        self.register_buffer("final", final.detach().float().clone())

    @property
    def stored_scalars(self) -> int:
        return self.first.numel() + self.middle.numel() + self.final.numel()

    def first_distribution(self, symbol: Tensor) -> Tensor:
        left = self.first[symbol]
        states = torch.einsum("br,ryq->byq", left, self.middle)
        amplitudes = torch.einsum("byq,qz->byz", states, self.final)
        probabilities = amplitudes.square().sum(2)
        return probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-30)

    def distribution(self, previous: Tensor, current: Tensor) -> Tensor:
        middle = self.middle[:, current, :].permute(1, 0, 2)
        state = torch.bmm(self.first[previous, None, :], middle).squeeze(1)
        probabilities = (state @ self.final).square()
        return probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-30)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 3:
            raise ValueError("tokens must have shape [batch, length >= 3]")
        first = self.first_distribution(tokens[:, 0]).gather(1, tokens[:, 1, None])
        previous = tokens[:, :-2].flatten()
        current = tokens[:, 1:-1].flatten()
        target = tokens[:, 2:].flatten()
        later = self.distribution(previous, current).gather(1, target[:, None])
        total = -first.clamp_min(1e-15).log().sum() - later.clamp_min(1e-15).log().sum()
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))


@dataclass(frozen=True)
class SpectralConfig:
    seed: int = 31415
    training_steps: int = 300
    training_batch_size: int = 32
    sequence_length: int = 64
    first_rank: int = 5
    second_rank: int = 21
    smoothing: float = 0.001
    validation_windows: int = 1024
    evaluation_batch_size: int = 32
    dataset: str = "wikitext-2-raw-v1"


def training_windows(data: Tensor, config: SpectralConfig) -> Tensor:
    generator = torch.Generator().manual_seed(config.seed)
    starts = torch.randint(
        0,
        data.numel() - config.sequence_length - 1,
        (config.training_steps, config.training_batch_size),
        generator=generator,
    )
    positions = starts[..., None] + torch.arange(config.sequence_length + 1)
    return data[positions].long()


def fit_tensor_train(
    windows: Tensor,
    *,
    vocabulary: int,
    first_rank: int,
    second_rank: int,
    smoothing: float,
) -> SpectralTensorLM:
    if not 1 <= first_rank <= vocabulary or not 1 <= second_rank <= vocabulary:
        raise ValueError("Schmidt ranks must be within the vocabulary")
    if smoothing < 0.0 or not math.isfinite(smoothing):
        raise ValueError("smoothing must be finite and nonnegative")
    indices = (
        windows[..., :-2] * vocabulary * vocabulary
        + windows[..., 1:-1] * vocabulary
        + windows[..., 2:]
    )
    counts = torch.bincount(
        indices.flatten(), minlength=vocabulary**3
    ).float().reshape(vocabulary, vocabulary, vocabulary)
    amplitude = (counts + smoothing).sqrt()
    amplitude = amplitude / amplitude.square().sum().sqrt()
    flattened = amplitude.reshape(vocabulary, -1)
    eigenvalues, eigenvectors = torch.linalg.eigh(flattened @ flattened.T)
    order = torch.argsort(eigenvalues, descending=True)
    first = eigenvectors[:, order[:first_rank]]
    residual = (first.T @ flattened).reshape(first_rank * vocabulary, vocabulary)
    middle, singular_values, final = torch.linalg.svd(residual, full_matrices=False)
    middle = middle[:, :second_rank].reshape(first_rank, vocabulary, second_rank)
    final = singular_values[:second_rank, None] * final[:second_rank]
    return SpectralTensorLM(first, middle, final)


@torch.no_grad()
def evaluate_bits(
    model: nn.Module,
    data: Tensor,
    starts: Tensor,
    sequence_length: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    positions = torch.arange(sequence_length + 1)
    for offset in range(0, starts.numel(), batch_size):
        local = starts[offset : offset + batch_size]
        tokens = data[local[:, None] + positions].long().to(device)
        total += float(model.sequence_nll(tokens)) * local.numel()
        count += local.numel()
    return total / count / math.log(2.0)


def _load_control(
    name: str, checkpoint: Path, sequence_length: int, device: torch.device
) -> nn.Module:
    model: nn.Module
    if name == "gru":
        model = GRUByteLM()
    elif name == "transformer":
        model = TransformerByteLM(maximum_length=sequence_length)
    else:
        raise ValueError("unknown control")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def run_validation(
    config: SpectralConfig,
    *,
    gru_checkpoint: Path,
    transformer_checkpoint: Path,
    checkpoint: Path,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    windows = training_windows(data["train"], config)
    started = time.perf_counter()
    model = fit_tensor_train(
        windows,
        vocabulary=BYTE_VOCABULARY,
        first_rank=config.first_rank,
        second_rank=config.second_rank,
        smoothing=config.smoothing,
    )
    fit_seconds = time.perf_counter() - started
    torch.save(model.state_dict(), checkpoint)
    starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.validation_windows,
    ).long()
    models = {
        "spectral_tensor": model.to(device),
        "gru": _load_control("gru", gru_checkpoint, config.sequence_length, device),
        "transformer": _load_control(
            "transformer", transformer_checkpoint, config.sequence_length, device
        ),
    }
    scores = {
        name: evaluate_bits(
            candidate,
            data["validation"],
            starts,
            config.sequence_length,
            config.evaluation_batch_size,
            device,
        )
        for name, candidate in models.items()
    }
    return {
        "experiment": "spectral-tensor-raw-text-validation-v1",
        "config": asdict(config),
        "dataset_hashes": hashes,
        "fit": {
            "method": "count_then_two_schmidt_decompositions",
            "gradient_steps": 0,
            "training_windows": config.training_steps * config.training_batch_size,
            "training_prediction_bytes": (
                config.training_steps
                * config.training_batch_size
                * config.sequence_length
            ),
            "observed_trigrams": windows[..., 2:].numel(),
            "seconds": fit_seconds,
        },
        "model": {
            "stored_scalars": model.stored_scalars,
            "persistent_context_bytes": 2,
            "validation_bits_per_byte": scores["spectral_tensor"],
            "checkpoint": str(checkpoint),
        },
        "controls_validation_bits_per_byte": {
            "gru": scores["gru"],
            "transformer": scores["transformer"],
        },
        "validation_gate": {
            "beats_gru": scores["spectral_tensor"] < scores["gru"],
            "beats_transformer": scores["spectral_tensor"] < scores["transformer"],
            "sealed_test_earned": scores["spectral_tensor"]
            < min(scores["gru"], scores["transformer"]),
        },
        "test_split_loaded_or_evaluated": False,
        "scope": "byte-level WikiText development",
    }


def main() -> None:
    defaults = SpectralConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--training-steps", type=int, default=defaults.training_steps)
    parser.add_argument("--training-batch-size", type=int, default=defaults.training_batch_size)
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument("--first-rank", type=int, default=defaults.first_rank)
    parser.add_argument("--second-rank", type=int, default=defaults.second_rank)
    parser.add_argument("--smoothing", type=float, default=defaults.smoothing)
    parser.add_argument("--validation-windows", type=int, default=defaults.validation_windows)
    parser.add_argument("--evaluation-batch-size", type=int, default=defaults.evaluation_batch_size)
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--gru-checkpoint", type=Path, required=True)
    parser.add_argument("--transformer-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    report = arguments.pop("report")
    gru_checkpoint = arguments.pop("gru_checkpoint")
    transformer_checkpoint = arguments.pop("transformer_checkpoint")
    checkpoint = arguments.pop("checkpoint")
    payload = run_validation(
        SpectralConfig(**arguments),
        gru_checkpoint=gru_checkpoint,
        transformer_checkpoint=transformer_checkpoint,
        checkpoint=checkpoint,
    )
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "SpectralConfig",
    "SpectralTensorLM",
    "evaluate_bits",
    "fit_tensor_train",
    "run_validation",
    "training_windows",
]
