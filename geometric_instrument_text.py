"""Tokenizer-free language model from one complete geometric instrument."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


BYTE_VOCABULARY = 256


class GeometricInstrumentLM(nn.Module):
    """A byte is a complete measurement followed by an orthogonal action."""

    def __init__(self, rank: int = 64, vocabulary: int = BYTE_VOCABULARY) -> None:
        super().__init__()
        if rank < 2 or vocabulary < 2:
            raise ValueError("rank and vocabulary must be at least two")
        self.rank = rank
        self.vocabulary = vocabulary
        self.initial_logits = nn.Parameter(torch.zeros(rank))
        self.emission_logits = nn.Parameter(torch.randn(rank, vocabulary) * 0.02)
        reference = torch.randn(rank)
        self.reference_vector = nn.Parameter(reference.clone())
        self.action_vectors = nn.Parameter(
            reference.expand(vocabulary, -1) + torch.randn(vocabulary, rank) * 0.05
        )

    @property
    def emissions(self) -> Tensor:
        return self.emission_logits.softmax(dim=1)

    def start(self, batch_size: int) -> Tensor:
        state = self.initial_logits.softmax(dim=0).sqrt()
        return state.expand(batch_size, -1)

    def apply_instrument(
        self, state: Tensor, symbol: Tensor, emissions: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        emissions = self.emissions if emissions is None else emissions
        likelihood = emissions[:, symbol].T
        measured = state * likelihood.clamp_min(1e-12).sqrt()
        probability = measured.square().sum(dim=1)
        measured = measured / probability.clamp_min(1e-12).sqrt().unsqueeze(1)
        reference = F.normalize(self.reference_vector, dim=0)
        reflected = measured - 2.0 * (measured * reference).sum(
            1, keepdim=True
        ) * reference
        direction = F.normalize(self.action_vectors[symbol], dim=1)
        acted = reflected - 2.0 * (reflected * direction).sum(
            1, keepdim=True
        ) * direction
        return acted, probability

    def distribution(self, state: Tensor, emissions: Tensor | None = None) -> Tensor:
        emissions = self.emissions if emissions is None else emissions
        probabilities = state.square() @ emissions
        return probabilities / probabilities.sum(dim=1, keepdim=True)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("tokens must have shape [batch, length >= 2]")
        emissions = self.emissions
        state = self.start(tokens.shape[0])
        state, _ = self.apply_instrument(state, tokens[:, 0], emissions)
        total = state.new_zeros(())
        for index in range(1, tokens.shape[1]):
            state, probability = self.apply_instrument(
                state, tokens[:, index], emissions
            )
            total = total - probability.clamp_min(1e-12).log().sum()
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))

    def predict(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, length >= 1]")
        emissions = self.emissions
        state = self.start(context.shape[0])
        for index in range(context.shape[1]):
            state, _ = self.apply_instrument(state, context[:, index], emissions)
        return self.distribution(state, emissions)

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        emission_residual = float((self.emissions.sum(1) - 1.0).abs().max())
        directions = F.normalize(self.action_vectors, dim=1)
        reference = F.normalize(self.reference_vector, dim=0)
        direction_residual = float((directions.square().sum(1) - 1.0).abs().max())
        reference_residual = float(reference.square().sum() - 1.0)
        return {
            "measurement_completeness_residual": emission_residual,
            "action_unit_vector_residual": direction_residual,
            "reference_unit_vector_residual": abs(reference_residual),
            "valid": (
                emission_residual < 1e-6
                and direction_residual < 1e-6
                and abs(reference_residual) < 1e-6
            ),
        }


class CompleteOperatorLM(nn.Module):
    """The general symbol instrument subject only to exact completeness."""

    def __init__(self, rank: int = 11, vocabulary: int = BYTE_VOCABULARY) -> None:
        super().__init__()
        if rank < 2 or vocabulary < 2:
            raise ValueError("rank and vocabulary must be at least two")
        self.rank = rank
        self.vocabulary = vocabulary
        self.initial_state = nn.Parameter(torch.randn(rank))
        self.raw_operators = nn.Parameter(torch.randn(vocabulary, rank, rank))

    @property
    def operators(self) -> Tensor:
        stacked = self.raw_operators.reshape(self.vocabulary * self.rank, self.rank)
        orthonormal, _ = torch.linalg.qr(stacked, mode="reduced")
        return orthonormal.reshape(self.vocabulary, self.rank, self.rank)

    def start(self, batch_size: int) -> Tensor:
        state = F.normalize(self.initial_state, dim=0)
        return state.expand(batch_size, -1)

    def apply_operator(
        self, state: Tensor, symbol: Tensor, operators: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        operators = self.operators if operators is None else operators
        transformed = torch.bmm(
            operators[symbol], state.unsqueeze(-1)
        ).squeeze(-1)
        probability = transformed.square().sum(dim=1)
        updated = transformed / probability.clamp_min(1e-12).sqrt().unsqueeze(1)
        return updated, probability

    def distribution(self, state: Tensor, operators: Tensor | None = None) -> Tensor:
        operators = self.operators if operators is None else operators
        transformed = torch.einsum("vij,bj->bvi", operators, state)
        probabilities = transformed.square().sum(dim=2)
        return probabilities / probabilities.sum(dim=1, keepdim=True)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("tokens must have shape [batch, length >= 2]")
        operators = self.operators
        state = self.start(tokens.shape[0])
        state, _ = self.apply_operator(state, tokens[:, 0], operators)
        total = state.new_zeros(())
        for index in range(1, tokens.shape[1]):
            state, probability = self.apply_operator(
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
            state, _ = self.apply_operator(state, context[:, index], operators)
        return self.distribution(state, operators)

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        stacked = self.operators.reshape(self.vocabulary * self.rank, self.rank)
        identity = torch.eye(self.rank, device=stacked.device, dtype=stacked.dtype)
        residual = float((stacked.T @ stacked - identity).abs().max())
        return {
            "operator_completeness_residual": residual,
            "valid": residual < 1e-6,
        }


class GRUByteLM(nn.Module):
    def __init__(self, embedding: int = 24, hidden: int = 56) -> None:
        super().__init__()
        self.embedding = nn.Embedding(BYTE_VOCABULARY, embedding)
        self.gru = nn.GRU(embedding, hidden, batch_first=True)
        self.output = nn.Linear(hidden, BYTE_VOCABULARY)
        self.hidden = hidden

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        states, _ = self.gru(self.embedding(tokens[:, :-1]))
        return F.cross_entropy(
            self.output(states).flatten(0, 1), tokens[:, 1:].flatten()
        )


def _sinusoidal_positions(length: int, width: int) -> Tensor:
    positions = torch.arange(length).float().unsqueeze(1)
    scales = torch.exp(
        torch.arange(0, width, 2).float() * (-math.log(10_000.0) / width)
    )
    result = torch.zeros(length, width)
    result[:, 0::2] = torch.sin(positions * scales)
    result[:, 1::2] = torch.cos(positions * scales[: result[:, 1::2].shape[1]])
    return result


class TransformerByteLM(nn.Module):
    def __init__(self, width: int = 36, maximum_length: int = 2048) -> None:
        super().__init__()
        self.embedding = nn.Embedding(BYTE_VOCABULARY, width)
        layer = nn.TransformerEncoderLayer(
            width,
            4,
            dim_feedforward=128,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 1, nn.LayerNorm(width))
        self.output = nn.Linear(width, BYTE_VOCABULARY)
        self.width = width
        self.register_buffer(
            "positions", _sinusoidal_positions(maximum_length, width), persistent=False
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(maximum_length, maximum_length, dtype=torch.bool), 1),
            persistent=False,
        )

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        length = tokens.shape[1] - 1
        values = self.embedding(tokens[:, :-1]) * math.sqrt(self.width)
        values = values + self.positions[:length]
        states = self.encoder(values, mask=self.causal_mask[:length, :length])
        return F.cross_entropy(
            self.output(states).flatten(0, 1), tokens[:, 1:].flatten()
        )


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 31415
    steps: int = 300
    batch_size: int = 32
    sequence_length: int = 64
    validation_windows: int = 128
    evaluation_batch_size: int = 16
    evaluation_interval: int = 50
    learning_rate: float = 3e-3
    rank: int = 11
    dataset: str = "wikitext-2-raw-v1"


def _bytes(lines: Sequence[str]) -> tuple[Tensor, str]:
    raw = "".join(lines).encode("utf-8")
    values = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    return values, sha256(raw).hexdigest()


def load_wikitext(
    configuration: str, splits: Sequence[str]
) -> tuple[dict[str, Tensor], dict[str, str]]:
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    dataset = load_dataset("wikitext", configuration)
    tensors: dict[str, Tensor] = {}
    hashes: dict[str, str] = {}
    for split in splits:
        tensors[split], hashes[split] = _bytes(dataset[split]["text"])
    return tensors, hashes


def _windows(data: Tensor, starts: Tensor, length: int, device: torch.device) -> Tensor:
    positions = starts[:, None] + torch.arange(length + 1)
    return data[positions].long().to(device)


@torch.no_grad()
def evaluate(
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
    for offset in range(0, starts.numel(), batch_size):
        local = starts[offset : offset + batch_size]
        batch = _windows(data, local, sequence_length, device)
        total += float(model.sequence_nll(batch)) * local.numel()
        count += local.numel()
    return total / count


def train_one(
    model: nn.Module,
    train: Tensor,
    validation: Tensor,
    schedule: Tensor,
    validation_starts: Tensor,
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, object]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    best_nll = math.inf
    best_state: dict[str, Tensor] | None = None
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, config.steps + 1):
        model.train()
        batch = _windows(train, schedule[step - 1], config.sequence_length, device)
        loss = model.sequence_nll(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % config.evaluation_interval == 0 or step == config.steps:
            value = evaluate(
                model,
                validation,
                validation_starts,
                config.sequence_length,
                config.evaluation_batch_size,
                device,
            )
            if value < best_nll:
                best_nll = value
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
    seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("training produced no validation checkpoint")
    model.load_state_dict(best_state)
    parameters = sum(value.numel() for value in model.parameters())
    prediction_tokens = config.steps * config.batch_size * config.sequence_length
    report: dict[str, object] = {
        "parameters": parameters,
        "best_validation_nll_nats_per_byte": best_nll,
        "best_validation_bits_per_byte": best_nll / math.log(2.0),
        "byte_perplexity": math.exp(best_nll),
        "training_prediction_tokens": prediction_tokens,
        "training_seconds": seconds,
        "training_tokens_per_second": prediction_tokens / seconds,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "state_dict": best_state,
    }
    if isinstance(model, GeometricInstrumentLM):
        report["certificate"] = model.certificate()
        report["action_geometry"] = "two_householder_rotation_shared_reference"
        report["persistent_state_bytes_per_stream"] = model.rank * 4
        report["constant_state_with_context_length"] = True
    elif isinstance(model, CompleteOperatorLM):
        report["certificate"] = model.certificate()
        report["operator_geometry"] = "complete_stiefel_instrument"
        report["persistent_state_bytes_per_stream"] = model.rank * 4
        report["constant_state_with_context_length"] = True
    elif isinstance(model, GRUByteLM):
        report["persistent_state_bytes_per_stream"] = model.hidden * 4
        report["constant_state_with_context_length"] = True
    else:
        report["persistent_state_bytes_per_stream"] = None
        report["constant_state_with_context_length"] = False
    return report


def run_development(config: ExperimentConfig, output_directory: Path) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    generator = torch.Generator().manual_seed(config.seed)
    schedule = torch.randint(
        0,
        data["train"].numel() - config.sequence_length - 1,
        (config.steps, config.batch_size),
        generator=generator,
    )
    validation_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.validation_windows,
    ).long()
    factories = {
        "complete_operator": lambda: CompleteOperatorLM(config.rank),
        "gru": GRUByteLM,
        "transformer": lambda: TransformerByteLM(
            maximum_length=config.sequence_length
        ),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    reports: dict[str, object] = {}
    for index, (name, factory) in enumerate(factories.items()):
        torch.manual_seed(config.seed + index)
        model_report = train_one(
            factory(),
            data["train"],
            data["validation"],
            schedule,
            validation_starts,
            config,
            device,
        )
        state = model_report.pop("state_dict")
        checkpoint = output_directory / f"raw_text_{name}_development.pt"
        torch.save(state, checkpoint)
        model_report["checkpoint"] = str(checkpoint)
        reports[name] = model_report
        print(
            f"{name}: {model_report['best_validation_bits_per_byte']:.4f} bpb",
            flush=True,
        )
    geometric = float(reports["complete_operator"]["best_validation_bits_per_byte"])
    controls = {
        name: float(reports[name]["best_validation_bits_per_byte"])
        for name in ("gru", "transformer")
    }
    return {
        "experiment": "raw-byte-complete-operator-development-v3",
        "config": asdict(config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "models": reports,
        "validation_gate": {
            "geometric_beats_gru": geometric < controls["gru"],
            "geometric_beats_transformer": geometric < controls["transformer"],
            "sealed_test_earned": geometric <= min(controls.values()),
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument("--validation-windows", type=int, default=defaults.validation_windows)
    parser.add_argument("--evaluation-batch-size", type=int, default=defaults.evaluation_batch_size)
    parser.add_argument("--evaluation-interval", type=int, default=defaults.evaluation_interval)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--rank", type=int, default=defaults.rank)
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    output_directory = arguments.pop("output_directory")
    report = arguments.pop("report")
    payload = run_development(ExperimentConfig(**arguments), output_directory)
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "CompleteOperatorLM",
    "ExperimentConfig",
    "GRUByteLM",
    "GeometricInstrumentLM",
    "TransformerByteLM",
    "evaluate",
    "run_development",
    "train_one",
]
