"""Train geometric parallel transport on observable text events."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from predictive_text_benchmark import (
    BenchmarkConfig,
    EVENT_VOCABULARY,
    TextPredictionExample,
    evaluate_predictions,
    generate_benchmark,
    pack_recurrent,
)
from predictive_text_training_benchmark import (
    ObservableTrainingExample,
    build_batch_schedule,
    observable_training_examples,
    pack_training_recurrent,
)


class GeometricTransportTextModel(nn.Module):
    """A text history is one noncommutative geometric transport."""

    def __init__(self, dimension: int = 33) -> None:
        super().__init__()
        if dimension < 2:
            raise ValueError("dimension must be at least two")
        self.dimension = dimension
        coordinates = dimension * (dimension - 1) // 2
        self.connection_coordinates = nn.Parameter(
            torch.randn(len(EVENT_VOCABULARY), coordinates) * 0.02
        )
        self.initial_frame = nn.Parameter(torch.eye(dimension))
        self.measurement = nn.Linear(dimension * dimension, 2)
        indices = torch.triu_indices(dimension, dimension, offset=1)
        self.register_buffer("connection_rows", indices[0], persistent=False)
        self.register_buffer("connection_columns", indices[1], persistent=False)

    @property
    def connections(self) -> Tensor:
        matrices = self.connection_coordinates.new_zeros(
            len(EVENT_VOCABULARY), self.dimension, self.dimension
        )
        rows = self.connection_rows
        columns = self.connection_columns
        matrices[:, rows, columns] = self.connection_coordinates
        matrices[:, columns, rows] = -self.connection_coordinates
        return matrices

    @property
    def edges(self) -> Tensor:
        return torch.matrix_exp(-self.connections)

    def initial_state(self, batch: int) -> Tensor:
        return self.initial_frame.expand(batch, -1, -1)

    def read(self, state: Tensor) -> Tensor:
        return self.measurement(state.flatten(1))

    def forward(self, tokens: Tensor, lengths: Tensor) -> Tensor:
        if tokens.ndim != 2 or lengths.ndim != 1 or tokens.shape[0] != lengths.shape[0]:
            raise ValueError("tokens must be [batch,time] and lengths [batch]")
        state = self.initial_state(tokens.shape[0])
        edges = self.edges
        lengths = lengths.to(device=tokens.device)
        for index in range(tokens.shape[1]):
            active = index < lengths
            token = tokens[:, index].clamp_max(len(EVENT_VOCABULARY) - 1)
            updated = torch.bmm(edges[token], state)
            state = torch.where(active[:, None, None], updated, state)
        return self.read(state)

    def stream_step(self, token: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if token.ndim != 1:
            raise ValueError("token must have shape [batch]")
        state = self.initial_state(token.shape[0]) if state is None else state
        edge = self.edges[token.clamp_max(len(EVENT_VOCABULARY) - 1)]
        state = torch.bmm(edge, state)
        return self.read(state), state

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        connections = self.connections
        edges = self.edges
        identity = torch.eye(self.dimension, device=edges.device, dtype=edges.dtype)
        skew_residual = float((connections + connections.transpose(-1, -2)).abs().max())
        orthogonal_residual = float(
            (edges.transpose(-1, -2) @ edges - identity).abs().max()
        )
        return {
            "connection_skew_residual": skew_residual,
            "edge_orthogonality_residual": orthogonal_residual,
            "valid": skew_residual <= 1e-6 and orthogonal_residual <= 1e-5,
        }


@dataclass(frozen=True)
class FitResult:
    model: GeometricTransportTextModel
    best_epoch: int
    best_validation_nll: float
    seconds: float


def _loss_on_examples(
    model: GeometricTransportTextModel,
    examples: Sequence[ObservableTrainingExample],
    device: torch.device,
) -> Tensor:
    batch = pack_training_recurrent(examples)
    logits = model(batch.tokens.to(device), batch.lengths)
    return F.cross_entropy(logits, batch.labels.to(device))


def fit(
    train: Sequence[ObservableTrainingExample],
    validation: Sequence[ObservableTrainingExample],
    *,
    dimension: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> FitResult:
    torch.manual_seed(seed)
    model = GeometricTransportTextModel(dimension).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    schedule = build_batch_schedule(len(train), batch_size, epochs, seed)
    best_nll = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    started = time.perf_counter()

    for epoch, batches in enumerate(schedule.epoch_batches, start=1):
        model.train()
        for indices in batches:
            local = tuple(train[index] for index in indices)
            loss = _loss_on_examples(model, local, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_nll = float(_loss_on_examples(model, validation, device))
        if validation_nll < best_nll:
            best_nll = validation_nll
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    return FitResult(model, best_epoch, best_nll, time.perf_counter() - started)


@torch.no_grad()
def score(
    model: GeometricTransportTextModel,
    examples: Sequence[TextPredictionExample],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, int | float]:
    rows: list[Tensor] = []
    model.eval()
    for start in range(0, len(examples), batch_size):
        local = examples[start : start + batch_size]
        batch = pack_recurrent(local)
        rows.append(model(batch.tokens.to(device), batch.lengths).cpu())
    return evaluate_predictions(examples, torch.cat(rows), from_logits=True).as_dict()


def run(
    *,
    dimension: int = 33,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 3e-3,
    seed: int = 1729,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = generate_benchmark(BenchmarkConfig(seed=seed))
    result = fit(
        observable_training_examples(dataset.train),
        observable_training_examples(dataset.validation),
        dimension=dimension,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        device=device,
    )
    evaluations = {
        "test_long": score(result.model, dataset.test_long, device),
        "test_composition": score(result.model, dataset.test_composition, device),
    }
    parameters = sum(parameter.numel() for parameter in result.model.parameters())
    return {
        "model": "geometric_parallel_transport",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dimension": dimension,
        "parameters": parameters,
        "epochs": epochs,
        "best_epoch": result.best_epoch,
        "best_validation_sampled_nll": result.best_validation_nll,
        "training_seconds": result.seconds,
        "retained_state_floats": dimension * dimension,
        "connection_is_geometry": True,
        "oracle_probabilities_used_for_training": False,
        "hidden_state_labels_used": False,
        "certificate": result.model.certificate(),
        "evaluation": evaluations,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension", type=int, default=33)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1729)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()


__all__ = ["GeometricTransportTextModel", "fit", "run", "score"]
