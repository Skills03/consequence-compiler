"""Geometric text world model on the Fisher probability sphere."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import torch
from torch import Tensor, nn

from positive_operator_text_model import ObservableBatch, pack_examples
from predictive_text_benchmark import (
    BenchmarkConfig,
    TextPredictionExample,
    evaluate_predictions,
    generate_benchmark,
)


class FisherGeometryTextModel(nn.Module):
    """Actions transport sqrt-beliefs; observations project and renormalize."""

    def __init__(self, rank: int = 5, chart: str = "exponential") -> None:
        super().__init__()
        if rank < 2:
            raise ValueError("rank must be at least two")
        if chart not in ("exponential", "cayley", "givens"):
            raise ValueError("chart must be exponential, cayley, or givens")
        self.rank = rank
        self.chart = chart
        coordinates = rank * (rank - 1) // 2
        self.initial_logits = nn.Parameter(torch.randn(rank) * 0.1)
        self.action_coordinates = nn.Parameter(torch.randn(2, coordinates) * 0.5)
        self.emission_logits = nn.Parameter(torch.randn(rank, 2) * 0.3)
        indices = torch.triu_indices(rank, rank, offset=1)
        self.planes = tuple(zip(indices[0].tolist(), indices[1].tolist()))
        self.register_buffer("rows", indices[0], persistent=False)
        self.register_buffer("columns", indices[1], persistent=False)

    @property
    def connections(self) -> Tensor:
        result = self.action_coordinates.new_zeros(2, self.rank, self.rank)
        result[:, self.rows, self.columns] = self.action_coordinates
        result[:, self.columns, self.rows] = -self.action_coordinates
        return result

    @property
    def actions(self) -> Tensor:
        if self.chart == "exponential":
            return torch.matrix_exp(-self.connections)
        if self.chart == "cayley":
            identity = torch.eye(
                self.rank,
                dtype=self.action_coordinates.dtype,
                device=self.action_coordinates.device,
            ).expand(2, -1, -1)
            return torch.linalg.solve(
                identity + self.connections, identity - self.connections
            )
        result = torch.eye(
            self.rank,
            dtype=self.action_coordinates.dtype,
            device=self.action_coordinates.device,
        ).expand(2, -1, -1)
        for index, (row, column) in enumerate(self.planes):
            angle = self.action_coordinates[:, index]
            rotation = torch.eye(
                self.rank,
                dtype=angle.dtype,
                device=angle.device,
            ).repeat(2, 1, 1)
            cosine = angle.cos()
            sine = angle.sin()
            rotation[:, row, row] = cosine
            rotation[:, column, column] = cosine
            rotation[:, row, column] = -sine
            rotation[:, column, row] = sine
            result = rotation @ result
        return result

    @property
    def emissions(self) -> Tensor:
        return self.emission_logits.softmax(dim=-1)

    def start(self, batch: int) -> Tensor:
        amplitude = self.initial_logits.softmax(dim=0).sqrt()
        return amplitude.expand(batch, -1)

    def act(
        self, state: Tensor, action: Tensor, transports: Tensor | None = None
    ) -> Tensor:
        if self.chart == "givens":
            result = state
            for index, (row, column) in enumerate(self.planes):
                angle = self.action_coordinates[action, index]
                cosine = angle.cos()
                sine = angle.sin()
                row_value = result[:, row]
                column_value = result[:, column]
                updated = result.clone()
                updated[:, row] = cosine * row_value - sine * column_value
                updated[:, column] = sine * row_value + cosine * column_value
                result = updated
            return result
        transports = self.actions if transports is None else transports
        return torch.bmm(transports[action], state.unsqueeze(-1)).squeeze(-1)

    def observe(self, state: Tensor, observation: Tensor) -> tuple[Tensor, Tensor]:
        likelihood = self.emissions.T[observation]
        unnormalized = state * likelihood.sqrt()
        evidence = unnormalized.square().sum(dim=1)
        return unnormalized / evidence.clamp_min(1e-12).sqrt().unsqueeze(1), evidence

    def predict(
        self, state: Tensor, action: Tensor, transports: Tensor | None = None
    ) -> Tensor:
        advanced = self.act(state, action, transports)
        probabilities = advanced.square() @ self.emissions
        return probabilities / probabilities.sum(dim=1, keepdim=True)

    def filter(self, batch: ObservableBatch, transports: Tensor | None = None) -> Tensor:
        if transports is None and self.chart != "givens":
            transports = self.actions
        state, _ = self.observe(
            self.start(batch.actions.shape[0]), batch.initial_observations
        )
        for index in range(batch.actions.shape[1]):
            updated, _ = self.observe(
                self.act(state, batch.actions[:, index], transports),
                batch.observations[:, index],
            )
            active = index < batch.lengths
            state = torch.where(active[:, None], updated, state)
        return state

    def forward(self, batch: ObservableBatch) -> Tensor:
        transports = self.actions if self.chart != "givens" else None
        return self.predict(
            self.filter(batch, transports), batch.query_actions, transports
        )

    def sequence_surprise(self, batch: ObservableBatch) -> Tensor:
        transports = self.actions if self.chart != "givens" else None
        state, evidence = self.observe(
            self.start(batch.actions.shape[0]), batch.initial_observations
        )
        total = -evidence.clamp_min(1e-12).log().sum()
        count = batch.initial_observations.numel() + int(batch.lengths.sum())
        for index in range(batch.actions.shape[1]):
            updated, evidence = self.observe(
                self.act(state, batch.actions[:, index], transports),
                batch.observations[:, index],
            )
            active = index < batch.lengths
            total = total - evidence[active].clamp_min(1e-12).log().sum()
            state = torch.where(active[:, None], updated, state)
        target = self.predict(state, batch.query_actions, transports).gather(
            1, batch.labels[:, None]
        )
        return (total - target.clamp_min(1e-12).log().sum()) / (
            count + batch.labels.numel()
        )

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        actions = self.actions
        identity = torch.eye(self.rank, device=actions.device, dtype=actions.dtype)
        skew_residual = float(
            (self.connections + self.connections.transpose(-1, -2)).abs().max()
        )
        orthogonal_residual = float(
            (actions.transpose(-1, -2) @ actions - identity).abs().max()
        )
        emission_residual = float((self.emissions.sum(1) - 1.0).abs().max())
        return {
            "connection_skew_residual": skew_residual,
            "action_orthogonality_residual": orthogonal_residual,
            "emission_mass_residual": emission_residual,
            "valid": (
                skew_residual <= 1e-6
                and orthogonal_residual <= 1e-5
                and emission_residual <= 1e-6
            ),
        }


@dataclass(frozen=True)
class FitResult:
    model: FisherGeometryTextModel
    best_validation_surprise: float
    steps: int
    seconds: float


def fit(
    train: ObservableBatch,
    validation: ObservableBatch,
    *,
    rank: int,
    chart: str,
    steps: int,
    restarts: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> FitResult:
    train = train.to(device)
    validation = validation.to(device)
    best_loss = math.inf
    best_state: dict[str, Tensor] | None = None
    best_model: FisherGeometryTextModel | None = None
    started = time.perf_counter()

    for restart in range(restarts):
        torch.manual_seed(seed + restart)
        model = FisherGeometryTextModel(rank, chart).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        local_best = math.inf
        local_state: dict[str, Tensor] | None = None
        for step in range(1, steps + 1):
            loss = model.sequence_surprise(train)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 20 == 0 or step == steps:
                with torch.no_grad():
                    value = float(model.sequence_surprise(validation))
                if value < local_best:
                    local_best = value
                    local_state = {
                        name: parameter.detach().cpu().clone()
                        for name, parameter in model.state_dict().items()
                    }
        if local_state is not None and local_best < best_loss:
            best_loss = local_best
            best_state = local_state
            best_model = model

    if best_model is None or best_state is None:
        raise RuntimeError("training produced no checkpoint")
    best_model.load_state_dict(best_state)
    return FitResult(best_model, best_loss, steps * restarts, time.perf_counter() - started)


@torch.no_grad()
def score(
    model: FisherGeometryTextModel,
    examples: tuple[TextPredictionExample, ...],
    device: torch.device,
) -> dict[str, int | float]:
    probabilities = model(pack_examples(examples).to(device)).cpu()
    return evaluate_predictions(examples, probabilities, from_logits=False).as_dict()


def run(
    *,
    rank: int = 5,
    chart: str = "exponential",
    steps: int = 1200,
    restarts: int = 4,
    seed: int = 1729,
    checkpoint: Path | None = None,
    evaluate: bool = True,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = generate_benchmark(BenchmarkConfig(seed=seed))
    result = fit(
        pack_examples(dataset.train),
        pack_examples(dataset.validation),
        rank=rank,
        chart=chart,
        steps=steps,
        restarts=restarts,
        learning_rate=0.03,
        seed=seed,
        device=device,
    )
    if checkpoint is not None:
        torch.save(result.model.state_dict(), checkpoint)
    evaluation = None
    if evaluate:
        evaluation = {
            "test_long": score(result.model, dataset.test_long, device),
            "test_composition": score(result.model, dataset.test_composition, device),
        }
    return {
        "model": "fisher_geometric_action_measurement",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "rank": rank,
        "chart": chart,
        "parameters": sum(parameter.numel() for parameter in result.model.parameters()),
        "optimization_steps": result.steps,
        "training_seconds": result.seconds,
        "best_validation_mean_surprise": result.best_validation_surprise,
        "oracle_probabilities_used_for_training": False,
        "hidden_state_labels_used": False,
        "certificate": result.model.certificate(),
        "evaluation": evaluation,
        "general_transformer_replacement_complete": False,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=5)
    parser.add_argument(
        "--chart",
        choices=("exponential", "cayley", "givens"),
        default="exponential",
    )
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--train-only", action="store_true")
    arguments = vars(parser.parse_args())
    report = arguments.pop("report")
    arguments["evaluate"] = not arguments.pop("train_only")
    payload = json.dumps(run(**arguments), indent=2)
    if report is not None:
        report.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()


__all__ = ["FisherGeometryTextModel", "fit", "run", "score"]
