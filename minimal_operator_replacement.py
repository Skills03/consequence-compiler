"""A trainable, probability-conserving operator core for token streams."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
import math
import time

import torch
from torch import nn

from controlled_hankel_discovery_test import (
    StochasticDynamicsOracle,
    combined_evidence,
    discover_controlled_hankel,
    transformer_metrics,
)
from minimal_quotient_discovery_test import TerminalTransformer
from stochastic_quotient_discovery_test import pack_evidence


class ConservedOperatorPredictor(nn.Module):
    """A positive weighted automaton with exact probability conservation."""

    def __init__(self, rank: int, actions: int = 2) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.rank = rank
        self.actions = actions
        self.initial_logits = nn.Parameter(torch.zeros(rank))
        self.operator_logits = nn.Parameter(torch.randn(actions, rank, rank) * 0.1)
        self.emission_logits = nn.Parameter(torch.linspace(1.0, -1.0, rank))

    @property
    def operators(self) -> torch.Tensor:
        return self.operator_logits.softmax(dim=-1)

    def initial_state(self, batch: int) -> torch.Tensor:
        return self.initial_logits.softmax(dim=0).expand(batch, -1)

    def step(self, state: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """Advance on action tokens; non-action query/padding tokens are identity."""
        active = token < self.actions
        action = token.clamp(min=0, max=self.actions - 1)
        selected = self.operators[action]
        updated = torch.bmm(state.unsqueeze(1), selected).squeeze(1)
        return torch.where(active.unsqueeze(1), updated, state)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        state = self.initial_state(tokens.shape[0])
        for index in range(tokens.shape[1]):
            state = self.step(state, tokens[:, index])
        return state @ self.emission_logits.sigmoid()

    def conservation_error(self) -> torch.Tensor:
        return (self.operators.sum(dim=-1) - 1.0).abs().max()

    def streaming_state_elements(self, batch: int = 1) -> int:
        return batch * self.rank


@dataclass(frozen=True)
class TrainingResult:
    best_loss: float
    final_loss: float
    seconds: float


def weighted_bernoulli_loss(
    probabilities: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    probabilities = probabilities.clamp(1e-7, 1.0 - 1e-7)
    failures = counts[:, 0]
    successes = counts[:, 1]
    return -(
        failures * torch.log1p(-probabilities)
        + successes * torch.log(probabilities)
    ).sum() / counts.sum()


def train_operator(
    model: ConservedOperatorPredictor,
    tokens: torch.Tensor,
    counts: torch.Tensor,
    *,
    steps: int,
    learning_rate: float = 3e-2,
) -> TrainingResult:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = math.inf
    best_parameters: dict[str, torch.Tensor] | None = None
    final_loss = math.inf
    started = time.perf_counter()
    for _step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        probabilities = model(tokens)
        loss = weighted_bernoulli_loss(probabilities, counts)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())
        if final_loss < best_loss:
            best_loss = final_loss
            best_parameters = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
    if best_parameters is None:
        raise RuntimeError("operator training ran for zero steps")
    model.load_state_dict(best_parameters)
    return TrainingResult(best_loss, final_loss, time.perf_counter() - started)


@torch.no_grad()
def operator_metrics(
    model: ConservedOperatorPredictor,
    length: int,
    device: torch.device,
    *,
    batch: int = 2048,
) -> dict[str, float]:
    actions = torch.randint(0, 2, (batch, length), device=device)
    prediction = model(actions)
    hidden_probability = torch.ones(batch, device=device)
    for index in range(length):
        hidden_probability = torch.where(
            actions[:, index] == 0,
            0.7 + 0.3 * hidden_probability,
            0.3 * hidden_probability,
        )
    expected = 0.1 + 0.8 * hidden_probability
    return {
        "probability_mae": float((prediction - expected).abs().mean().cpu()),
        "valid_probability_fraction": float(
            ((prediction >= 0.0) & (prediction <= 1.0)).float().mean().cpu()
        ),
    }


@torch.no_grad()
def exhaustive_metrics(
    operator: ConservedOperatorPredictor,
    transformer: TerminalTransformer,
    length: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    actions = torch.tensor(
        list(product((0, 1), repeat=length)), dtype=torch.long, device=device
    )
    hidden_probability = torch.ones(actions.shape[0], device=device)
    for index in range(length):
        hidden_probability = torch.where(
            actions[:, index] == 0,
            0.7 + 0.3 * hidden_probability,
            0.3 * hidden_probability,
        )
    expected = 0.1 + 0.8 * hidden_probability

    operator_error = (operator(actions) - expected).abs()
    query = torch.full((actions.shape[0], 1), transformer.QUERY, device=device)
    transformer_tokens = torch.cat((actions, query), dim=1)
    query_positions = torch.full(
        (actions.shape[0],), length, dtype=torch.long, device=device
    )
    transformer_probability = transformer(
        transformer_tokens, query_positions
    ).softmax(dim=1)[:, 1]
    transformer_error = (transformer_probability - expected).abs()
    return {
        "operator": {
            "probability_mae": float(operator_error.mean().cpu()),
            "worst_case_probability_error": float(operator_error.max().cpu()),
        },
        "transformer": {
            "probability_mae": float(transformer_error.mean().cpu()),
            "worst_case_probability_error": float(transformer_error.max().cpu()),
        },
    }


def run(operator_steps: int, transformer_steps: int, seed: int) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    discovery_started = time.perf_counter()
    oracle = StochasticDynamicsOracle(seed=seed)
    discovery = discover_controlled_hankel(oracle, verification_horizon=7)
    discovery_seconds = time.perf_counter() - discovery_started
    evidence = combined_evidence(oracle)
    tokens, query_positions, padding, counts = pack_evidence(evidence, device)

    operator = ConservedOperatorPredictor(discovery.model.rank).to(device)
    operator_training = train_operator(
        operator,
        tokens,
        counts,
        steps=operator_steps,
    )

    transformer = TerminalTransformer().to(device)
    transformer_optimizer = torch.optim.AdamW(
        transformer.parameters(), lr=1e-3, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    transformer_best_loss = math.inf
    transformer_best: dict[str, torch.Tensor] | None = None
    transformer_final_loss = math.inf
    transformer_started = time.perf_counter()
    for step in range(1, transformer_steps + 1):
        transformer_optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = transformer(tokens, query_positions, padding)
            loss = -(counts * logits.log_softmax(dim=1)).sum() / counts.sum()
        scaler.scale(loss).backward()
        scaler.step(transformer_optimizer)
        scaler.update()
        transformer_final_loss = float(loss.detach().cpu())
        if transformer_final_loss < transformer_best_loss:
            transformer_best_loss = transformer_final_loss
            transformer_best = {
                name: value.detach().clone()
                for name, value in transformer.state_dict().items()
            }
        if step % 500 == 0:
            print(json.dumps({"transformer_step": step, "loss": transformer_final_loss}))
    if transformer_best is None:
        raise RuntimeError("transformer training ran for zero steps")
    transformer.load_state_dict(transformer_best)
    transformer_seconds = time.perf_counter() - transformer_started

    with torch.no_grad():
        empirical = counts[:, 1] / counts.sum(dim=1)
        operator_evidence_mae = float((operator(tokens) - empirical).abs().mean().cpu())
        transformer_evidence_mae = float(
            (
                transformer(tokens, query_positions, padding).softmax(dim=1)[:, 1]
                - empirical
            )
            .abs()
            .mean()
            .cpu()
        )

    lengths = (7, 16, 32, 64, 128, 512)
    operator_scores = {
        str(length): operator_metrics(operator, length, device) for length in lengths
    }
    transformer_scores = {
        str(length): transformer_metrics(transformer, oracle, length, device)
        for length in lengths
    }
    exhaustive_length = 12
    exhaustive = exhaustive_metrics(
        operator, transformer, exhaustive_length, device
    )
    long_operator_mae = max(
        operator_scores[str(length)]["probability_mae"] for length in lengths[1:]
    )
    long_transformer_mae = min(
        transformer_scores[str(length)]["probability_mae"] for length in lengths[1:]
    )
    return {
        "claim_tested": "discovered predictive rank plus conserved learned token operators can replace attention on a controlled text process",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "text_vocabulary": {
            "0": "restore",
            "1": "perturb",
            "terminal_consequence": ["failure", "success"],
        },
        "evidence": {
            "state_labels_exposed": False,
            "true_rank_exposed_to_discovery": False,
            "rank_given_to_trainable_core": discovery.model.rank,
            "rank_discovery_seconds": discovery_seconds,
            "unique_sequences": len(evidence),
            "terminal_bits": sum(item.trials for _, item in evidence),
            "maximum_length": max(len(sequence) for sequence, _ in evidence),
        },
        "operator_model": {
            "parameters": sum(parameter.numel() for parameter in operator.parameters()),
            "training_steps": operator_steps,
            "training_seconds": operator_training.seconds,
            "discovery_plus_training_seconds": (
                discovery_seconds + operator_training.seconds
            ),
            "best_evidence_loss": operator_training.best_loss,
            "evidence_probability_mae": operator_evidence_mae,
            "conservation_error": float(operator.conservation_error().cpu()),
            "streaming_state_elements": operator.streaming_state_elements(),
            "accuracy": operator_scores,
        },
        "transformer": {
            "parameters": sum(parameter.numel() for parameter in transformer.parameters()),
            "training_steps": transformer_steps,
            "training_seconds": transformer_seconds,
            "best_evidence_loss": transformer_best_loss,
            "final_loss": transformer_final_loss,
            "evidence_probability_mae": transformer_evidence_mae,
            "accuracy": transformer_scores,
        },
        "exhaustive_evaluation": {
            "length": exhaustive_length,
            "sequences": 2**exhaustive_length,
            **exhaustive,
        },
        "valid_comparison": (
            operator_evidence_mae <= 0.03 and transformer_evidence_mae <= 0.03
        ),
        "replacement_succeeded_on_this_process": (
            operator_evidence_mae <= 0.03
            and transformer_evidence_mae <= 0.03
            and long_operator_mae <= 0.03
            and exhaustive["operator"]["worst_case_probability_error"] <= 0.03
            and long_transformer_mae >= long_operator_mae + 0.1
        ),
        "general_transformer_replacement_complete": False,
        "limitation": "This is an end-to-end replacement only for a synthetic finite-rank controlled text process, not open-domain language.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-steps", type=int, default=3000)
    parser.add_argument("--transformer-steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.operator_steps, args.transformer_steps, args.seed), indent=2
        )
    )


if __name__ == "__main__":
    main()
