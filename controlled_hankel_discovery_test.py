"""Discover predictive-state operators from stochastic action consequences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time

import torch
from torch import nn

from minimal_quotient_discovery_test import ActionSequence, TerminalTransformer, words
from stochastic_quotient_discovery_test import BernoulliEvidence, pack_evidence


class StochasticDynamicsOracle:
    """A hidden Markov world observed through reset-and-intervene experiments."""

    def __init__(
        self,
        *,
        confidence: float = 0.99,
        verification_horizon: int = 7,
        seed: int = 31,
    ) -> None:
        self.delta_per_channel = (1.0 - confidence) / 2.0
        # A shifted Hankel entry is prefix + action + suffix. Counterexample
        # splits can make each side length H, so confidence must cover 2H + 1.
        self.max_sequence_length = 2 * verification_horizon + 1
        self.max_words = 2 ** (self.max_sequence_length + 1) - 1
        self.generator = torch.Generator().manual_seed(seed)
        self.fit_cache: dict[ActionSequence, BernoulliEvidence] = {}
        self.verify_cache: dict[ActionSequence, BernoulliEvidence] = {}

    def true_probability(self, actions: ActionSequence) -> float:
        # p is the hidden probability of state zero. Both actions are stochastic.
        p = 1.0
        for action in actions:
            p = 0.7 + 0.3 * p if action == 0 else 0.3 * p
        return 0.1 + 0.8 * p

    def radius(self, trials: int) -> float:
        if trials <= 0:
            return math.inf
        numerator = math.pi**2 * self.max_words * trials**2
        return math.sqrt(
            math.log(numerator / (3.0 * self.delta_per_channel)) / (2.0 * trials)
        )

    def sample(
        self, actions: ActionSequence, trials: int, *, channel: str
    ) -> BernoulliEvidence:
        cache = self.fit_cache if channel == "fit" else self.verify_cache
        evidence = cache.setdefault(actions, BernoulliEvidence())
        additional = trials - evidence.trials
        if additional > 0:
            draws = torch.rand(additional, generator=self.generator)
            evidence.successes += int(
                (draws < self.true_probability(actions)).sum()
            )
            evidence.trials += additional
        return evidence

    def estimate(self, actions: ActionSequence, target_radius: float) -> float:
        trials = 32
        while self.radius(trials) > target_radius:
            trials *= 2
        return self.sample(actions, trials, channel="fit").mean

    def agrees(
        self,
        actions: ActionSequence,
        prediction: float,
        epsilon: float,
        *,
        max_trials: int = 1_048_576,
    ) -> bool:
        """Certify whether a fixed prediction is within epsilon of the truth."""
        target = 32
        existing = self.verify_cache.get(actions, BernoulliEvidence()).trials
        while target < existing:
            target *= 2
        while target <= max_trials:
            evidence = self.sample(actions, target, channel="verify")
            radius = self.radius(evidence.trials)
            error = abs(evidence.mean - prediction)
            if error - radius > epsilon:
                return False
            if error + radius <= epsilon:
                return True
            target *= 2
        raise RuntimeError(f"prediction for {actions!r} lies inside the epsilon margin")


@dataclass(frozen=True)
class ControlledHankelModel:
    rank: int
    initial: torch.Tensor
    operators: tuple[torch.Tensor, torch.Tensor]
    terminal: torch.Tensor
    singular_values: tuple[float, ...]
    noise_floor: float
    invariant: torch.Tensor | None

    def predict(self, actions: ActionSequence) -> float:
        state = self.initial
        for action in actions:
            state = state @ self.operators[action]
        return float(state @ self.terminal)


@dataclass(frozen=True)
class HankelDiscovery:
    model: ControlledHankelModel
    prefixes: tuple[ActionSequence, ...]
    suffixes: tuple[ActionSequence, ...]
    refinements: tuple[dict[str, object], ...]


def _ordered(items: set[ActionSequence]) -> list[ActionSequence]:
    return sorted(items, key=lambda item: (len(item), item))


def fit_controlled_hankel(
    oracle: StochasticDynamicsOracle,
    prefixes: set[ActionSequence],
    suffixes: set[ActionSequence],
    fit_radius: float,
    *,
    conserve_probability: bool,
) -> ControlledHankelModel:
    """Fit the confidence-resolved rank and its observable action operators."""
    prefix_list = _ordered(prefixes)
    suffix_list = _ordered(suffixes)

    def probability(sequence: ActionSequence) -> float:
        return oracle.estimate(sequence, fit_radius)

    hankel = torch.tensor(
        [[probability(prefix + suffix) for suffix in suffix_list] for prefix in prefix_list],
        dtype=torch.float64,
    )
    left_singular, singular_values, right_singular = torch.linalg.svd(
        hankel, full_matrices=False
    )
    noise_floor = math.sqrt(len(prefix_list) * len(suffix_list)) * fit_radius
    rank = int((singular_values > 2.0 * noise_floor).sum())
    if rank == 0:
        raise RuntimeError("no predictive dimension is resolved above the noise floor")

    root = singular_values[:rank].sqrt()
    prefix_features = left_singular[:, :rank] * root
    suffix_features = root[:, None] * right_singular[:rank, :]
    prefix_inverse = torch.linalg.pinv(prefix_features)
    suffix_inverse = torch.linalg.pinv(suffix_features)

    operators: list[torch.Tensor] = []
    for action in (0, 1):
        shifted = torch.tensor(
            [
                [
                    probability(prefix + (action,) + suffix)
                    for suffix in suffix_list
                ]
                for prefix in prefix_list
            ],
            dtype=torch.float64,
        )
        operators.append(prefix_inverse @ shifted @ suffix_inverse)

    invariant = None
    if conserve_probability:
        identity = torch.eye(rank, dtype=torch.float64)
        residual = torch.cat([operator - identity for operator in operators], dim=0)
        _, _, residual_right = torch.linalg.svd(residual, full_matrices=False)
        invariant = residual_right[-1]
        invariant = invariant / torch.linalg.vector_norm(invariant)
        operators = [
            operator
            + torch.outer(invariant - operator @ invariant, invariant)
            for operator in operators
        ]

    empty_row = torch.tensor(
        [probability(suffix) for suffix in suffix_list], dtype=torch.float64
    )
    empty_column = torch.tensor(
        [probability(prefix) for prefix in prefix_list], dtype=torch.float64
    )
    return ControlledHankelModel(
        rank=rank,
        initial=empty_row @ suffix_inverse,
        operators=(operators[0], operators[1]),
        terminal=prefix_inverse @ empty_column,
        singular_values=tuple(float(value) for value in singular_values),
        noise_floor=noise_floor,
        invariant=invariant,
    )


def discover_controlled_hankel(
    oracle: StochasticDynamicsOracle,
    verification_horizon: int,
    *,
    epsilon: float = 0.04,
    fit_radius: float = 0.0065,
) -> HankelDiscovery:
    """Predict, falsify, and enlarge the Hankel basis only on counterexamples."""
    prefixes: set[ActionSequence] = {()}
    suffixes: set[ActionSequence] = {()}
    refinements: list[dict[str, object]] = []

    for _round in range(verification_horizon + 1):
        model = fit_controlled_hankel(
            oracle,
            prefixes,
            suffixes,
            fit_radius,
            conserve_probability=True,
        )
        counterexample = next(
            (
                sequence
                for sequence in words(verification_horizon)
                if not oracle.agrees(sequence, model.predict(sequence), epsilon)
            ),
            None,
        )
        if counterexample is None:
            return HankelDiscovery(
                model=model,
                prefixes=tuple(_ordered(prefixes)),
                suffixes=tuple(_ordered(suffixes)),
                refinements=tuple(refinements),
            )

        refinements.append(
            {
                "rank_before": model.rank,
                "counterexample": "".join(map(str, counterexample)),
                "counterexample_length": len(counterexample),
            }
        )
        prefixes.update(
            counterexample[:index] for index in range(len(counterexample) + 1)
        )
        suffixes.update(
            counterexample[index:] for index in range(len(counterexample) + 1)
        )

    raise RuntimeError("controlled Hankel refinement did not converge")


def combined_evidence(
    oracle: StochasticDynamicsOracle,
) -> list[tuple[ActionSequence, BernoulliEvidence]]:
    combined: dict[ActionSequence, BernoulliEvidence] = {}
    for cache in (oracle.fit_cache, oracle.verify_cache):
        for sequence, evidence in cache.items():
            total = combined.setdefault(sequence, BernoulliEvidence())
            total.successes += evidence.successes
            total.trials += evidence.trials
    return sorted(combined.items(), key=lambda item: (len(item[0]), item[0]))


def model_metrics(
    model: ControlledHankelModel,
    oracle: StochasticDynamicsOracle,
    length: int,
    seed: int,
    batch: int = 2048,
) -> dict[str, float]:
    generator = torch.Generator().manual_seed(seed + length)
    actions = torch.randint(0, 2, (batch, length), generator=generator)
    errors = []
    valid = 0
    for raw_sequence in actions.tolist():
        sequence = tuple(raw_sequence)
        prediction = model.predict(sequence)
        errors.append(abs(prediction - oracle.true_probability(sequence)))
        valid += int(0.0 <= prediction <= 1.0)
    return {
        "probability_mae": sum(errors) / len(errors),
        "valid_probability_fraction": valid / len(errors),
    }


@torch.no_grad()
def transformer_metrics(
    model: TerminalTransformer,
    oracle: StochasticDynamicsOracle,
    length: int,
    device: torch.device,
    batch: int = 2048,
) -> dict[str, float]:
    actions = torch.randint(0, 2, (batch, length), device=device)
    query = torch.full((batch, 1), model.QUERY, device=device)
    tokens = torch.cat((actions, query), dim=1)
    positions = torch.full((batch,), length, dtype=torch.long, device=device)
    prediction = model(tokens, positions).softmax(dim=1)[:, 1]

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
        "valid_probability_fraction": 1.0,
    }


def run(steps: int, seed: int) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    verification_horizon = 7
    fit_radius = 0.0065
    epsilon = 0.04
    oracle = StochasticDynamicsOracle(
        verification_horizon=verification_horizon, seed=seed
    )
    discovery = discover_controlled_hankel(
        oracle,
        verification_horizon,
        epsilon=epsilon,
        fit_radius=fit_radius,
    )
    unconstrained = fit_controlled_hankel(
        oracle,
        set(discovery.prefixes),
        set(discovery.suffixes),
        fit_radius,
        conserve_probability=False,
    )

    evidence = combined_evidence(oracle)
    tokens, query_positions, padding, counts = pack_evidence(evidence, device)
    transformer = TerminalTransformer().to(device)
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_loss = math.inf
    best_parameters: dict[str, torch.Tensor] | None = None
    final_loss = math.inf
    started = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = transformer(tokens, query_positions, padding)
            loss = -(counts * logits.log_softmax(dim=1)).sum() / counts.sum()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        final_loss = float(loss.detach().cpu())
        if final_loss < best_loss:
            best_loss = final_loss
            best_parameters = {
                name: parameter.detach().clone()
                for name, parameter in transformer.state_dict().items()
            }
        if step % 500 == 0:
            empirical = counts[:, 1] / counts.sum(dim=1)
            train_mae = float(
                (logits.softmax(dim=1)[:, 1] - empirical).abs().mean().detach().cpu()
            )
            print(json.dumps({"step": step, "loss": final_loss, "evidence_mae": train_mae}))

    if best_parameters is None:
        raise RuntimeError("transformer training ran for zero steps")
    transformer.load_state_dict(best_parameters)
    with torch.no_grad():
        empirical = counts[:, 1] / counts.sum(dim=1)
        evidence_mae = float(
            (
                transformer(tokens, query_positions, padding).softmax(dim=1)[:, 1]
                - empirical
            )
            .abs()
            .mean()
            .cpu()
        )

    lengths = (7, 16, 32, 64, 128)
    conserved_scores = {
        str(length): model_metrics(discovery.model, oracle, length, seed)
        for length in lengths
    }
    unconstrained_scores = {
        str(length): model_metrics(unconstrained, oracle, length, seed)
        for length in lengths
    }
    transformer_scores = {
        str(length): transformer_metrics(transformer, oracle, length, device)
        for length in lengths
    }
    long_conserved_mae = max(
        conserved_scores[str(length)]["probability_mae"] for length in lengths[1:]
    )
    long_transformer_mae = min(
        transformer_scores[str(length)]["probability_mae"] for length in lengths[1:]
    )
    return {
        "claim_tested": "a confidence-resolved controlled Hankel model can discover stochastic predictive state",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "world": {
            "state_labels_exposed": False,
            "transition_probabilities_exposed": False,
            "true_rank_exposed": False,
            "resettable": True,
            "hidden_transition_0": [[1.0, 0.0], [0.7, 0.3]],
            "hidden_transition_1": [[0.3, 0.7], [0.0, 1.0]],
        },
        "evidence": {
            "unique_intervention_sequences": len(evidence),
            "terminal_bits": sum(item.trials for _, item in evidence),
            "primitive_actions": sum(
                len(sequence) * item.trials for sequence, item in evidence
            ),
            "maximum_experiment_length": max(len(sequence) for sequence, _ in evidence),
            "confidence_domain_maximum_length": oracle.max_sequence_length,
            "transformer_received_verification_evidence": True,
        },
        "hankel": {
            "discovered_rank": discovery.model.rank,
            "refinements": discovery.refinements,
            "prefix_basis": discovery.prefixes,
            "suffix_basis": discovery.suffixes,
            "singular_values": discovery.model.singular_values,
            "confidence_noise_floor": discovery.model.noise_floor,
            "conservation_rule": "all action operators share one invariant probability direction",
            "accuracy": conserved_scores,
        },
        "unconstrained_hankel_ablation": {
            "accuracy": unconstrained_scores,
        },
        "transformer": {
            "parameters": sum(parameter.numel() for parameter in transformer.parameters()),
            "training_steps": steps,
            "training_seconds": time.perf_counter() - started,
            "final_loss": final_loss,
            "best_evidence_loss": best_loss,
            "evidence_probability_mae": evidence_mae,
            "accuracy": transformer_scores,
        },
        "valid_comparison": evidence_mae <= 0.03,
        "hypothesis_survived": (
            evidence_mae <= 0.03
            and discovery.model.rank == 2
            and long_conserved_mae <= 0.03
            and long_transformer_mae >= long_conserved_mae + 0.1
        ),
        "limitation": "The world is still finite, resettable, exactly controlled, and queried exhaustively through length seven; spectral conditioning and sample cost remain severe.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    print(json.dumps(run(args.steps, args.seed), indent=2))


if __name__ == "__main__":
    main()
