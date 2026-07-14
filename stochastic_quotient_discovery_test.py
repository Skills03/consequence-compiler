"""Discover action-distinguishable state from noisy terminal consequences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import math
import time

import torch
from torch import nn

from minimal_quotient_discovery_test import ActionSequence, TerminalTransformer, words


@dataclass
class BernoulliEvidence:
    successes: int = 0
    trials: int = 0

    @property
    def mean(self) -> float:
        if not self.trials:
            raise RuntimeError("an unsampled intervention has no estimate")
        return self.successes / self.trials


class StochasticTerminalOracle:
    """Resettable hidden world exposing one noisy terminal bit per trial."""

    def __init__(
        self,
        probabilities: tuple[float, float, float, float] = (0.8, 0.8, 0.2, 0.2),
        *,
        confidence: float = 0.99,
        max_sequence_length: int = 15,
        seed: int = 17,
    ) -> None:
        self.probabilities = probabilities
        self.delta = 1.0 - confidence
        self.max_words = 2 ** (max_sequence_length + 1) - 1
        self.generator = torch.Generator().manual_seed(seed)
        self.cache: dict[ActionSequence, BernoulliEvidence] = {}

    def true_probability(self, actions: ActionSequence) -> float:
        return self.probabilities[sum(actions) % 4]

    def sample(self, actions: ActionSequence, trials: int) -> BernoulliEvidence:
        evidence = self.cache.setdefault(actions, BernoulliEvidence())
        additional = trials - evidence.trials
        if additional > 0:
            probability = self.true_probability(actions)
            draws = torch.rand(additional, generator=self.generator)
            evidence.successes += int((draws < probability).sum())
            evidence.trials += additional
        return evidence

    def radius(self, trials: int) -> float:
        """Anytime Hoeffding radius, union-bounded over all intervention words."""
        if trials <= 0:
            return math.inf
        numerator = math.pi**2 * self.max_words * trials**2
        return math.sqrt(math.log(numerator / (3.0 * self.delta)) / (2.0 * trials))

    def distinguishable(
        self,
        left: ActionSequence,
        right: ActionSequence,
        epsilon: float,
        *,
        max_trials: int = 131_072,
    ) -> bool:
        """Return whether |P(left)-P(right)| > epsilon with confidence."""
        if left == right:
            return False

        target = 32
        existing = max(
            self.cache.get(left, BernoulliEvidence()).trials,
            self.cache.get(right, BernoulliEvidence()).trials,
        )
        while target < existing:
            target *= 2

        while target <= max_trials:
            left_evidence = self.sample(left, target)
            right_evidence = self.sample(right, target)
            uncertainty = self.radius(left_evidence.trials) + self.radius(
                right_evidence.trials
            )
            difference = abs(left_evidence.mean - right_evidence.mean)
            if difference - uncertainty > epsilon:
                return True
            if difference + uncertainty <= epsilon:
                return False
            target *= 2

        raise RuntimeError(
            f"interventions {left!r} and {right!r} lie inside the epsilon margin"
        )

    def estimate(self, actions: ActionSequence, target_radius: float) -> float:
        trials = 32
        while self.radius(trials) > target_radius:
            trials *= 2
        return self.sample(actions, trials).mean


@dataclass(frozen=True)
class StochasticQuotient:
    initial_state: int
    transitions: tuple[tuple[int, int], ...]
    outputs: tuple[float, ...]
    representatives: tuple[ActionSequence, ...]
    refinements: tuple[dict[str, object], ...]

    def predict(self, actions: ActionSequence) -> float:
        state = self.initial_state
        for action in actions:
            state = self.transitions[state][action]
        return self.outputs[state]


def discover_epsilon_quotient(
    oracle: StochasticTerminalOracle,
    verification_horizon: int,
    epsilon: float,
) -> StochasticQuotient:
    """Grow the coarsest confidence-certified epsilon quotient."""
    prefixes: set[ActionSequence] = {()}
    suffixes: set[ActionSequence] = {()}
    refinements: list[dict[str, object]] = []

    def ordered(items: set[ActionSequence]) -> list[ActionSequence]:
        return sorted(items, key=lambda item: (len(item), item))

    def same_row(left: ActionSequence, right: ActionSequence) -> bool:
        return all(
            not oracle.distinguishable(left + suffix, right + suffix, epsilon)
            for suffix in ordered(suffixes)
        )

    def representatives() -> list[ActionSequence]:
        result: list[ActionSequence] = []
        for prefix in ordered(prefixes):
            matches = [item for item in result if same_row(prefix, item)]
            if len(matches) > 1:
                raise RuntimeError("epsilon relation is not transitive at this resolution")
            if not matches:
                result.append(prefix)
        return result

    def state_for(sequence: ActionSequence, states: list[ActionSequence]) -> int:
        matches = [index for index, state in enumerate(states) if same_row(sequence, state)]
        if len(matches) != 1:
            raise RuntimeError("observation table is not closed or has an epsilon ambiguity")
        return matches[0]

    def close_and_make_consistent() -> None:
        while True:
            states = representatives()
            unclosed = next(
                (
                    prefix + (action,)
                    for prefix in ordered(prefixes)
                    for action in (0, 1)
                    if not any(
                        same_row(prefix + (action,), state) for state in states
                    )
                ),
                None,
            )
            if unclosed is not None:
                prefixes.add(unclosed)
                continue

            new_suffix = None
            for left, right in combinations(ordered(prefixes), 2):
                if not same_row(left, right):
                    continue
                for action in (0, 1):
                    if same_row(left + (action,), right + (action,)):
                        continue
                    new_suffix = next(
                        (action,) + suffix
                        for suffix in ordered(suffixes)
                        if oracle.distinguishable(
                            left + (action,) + suffix,
                            right + (action,) + suffix,
                            epsilon,
                        )
                    )
                    break
                if new_suffix is not None:
                    break
            if new_suffix is None:
                return
            suffixes.add(new_suffix)

    def hypothesis() -> StochasticQuotient:
        close_and_make_consistent()
        states = representatives()
        transitions = tuple(
            tuple(state_for(state + (action,), states) for action in (0, 1))
            for state in states
        )
        outputs = tuple(
            oracle.estimate(state, target_radius=epsilon / 4.0) for state in states
        )
        return StochasticQuotient(
            initial_state=state_for((), states),
            transitions=transitions,
            outputs=outputs,
            representatives=tuple(states),
            refinements=tuple(refinements),
        )

    for _round in range(verification_horizon + 1):
        model = hypothesis()
        counterexample = next(
            (
                sequence
                for sequence in words(verification_horizon)
                if oracle.distinguishable(
                    sequence,
                    model.representatives[
                        _predicted_state(sequence, model.initial_state, model.transitions)
                    ],
                    epsilon,
                )
            ),
            None,
        )
        if counterexample is None:
            return model

        refinements.append(
            {
                "states_before": len(model.transitions),
                "counterexample": "".join(map(str, counterexample)),
                "counterexample_length": len(counterexample),
            }
        )
        prefixes.update(
            counterexample[:length] for length in range(len(counterexample) + 1)
        )

    raise RuntimeError("counterexample refinement did not converge")


def _predicted_state(
    actions: ActionSequence,
    initial_state: int,
    transitions: tuple[tuple[int, int], ...],
) -> int:
    state = initial_state
    for action in actions:
        state = transitions[state][action]
    return state


def pack_evidence(
    evidence: list[tuple[ActionSequence, BernoulliEvidence]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(sequence) for sequence, _ in evidence) + 1
    tokens = torch.full(
        (len(evidence), width),
        TerminalTransformer.PAD,
        dtype=torch.long,
        device=device,
    )
    padding = torch.ones_like(tokens, dtype=torch.bool)
    query_positions = torch.empty(len(evidence), dtype=torch.long, device=device)
    counts = torch.empty((len(evidence), 2), dtype=torch.float32, device=device)
    for row, (sequence, observation) in enumerate(evidence):
        length = len(sequence)
        if length:
            tokens[row, :length] = torch.tensor(sequence, device=device)
        tokens[row, length] = TerminalTransformer.QUERY
        padding[row, : length + 1] = False
        query_positions[row] = length
        counts[row] = torch.tensor(
            (observation.trials - observation.successes, observation.successes),
            device=device,
        )
    return tokens, query_positions, padding, counts


@torch.no_grad()
def transformer_metrics(
    model: TerminalTransformer,
    length: int,
    probabilities: tuple[float, float, float, float],
    device: torch.device,
    batch: int = 2048,
) -> dict[str, float]:
    actions = torch.randint(0, 2, (batch, length), device=device)
    query = torch.full((batch, 1), model.QUERY, device=device)
    tokens = torch.cat((actions, query), dim=1)
    positions = torch.full((batch,), length, dtype=torch.long, device=device)
    predicted = model(tokens, positions).softmax(dim=1)[:, 1]
    probability_table = torch.tensor(probabilities, device=device)
    expected = probability_table[actions.sum(dim=1).remainder(4)]
    return {
        "probability_mae": float((predicted - expected).abs().mean().cpu()),
        "decision_accuracy": float(
            ((predicted >= 0.5) == (expected >= 0.5)).float().mean().cpu()
        ),
    }


def quotient_metrics(
    model: StochasticQuotient,
    oracle: StochasticTerminalOracle,
    length: int,
    seed: int,
    batch: int = 2048,
) -> dict[str, float]:
    generator = torch.Generator().manual_seed(seed + length)
    actions = torch.randint(0, 2, (batch, length), generator=generator)
    errors = []
    correct = 0
    for raw_sequence in actions.tolist():
        sequence = tuple(raw_sequence)
        predicted = model.predict(sequence)
        expected = oracle.true_probability(sequence)
        errors.append(abs(predicted - expected))
        correct += int((predicted >= 0.5) == (expected >= 0.5))
    return {
        "probability_mae": sum(errors) / len(errors),
        "decision_accuracy": correct / len(errors),
    }


def run(steps: int, seed: int) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    verification_horizon = 7
    epsilon = 0.2
    confidence = 0.99
    oracle = StochasticTerminalOracle(
        confidence=confidence,
        max_sequence_length=2 * verification_horizon + 1,
        seed=seed,
    )
    quotient = discover_epsilon_quotient(oracle, verification_horizon, epsilon)
    evidence = sorted(oracle.cache.items(), key=lambda item: (len(item[0]), item[0]))
    tokens, query_positions, padding, counts = pack_evidence(evidence, device)

    transformer = TerminalTransformer().to(device)
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    started = time.perf_counter()
    final_loss = math.inf
    best_loss = math.inf
    best_parameters: dict[str, torch.Tensor] | None = None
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
        evidence_probabilities = counts[:, 1] / counts.sum(dim=1)
        evidence_mae = float(
            (
                transformer(tokens, query_positions, padding).softmax(dim=1)[:, 1]
                - evidence_probabilities
            )
            .abs()
            .mean()
            .cpu()
        )

    lengths = (7, 16, 32, 64, 128)
    quotient_scores = {
        str(length): quotient_metrics(quotient, oracle, length, seed)
        for length in lengths
    }
    transformer_scores = {
        str(length): transformer_metrics(
            transformer, length, oracle.probabilities, device
        )
        for length in lengths
    }
    long_quotient_mae = max(
        quotient_scores[str(length)]["probability_mae"] for length in lengths[1:]
    )
    long_transformer_mae = min(
        transformer_scores[str(length)]["probability_mae"] for length in lengths[1:]
    )
    learned_evidence = evidence_mae <= 0.03
    return {
        "claim_tested": "confidence-bounded interventions can discover minimal predictive state from noisy terminal bits",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "statistical_rule": {
            "equivalence": "histories merge unless an action suffix certifies a probability difference > epsilon",
            "epsilon": epsilon,
            "simultaneous_confidence": confidence,
            "bound": "anytime Hoeffding plus a union bound over intervention words",
        },
        "evidence": {
            "state_labels_exposed": False,
            "true_probabilities_exposed": False,
            "unique_intervention_sequences": len(evidence),
            "terminal_bits": sum(item.trials for _, item in evidence),
            "primitive_actions": sum(
                len(sequence) * item.trials for sequence, item in evidence
            ),
            "maximum_experiment_length": max(len(sequence) for sequence, _ in evidence),
        },
        "quotient": {
            "discovered_states": len(quotient.transitions),
            "refinements": quotient.refinements,
            "transitions": quotient.transitions,
            "estimated_outputs": quotient.outputs,
            "accuracy": quotient_scores,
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
        "valid_comparison": learned_evidence,
        "hypothesis_survived": (
            learned_evidence
            and long_quotient_mae <= 0.05
            and long_transformer_mae >= long_quotient_mae + 0.1
        ),
        "limitation": "Noise is iid Bernoulli and the hidden dynamics are deterministic, finite, resettable, and exhaustively probed through length seven.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    print(json.dumps(run(args.steps, args.seed), indent=2))


if __name__ == "__main__":
    main()
