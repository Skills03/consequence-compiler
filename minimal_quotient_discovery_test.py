"""Discover action-distinguishable state from terminal consequences only."""

from __future__ import annotations

import argparse
from itertools import combinations, product
import json
import math
import time

import torch
from torch import nn


ActionSequence = tuple[int, ...]


def words(depth: int) -> list[ActionSequence]:
    return [
        sequence
        for length in range(depth + 1)
        for sequence in product((0, 1), repeat=length)
    ]


class TerminalOracle:
    """Hidden four-state world; only a terminal binary consequence is visible."""

    def __init__(self) -> None:
        self.cache: dict[ActionSequence, int] = {}

    def query(self, actions: ActionSequence) -> int:
        if actions not in self.cache:
            hidden_state = sum(actions) % 4
            self.cache[actions] = int(hidden_state in (0, 1))
        return self.cache[actions]


def predict(
    actions: ActionSequence,
    initial_state: int,
    transitions: tuple[tuple[int, int], ...],
    outputs: tuple[int, ...],
) -> int:
    state = initial_state
    for action in actions:
        state = transitions[state][action]
    return outputs[state]


def discover_quotient(
    oracle: TerminalOracle, verification_horizon: int
) -> tuple[
    int,
    tuple[tuple[int, int], ...],
    tuple[int, ...],
    tuple[dict[str, object], ...],
]:
    """Learn the coarsest machine, refining it only with counterexamples."""
    prefixes: set[ActionSequence] = {()}
    suffixes: set[ActionSequence] = {()}
    refinements: list[dict[str, object]] = []

    def ordered(items: set[ActionSequence]) -> list[ActionSequence]:
        return sorted(items, key=lambda item: (len(item), item))

    def row(prefix: ActionSequence) -> tuple[int, ...]:
        return tuple(oracle.query(prefix + suffix) for suffix in ordered(suffixes))

    def close_and_make_consistent() -> None:
        while True:
            base_rows = {row(prefix) for prefix in prefixes}
            unclosed = next(
                (
                    prefix + (action,)
                    for prefix in ordered(prefixes)
                    for action in (0, 1)
                    if row(prefix + (action,)) not in base_rows
                ),
                None,
            )
            if unclosed is not None:
                prefixes.add(unclosed)
                continue

            new_suffix = None
            for left, right in combinations(ordered(prefixes), 2):
                if row(left) != row(right):
                    continue
                for action in (0, 1):
                    if row(left + (action,)) == row(right + (action,)):
                        continue
                    new_suffix = next(
                        (action,) + suffix
                        for suffix in ordered(suffixes)
                        if oracle.query(left + (action,) + suffix)
                        != oracle.query(right + (action,) + suffix)
                    )
                    break
                if new_suffix is not None:
                    break
            if new_suffix is None:
                return
            suffixes.add(new_suffix)

    def hypothesis() -> tuple[int, tuple[tuple[int, int], ...], tuple[int, ...]]:
        close_and_make_consistent()
        representatives: dict[tuple[int, ...], ActionSequence] = {}
        for prefix in ordered(prefixes):
            representatives.setdefault(row(prefix), prefix)
        state_by_row = {
            signature: index for index, signature in enumerate(representatives)
        }
        transitions = tuple(
            tuple(state_by_row[row(representative + (action,))] for action in (0, 1))
            for representative in representatives.values()
        )
        outputs = tuple(oracle.query(representative) for representative in representatives.values())
        return state_by_row[row(())], transitions, outputs

    for _round in range(verification_horizon + 1):
        initial_state, transitions, outputs = hypothesis()
        counterexample = next(
            (
                sequence
                for sequence in words(verification_horizon)
                if predict(sequence, initial_state, transitions, outputs)
                != oracle.query(sequence)
            ),
            None,
        )
        if counterexample is None:
            return initial_state, transitions, outputs, tuple(refinements)

        refinements.append(
            {
                "states_before": len(transitions),
                "counterexample": "".join(map(str, counterexample)),
                "counterexample_length": len(counterexample),
            }
        )
        prefixes.update(
            counterexample[:length] for length in range(len(counterexample) + 1)
        )

    raise RuntimeError("counterexample refinement did not converge")


def positions(length: int, width: int, device: torch.device) -> torch.Tensor:
    index = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / width)
    )
    result = torch.zeros(length, width, device=device)
    result[:, 0::2] = torch.sin(index * scale)
    result[:, 1::2] = torch.cos(index * scale)
    return result


class TerminalTransformer(nn.Module):
    QUERY = 2
    PAD = 3

    def __init__(self, width: int = 64, layers: int = 4) -> None:
        super().__init__()
        self.width = width
        self.embedding = nn.Embedding(4, width, padding_idx=self.PAD)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output = nn.Linear(width, 2)

    def forward(
        self,
        tokens: torch.Tensor,
        query_positions: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.embedding(tokens) + positions(
            tokens.shape[1], self.width, tokens.device
        )
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)
        query_hidden = hidden[torch.arange(tokens.shape[0], device=tokens.device), query_positions]
        return self.output(query_hidden)


def pack(
    examples: list[tuple[ActionSequence, int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(sequence) for sequence, _ in examples) + 1
    tokens = torch.full(
        (len(examples), width), TerminalTransformer.PAD, dtype=torch.long, device=device
    )
    padding = torch.ones_like(tokens, dtype=torch.bool)
    query_positions = torch.empty(len(examples), dtype=torch.long, device=device)
    labels = torch.empty(len(examples), dtype=torch.long, device=device)
    for row, (sequence, label) in enumerate(examples):
        length = len(sequence)
        if length:
            tokens[row, :length] = torch.tensor(sequence, device=device)
        tokens[row, length] = TerminalTransformer.QUERY
        padding[row, : length + 1] = False
        query_positions[row] = length
        labels[row] = label
    return tokens, query_positions, padding, labels


@torch.no_grad()
def transformer_accuracy(
    model: TerminalTransformer, length: int, device: torch.device, batch: int = 2048
) -> float:
    actions = torch.randint(0, 2, (batch, length), device=device)
    query = torch.full((batch, 1), model.QUERY, device=device)
    tokens = torch.cat((actions, query), dim=1)
    positions_tensor = torch.full((batch,), length, dtype=torch.long, device=device)
    labels = torch.isin(actions.sum(dim=1).remainder(4), torch.tensor((0, 1), device=device)).long()
    return float((model(tokens, positions_tensor).argmax(dim=1) == labels).float().mean().cpu())


def run(steps: int, seed: int) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    oracle = TerminalOracle()
    verification_horizon = 7
    initial_state, transitions, outputs, refinements = discover_quotient(
        oracle, verification_horizon
    )
    examples = sorted(oracle.cache.items(), key=lambda item: (len(item[0]), item[0]))
    packed = pack(examples, device)
    tokens, query_positions, padding, labels = packed

    model = TerminalTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    started = time.perf_counter()
    final_loss = math.inf
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(tokens, query_positions, padding)
            loss = nn.functional.cross_entropy(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        final_loss = float(loss.detach().cpu())
        if step % 500 == 0:
            train_accuracy = float((logits.argmax(dim=1) == labels).float().mean().detach().cpu())
            print(json.dumps({"step": step, "loss": final_loss, "train_accuracy": train_accuracy}))

    lengths = (7, 16, 32, 64, 128)
    transformer_scores = {
        str(length): transformer_accuracy(model, length, device) for length in lengths
    }
    generator = torch.Generator().manual_seed(seed + 1)
    quotient_scores = {}
    for length in lengths:
        test_actions = torch.randint(0, 2, (2048, length), generator=generator)
        correct = 0
        for sequence in test_actions.tolist():
            sequence_tuple = tuple(sequence)
            expected = int(sum(sequence_tuple) % 4 in (0, 1))
            correct += int(
                predict(sequence_tuple, initial_state, transitions, outputs) == expected
            )
        quotient_scores[str(length)] = correct / len(test_actions)

    train_accuracy = float(
        (model(tokens, query_positions, padding).argmax(dim=1) == labels).float().mean().detach().cpu()
    )
    learned_evidence = train_accuracy >= 0.99
    extrapolated = min(transformer_scores[str(length)] for length in lengths[1:]) >= 0.95
    return {
        "claim_tested": "a minimal action-distinguishable state can be discovered from terminal consequences",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "evidence": {
            "state_labels_exposed": False,
            "terminal_observation_bits": len(examples),
            "primitive_actions": sum(len(sequence) for sequence, _ in examples),
            "maximum_experiment_length": max(len(sequence) for sequence, _ in examples),
        },
        "quotient": {
            "discovered_states": len(transitions),
            "refinements": refinements,
            "transitions": transitions,
            "outputs": outputs,
            "accuracy": quotient_scores,
        },
        "transformer": {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "training_steps": steps,
            "training_seconds": time.perf_counter() - started,
            "final_loss": final_loss,
            "evidence_accuracy": train_accuracy,
            "accuracy": transformer_scores,
        },
        "valid_comparison": learned_evidence,
        "transformer_extrapolated": extrapolated,
        "hypothesis_survived": learned_evidence and not extrapolated,
        "limitation": "The world is deterministic, finite, resettable, and exhaustively probed through length seven; this does not establish scalable discovery in noisy text or continuous worlds.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    print(json.dumps(run(args.steps, args.seed), indent=2))


if __name__ == "__main__":
    main()
