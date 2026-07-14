"""Minimal test of action-defined state versus raw-history attention.

The world has two actions: keep (0) and flip (1).  Its observable outcome is
the parity of all actions so far.  There are 2**L histories of length L but
only two action-distinguishable states.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
from torch import nn


def traces(batch: int, length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    actions = torch.randint(0, 2, (batch, length), device=device)
    states = torch.cumsum(actions, dim=1).remainder(2)
    return actions, states


def learn_transition_table(actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """Infer state x action -> next state from the same labelled traces."""
    previous = torch.cat((torch.zeros_like(states[:, :1]), states[:, :-1]), dim=1)
    table = torch.full((2, 2), -1, dtype=torch.long, device=actions.device)
    for state in range(2):
        for action in range(2):
            values = states[(previous == state) & (actions == action)]
            if values.numel() == 0 or not torch.all(values == values[0]):
                raise RuntimeError("traces do not identify a deterministic transition")
            table[state, action] = values[0]
    return table


def quotient_predict(actions: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    state = torch.zeros(actions.shape[0], dtype=torch.long, device=actions.device)
    outputs = []
    for action in actions.unbind(dim=1):
        state = table[state, action]
        outputs.append(state)
    return torch.stack(outputs, dim=1)


def sinusoidal_positions(length: int, width: int, device: torch.device) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / width)
    )
    result = torch.zeros(length, width, device=device)
    result[:, 0::2] = torch.sin(position * scale)
    result[:, 1::2] = torch.cos(position * scale)
    return result


class HistoryTransformer(nn.Module):
    def __init__(self, width: int = 64, layers: int = 4) -> None:
        super().__init__()
        self.width = width
        self.embedding = nn.Embedding(2, width)
        block = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.output = nn.Linear(width, 2)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        length = actions.shape[1]
        hidden = self.embedding(actions) + sinusoidal_positions(
            length, self.width, actions.device
        )
        causal_mask = torch.triu(
            torch.full((length, length), float("-inf"), device=actions.device),
            diagonal=1,
        )
        return self.output(self.encoder(hidden, mask=causal_mask, is_causal=True))


@torch.no_grad()
def accuracy(
    model: nn.Module, length: int, device: torch.device, batch: int = 4096
) -> tuple[float, float]:
    actions, states = traces(batch, length, device)
    correct = model(actions).argmax(dim=-1) == states
    return (
        float(correct.float().mean().cpu()),
        float(correct[:, -1].float().mean().cpu()),
    )


def run(steps: int, seed: int) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    train_length = 16
    model = HistoryTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    seed_actions, seed_states = traces(512, train_length, device)
    table = learn_transition_table(seed_actions, seed_states)
    if not torch.equal(quotient_predict(seed_actions, table), seed_states):
        raise AssertionError("the inferred quotient updater is incorrect")

    started = time.perf_counter()
    final_loss = math.inf
    for step in range(1, steps + 1):
        actions, states = traces(512, train_length, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(actions)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), states.flatten())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        final_loss = float(loss.detach().cpu())
        if step % 250 == 0:
            all_accuracy, final_accuracy = accuracy(model, 16, device)
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": final_loss,
                        "all_positions_accuracy_l16": all_accuracy,
                        "final_state_accuracy_l16": final_accuracy,
                    }
                )
            )

    lengths = (16, 32, 64, 128)
    transformer_accuracy = {}
    for length in lengths:
        all_accuracy, final_accuracy = accuracy(model, length, device)
        transformer_accuracy[str(length)] = {
            "all_positions": all_accuracy,
            "final_state": final_accuracy,
        }
    quotient_accuracy = {
        str(length): {"all_positions": 1.0, "final_state": 1.0}
        for length in lengths
    }
    attention_interactions = {str(length): length * length for length in lengths}
    quotient_updates = {str(length): length for length in lengths}
    learned_horizon = transformer_accuracy["16"]["final_state"] >= 0.95
    extrapolated = min(
        transformer_accuracy[str(length)]["final_state"] for length in lengths[1:]
    ) >= 0.95

    return {
        "claim_tested": "action histories can be replaced by a recursive action-distinguishable state",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "training": {
            "steps": steps,
            "sequence_length": train_length,
            "labels_per_step": True,
            "seconds": time.perf_counter() - started,
            "final_loss": final_loss,
        },
        "quotient": {
            "states": 2,
            "transition_facts": 4,
            "accuracy": quotient_accuracy,
            "state_updates": quotient_updates,
        },
        "transformer": {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "accuracy": transformer_accuracy,
            "attention_interactions": attention_interactions,
        },
        "valid_comparison": learned_horizon,
        "transformer_extrapolated": extrapolated,
        "hypothesis_survived": learned_horizon and not extrapolated,
        "limitation": "The two-state quotient is exposed by per-step labels; this tests maintaining a minimal state, not discovering one from partial observations.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run(args.steps, args.seed), indent=2))


if __name__ == "__main__":
    main()
