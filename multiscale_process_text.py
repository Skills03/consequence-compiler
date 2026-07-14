"""Positive multiscale predictive process for raw byte text."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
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


class MultiscaleProcessLM(nn.Module):
    """A stochastic tree process with logarithmic causal depth."""

    def __init__(
        self, states: int = 27, vocabulary: int = BYTE_VOCABULARY
    ) -> None:
        super().__init__()
        if states < 2 or vocabulary < 2:
            raise ValueError("states and vocabulary must be at least two")
        self.states = states
        self.vocabulary = vocabulary
        self.leaf_logits = nn.Parameter(torch.randn(vocabulary, states) * 0.02)
        merge = torch.randn(states, states, states) * 0.01
        merge += 3.0 * torch.eye(states)[:, None, :]
        self.merge_logits = nn.Parameter(merge)
        self.measurement_logits = nn.Parameter(
            torch.randn(states, vocabulary) * 0.02
        )

    @property
    def leaves(self) -> Tensor:
        return self.leaf_logits.softmax(dim=1)

    @property
    def merge_tensor(self) -> Tensor:
        return self.merge_logits.softmax(dim=0)

    @property
    def measurement(self) -> Tensor:
        return self.measurement_logits.softmax(dim=1)

    @staticmethod
    def merge_states(left: Tensor, right: Tensor, merge: Tensor) -> Tensor:
        return torch.einsum("kij,bi,bj->bk", merge, left, right)

    def _push(
        self,
        stack: list[Tensor | None],
        state: Tensor,
        merge: Tensor,
    ) -> None:
        level = 0
        while level < len(stack) and stack[level] is not None:
            state = self.merge_states(stack[level], state, merge)
            stack[level] = None
            level += 1
        if level == len(stack):
            stack.append(state)
        else:
            stack[level] = state

    def _fold(self, stack: list[Tensor | None], merge: Tensor) -> Tensor:
        state: Tensor | None = None
        for block in reversed(stack):
            if block is None:
                continue
            state = block if state is None else self.merge_states(state, block, merge)
        if state is None:
            raise ValueError("cannot fold an empty causal stack")
        return state

    def distribution(
        self, state: Tensor, measurement: Tensor | None = None
    ) -> Tensor:
        measurement = self.measurement if measurement is None else measurement
        probabilities = state @ measurement
        return probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("tokens must have shape [batch, length >= 2]")
        leaves = self.leaves
        merge = self.merge_tensor
        measurement = self.measurement
        stack: list[Tensor | None] = []
        self._push(stack, leaves[tokens[:, 0]], merge)
        total = leaves.new_zeros(())
        for index in range(1, tokens.shape[1]):
            state = self._fold(stack, merge)
            probability = self.distribution(state, measurement).gather(
                1, tokens[:, index, None]
            )
            total = total - probability.clamp_min(1e-12).log().sum()
            self._push(stack, leaves[tokens[:, index]], merge)
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))

    def predict(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, length >= 1]")
        leaves = self.leaves
        merge = self.merge_tensor
        stack: list[Tensor | None] = []
        for index in range(context.shape[1]):
            self._push(stack, leaves[context[:, index]], merge)
        return self.distribution(self._fold(stack, merge))

    @staticmethod
    def maximum_stack_blocks(context_length: int) -> int:
        if context_length < 1:
            raise ValueError("context length must be positive")
        return context_length.bit_length()

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        leaf_residual = float((self.leaves.sum(1) - 1.0).abs().max())
        merge_residual = float((self.merge_tensor.sum(0) - 1.0).abs().max())
        measurement_residual = float(
            (self.measurement.sum(1) - 1.0).abs().max()
        )
        minimum = min(
            float(self.leaves.min()),
            float(self.merge_tensor.min()),
            float(self.measurement.min()),
        )
        return {
            "leaf_normalization_residual": leaf_residual,
            "merge_normalization_residual": merge_residual,
            "measurement_completeness_residual": measurement_residual,
            "minimum_probability": minimum,
            "valid": (
                leaf_residual < 1e-6
                and merge_residual < 1e-6
                and measurement_residual < 1e-6
                and minimum >= 0.0
            ),
        }


@dataclass(frozen=True)
class MultiscaleExperimentConfig:
    seed: int = 31415
    steps: int = 300
    batch_size: int = 32
    sequence_length: int = 64
    checkpoint_validation_windows: int = 128
    formal_validation_windows: int = 1024
    evaluation_batch_size: int = 16
    evaluation_interval: int = 50
    learning_rate: float = 3e-3
    states: int = 27
    dataset: str = "wikitext-2-raw-v1"


def _load_control(
    model: nn.Module, checkpoint: Path, device: torch.device
) -> nn.Module:
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def run_development(
    config: MultiscaleExperimentConfig,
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
    model = MultiscaleProcessLM(config.states)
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
            "state_geometry": "probability_simplex",
            "action_geometry": "shared_stochastic_dyadic_composition",
            "persistent_state_bytes_per_stream_at_training_length": (
                model.maximum_stack_blocks(config.sequence_length)
                * config.states
                * 4
            ),
            "state_growth_with_context": "logarithmic",
        }
    )

    formal_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.formal_validation_windows,
    ).long()
    candidates = {
        "multiscale_process": model,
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
    candidate_score = scores["multiscale_process"]
    return {
        "experiment": "multiscale-process-raw-text-development-v1",
        "hypothesis": "positive dyadic composition preserves predictive action across scale",
        "config": asdict(config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "fit": training,
        "formal_validation_bits_per_byte": scores,
        "validation_gate": {
            "beats_gru": candidate_score < scores["gru"],
            "beats_transformer": candidate_score < scores["transformer"],
            "sealed_test_earned": candidate_score
            < min(scores["gru"], scores["transformer"]),
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = MultiscaleExperimentConfig()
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
    parser.add_argument("--states", type=int, default=defaults.states)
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
        MultiscaleExperimentConfig(**arguments),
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


__all__ = [
    "MultiscaleExperimentConfig",
    "MultiscaleProcessLM",
    "run_development",
]
