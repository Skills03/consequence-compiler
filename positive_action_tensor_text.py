"""Positive action tensor fitted directly under predictive log loss."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
import torch
from torch import Tensor, nn

from geometric_instrument_text import (
    BYTE_VOCABULARY,
    GRUByteLM,
    TransformerByteLM,
    load_wikitext,
)
from spectral_tensor_text import SpectralConfig, evaluate_bits, training_windows


class PositiveActionTensorLM(nn.Module):
    """A positive finite-horizon process: initialize, act, then measure."""

    def __init__(self, initial: Tensor, action: Tensor, measurement: Tensor) -> None:
        super().__init__()
        if initial.ndim != 2 or action.ndim != 3 or measurement.ndim != 2:
            raise ValueError("factors must have ranks two, three, and two")
        if initial.shape[1] != action.shape[0]:
            raise ValueError("initial and action ranks must match")
        if action.shape[2] != measurement.shape[0]:
            raise ValueError("action and measurement ranks must match")
        if initial.shape[0] != action.shape[1] or action.shape[1] != measurement.shape[1]:
            raise ValueError("all physical vocabulary dimensions must match")
        if min(float(initial.min()), float(action.min()), float(measurement.min())) <= 0.0:
            raise ValueError("all process factors must be strictly positive")
        self.vocabulary = initial.shape[0]
        self.register_buffer("initial", initial.detach().float().clone())
        self.register_buffer("action", action.detach().float().clone())
        self.register_buffer("measurement", measurement.detach().float().clone())

    @property
    def stored_scalars(self) -> int:
        return self.initial.numel() + self.action.numel() + self.measurement.numel()

    def first_distribution(self, symbol: Tensor) -> Tensor:
        states = torch.einsum("ba,ayq->byq", self.initial[symbol], self.action)
        evidence = states @ self.measurement.sum(dim=1)
        return evidence / evidence.sum(dim=1, keepdim=True).clamp_min(1e-30)

    def distribution(self, previous: Tensor, current: Tensor) -> Tensor:
        actions = self.action[:, current, :].permute(1, 0, 2)
        state = torch.bmm(self.initial[previous, None, :], actions).squeeze(1)
        scores = state @ self.measurement
        return scores / scores.sum(dim=1, keepdim=True).clamp_min(1e-30)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 3:
            raise ValueError("tokens must have shape [batch, length >= 3]")
        first = self.first_distribution(tokens[:, 0]).gather(1, tokens[:, 1, None])
        later = self.distribution(
            tokens[:, :-2].flatten(), tokens[:, 1:-1].flatten()
        ).gather(1, tokens[:, 2:].flatten()[:, None])
        total = -first.clamp_min(1e-30).log().sum() - later.clamp_min(1e-30).log().sum()
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        symbols = torch.arange(self.vocabulary, device=self.initial.device)
        first_residual = float(
            (self.first_distribution(symbols).sum(1) - 1.0).abs().max()
        )
        previous = symbols.repeat_interleave(self.vocabulary)
        current = symbols.repeat(self.vocabulary)
        later_residual = 0.0
        for offset in range(0, previous.numel(), 4096):
            probabilities = self.distribution(
                previous[offset : offset + 4096], current[offset : offset + 4096]
            )
            later_residual = max(
                later_residual,
                float((probabilities.sum(1) - 1.0).abs().max()),
            )
        minimum = min(
            float(self.initial.min()),
            float(self.action.min()),
            float(self.measurement.min()),
        )
        return {
            "first_distribution_residual": first_residual,
            "later_distribution_residual": later_residual,
            "minimum_factor": minimum,
            "valid": (
                first_residual < 1e-6
                and later_residual < 1e-6
                and minimum > 0.0
            ),
        }


@dataclass(frozen=True)
class PositiveActionConfig:
    seed: int = 31415
    training_steps: int = 300
    training_batch_size: int = 32
    sequence_length: int = 64
    first_rank: int = 5
    second_rank: int = 21
    first_nmf_iterations: int = 800
    second_nmf_iterations: int = 1000
    nmf_tolerance: float = 1e-5
    refinement_steps: int = 500
    refinement_learning_rate: float = 0.03
    gauge_interval: int = 100
    validation_windows: int = 1024
    evaluation_batch_size: int = 16
    dataset: str = "wikitext-2-raw-v1"


def _context_counts(
    windows: Tensor, vocabulary: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = windows.reshape(-1, windows.shape[-1]).cpu().numpy().astype(np.int64)
    codes = (values[:, :-2] * vocabulary + values[:, 1:-1]).reshape(-1)
    targets = values[:, 2:].reshape(-1)
    contexts, inverse = np.unique(codes, return_inverse=True)
    counts = np.zeros((contexts.size, vocabulary), dtype=np.float64)
    np.add.at(counts, (inverse, targets), 1.0)
    first_counts = np.zeros((vocabulary, vocabulary), dtype=np.float64)
    np.add.at(first_counts, (values[:, 0], values[:, 1]), 1.0)
    return contexts, counts, first_counts


def _positive_nmf(
    values: np.ndarray,
    rank: int,
    *,
    iterations: int,
    tolerance: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        factorizer = NMF(
            n_components=rank,
            init="nndsvda",
            solver="mu",
            beta_loss="kullback-leibler",
            max_iter=iterations,
            tol=tolerance,
            random_state=seed,
        )
        left = factorizer.fit_transform(values)
    return left, factorizer.components_, factorizer.n_iter_


def _log_parameter(values: np.ndarray, device: torch.device) -> nn.Parameter:
    logs = np.log(np.maximum(values, 1e-12))
    return nn.Parameter(torch.tensor(logs, dtype=torch.float32, device=device))


def _refine_factors(
    initial: np.ndarray,
    action: np.ndarray,
    measurement: np.ndarray,
    contexts: np.ndarray,
    counts: np.ndarray,
    first_counts: np.ndarray,
    *,
    config: PositiveActionConfig,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, float]:
    vocabulary = initial.shape[0]
    initial = initial / np.maximum(initial.sum(1, keepdims=True), 1e-30)
    measurement_scale = np.maximum(measurement.sum(1), 1e-30)
    measurement = measurement / measurement_scale[:, None]
    action = action * measurement_scale[None, None, :]
    action = action / max(float(action.mean()), 1e-30)

    initial_log = _log_parameter(initial, device)
    action_log = _log_parameter(action, device)
    measurement_log = _log_parameter(measurement, device)
    optimizer = torch.optim.Adam(
        (initial_log, action_log, measurement_log),
        lr=config.refinement_learning_rate,
    )

    context_initial = torch.tensor(contexts // vocabulary, device=device)
    context_action = torch.tensor(contexts % vocabulary, device=device)
    row, column = np.nonzero(counts)
    total_targets = first_counts.sum() + counts.sum()
    later_weight = torch.tensor(
        counts[row, column] / total_targets, dtype=torch.float32, device=device
    )
    row = torch.tensor(row, device=device)
    column = torch.tensor(column, device=device)
    first_x, first_y = np.nonzero(first_counts)
    first_weight = torch.tensor(
        first_counts[first_x, first_y] / total_targets,
        dtype=torch.float32,
        device=device,
    )
    first_x = torch.tensor(first_x, device=device)
    first_y = torch.tensor(first_y, device=device)

    final_loss = math.inf
    for step in range(config.refinement_steps + 1):
        left = initial_log.exp()
        middle = action_log.exp()
        right = measurement_log.exp()
        measurement_sum = right.sum(1)
        states = torch.einsum(
            "na,anb->nb", left[context_initial], middle[:, context_action, :]
        )
        observed = (states[row] * right[:, column].T).sum(1)
        evidence = states @ measurement_sum
        later_loss = (
            later_weight
            * (
                evidence[row].clamp_min(1e-30).log()
                - observed.clamp_min(1e-30).log()
            )
        ).sum()
        all_states = torch.einsum("xa,ayb->xyb", left, middle)
        first_evidence = all_states @ measurement_sum
        first_loss = (
            first_weight
            * (
                first_evidence.sum(1)[first_x].clamp_min(1e-30).log()
                - first_evidence[first_x, first_y].clamp_min(1e-30).log()
            )
        ).sum()
        loss = later_loss + first_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite refinement objective at step {step}")
        final_loss = float(loss)
        if step == config.refinement_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_((initial_log, action_log, measurement_log), 10.0)
        optimizer.step()
        if config.gauge_interval > 0 and (step + 1) % config.gauge_interval == 0:
            with torch.no_grad():
                initial_log.sub_(torch.logsumexp(initial_log, 1, keepdim=True))
                scale = torch.logsumexp(measurement_log, 1)
                measurement_log.sub_(scale[:, None])
                action_log.add_(scale[None, None, :])
                action_log.sub_(action_log.mean())

    return (
        initial_log.exp().detach().cpu(),
        action_log.exp().detach().cpu(),
        measurement_log.exp().detach().cpu(),
        final_loss,
    )


def fit_positive_action_tensor(
    windows: Tensor,
    *,
    vocabulary: int,
    config: PositiveActionConfig,
    device: torch.device,
) -> tuple[PositiveActionTensorLM, dict[str, object]]:
    if not 1 <= config.first_rank <= vocabulary:
        raise ValueError("first rank must fit the vocabulary")
    if not 1 <= config.second_rank <= vocabulary:
        raise ValueError("second rank must fit the vocabulary")
    contexts, counts, first_counts = _context_counts(windows, vocabulary)
    context_factor, measurement, first_iterations = _positive_nmf(
        counts,
        config.second_rank,
        iterations=config.first_nmf_iterations,
        tolerance=config.nmf_tolerance,
        seed=config.seed,
    )
    context_tensor = np.zeros(
        (vocabulary, vocabulary, config.second_rank), dtype=np.float64
    )
    context_tensor[contexts // vocabulary, contexts % vocabulary] = context_factor
    initial, flattened_action, second_iterations = _positive_nmf(
        context_tensor.reshape(vocabulary, -1),
        config.first_rank,
        iterations=config.second_nmf_iterations,
        tolerance=config.nmf_tolerance / 10.0,
        seed=config.seed + 1,
    )
    action = flattened_action.reshape(
        config.first_rank, vocabulary, config.second_rank
    )
    initial, action, measurement, objective = _refine_factors(
        initial,
        action,
        measurement,
        contexts,
        counts,
        first_counts,
        config=config,
        device=device,
    )
    model = PositiveActionTensorLM(initial, action, measurement)
    return model, {
        "method": "two_kl_nmf_then_conditional_kl_refinement",
        "first_nmf_iterations_completed": first_iterations,
        "second_nmf_iterations_completed": second_iterations,
        "refinement_steps": config.refinement_steps,
        "final_training_nats_per_prediction": objective,
        "observed_contexts": int(contexts.size),
        "observed_triples": int(counts.sum()),
        "gradient_refinement_of_factors": config.refinement_steps > 0,
    }


def _load_control(
    model: nn.Module, checkpoint: Path, device: torch.device
) -> nn.Module:
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def run_validation(
    config: PositiveActionConfig,
    *,
    checkpoint: Path,
    gru_checkpoint: Path,
    transformer_checkpoint: Path,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    sampling = SpectralConfig(
        seed=config.seed,
        training_steps=config.training_steps,
        training_batch_size=config.training_batch_size,
        sequence_length=config.sequence_length,
        dataset=config.dataset,
    )
    windows = training_windows(data["train"], sampling)
    started = time.perf_counter()
    model, fit = fit_positive_action_tensor(
        windows,
        vocabulary=BYTE_VOCABULARY,
        config=config,
        device=device,
    )
    fit["seconds"] = time.perf_counter() - started
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.validation_windows,
    ).long()
    candidates = {
        "positive_action_tensor": model.to(device),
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
            starts,
            config.sequence_length,
            config.evaluation_batch_size,
            device,
        )
        for name, candidate in candidates.items()
    }
    candidate_score = scores["positive_action_tensor"]
    return {
        "experiment": "positive-action-tensor-raw-text-validation-v1",
        "config": asdict(config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "fit": fit,
        "model": {
            "stored_scalars": model.stored_scalars,
            "persistent_context_bytes": 2,
            "checkpoint": str(checkpoint),
            "certificate": model.certificate(),
        },
        "validation_bits_per_byte": scores,
        "validation_gate": {
            "beats_gru": candidate_score < scores["gru"],
            "beats_transformer": candidate_score < scores["transformer"],
            "beats_both_by_one_percent": candidate_score
            <= 0.99 * min(scores["gru"], scores["transformer"]),
            "sealed_test_earned": False,
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = PositiveActionConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--training-steps", type=int, default=defaults.training_steps)
    parser.add_argument(
        "--training-batch-size", type=int, default=defaults.training_batch_size
    )
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length)
    parser.add_argument("--first-rank", type=int, default=defaults.first_rank)
    parser.add_argument("--second-rank", type=int, default=defaults.second_rank)
    parser.add_argument(
        "--first-nmf-iterations", type=int, default=defaults.first_nmf_iterations
    )
    parser.add_argument(
        "--second-nmf-iterations", type=int, default=defaults.second_nmf_iterations
    )
    parser.add_argument("--nmf-tolerance", type=float, default=defaults.nmf_tolerance)
    parser.add_argument("--refinement-steps", type=int, default=defaults.refinement_steps)
    parser.add_argument(
        "--refinement-learning-rate",
        type=float,
        default=defaults.refinement_learning_rate,
    )
    parser.add_argument("--gauge-interval", type=int, default=defaults.gauge_interval)
    parser.add_argument("--validation-windows", type=int, default=defaults.validation_windows)
    parser.add_argument(
        "--evaluation-batch-size", type=int, default=defaults.evaluation_batch_size
    )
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
    payload = run_validation(
        PositiveActionConfig(**arguments),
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
    "PositiveActionConfig",
    "PositiveActionTensorLM",
    "fit_positive_action_tensor",
    "run_validation",
]
