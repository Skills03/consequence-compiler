"""Positive predictive process whose byte action is closed under recurrence."""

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
from positive_action_tensor_text import (
    PositiveActionConfig,
    PositiveActionTensorLM,
    fit_positive_action_tensor,
)
from spectral_tensor_text import SpectralConfig, evaluate_bits, training_windows


class ClosedActionLM(nn.Module):
    """Initialize at rank r, act into rank d, then close d -> r for reuse."""

    def __init__(
        self,
        initial: Tensor,
        symbol_modes: Tensor,
        action_bases: Tensor,
        closure: Tensor,
        measurement: Tensor,
    ) -> None:
        super().__init__()
        if initial.ndim != 2 or symbol_modes.ndim != 2:
            raise ValueError("initial and symbol modes must be matrices")
        if action_bases.ndim != 3 or closure.ndim != 2 or measurement.ndim != 2:
            raise ValueError("action bases, closure, and measurement have wrong rank")
        vocabulary, initial_rank = initial.shape
        modes = symbol_modes.shape[1]
        state_rank = measurement.shape[0]
        if symbol_modes.shape[0] != vocabulary or measurement.shape[1] != vocabulary:
            raise ValueError("physical vocabulary dimensions must match")
        if action_bases.shape != (modes, initial_rank, state_rank):
            raise ValueError("action basis dimensions do not match")
        if closure.shape != (state_rank, initial_rank):
            raise ValueError("closure must map state rank back to initial rank")
        factors = (initial, symbol_modes, action_bases, closure, measurement)
        if min(float(factor.min()) for factor in factors) <= 0.0:
            raise ValueError("all closed-action factors must be strictly positive")
        self.vocabulary = vocabulary
        self.initial_rank = initial_rank
        self.state_rank = state_rank
        self.modes = modes
        self.register_buffer("initial", initial.detach().float().clone())
        self.register_buffer("symbol_modes", symbol_modes.detach().float().clone())
        self.register_buffer("action_bases", action_bases.detach().float().clone())
        self.register_buffer("closure", closure.detach().float().clone())
        self.register_buffer("measurement", measurement.detach().float().clone())

    @property
    def actions(self) -> Tensor:
        return torch.einsum("yc,cab->ayb", self.symbol_modes, self.action_bases)

    @property
    def stored_scalars(self) -> int:
        return sum(buffer.numel() for buffer in self.buffers())

    def local_state(
        self, previous: Tensor, current: Tensor, actions: Tensor | None = None
    ) -> Tensor:
        actions = self.actions if actions is None else actions
        selected = actions[:, current, :].permute(1, 0, 2)
        state = torch.bmm(self.initial[previous, None, :], selected).squeeze(1)
        return state / state.sum(1, keepdim=True).clamp_min(1e-30)

    def apply_action(
        self, state: Tensor, symbol: Tensor, actions: Tensor | None = None
    ) -> Tensor:
        actions = self.actions if actions is None else actions
        selected = actions[:, symbol, :].permute(1, 0, 2)
        updated = torch.bmm((state @ self.closure)[:, None, :], selected).squeeze(1)
        return updated / updated.sum(1, keepdim=True).clamp_min(1e-30)

    def distribution(self, state: Tensor) -> Tensor:
        probabilities = state @ self.measurement
        return probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-30)

    def first_distribution(self, symbol: Tensor, actions: Tensor | None = None) -> Tensor:
        actions = self.actions if actions is None else actions
        states = torch.einsum("ba,ayq->byq", self.initial[symbol], actions)
        evidence = states @ self.measurement.sum(1)
        return evidence / evidence.sum(1, keepdim=True).clamp_min(1e-30)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 3:
            raise ValueError("tokens must have shape [batch, length >= 3]")
        actions = self.actions
        first = self.first_distribution(tokens[:, 0], actions).gather(
            1, tokens[:, 1, None]
        )
        state = self.local_state(tokens[:, 0], tokens[:, 1], actions)
        total = -first.clamp_min(1e-30).log().sum()
        for position in range(2, tokens.shape[1]):
            probability = self.distribution(state).gather(
                1, tokens[:, position, None]
            )
            total = total - probability.clamp_min(1e-30).log().sum()
            if position + 1 < tokens.shape[1]:
                state = self.apply_action(state, tokens[:, position], actions)
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))

    def predict(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] < 2:
            raise ValueError("context must have shape [batch, length >= 2]")
        actions = self.actions
        state = self.local_state(context[:, 0], context[:, 1], actions)
        for position in range(2, context.shape[1]):
            state = self.apply_action(state, context[:, position], actions)
        return self.distribution(state)

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        symbols = torch.arange(self.vocabulary, device=self.initial.device)
        first_residual = float(
            (self.first_distribution(symbols).sum(1) - 1.0).abs().max()
        )
        state = self.local_state(symbols, symbols.roll(1))
        local_residual = float((state.sum(1) - 1.0).abs().max())
        updated = self.apply_action(state, symbols.roll(2))
        closure_residual = float((updated.sum(1) - 1.0).abs().max())
        measurement_residual = float(
            (self.distribution(updated).sum(1) - 1.0).abs().max()
        )
        minimum = min(float(factor.min()) for factor in self.buffers())
        return {
            "first_distribution_residual": first_residual,
            "local_state_residual": local_residual,
            "closure_state_residual": closure_residual,
            "measurement_residual": measurement_residual,
            "minimum_factor": minimum,
            "valid": (
                max(
                    first_residual,
                    local_residual,
                    closure_residual,
                    measurement_residual,
                )
                < 1e-6
                and minimum > 0.0
            ),
        }


@dataclass(frozen=True)
class ClosedActionConfig:
    seed: int = 31415
    training_steps: int = 300
    training_batch_size: int = 32
    sequence_length: int = 64
    initial_rank: int = 5
    state_rank: int = 21
    symbol_rank: int = 74
    symbol_nmf_iterations: int = 1000
    local_refinement_steps: int = 500
    closure_refinement_steps: int = 500
    recurrent_steps: int = 300
    factor_learning_rate: float = 0.03
    recurrent_learning_rate: float = 0.003
    gauge_interval: int = 100
    validation_windows: int = 1024
    evaluation_batch_size: int = 16
    dataset: str = "wikitext-2-raw-v1"


def _log_parameter(values: np.ndarray | Tensor, device: torch.device) -> nn.Parameter:
    array = values.detach().cpu().numpy() if isinstance(values, Tensor) else values
    return nn.Parameter(
        torch.tensor(
            np.log(np.maximum(array, 1e-12)), dtype=torch.float32, device=device
        )
    )


def _conditional_table(
    codes: np.ndarray, targets: np.ndarray, vocabulary: int
) -> tuple[np.ndarray, np.ndarray]:
    contexts, inverse = np.unique(codes, return_inverse=True)
    counts = np.zeros((contexts.size, vocabulary), dtype=np.float64)
    np.add.at(counts, (inverse, targets), 1.0)
    return contexts, counts


def _factor_actions(
    actions: Tensor, rank: int, config: ClosedActionConfig
) -> tuple[np.ndarray, np.ndarray, int]:
    vocabulary = actions.shape[1]
    flattened = actions.permute(1, 0, 2).reshape(vocabulary, -1).cpu().numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        factorizer = NMF(
            n_components=rank,
            init="nndsvda",
            solver="mu",
            beta_loss="kullback-leibler",
            max_iter=config.symbol_nmf_iterations,
            tol=1e-6,
            random_state=config.seed + 2,
        )
        modes = factorizer.fit_transform(flattened)
    bases = factorizer.components_.reshape(
        rank, actions.shape[0], actions.shape[2]
    )
    return modes, bases, factorizer.n_iter_


def fit_closed_action(
    windows: Tensor,
    finite_model: PositiveActionTensorLM,
    *,
    config: ClosedActionConfig,
    device: torch.device,
) -> tuple[ClosedActionLM, dict[str, object]]:
    if finite_model.initial.shape[1] != config.initial_rank:
        raise ValueError("finite model initial rank does not match config")
    if finite_model.measurement.shape[0] != config.state_rank:
        raise ValueError("finite model state rank does not match config")
    vocabulary = finite_model.vocabulary
    modes, bases, nmf_iterations = _factor_actions(
        finite_model.action, config.symbol_rank, config
    )
    values = windows.reshape(-1, windows.shape[-1]).cpu().numpy().astype(np.int64)
    total_predictions = values.shape[0] * (values.shape[1] - 1)
    contexts, counts = _conditional_table(
        (values[:, :-2] * vocabulary + values[:, 1:-1]).reshape(-1),
        values[:, 2:].reshape(-1),
        vocabulary,
    )
    row_np, column_np = np.nonzero(counts)
    first_counts = np.zeros((vocabulary, vocabulary), dtype=np.float64)
    np.add.at(first_counts, (values[:, 0], values[:, 1]), 1.0)
    first_x_np, first_y_np = np.nonzero(first_counts)

    initial_log = _log_parameter(finite_model.initial, device)
    modes_log = _log_parameter(modes, device)
    bases_log = _log_parameter(bases, device)
    measurement_log = _log_parameter(finite_model.measurement, device)
    local_parameters = (initial_log, modes_log, bases_log, measurement_log)
    optimizer = torch.optim.Adam(
        local_parameters, lr=config.factor_learning_rate
    )
    context_x = torch.tensor(contexts // vocabulary, device=device)
    context_y = torch.tensor(contexts % vocabulary, device=device)
    row = torch.tensor(row_np, device=device)
    column = torch.tensor(column_np, device=device)
    later_weight = torch.tensor(
        counts[row_np, column_np] / total_predictions,
        dtype=torch.float32,
        device=device,
    )
    first_x = torch.tensor(first_x_np, device=device)
    first_y = torch.tensor(first_y_np, device=device)
    first_weight = torch.tensor(
        first_counts[first_x_np, first_y_np] / total_predictions,
        dtype=torch.float32,
        device=device,
    )
    local_loss = math.inf
    for step in range(config.local_refinement_steps):
        initial, symbol_modes, action_bases, measurement = (
            parameter.exp() for parameter in local_parameters
        )
        actions = torch.einsum("yc,cab->ayb", symbol_modes, action_bases)
        selected = actions[:, context_y, :].permute(1, 0, 2)
        state = torch.bmm(initial[context_x, None, :], selected).squeeze(1)
        probabilities = state @ measurement
        probabilities /= probabilities.sum(1, keepdim=True).clamp_min(1e-30)
        later_loss = (
            later_weight
            * -probabilities[row, column].clamp_min(1e-30).log()
        ).sum()
        all_states = torch.einsum("xa,ayb->xyb", initial, actions)
        evidence = all_states @ measurement.sum(1)
        first_probabilities = evidence / evidence.sum(1, keepdim=True).clamp_min(1e-30)
        first_loss = (
            first_weight
            * -first_probabilities[first_x, first_y].clamp_min(1e-30).log()
        ).sum()
        loss = first_loss + later_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite local objective at step {step}")
        local_loss = float(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(local_parameters, 10.0)
        optimizer.step()
        if config.gauge_interval > 0 and (step + 1) % config.gauge_interval == 0:
            with torch.no_grad():
                initial_log.sub_(torch.logsumexp(initial_log, 1, keepdim=True))
                measurement_log.sub_(
                    torch.logsumexp(measurement_log, 1, keepdim=True)
                )
                modes_log.sub_(modes_log.mean())

    initial, symbol_modes, action_bases, measurement = (
        parameter.exp().detach() for parameter in local_parameters
    )
    actions = torch.einsum("yc,cab->ayb", symbol_modes, action_bases)
    states = torch.einsum("xa,ayb->xyb", initial, actions)
    states /= states.sum(2, keepdim=True).clamp_min(1e-30)

    transitions = (
        (values[:, :-2] * vocabulary + values[:, 1:-1]) * vocabulary
        + values[:, 2:]
    ).reshape(-1)
    transition_codes, transition_counts = np.unique(
        transitions, return_counts=True
    )
    source_x = transition_codes // (vocabulary * vocabulary)
    successor = transition_codes % (vocabulary * vocabulary)
    source_y = successor // vocabulary
    source_state = states[source_x, source_y].cpu().double().numpy()
    target_initial = initial[source_y].cpu().double().numpy()
    transition_weight = transition_counts / transition_counts.sum()
    gram = source_state.T @ (transition_weight[:, None] * source_state)
    cross = source_state.T @ (transition_weight[:, None] * target_initial)
    closure = np.linalg.solve(
        gram + 1e-8 * np.eye(config.state_rank), cross
    )
    closure_log = _log_parameter(np.maximum(closure, 1e-12), device)

    triple_contexts, triple_counts = _conditional_table(
        (
            (values[:, :-3] * vocabulary + values[:, 1:-2]) * vocabulary
            + values[:, 2:-1]
        ).reshape(-1),
        values[:, 3:].reshape(-1),
        vocabulary,
    )
    triple_x = triple_contexts // (vocabulary * vocabulary)
    triple_suffix = triple_contexts % (vocabulary * vocabulary)
    triple_y = triple_suffix // vocabulary
    triple_action = torch.tensor(triple_suffix % vocabulary, device=device)
    triple_source = states[triple_x, triple_y].to(device)
    triple_row_np, triple_column_np = np.nonzero(triple_counts)
    triple_row = torch.tensor(triple_row_np, device=device)
    triple_column = torch.tensor(triple_column_np, device=device)
    triple_weight = torch.tensor(
        triple_counts[triple_row_np, triple_column_np] / triple_counts.sum(),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.Adam(
        (closure_log,), lr=config.factor_learning_rate
    )
    closure_loss = math.inf
    for step in range(config.closure_refinement_steps):
        closure_factor = closure_log.exp()
        selected = actions[:, triple_action, :].permute(1, 0, 2)
        state = torch.bmm(
            (triple_source @ closure_factor)[:, None, :], selected
        ).squeeze(1)
        probabilities = state @ measurement
        probabilities /= probabilities.sum(1, keepdim=True).clamp_min(1e-30)
        loss = (
            triple_weight
            * -probabilities[triple_row, triple_column].clamp_min(1e-30).log()
        ).sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite closure objective at step {step}")
        closure_loss = float(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_((closure_log,), 10.0)
        optimizer.step()

    recurrent_parameters = tuple(
        nn.Parameter(factor.log())
        for factor in (initial, symbol_modes, action_bases, measurement)
    ) + (closure_log,)
    optimizer = torch.optim.Adam(
        recurrent_parameters, lr=config.recurrent_learning_rate
    )
    recurrent_loss = math.inf
    recurrent_windows = windows.reshape(-1, *windows.shape[-2:])
    if recurrent_windows.shape[0] < config.recurrent_steps:
        raise ValueError("not enough training batches for recurrent steps")
    for step in range(config.recurrent_steps):
        tokens = recurrent_windows[step].long().to(device)
        initial_log, modes_log, bases_log, measurement_log, closure_log = (
            recurrent_parameters
        )
        initial = initial_log.exp()
        symbol_modes = modes_log.exp()
        action_bases = bases_log.exp()
        measurement = measurement_log.exp()
        closure_factor = closure_log.exp()
        actions = torch.einsum("yc,cab->ayb", symbol_modes, action_bases)
        all_states = torch.einsum("ba,ayq->byq", initial[tokens[:, 0]], actions)
        evidence = all_states @ measurement.sum(1)
        first = evidence / evidence.sum(1, keepdim=True).clamp_min(1e-30)
        loss = -first.gather(1, tokens[:, 1, None]).clamp_min(1e-30).log().sum()
        selected = actions[:, tokens[:, 1], :].permute(1, 0, 2)
        state = torch.bmm(initial[tokens[:, 0], None, :], selected).squeeze(1)
        state /= state.sum(1, keepdim=True).clamp_min(1e-30)
        for position in range(2, tokens.shape[1]):
            probabilities = state @ measurement
            probabilities /= probabilities.sum(1, keepdim=True).clamp_min(1e-30)
            loss = loss - probabilities.gather(
                1, tokens[:, position, None]
            ).clamp_min(1e-30).log().sum()
            if position + 1 < tokens.shape[1]:
                selected = actions[:, tokens[:, position], :].permute(1, 0, 2)
                state = torch.bmm(
                    (state @ closure_factor)[:, None, :], selected
                ).squeeze(1)
                state /= state.sum(1, keepdim=True).clamp_min(1e-30)
        loss /= tokens.shape[0] * (tokens.shape[1] - 1)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite recurrent objective at step {step}")
        recurrent_loss = float(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(recurrent_parameters, 10.0)
        optimizer.step()

    initial, symbol_modes, action_bases, measurement, closure = (
        parameter.exp().detach().cpu() for parameter in recurrent_parameters
    )
    model = ClosedActionLM(
        initial, symbol_modes, action_bases, closure, measurement
    )
    return model, {
        "method": "positive_action_initialization_then_closed_recurrent_refinement",
        "symbol_nmf_iterations_completed": nmf_iterations,
        "local_refinement_steps": config.local_refinement_steps,
        "closure_refinement_steps": config.closure_refinement_steps,
        "recurrent_steps": config.recurrent_steps,
        "final_local_nats_per_prediction": local_loss,
        "final_closure_nats_per_prediction": closure_loss,
        "final_recurrent_nats_per_prediction": recurrent_loss,
        "gradient_refinement_of_factors": True,
    }


def _load_control(
    model: nn.Module, checkpoint: Path, device: torch.device
) -> nn.Module:
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def run_validation(
    config: ClosedActionConfig,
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
    finite_config = PositiveActionConfig(
        seed=config.seed,
        training_steps=config.training_steps,
        training_batch_size=config.training_batch_size,
        sequence_length=config.sequence_length,
        first_rank=config.initial_rank,
        second_rank=config.state_rank,
        dataset=config.dataset,
    )
    started = time.perf_counter()
    finite_model, finite_fit = fit_positive_action_tensor(
        windows,
        vocabulary=BYTE_VOCABULARY,
        config=finite_config,
        device=device,
    )
    model, fit = fit_closed_action(
        windows, finite_model, config=config, device=device
    )
    fit["finite_initialization"] = finite_fit
    fit["seconds"] = time.perf_counter() - started
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.validation_windows,
    ).long()
    candidates = {
        "closed_action": model.to(device),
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
    candidate_score = scores["closed_action"]
    return {
        "experiment": "closed-action-raw-text-development-v1",
        "config": asdict(config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "fit": fit,
        "model": {
            "stored_scalars": model.stored_scalars,
            "persistent_state_bytes": config.state_rank * 4,
            "context_growth": "constant",
            "checkpoint": str(checkpoint),
            "certificate": model.certificate(),
        },
        "validation_bits_per_byte": scores,
        "validation_gate": {
            "beats_gru": candidate_score < scores["gru"],
            "beats_transformer": candidate_score < scores["transformer"],
            "beats_both": candidate_score < min(scores["gru"], scores["transformer"]),
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = ClosedActionConfig()
    parser = argparse.ArgumentParser()
    for name in (
        "seed",
        "training_steps",
        "training_batch_size",
        "sequence_length",
        "initial_rank",
        "state_rank",
        "symbol_rank",
        "symbol_nmf_iterations",
        "local_refinement_steps",
        "closure_refinement_steps",
        "recurrent_steps",
        "gauge_interval",
        "validation_windows",
        "evaluation_batch_size",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name))
    parser.add_argument(
        "--factor-learning-rate", type=float, default=defaults.factor_learning_rate
    )
    parser.add_argument(
        "--recurrent-learning-rate", type=float, default=defaults.recurrent_learning_rate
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
        ClosedActionConfig(**arguments),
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
    "ClosedActionConfig",
    "ClosedActionLM",
    "fit_closed_action",
    "run_validation",
]
