"""Full-rank positive byte actions on a finite predictive state."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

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


class ProjectiveActionLM(nn.Module):
    """Act by a positive diagonal plus a shared low-rank SPD update."""

    def __init__(
        self,
        vocabulary: int = BYTE_VOCABULARY,
        state_rank: int = 59,
        interaction_rank: int = 10,
        *,
        seed: int = 0,
        unigram: Tensor | None = None,
    ) -> None:
        super().__init__()
        if vocabulary < 2 or state_rank < 1 or interaction_rank < 1:
            raise ValueError("all dimensions must be positive and vocabulary >= 2")
        if interaction_rank > state_rank:
            raise ValueError("interaction rank cannot exceed state rank")
        if unigram is None:
            unigram = torch.ones(vocabulary)
        if unigram.shape != (vocabulary,) or bool((unigram <= 0).any()):
            raise ValueError("unigram must be a strictly positive vocabulary vector")

        generator = torch.Generator().manual_seed(seed)
        noise = lambda *shape: torch.randn(*shape, generator=generator)
        probabilities = unigram.float() / unigram.sum()
        mixing_scale = math.sqrt(0.2 / (state_rank * interaction_rank))
        self.initial_log = nn.Parameter(0.02 * noise(state_rank))
        self.gates_log = nn.Parameter(0.02 * noise(vocabulary, state_rank))
        self.modes_log = nn.Parameter(0.05 * noise(vocabulary, interaction_rank))
        self.mixing_log = nn.Parameter(
            math.log(mixing_scale) + 0.05 * noise(state_rank, interaction_rank)
        )
        self.measurement_log = nn.Parameter(
            probabilities.log()[None, :] + 0.10 * noise(state_rank, vocabulary)
        )
        self.vocabulary = vocabulary
        self.state_rank = state_rank
        self.interaction_rank = interaction_rank

    @property
    def stored_scalars(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def positive_factors(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return (
            self.initial_log.exp(),
            self.gates_log.exp(),
            self.modes_log.exp(),
            self.mixing_log.exp(),
            self.measurement_log.exp(),
        )

    def initial_state(self, batch_size: int) -> Tensor:
        state = self.initial_log.exp()
        state = state / state.sum().clamp_min(1e-30)
        return state[None, :].expand(batch_size, -1)

    def apply_action(
        self,
        state: Tensor,
        symbol: Tensor,
        factors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        _, gates, modes, mixing, _ = (
            self.positive_factors() if factors is None else factors
        )
        diagonal = state * gates[symbol]
        interaction = ((state @ mixing) * modes[symbol]) @ mixing.T
        updated = diagonal + interaction
        return updated / updated.sum(1, keepdim=True).clamp_min(1e-30)

    def distribution(
        self,
        state: Tensor,
        factors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        measurement = (
            self.positive_factors()[-1] if factors is None else factors[-1]
        )
        probabilities = state @ measurement
        return probabilities / probabilities.sum(1, keepdim=True).clamp_min(1e-30)

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("tokens must have shape [batch, length >= 2]")
        factors = self.positive_factors()
        state = self.initial_state(tokens.shape[0])
        total = tokens.new_zeros((), dtype=torch.float32)
        for position in range(tokens.shape[1] - 1):
            state = self.apply_action(state, tokens[:, position], factors)
            probability = self.distribution(state, factors).gather(
                1, tokens[:, position + 1, None]
            )
            total = total - probability.clamp_min(1e-30).log().sum()
        return total / (tokens.shape[0] * (tokens.shape[1] - 1))

    def predict(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, length >= 1]")
        factors = self.positive_factors()
        state = self.initial_state(context.shape[0])
        for position in range(context.shape[1]):
            state = self.apply_action(state, context[:, position], factors)
        return self.distribution(state, factors)

    def action_matrices(self, symbols: Tensor) -> Tensor:
        _, gates, modes, mixing, _ = self.positive_factors()
        low_rank = torch.einsum(
            "ir,br,jr->bij", mixing, modes[symbols], mixing
        )
        return torch.diag_embed(gates[symbols]) + low_rank

    @torch.no_grad()
    def stabilize_(self) -> None:
        # Scaling a whole symbol action is invisible after projectivization.
        action_scale = self.gates_log.mean(1, keepdim=True)
        self.gates_log.sub_(action_scale)
        self.modes_log.sub_(action_scale)
        self.initial_log.sub_(self.initial_log.mean())
        self.measurement_log.sub_(self.measurement_log.mean())
        for parameter in self.parameters():
            parameter.clamp_(-16.0, 8.0)

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        device = self.initial_log.device
        symbols = torch.arange(self.vocabulary, device=device)
        state = self.initial_state(self.vocabulary)
        updated = self.apply_action(state, symbols)
        probabilities = self.distribution(updated)
        factors = self.positive_factors()
        minimum = min(float(factor.min()) for factor in factors)
        state_residual = float((updated.sum(1) - 1.0).abs().max())
        probability_residual = float((probabilities.sum(1) - 1.0).abs().max())
        minimum_diagonal = float(factors[1].min())
        return {
            "state_normalization_residual": state_residual,
            "probability_normalization_residual": probability_residual,
            "minimum_factor": minimum,
            "minimum_action_diagonal": minimum_diagonal,
            "actions_are_spd_by_construction": True,
            "valid": (
                max(state_residual, probability_residual) < 1e-6
                and minimum > 0.0
                and minimum_diagonal > 0.0
            ),
        }


@dataclass(frozen=True)
class ProjectiveActionConfig:
    seed: int = 31415
    unique_training_steps: int = 300
    optimization_steps: int = 6000
    training_batch_size: int = 32
    sequence_length: int = 64
    state_rank: int = 59
    interaction_rank: int = 10
    learning_rate: float = 0.01
    control_learning_rate: float = 0.003
    checkpoint_interval: int = 300
    selection_windows: int = 128
    validation_windows: int = 1024
    evaluation_batch_size: int = 16
    dataset: str = "wikitext-2-raw-v1"


def _windows(data: Tensor, starts: Tensor, length: int) -> Tensor:
    positions = starts[..., None] + torch.arange(length + 1)
    return data[positions].long()


def fit_projective_action(
    model: ProjectiveActionLM,
    windows: Tensor,
    validation: Tensor,
    selection_starts: Tensor,
    config: ProjectiveActionConfig,
    device: torch.device,
) -> tuple[ProjectiveActionLM, dict[str, object]]:
    if windows.shape != (
        config.unique_training_steps,
        config.training_batch_size,
        config.sequence_length + 1,
    ):
        raise ValueError("training windows do not match the frozen configuration")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.optimization_steps,
        eta_min=config.learning_rate * 0.05,
    )
    best_bits = math.inf
    best_step = 0
    best_state: dict[str, Tensor] | None = None
    trace: list[dict[str, float | int]] = []
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, config.optimization_steps + 1):
        model.train()
        tokens = windows[(step - 1) % windows.shape[0]].to(device)
        loss = model.sequence_nll(tokens)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite projective action loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.stabilize_()
        scheduler.step()
        if step % config.checkpoint_interval == 0 or step == config.optimization_steps:
            bits = evaluate_bits(
                model,
                validation,
                selection_starts,
                config.sequence_length,
                config.evaluation_batch_size,
                device,
            )
            trace.append(
                {
                    "step": step,
                    "training_nats_per_byte": float(loss),
                    "selection_bits_per_byte": bits,
                }
            )
            if bits < best_bits:
                best_bits = bits
                best_step = step
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
    seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("training produced no projective action checkpoint")
    model.load_state_dict(best_state)
    model = model.cpu()
    exposures = (
        config.optimization_steps
        * config.training_batch_size
        * config.sequence_length
    )
    return model, {
        "best_step": best_step,
        "best_selection_bits_per_byte": best_bits,
        "trace": trace,
        "optimization_prediction_exposures": exposures,
        "training_seconds": seconds,
        "training_exposures_per_second": exposures / seconds,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }


def run_development(
    config: ProjectiveActionConfig,
    *,
    output_directory: Path,
) -> dict[str, object]:
    if config.optimization_steps < config.unique_training_steps:
        raise ValueError("optimization steps cannot be below unique training steps")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, hashes = load_wikitext(config.dataset, ("train", "validation"))
    generator = torch.Generator().manual_seed(config.seed)
    base_schedule = torch.randint(
        0,
        data["train"].numel() - config.sequence_length - 1,
        (config.unique_training_steps, config.training_batch_size),
        generator=generator,
    )
    windows = _windows(data["train"], base_schedule, config.sequence_length)
    counts = torch.bincount(windows[..., 1:].flatten(), minlength=BYTE_VOCABULARY)
    unigram = counts.float() + 1.0
    selection_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.selection_windows,
    ).long()
    validation_starts = torch.linspace(
        0,
        data["validation"].numel() - config.sequence_length - 1,
        config.validation_windows,
    ).long()
    model = ProjectiveActionLM(
        state_rank=config.state_rank,
        interaction_rank=config.interaction_rank,
        seed=config.seed,
        unigram=unigram,
    )
    model, candidate_fit = fit_projective_action(
        model, windows, data["validation"], selection_starts, config, device
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    candidate_checkpoint = output_directory / "projective_action_development.pt"
    torch.save(model.state_dict(), candidate_checkpoint)

    repeats = math.ceil(config.optimization_steps / config.unique_training_steps)
    schedule = base_schedule.repeat((repeats, 1))[: config.optimization_steps]
    control_config = ExperimentConfig(
        seed=config.seed,
        steps=config.optimization_steps,
        batch_size=config.training_batch_size,
        sequence_length=config.sequence_length,
        validation_windows=config.selection_windows,
        evaluation_batch_size=config.evaluation_batch_size,
        evaluation_interval=config.checkpoint_interval,
        learning_rate=config.control_learning_rate,
        dataset=config.dataset,
    )
    controls: dict[str, nn.Module] = {}
    control_fit: dict[str, dict[str, object]] = {}
    factories = {
        "gru": lambda: GRUByteLM(hidden=54),
        "transformer": lambda: TransformerByteLM(
            maximum_length=config.sequence_length
        ),
    }
    for offset, (name, factory) in enumerate(factories.items(), start=1):
        torch.manual_seed(config.seed + offset)
        control = factory()
        fit = train_one(
            control,
            data["train"],
            data["validation"],
            schedule,
            selection_starts,
            control_config,
            device,
        )
        state = fit.pop("state_dict")
        checkpoint = output_directory / f"projective_action_{name}_development.pt"
        torch.save(state, checkpoint)
        fit["checkpoint"] = str(checkpoint)
        control_fit[name] = fit
        controls[name] = control

    candidates: dict[str, nn.Module] = {
        "projective_action": model.to(device),
        **controls,
    }
    scores = {
        name: evaluate_bits(
            candidate,
            data["validation"],
            validation_starts,
            config.sequence_length,
            config.evaluation_batch_size,
            device,
        )
        for name, candidate in candidates.items()
    }
    best_control = min(scores["gru"], scores["transformer"])
    return {
        "experiment": "full-rank-projective-action-development-v1",
        "config": asdict(config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dataset_hashes": hashes,
        "fixed_unique_training_prediction_bytes": (
            config.unique_training_steps
            * config.training_batch_size
            * config.sequence_length
        ),
        "repeated_optimization_prediction_exposures_per_model": (
            config.optimization_steps
            * config.training_batch_size
            * config.sequence_length
        ),
        "model": {
            "equation": "q' proportional to q*gate[x] + ((q@U)*mode[x])@U.T",
            "stored_scalars": model.stored_scalars,
            "persistent_state_bytes": config.state_rank * 4,
            "context_growth": "constant",
            "checkpoint": str(candidate_checkpoint),
            "certificate": model.certificate(),
        },
        "candidate_fit": candidate_fit,
        "control_fit": control_fit,
        "validation_bits_per_byte": scores,
        "validation_gate": {
            "beats_gru": scores["projective_action"] < scores["gru"],
            "beats_transformer": scores["projective_action"] < scores["transformer"],
            "relative_advantage_over_best_control": (
                best_control - scores["projective_action"]
            )
            / best_control,
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = ProjectiveActionConfig()
    parser = argparse.ArgumentParser()
    for name in (
        "seed",
        "unique_training_steps",
        "optimization_steps",
        "training_batch_size",
        "sequence_length",
        "state_rank",
        "interaction_rank",
        "checkpoint_interval",
        "selection_windows",
        "validation_windows",
        "evaluation_batch_size",
    ):
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=int, default=getattr(defaults, name)
        )
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument(
        "--control-learning-rate", type=float, default=defaults.control_learning_rate
    )
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    arguments = vars(parser.parse_args())
    output_directory = arguments.pop("output_directory")
    report = arguments.pop("report")
    payload = run_development(
        ProjectiveActionConfig(**arguments), output_directory=output_directory
    )
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "ProjectiveActionConfig",
    "ProjectiveActionLM",
    "fit_projective_action",
    "run_development",
]
