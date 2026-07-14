"""A language model whose prediction and state update are one causal action."""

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


class CausalActionLM(nn.Module):
    """A positive projective instrument with diagonal-plus-low-rank actions.

    Every token ``x`` has one substochastic operator ``M_x``.  Its mass is the
    probability of ``x`` and its normalized image is the state after ``x``:

        p(x | q) = q M_x 1
        q'       = q M_x / p(x | q)

    The factorization below makes ``sum_x M_x 1 = 1`` exact while retaining a
    full-rank diagonal path and shared low-rank transition paths.
    """

    def __init__(
        self,
        vocabulary: int = BYTE_VOCABULARY,
        state_rank: int = 78,
        transition_rank: int = 32,
        *,
        seed: int = 0,
        unigram: Tensor | None = None,
    ) -> None:
        super().__init__()
        if min(vocabulary, state_rank, transition_rank) < 1:
            raise ValueError("all dimensions must be positive")
        if unigram is None:
            unigram = torch.ones(vocabulary)
        if unigram.shape != (vocabulary,) or bool((unigram <= 0).any()):
            raise ValueError("unigram must be a strictly positive vocabulary vector")

        generator = torch.Generator().manual_seed(seed)

        def noise(*shape: int, scale: float = 1.0) -> Tensor:
            return scale * torch.randn(*shape, generator=generator)

        base = (unigram.float() / unigram.sum()).log()
        stay_probability = 0.80
        channel_base = torch.cat(
            (
                torch.tensor([math.log(stay_probability)]),
                torch.full(
                    (transition_rank,),
                    math.log((1.0 - stay_probability) / transition_rank),
                ),
            )
        )
        self.initial_logits = nn.Parameter(noise(state_rank, scale=0.10))
        self.channel_logits = nn.Parameter(
            channel_base[None, :].expand(state_rank, -1).clone()
            + noise(state_rank, transition_rank + 1, scale=0.15)
        )
        self.self_emission_logits = nn.Parameter(
            base[None, :].expand(state_rank, -1).clone()
            + noise(state_rank, vocabulary, scale=0.20)
        )
        self.mode_emission_logits = nn.Parameter(
            base[None, :].expand(transition_rank, -1).clone()
            + noise(transition_rank, vocabulary, scale=0.20)
        )
        self.destination_logits = nn.Parameter(
            noise(transition_rank, state_rank, scale=0.35)
        )
        self.vocabulary = vocabulary
        self.state_rank = state_rank
        self.transition_rank = transition_rank

    @property
    def stored_scalars(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def factors(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        channels = self.channel_logits.softmax(dim=1)
        return (
            self.initial_logits.softmax(dim=0),
            channels[:, 0],
            channels[:, 1:],
            self.self_emission_logits.softmax(dim=1),
            self.mode_emission_logits.softmax(dim=1),
            self.destination_logits.softmax(dim=1),
        )

    def initial_state(self, batch_size: int) -> Tensor:
        initial = self.initial_logits.softmax(dim=0)
        return initial[None, :].expand(batch_size, -1)

    @staticmethod
    def _distribution_from_factors(
        state: Tensor,
        stay: Tensor,
        source_modes: Tensor,
        self_emissions: Tensor,
        mode_emissions: Tensor,
    ) -> Tensor:
        emission = stay[:, None] * self_emissions + source_modes @ mode_emissions
        return state @ emission

    def distribution(
        self,
        state: Tensor,
        factors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> Tensor:
        _, stay, source_modes, self_emissions, mode_emissions, _ = (
            self.factors() if factors is None else factors
        )
        return self._distribution_from_factors(
            state, stay, source_modes, self_emissions, mode_emissions
        )

    def step(
        self,
        state: Tensor,
        symbol: Tensor,
        factors: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        _, stay, source_modes, self_emissions, mode_emissions, destinations = (
            self.factors() if factors is None else factors
        )
        self_mass = state * stay * self_emissions.T[symbol]
        mode_mass = (state @ source_modes) * mode_emissions.T[symbol]
        unnormalized = self_mass + mode_mass @ destinations
        probability = unnormalized.sum(dim=1)
        posterior = unnormalized / probability[:, None].clamp_min(1e-30)
        return posterior, probability

    def sequence_nll(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("tokens must have shape [batch, length >= 2]")
        factors = self.factors()
        state = factors[0][None, :].expand(tokens.shape[0], -1)
        state, _ = self.step(state, tokens[:, 0], factors)
        surprise = tokens.new_zeros((), dtype=torch.float32)
        for position in range(1, tokens.shape[1]):
            state, probability = self.step(state, tokens[:, position], factors)
            surprise = surprise - probability.clamp_min(1e-30).log().sum()
        return surprise / (tokens.shape[0] * (tokens.shape[1] - 1))

    def predict(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError("context must have shape [batch, length >= 1]")
        factors = self.factors()
        state = factors[0][None, :].expand(context.shape[0], -1)
        for symbol in context.unbind(1):
            state, _ = self.step(state, symbol, factors)
        return self.distribution(state, factors)

    def action_matrices(self, symbols: Tensor) -> Tensor:
        _, stay, source_modes, self_emissions, mode_emissions, destinations = (
            self.factors()
        )
        diagonal = stay[None, :] * self_emissions.T[symbols]
        modes = source_modes[None, :, :] * mode_emissions.T[symbols][:, None, :]
        return torch.diag_embed(diagonal) + modes @ destinations

    @torch.no_grad()
    def certificate(self) -> dict[str, float | bool]:
        device = self.initial_logits.device
        symbols = torch.arange(self.vocabulary, device=device)
        operators = self.action_matrices(symbols)
        completeness = operators.sum(dim=(0, 2))
        state = self.initial_state(self.vocabulary)
        posterior, action_probability = self.step(state, symbols)
        predicted_probability = self.distribution(state).diagonal()
        minimum = float(operators.min())
        completeness_residual = float((completeness - 1.0).abs().max())
        probability_action_residual = float(
            (predicted_probability - action_probability).abs().max()
        )
        posterior_residual = float((posterior.sum(1) - 1.0).abs().max())
        return {
            "minimum_operator_entry": minimum,
            "completeness_residual": completeness_residual,
            "probability_action_identity_residual": probability_action_residual,
            "posterior_normalization_residual": posterior_residual,
            "valid": (
                minimum >= 0.0
                and max(
                    completeness_residual,
                    probability_action_residual,
                    posterior_residual,
                )
                < 1e-6
            ),
        }


@dataclass(frozen=True)
class CausalActionConfig:
    seed: int = 31415
    unique_training_steps: int = 300
    optimization_steps: int = 1200
    training_batch_size: int = 32
    sequence_length: int = 64
    state_rank: int = 78
    transition_rank: int = 32
    learning_rate: float = 0.01
    control_learning_rate: float = 0.003
    checkpoint_interval: int = 100
    selection_windows: int = 128
    validation_windows: int = 1024
    evaluation_batch_size: int = 16
    dataset: str = "wikitext-2-raw-v1"


def _windows(data: Tensor, starts: Tensor, length: int) -> Tensor:
    positions = starts[..., None] + torch.arange(length + 1)
    return data[positions].long()


def fit_causal_action(
    model: CausalActionLM,
    windows: Tensor,
    validation: Tensor,
    selection_starts: Tensor,
    config: CausalActionConfig,
    device: torch.device,
) -> tuple[CausalActionLM, dict[str, object]]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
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
            raise RuntimeError(f"non-finite causal action loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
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
        raise RuntimeError("training produced no causal action checkpoint")
    model.load_state_dict(best_state)
    exposures = (
        config.optimization_steps
        * config.training_batch_size
        * config.sequence_length
    )
    return model.cpu(), {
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
    config: CausalActionConfig,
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

    model = CausalActionLM(
        state_rank=config.state_rank,
        transition_rank=config.transition_rank,
        seed=config.seed,
        unigram=unigram,
    )
    model, candidate_fit = fit_causal_action(
        model, windows, data["validation"], selection_starts, config, device
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    candidate_checkpoint = output_directory / "causal_action_development.pt"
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
        checkpoint = output_directory / f"causal_action_{name}_development.pt"
        torch.save(state, checkpoint)
        fit["checkpoint"] = str(checkpoint)
        control_fit[name] = fit
        controls[name] = control

    candidates: dict[str, nn.Module] = {
        "causal_action": model.to(device),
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
        "experiment": "single-law-causal-action-development-v1",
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
            "law": "p(x|q)=q M_x 1; q'=q M_x/p(x|q)",
            "factorization": "M_x=diag(stay*E_self[:,x])+U*diag(E_mode[:,x])*V",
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
            "beats_gru": scores["causal_action"] < scores["gru"],
            "beats_transformer": scores["causal_action"] < scores["transformer"],
            "relative_advantage_over_best_control": (
                best_control - scores["causal_action"]
            )
            / best_control,
        },
        "test_split_loaded_or_evaluated": False,
        "general_transformer_replacement_complete": False,
    }


def main() -> None:
    defaults = CausalActionConfig()
    parser = argparse.ArgumentParser()
    for name in (
        "seed",
        "unique_training_steps",
        "optimization_steps",
        "training_batch_size",
        "sequence_length",
        "state_rank",
        "transition_rank",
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
        CausalActionConfig(**arguments), output_directory=output_directory
    )
    serialized = json.dumps(payload, indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "CausalActionConfig",
    "CausalActionLM",
    "fit_causal_action",
    "run_development",
]
