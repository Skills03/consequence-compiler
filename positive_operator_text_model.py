"""Train positive normalized action-observation operators on text histories."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time

import torch

from axiom_machine import AxiomMachine

from predictive_text_benchmark import (
    BenchmarkConfig,
    DO_ADVANCE,
    DO_REFLECT,
    OBS_HIGH,
    OBS_LOW,
    TextPredictionExample,
    evaluate_predictions,
    generate_benchmark,
)


ACTION_ID = {DO_ADVANCE: 0, DO_REFLECT: 1}
OBSERVATION_ID = {OBS_LOW: 0, OBS_HIGH: 1}


@dataclass(frozen=True)
class ObservableBatch:
    initial_observations: torch.Tensor
    actions: torch.Tensor
    observations: torch.Tensor
    lengths: torch.Tensor
    query_actions: torch.Tensor
    labels: torch.Tensor

    def to(self, device: torch.device) -> "ObservableBatch":
        return ObservableBatch(
            self.initial_observations.to(device),
            self.actions.to(device),
            self.observations.to(device),
            self.lengths.to(device),
            self.query_actions.to(device),
            self.labels.to(device),
        )


def encode_example(
    example: TextPredictionExample,
) -> tuple[int, list[int], list[int], int, int]:
    tokens = example.input_tokens
    actions: list[int] = []
    observations: list[int] = []
    for index in range(1, len(tokens) - 1, 2):
        actions.append(ACTION_ID[tokens[index]])
        observations.append(OBSERVATION_ID[tokens[index + 1]])
    return (
        OBSERVATION_ID[tokens[0]],
        actions,
        observations,
        ACTION_ID[tokens[-1]],
        example.target_index,
    )


def pack_examples(examples: tuple[TextPredictionExample, ...]) -> ObservableBatch:
    encoded = [encode_example(example) for example in examples]
    width = max(len(actions) for _, actions, _, _, _ in encoded)
    initial_observations = torch.empty(len(encoded), dtype=torch.long)
    actions = torch.zeros((len(encoded), width), dtype=torch.long)
    observations = torch.zeros_like(actions)
    lengths = torch.empty(len(encoded), dtype=torch.long)
    queries = torch.empty(len(encoded), dtype=torch.long)
    labels = torch.empty(len(encoded), dtype=torch.long)
    for row, encoded_example in enumerate(encoded):
        initial, action_sequence, observation_sequence, query, label = encoded_example
        length = len(action_sequence)
        initial_observations[row] = initial
        actions[row, :length] = torch.tensor(action_sequence)
        observations[row, :length] = torch.tensor(observation_sequence)
        lengths[row] = length
        queries[row] = query
        labels[row] = label
    return ObservableBatch(
        initial_observations, actions, observations, lengths, queries, labels
    )


class PositiveObservableOperatorModel(AxiomMachine):
    """Text adapter around the minimal controlled predictive-state machine."""

    def __init__(
        self,
        state_size: int,
        action_count: int = 2,
        observation_count: int = 2,
    ) -> None:
        super().__init__(state_size, action_count, observation_count)
        self.state_size = state_size
        self.action_count = action_count
        self.observation_count = observation_count
        with torch.no_grad():
            diagonal = torch.arange(state_size)
            self.transition_logits[:, diagonal, diagonal] += 1.0

    @property
    def initial(self) -> torch.Tensor:
        return self.initial_logits.softmax(dim=0)

    @property
    def operators(self) -> torch.Tensor:
        return self.kernels

    def initial_state(self, batch: int) -> torch.Tensor:
        return self.start(batch)

    def observation_probabilities(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        probabilities = self.predict(state, action)
        return probabilities / probabilities.sum(dim=1, keepdim=True)

    def filter_step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.step(state, action, observation)

    def sequence_surprise(self, batch: ObservableBatch) -> torch.Tensor:
        """Mean surprise of every visible observation, including the target."""

        state = self.initial_state(batch.actions.shape[0])
        state, initial_probability = self.condition(
            state, batch.initial_observations
        )
        total = -initial_probability.clamp_min(1e-12).log().sum()
        count = torch.tensor(batch.initial_observations.numel(), device=state.device)
        for index in range(batch.actions.shape[1]):
            updated, probability = self.filter_step(
                state, batch.actions[:, index], batch.observations[:, index]
            )
            active = index < batch.lengths
            total = total - probability[active].clamp_min(1e-12).log().sum()
            count = count + active.sum()
            state = torch.where(active.unsqueeze(1), updated, state)
        target = self.observation_probabilities(state, batch.query_actions).gather(
            1, batch.labels[:, None]
        )
        return (total - target.clamp_min(1e-12).log().sum()) / (
            count + batch.labels.numel()
        )

    def forward(self, batch: ObservableBatch) -> torch.Tensor:
        state = self.initial_state(batch.actions.shape[0])
        state, _ = self.condition(state, batch.initial_observations)
        for index in range(batch.actions.shape[1]):
            updated, _ = self.filter_step(
                state, batch.actions[:, index], batch.observations[:, index]
            )
            active = index < batch.lengths
            state = torch.where(active.unsqueeze(1), updated, state)
        return self.observation_probabilities(state, batch.query_actions)

    def certificate(self) -> dict[str, float | bool]:
        operators = self.operators
        mass = operators.sum(dim=(1, 3))
        return {
            "minimum_operator_entry": float(operators.min().detach().cpu()),
            "operator_mass_residual": float(
                (mass - 1.0).abs().max().detach().cpu()
            ),
            "initial_mass_residual": float(
                (self.initial.sum() - 1.0).abs().detach().cpu()
            ),
            "valid": bool(
                operators.min() >= 0.0
                and (mass - 1.0).abs().max() <= 1e-6
                and (self.initial.sum() - 1.0).abs() <= 1e-6
            ),
        }


@dataclass(frozen=True)
class FitResult:
    model: PositiveObservableOperatorModel
    best_validation_nll: float
    steps: int
    seconds: float


def fit_model(
    train: ObservableBatch,
    validation: ObservableBatch,
    *,
    state_size: int,
    steps: int,
    restarts: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> FitResult:
    train = train.to(device)
    validation = validation.to(device)
    overall_best = math.inf
    overall_parameters: dict[str, torch.Tensor] | None = None
    overall_model: PositiveObservableOperatorModel | None = None
    started = time.perf_counter()

    for restart in range(restarts):
        torch.manual_seed(seed + restart)
        model = PositiveObservableOperatorModel(state_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        best = math.inf
        best_parameters: dict[str, torch.Tensor] | None = None
        for step in range(1, steps + 1):
            loss = model.sequence_surprise(train)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 20 == 0 or step == steps:
                with torch.no_grad():
                    validation_loss = float(model.sequence_surprise(validation).cpu())
                if validation_loss < best:
                    best = validation_loss
                    best_parameters = {
                        name: value.detach().clone()
                        for name, value in model.state_dict().items()
                    }
        if best_parameters is None:
            raise RuntimeError("training produced no checkpoint")
        if best < overall_best:
            overall_best = best
            overall_parameters = best_parameters
            overall_model = model

    if overall_model is None or overall_parameters is None:
        raise RuntimeError("training produced no model")
    overall_model.load_state_dict(overall_parameters)
    return FitResult(
        overall_model,
        overall_best,
        steps * restarts,
        time.perf_counter() - started,
    )


@torch.no_grad()
def score(
    model: PositiveObservableOperatorModel,
    examples: tuple[TextPredictionExample, ...],
    device: torch.device,
) -> dict[str, int | float]:
    probabilities = model(pack_examples(examples).to(device)).cpu()
    return evaluate_predictions(examples, probabilities, from_logits=False).as_dict()


def run(
    *,
    state_size: int,
    steps: int,
    restarts: int,
    seed: int,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = generate_benchmark(BenchmarkConfig(seed=seed))
    result = fit_model(
        pack_examples(dataset.train),
        pack_examples(dataset.validation),
        state_size=state_size,
        steps=steps,
        restarts=restarts,
        learning_rate=0.03,
        seed=seed,
        device=device,
    )
    return {
        "model": "positive_normalized_observable_operators",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "state_size": state_size,
        "parameters": sum(parameter.numel() for parameter in result.model.parameters()),
        "optimization_steps": result.steps,
        "training_seconds": result.seconds,
        "best_validation_mean_surprise": result.best_validation_nll,
        "hidden_state_labels_used": False,
        "oracle_probabilities_used_for_training": False,
        "certificate": result.model.certificate(),
        "evaluation": {
            "test_long": score(result.model, dataset.test_long, device),
            "test_composition": score(
                result.model, dataset.test_composition, device
            ),
        },
        "general_transformer_replacement_complete": False,
        "limitation": "Synthetic four-state text; rank is configured and one seeded run has no confidence interval.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
