"""Resolve uncertain action geometry by querying maximal predictive disagreement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Sequence

import torch
from torch import Tensor

from fisher_geometry_text_replacement import FisherGeometryTextModel
from geometric_ensemble_evaluation import load_model
from positive_operator_text_model import (
    ACTION_ID,
    OBSERVATION_ID,
    ObservableBatch,
    pack_examples,
)
from predictive_text_benchmark import (
    BenchmarkConfig,
    TextPredictionExample,
    evaluate_predictions,
    generate_benchmark,
)


def pack_histories(histories: Sequence[tuple[str, ...]]) -> ObservableBatch:
    """Pack only visible histories; no target field is accepted."""

    encoded: list[tuple[int, list[int], list[int], int]] = []
    for tokens in histories:
        actions: list[int] = []
        observations: list[int] = []
        for index in range(1, len(tokens) - 1, 2):
            actions.append(ACTION_ID[tokens[index]])
            observations.append(OBSERVATION_ID[tokens[index + 1]])
        encoded.append(
            (
                OBSERVATION_ID[tokens[0]],
                actions,
                observations,
                ACTION_ID[tokens[-1]],
            )
        )
    width = max(len(item[1]) for item in encoded)
    initial = torch.empty(len(encoded), dtype=torch.long)
    actions = torch.zeros((len(encoded), width), dtype=torch.long)
    observations = torch.zeros_like(actions)
    lengths = torch.empty(len(encoded), dtype=torch.long)
    queries = torch.empty(len(encoded), dtype=torch.long)
    for row, (first, local_actions, local_observations, query) in enumerate(encoded):
        length = len(local_actions)
        initial[row] = first
        actions[row, :length] = torch.tensor(local_actions)
        observations[row, :length] = torch.tensor(local_observations)
        lengths[row] = length
        queries[row] = query
    return ObservableBatch(
        initial,
        actions,
        observations,
        lengths,
        queries,
        torch.zeros(len(encoded), dtype=torch.long),
    )


@torch.no_grad()
def disagreement(
    models: Sequence[FisherGeometryTextModel],
    histories: Sequence[tuple[str, ...]],
    device: torch.device,
) -> Tensor:
    batch = pack_histories(histories).to(device)
    probabilities = torch.stack([model(batch) for model in models])
    mixture = probabilities.mean(0)
    return (
        probabilities
        * (probabilities.clamp_min(1e-12).log() - mixture.clamp_min(1e-12).log())
    ).sum(2).mean(0).cpu()


def select_queries(
    models: Sequence[FisherGeometryTextModel],
    histories: Sequence[tuple[str, ...]],
    count: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    if not 1 <= count <= len(histories):
        raise ValueError("count must be within the candidate pool")
    scores = disagreement(models, histories, device)
    indices = torch.topk(scores, count, largest=True, sorted=True).indices
    return indices, scores


def fine_tune(
    model: FisherGeometryTextModel,
    original: tuple[TextPredictionExample, ...],
    active: tuple[TextPredictionExample, ...],
    *,
    steps: int,
    learning_rate: float,
    device: torch.device,
) -> float:
    batch = pack_examples(original + active).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    started = time.perf_counter()
    for _ in range(steps):
        loss = model.sequence_surprise(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return time.perf_counter() - started


@torch.no_grad()
def mixture_score(
    models: Sequence[FisherGeometryTextModel],
    examples: tuple[TextPredictionExample, ...],
    device: torch.device,
) -> dict[str, int | float]:
    batch = pack_examples(examples).to(device)
    probabilities = torch.stack([model(batch) for model in models]).mean(0).double()
    probabilities = probabilities / probabilities.sum(1, keepdim=True)
    probabilities = probabilities.cpu()
    return evaluate_predictions(examples, probabilities, from_logits=False).as_dict()


def run(
    *,
    exponential: Path,
    second: Path,
    second_chart: str,
    dataset_seed: int,
    active_seed: int,
    pool_size: int,
    queries: int,
    fine_steps: int,
    learning_rate: float,
    output_directory: Path,
    evaluate: bool = True,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        load_model(exponential, "exponential", 5, device),
        load_model(second, second_chart, 5, device),
    ]
    dataset = generate_benchmark(BenchmarkConfig(seed=dataset_seed))
    active_dataset = generate_benchmark(
        BenchmarkConfig(
            seed=active_seed,
            train_size=1,
            validation_size=1,
            long_test_size=1,
            composition_test_size=pool_size,
        )
    )
    pool = active_dataset.test_composition
    histories = tuple(example.input_tokens for example in pool)
    indices, scores = select_queries(models, histories, queries, device)
    selected = tuple(pool[index] for index in indices.tolist())

    before = None
    if evaluate:
        before = {
            split: mixture_score(models, getattr(dataset, split), device)
            for split in ("test_long", "test_composition")
        }
    seconds = [
        fine_tune(
            model,
            dataset.train,
            selected,
            steps=fine_steps,
            learning_rate=learning_rate,
            device=device,
        )
        for model in models
    ]
    after = None
    if evaluate:
        after = {
            split: mixture_score(models, getattr(dataset, split), device)
            for split in ("test_long", "test_composition")
        }
    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoints: list[str] = []
    for chart, model in zip(("exponential", second_chart), models):
        path = output_directory / f"active_{chart}_seed{dataset_seed}.pt"
        torch.save(model.state_dict(), path)
        checkpoints.append(str(path))
    selected_scores = scores[indices]
    return {
        "method": "maximal_predictive_disagreement_holonomy_queries",
        "dataset_seed": dataset_seed,
        "active_seed": active_seed,
        "candidate_pool": pool_size,
        "active_queries": queries,
        "target_or_oracle_used_for_selection": False,
        "selected_disagreement": {
            "minimum": float(selected_scores.min()),
            "mean": float(selected_scores.mean()),
            "maximum": float(selected_scores.max()),
            "pool_mean": float(scores.mean()),
        },
        "fine_tuning": {
            "steps": fine_steps,
            "learning_rate": learning_rate,
            "seconds": seconds,
        },
        "before": before,
        "after": after,
        "oracle_probabilities_used_for_update": False,
        "test_splits_evaluated": evaluate,
        "checkpoints": checkpoints,
        "status": (
            "development_protocol_not_fresh_confirmation"
            if evaluate
            else "sealed_adaptation_checkpoint_no_test_evaluation"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exponential", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--second-chart", choices=("cayley", "givens"), required=True)
    parser.add_argument("--dataset-seed", type=int, required=True)
    parser.add_argument("--active-seed", type=int, default=9901)
    parser.add_argument("--pool-size", type=int, default=512)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--fine-steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--adapt-only", action="store_true")
    arguments = vars(parser.parse_args())
    report = arguments.pop("report")
    arguments["evaluate"] = not arguments.pop("adapt_only")
    serialized = json.dumps(run(**arguments), indent=2)
    if report is not None:
        report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = [
    "disagreement",
    "fine_tune",
    "mixture_score",
    "pack_histories",
    "run",
    "select_queries",
]
