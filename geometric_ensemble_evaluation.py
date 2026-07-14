"""Evaluate a gauge-invariant mixture of geometric text hypotheses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from fisher_geometry_text_replacement import FisherGeometryTextModel
from positive_operator_text_model import pack_examples
from predictive_text_benchmark import (
    BenchmarkConfig,
    TextPredictionExample,
    evaluate_predictions,
    generate_benchmark,
)


@torch.no_grad()
def predictions(
    model: FisherGeometryTextModel,
    examples: tuple[TextPredictionExample, ...],
    device: torch.device,
) -> Tensor:
    return model(pack_examples(examples).to(device)).cpu()


def load_model(
    checkpoint: Path, chart: str, rank: int, device: torch.device
) -> FisherGeometryTextModel:
    model = FisherGeometryTextModel(rank, chart).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    return model


def run(
    *,
    exponential: Path,
    second: Path,
    second_chart: str,
    baselines: Path,
    seed: int = 1729,
    rank: int = 5,
    fresh_confirmation: bool = False,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = (
        load_model(exponential, "exponential", rank, device),
        load_model(second, second_chart, rank, device),
    )
    dataset = generate_benchmark(BenchmarkConfig(seed=seed))
    baseline_report = json.loads(baselines.read_text(encoding="utf-8"))
    evaluations: dict[str, object] = {}
    clears_all = True
    for split in ("test_long", "test_composition"):
        examples = getattr(dataset, split)
        individual = [predictions(model, examples, device) for model in models]
        mixture = torch.stack(individual).mean(0)
        individual_metrics = [
            evaluate_predictions(examples, value, from_logits=False)
            for value in individual
        ]
        mixture_metrics = evaluate_predictions(
            examples, mixture, from_logits=False
        )
        jensen_bound = sum(metric.oracle_kl for metric in individual_metrics) / 2
        references = {
            name: baseline_report["models"][name]["evaluation"][split]["oracle_kl"]
            for name in ("terminal_transformer", "gru")
        }
        clears = {
            name: mixture_metrics.oracle_kl < value
            for name, value in references.items()
        }
        clears_all = clears_all and all(clears.values())
        evaluations[split] = {
            "mixture": mixture_metrics.as_dict(),
            "individual_oracle_kl": [
                metric.oracle_kl for metric in individual_metrics
            ],
            "jensen_upper_bound": jensen_bound,
            "jensen_bound_verified": mixture_metrics.oracle_kl <= jensen_bound + 1e-12,
            "baseline_oracle_kl": references,
            "clears_baseline": clears,
        }
    return {
        "model": "equal_mixture_of_geometric_hypotheses",
        "seed": seed,
        "rank_per_hypothesis": rank,
        "charts": ["exponential", second_chart],
        "parameters": sum(
            parameter.numel() for model in models for parameter in model.parameters()
        ),
        "mixture_weights": [0.5, 0.5],
        "evaluation": evaluations,
        "controlled_transformer_and_gru_gate_cleared": clears_all,
        "general_transformer_replacement_complete": False,
        "status": (
            "fresh_predeclared_confirmation"
            if fresh_confirmation
            else "exploratory_post_hoc_mixture_requires_fresh_seed_confirmation"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exponential", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument(
        "--second-chart", choices=("cayley", "givens"), required=True
    )
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--rank", type=int, default=5)
    parser.add_argument("--fresh-confirmation", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")
    serialized = json.dumps(run(**arguments), indent=2)
    if output is not None:
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = ["load_model", "predictions", "run"]
