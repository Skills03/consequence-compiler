from __future__ import annotations

from dataclasses import replace

import torch

from active_holonomy_discovery import (
    disagreement,
    mixture_score,
    pack_histories,
    select_queries,
)
from active_holonomy_confirmation import acceptance
from fisher_geometry_text_replacement import FisherGeometryTextModel
from predictive_text_benchmark import BenchmarkConfig, generate_benchmark


def _examples():
    return generate_benchmark(
        BenchmarkConfig(
            train_size=8,
            validation_size=2,
            long_test_size=2,
            composition_test_size=8,
        )
    ).test_composition


def test_query_representation_is_independent_of_target() -> None:
    examples = _examples()
    altered = tuple(
        replace(
            example,
            target_token=("obs:high" if example.target_index == 0 else "obs:low"),
        )
        for example in examples
    )
    original = pack_histories(tuple(example.input_tokens for example in examples))
    changed = pack_histories(tuple(example.input_tokens for example in altered))
    for field in (
        "initial_observations",
        "actions",
        "observations",
        "lengths",
        "query_actions",
    ):
        torch.testing.assert_close(getattr(original, field), getattr(changed, field))


def test_disagreement_is_a_valid_observable_score() -> None:
    histories = tuple(example.input_tokens for example in _examples())
    torch.manual_seed(1)
    models = (FisherGeometryTextModel(5), FisherGeometryTextModel(5, "cayley"))
    scores = disagreement(models, histories, torch.device("cpu"))
    assert scores.shape == (len(histories),)
    assert bool(torch.isfinite(scores).all())
    assert bool((scores >= -1e-7).all())


def test_selection_returns_exact_maximal_disagreements() -> None:
    histories = tuple(example.input_tokens for example in _examples())
    torch.manual_seed(2)
    models = (FisherGeometryTextModel(5), FisherGeometryTextModel(5, "cayley"))
    indices, scores = select_queries(models, histories, 3, torch.device("cpu"))
    expected = torch.topk(scores, 3, largest=True, sorted=True).indices
    torch.testing.assert_close(indices, expected)


def test_mixture_score_removes_float32_normalization_residual() -> None:
    examples = _examples()

    class OneUlpModel(torch.nn.Module):
        def forward(self, batch):
            row = torch.tensor([0.6, 0.40000012], device=batch.actions.device)
            return row.expand(batch.actions.shape[0], -1)

    metrics = mixture_score((OneUlpModel(),), examples, torch.device("cpu"))
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_frozen_acceptance_requires_mean_gain_and_split_guard() -> None:
    before = {
        "test_long": {"oracle_kl": 0.05},
        "test_composition": {"oracle_kl": 0.12},
    }
    accepted = acceptance(
        before,
        {
            "test_long": {"oracle_kl": 0.054},
            "test_composition": {"oracle_kl": 0.08},
        },
        maximum_relative_regression=0.1,
    )
    rejected = acceptance(
        before,
        {
            "test_long": {"oracle_kl": 0.06},
            "test_composition": {"oracle_kl": 0.06},
        },
        maximum_relative_regression=0.1,
    )
    assert accepted["passed"]
    assert not rejected["passed"]
