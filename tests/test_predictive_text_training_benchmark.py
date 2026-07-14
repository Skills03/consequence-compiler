from __future__ import annotations

from dataclasses import fields, replace
from fractions import Fraction
import json
import math

import pytest
import torch

from invariant_predictive_model import InvariantPredictiveModel
from minimal_quotient_discovery_test import TerminalTransformer
from predictive_text_benchmark import (
    BenchmarkConfig,
    generate_benchmark,
    pack_recurrent,
    pack_terminal_transformer,
)
from predictive_text_training_benchmark import (
    GRU_MODEL,
    INVARIANT_MODEL,
    MODEL_ORDER,
    TRANSFORMER_MODEL,
    GRURecurrentBaseline,
    InvariantTextPredictor,
    ObservableTrainingExample,
    TrainingBenchmarkConfig,
    build_batch_schedule,
    build_matched_model_specs,
    main,
    observable_training_examples,
    pack_training_recurrent,
    pack_training_terminal,
    parameter_count,
    run_benchmark,
)


def _tiny_config(*, seed: int = 17) -> TrainingBenchmarkConfig:
    dataset = BenchmarkConfig(
        seed=seed,
        train_size=24,
        validation_size=8,
        long_test_size=8,
        composition_test_size=8,
        train_context_range=(2, 3),
        validation_context_range=(4, 5),
        long_test_context_range=(9, 10),
        composition_test_context_range=(2, 3),
    )
    return TrainingBenchmarkConfig(
        seed=seed,
        epochs=1,
        batch_size=8,
        evaluation_batch_size=8,
        invariant_state_size=8,
        device="cpu",
        cpu_threads=1,
        dataset_config=dataset,
    )


def test_training_view_and_packers_exclude_oracles_and_match_public_inputs() -> None:
    dataset = generate_benchmark(_tiny_config().resolved_dataset_config)
    source = dataset.train[:5]
    visible = observable_training_examples(source)

    assert {field.name for field in fields(ObservableTrainingExample)} == {
        "example_id",
        "input_tokens",
        "target_index",
    }
    assert not any(
        hasattr(example, attribute)
        for example in visible
        for attribute in ("oracle_probabilities", "target_probability_one", "hidden_state")
    )

    recurrent = pack_training_recurrent(visible)
    public_recurrent = pack_recurrent(source)
    torch.testing.assert_close(recurrent.tokens, public_recurrent.tokens)
    torch.testing.assert_close(recurrent.lengths, public_recurrent.lengths)
    torch.testing.assert_close(recurrent.labels, public_recurrent.labels)

    terminal = pack_training_terminal(visible)
    public_terminal = pack_terminal_transformer(source)
    torch.testing.assert_close(terminal.tokens, public_terminal.tokens)
    torch.testing.assert_close(
        terminal.query_positions, public_terminal.query_positions
    )
    torch.testing.assert_close(terminal.padding_mask, public_terminal.padding_mask)
    torch.testing.assert_close(terminal.labels, public_terminal.labels)

    changed_oracles = tuple(
        replace(example, target_probability_one=Fraction(1, 2)) for example in source
    )
    assert observable_training_examples(changed_oracles) == visible


def test_matched_models_use_repository_implementations_and_balanced_counts() -> None:
    config = _tiny_config()
    specs = build_matched_model_specs(config)

    assert tuple(specs) == MODEL_ORDER
    assert isinstance(specs[INVARIANT_MODEL].model, InvariantTextPredictor)
    assert isinstance(specs[INVARIANT_MODEL].model.core, InvariantPredictiveModel)
    assert type(specs[TRANSFORMER_MODEL].model) is TerminalTransformer
    assert isinstance(specs[GRU_MODEL].model, GRURecurrentBaseline)

    reference = parameter_count(specs[INVARIANT_MODEL].model)
    for spec in specs.values():
        actual = parameter_count(spec.model)
        assert spec.match.parameter_count == actual
        assert spec.match.reference_parameter_count == reference
        assert abs(actual - reference) / reference <= config.parameter_match_tolerance

    gru = specs[GRU_MODEL].model
    assert isinstance(gru, GRURecurrentBaseline)
    assert 0.5 <= gru.embedding_size / gru.hidden_size <= 2.0


def test_batch_schedule_is_seeded_and_covers_every_example_once_per_epoch() -> None:
    first = build_batch_schedule(23, batch_size=6, epochs=3, seed=101)
    second = build_batch_schedule(23, batch_size=6, epochs=3, seed=101)
    changed = build_batch_schedule(23, batch_size=6, epochs=3, seed=102)

    assert first == second
    assert first.fingerprint != changed.fingerprint
    for epoch in first.epoch_batches:
        flattened = [index for batch in epoch for index in batch]
        assert sorted(flattened) == list(range(23))


@pytest.fixture(scope="module")
def cpu_report() -> dict[str, object]:
    return run_benchmark(_tiny_config())


def test_cpu_run_reports_fair_training_exact_metrics_and_streaming_memory(
    cpu_report: dict[str, object],
) -> None:
    report = cpu_report
    assert report["completed"] is True
    assert report["device"]["resolved"] == "cpu"
    assert report["completion"] == {
        "all_requested_epochs_completed": True,
        "both_test_splits_evaluated": True,
        "shared_train_validation_examples_verified": True,
        "all_required_metrics_finite": True,
        "resource_accounting_reported": True,
        "meaning": "execution completed, not a claim that any model met a quality threshold",
    }
    assert tuple(report["models"]) == MODEL_ORDER
    assert report["limitations"]

    training_reports = [
        report["models"][name]["training"] for name in MODEL_ORDER
    ]
    assert len({item["train_data_sha256"] for item in training_reports}) == 1
    assert len({item["validation_data_sha256"] for item in training_reports}) == 1
    assert len({item["batch_order_sha256"] for item in training_reports}) == 1
    assert len(
        {item["train_tokens"]["semantic_tokens"] for item in training_reports}
    ) == 1
    assert len(
        {item["validation_tokens"]["semantic_tokens"] for item in training_reports}
    ) == 1
    assert all(item["epochs_completed"] == 1 for item in training_reports)
    assert all(item["oracle_probabilities_used"] is False for item in training_reports)
    assert all(item["hidden_state_labels_used"] is False for item in training_reports)

    for name in MODEL_ORDER:
        model = report["models"][name]
        assert model["parameter_count"] > 0
        assert model["parameter_bytes"] >= 4 * model["parameter_count"]
        assert model["wall_time_seconds"]["total"] >= 0.0
        assert model["tokens"]["total"]["model_input_tokens"] > 0
        for split, expected_count in (("test_long", 8), ("test_composition", 8)):
            metrics = model["evaluation"][split]
            assert metrics["count"] == expected_count
            for key in ("oracle_nll", "oracle_kl", "oracle_brier", "sampled_nll"):
                assert math.isfinite(metrics[key])
                assert metrics[key] >= 0.0
            assert metrics["oracle_nll"] == pytest.approx(
                metrics["oracle_entropy"] + metrics["oracle_kl"], abs=1e-10
            )
            assert metrics["tokens"]["examples"] == expected_count

    invariant_memory = report["models"][INVARIANT_MODEL]["streaming_memory"]
    gru_memory = report["models"][GRU_MODEL]["streaming_memory"]
    transformer_memory = report["models"][TRANSFORMER_MODEL]["streaming_memory"]
    for memory in (invariant_memory, gru_memory):
        assert memory["supports_incremental_step"] is True
        assert memory["constant_with_sequence_length"] is True
        assert memory["short_retained_bytes"] == memory["long_retained_bytes"]
    assert transformer_memory["supports_incremental_step"] is False
    assert transformer_memory["requires_full_prefix"] is True
    assert transformer_memory["long_retained_bytes"] > transformer_memory["short_retained_bytes"]

    json.dumps(report, allow_nan=False)


def test_seed_reproduces_initial_parameters_without_using_gpu() -> None:
    first = build_matched_model_specs(_tiny_config(seed=31))
    second = build_matched_model_specs(_tiny_config(seed=31))
    changed = build_matched_model_specs(_tiny_config(seed=32))

    for name in MODEL_ORDER:
        for key, value in first[name].model.state_dict().items():
            torch.testing.assert_close(value, second[name].model.state_dict()[key])
    assert any(
        not torch.equal(value, changed[INVARIANT_MODEL].model.state_dict()[key])
        for key, value in first[INVARIANT_MODEL].model.state_dict().items()
        if value.is_floating_point()
    )


def test_cli_failure_emits_a_false_completion_flag(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--epochs", "0", "--device", "cpu"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert payload["completed"] is False
    assert payload["seed"] == TrainingBenchmarkConfig().seed
    assert "epochs" in payload["error"]
