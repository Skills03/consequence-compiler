from __future__ import annotations

import json

import pytest
import torch

from streaming_decode_benchmark import (
    ExplicitKVCacheAttention,
    FixedRankPredictiveRecurrence,
    StreamingDecodeConfig,
    build_matched_models,
    measure_decode_structure,
    parameter_match_accounting,
    run_benchmark,
)


def test_incremental_models_have_matched_parameters_and_output_shapes() -> None:
    batch_size, total_length, width = 2, 7, 8
    attention, recurrence = build_matched_models(width, heads=2)
    match = parameter_match_accounting(attention, recurrence)
    inputs = torch.randn(batch_size, total_length, width)

    cache = attention.initial_cache(batch_size, total_length)
    state = recurrence.initial_state(batch_size)
    attention_outputs = []
    recurrence_outputs = []
    for position in range(total_length):
        attention_step = attention.step(inputs[:, position], cache)
        recurrence_step = recurrence.step(inputs[:, position], state)
        state = recurrence_step.state
        attention_outputs.append(attention_step.output)
        recurrence_outputs.append(recurrence_step.output)

        active_length = position + 1
        assert cache.length == active_length
        assert cache.keys.shape == (
            batch_size,
            attention.heads,
            active_length,
            attention.head_width,
        )
        assert cache.values.shape == cache.keys.shape

    attention_output = torch.stack(attention_outputs, dim=1)
    recurrence_output = torch.stack(recurrence_outputs, dim=1)

    assert match.input_width == match.output_width == width
    assert match.recurrence_state_rank == width
    assert match.exact_parameter_match
    assert match.attention_parameter_elements == 4 * width**2
    assert match.recurrence_parameter_elements == 4 * width**2
    assert attention_output.shape == recurrence_output.shape == (
        batch_size,
        total_length,
        width,
    )


def test_attention_cumulative_sequence_work_is_quadratic() -> None:
    batch_size, width, heads = 2, 8, 2
    model = ExplicitKVCacheAttention(width, heads).eval()
    lengths = (4, 8, 16)
    measurements = [
        measure_decode_structure(
            model, torch.zeros(batch_size, total_length, width)
        )
        for total_length in lengths
    ]

    expected_pairs = [
        batch_size * heads * total_length * (total_length + 1) // 2
        for total_length in lengths
    ]
    expected_mixing_macs = [
        batch_size * width * total_length * (total_length + 1)
        for total_length in lengths
    ]

    assert [item.attention_query_key_pairs for item in measurements] == expected_pairs
    assert [item.sequence_mixing_macs for item in measurements] == expected_mixing_macs
    assert {
        item.sequence_mixing_macs
        // (item.total_length * (item.total_length + 1))
        for item in measurements
    } == {batch_size * width}
    assert all(item.decode_steps == item.total_length for item in measurements)


def test_recurrence_cumulative_work_is_linear() -> None:
    batch_size, width, rank = 3, 6, 6
    model = FixedRankPredictiveRecurrence(width, rank).eval()
    lengths = (3, 6, 12)
    measurements = [
        measure_decode_structure(
            model, torch.zeros(batch_size, total_length, width)
        )
        for total_length in lengths
    ]

    per_token_macs = batch_size * (
        width * rank + rank**2 + rank * width + width**2
    )
    assert [item.total_matmul_macs for item in measurements] == [
        total_length * per_token_macs for total_length in lengths
    ]
    assert {
        item.total_matmul_macs // item.total_length for item in measurements
    } == {per_token_macs}
    assert [item.decode_steps for item in measurements] == list(lengths)


def test_kv_retention_is_linear_and_recurrent_state_is_constant() -> None:
    batch_size, width, heads = 2, 8, 4
    attention, recurrence = build_matched_models(width, heads)
    lengths = (2, 5, 11)
    attention_measurements = []
    recurrence_measurements = []
    for total_length in lengths:
        inputs = torch.zeros(batch_size, total_length, width)
        attention_measurements.append(measure_decode_structure(attention, inputs))
        recurrence_measurements.append(measure_decode_structure(recurrence, inputs))

    element_size = torch.empty((), dtype=torch.float32).element_size()
    expected_kv_elements = [
        2 * batch_size * total_length * width for total_length in lengths
    ]
    expected_state_elements = batch_size * width

    assert [item.retained_state_elements for item in attention_measurements] == (
        expected_kv_elements
    )
    assert [item.allocated_state_elements for item in attention_measurements] == (
        expected_kv_elements
    )
    assert [item.retained_state_bytes for item in attention_measurements] == [
        elements * element_size for elements in expected_kv_elements
    ]
    assert {
        item.retained_state_elements // item.total_length
        for item in attention_measurements
    } == {2 * batch_size * width}

    assert [item.retained_state_elements for item in recurrence_measurements] == [
        expected_state_elements
    ] * len(lengths)
    assert [item.allocated_state_elements for item in recurrence_measurements] == [
        expected_state_elements
    ] * len(lengths)
    assert {
        item.retained_state_shapes for item in recurrence_measurements
    } == {((batch_size, width),)}


def test_cpu_runtime_fields_are_measured_and_labeled_by_source() -> None:
    config = StreamingDecodeConfig(
        lengths=(2, 4),
        batch_size=1,
        width=4,
        heads=1,
        devices=("cpu",),
        warmup_runs=0,
        repeats=2,
        iterations_per_sample=1,
        torch_intraop_threads=1,
        seed=41,
    )
    report = run_benchmark(config)

    assert report.parameter_match.exact_parameter_match
    assert len(report.points) == len(config.lengths)
    for point in report.points:
        assert point.device == "cpu"
        for runtime in (point.attention_runtime, point.recurrence_runtime):
            assert runtime.measured
            assert runtime.timer == "time.perf_counter_ns"
            assert runtime.source == "measured_cpu_wall_clock"
            assert runtime.device == "cpu"
            assert not runtime.cuda_synchronized
            assert runtime.synchronization.startswith("none;")
            assert len(runtime.sample_nanoseconds) == config.repeats
            assert all(sample > 0 for sample in runtime.sample_nanoseconds)
            assert runtime.minimum_seconds > 0

    payload = report.to_dict()
    serialized = json.dumps(payload).lower()
    assert payload["runtime_environment"]["cpu_timer"] == "time.perf_counter_ns"
    assert "speedup" not in serialized
    assert any("quality" in limitation.lower() for limitation in report.limitations)
    assert any(
        "raw measurements" in limitation.lower()
        for limitation in report.limitations
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_runtime_fields_report_wall_clock_synchronization() -> None:
    config = StreamingDecodeConfig(
        lengths=(2,),
        batch_size=1,
        width=4,
        heads=1,
        devices=("cuda",),
        warmup_runs=0,
        repeats=1,
        torch_intraop_threads=1,
    )
    report = run_benchmark(config)

    assert len(report.points) == 1
    for runtime in (
        report.points[0].attention_runtime,
        report.points[0].recurrence_runtime,
    ):
        assert runtime.measured
        assert runtime.device == "cuda:0"
        assert runtime.timer == "time.perf_counter_ns"
        assert runtime.source == "measured_synchronized_cuda_wall_clock"
        assert runtime.cuda_synchronized
        assert runtime.synchronization.startswith("torch.cuda.synchronize")


def test_parameter_match_rejects_a_different_recurrent_rank() -> None:
    with pytest.raises(ValueError, match="parameter matched"):
        build_matched_models(width=8, heads=2, state_rank=4)

    with pytest.raises(ValueError, match="state_rank == width"):
        StreamingDecodeConfig(
            lengths=(2, 4), width=8, heads=2, state_rank=4
        )
