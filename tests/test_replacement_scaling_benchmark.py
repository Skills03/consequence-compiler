from __future__ import annotations

import pytest
import torch

from replacement_scaling_benchmark import (
    ExplicitCausalSelfAttention,
    FixedRankPredictiveRecurrence,
    ScalingBenchmarkConfig,
    build_matched_models,
    fit_scaling_exponent,
    measure_structural_intermediates,
    parameter_match_accounting,
    run_benchmark,
)


def test_dense_attention_materializes_quadratic_matrices() -> None:
    batch, width, heads = 2, 8, 2
    model = ExplicitCausalSelfAttention(width, heads).eval()
    lengths = (4, 8, 16)
    measurements = [
        measure_structural_intermediates(
            model, torch.zeros(batch, length, width)
        )
        for length in lengths
    ]

    observed = [item.attention_matrix_elements for item in measurements]
    expected = [2 * batch * heads * length**2 for length in lengths]
    assert observed == expected
    assert observed[1] == 4 * observed[0]
    assert observed[2] == 4 * observed[1]
    assert measurements[-1].intermediate("attention_scores").shape == (
        batch,
        heads,
        lengths[-1],
        lengths[-1],
    )

    fit = fit_scaling_exponent(lengths, observed)
    assert fit.exponent == pytest.approx(2.0, abs=1e-12)
    assert fit.r_squared == pytest.approx(1.0)


def test_fixed_rank_recurrence_accounted_work_is_linear() -> None:
    batch, width, rank = 2, 8, 8
    model = FixedRankPredictiveRecurrence(width, rank).eval()
    lengths = (3, 6, 12)
    measurements = [
        measure_structural_intermediates(
            model, torch.zeros(batch, length, width)
        )
        for length in lengths
    ]

    per_token = width * rank + rank**2 + rank * width + width**2
    observed = [item.accounted_matmul_macs for item in measurements]
    assert observed == [batch * length * per_token for length in lengths]
    assert [item.sequential_recurrent_steps for item in measurements] == list(lengths)
    assert observed[1] == 2 * observed[0]
    assert observed[2] == 2 * observed[1]

    fit = fit_scaling_exponent(lengths, observed)
    assert fit.exponent == pytest.approx(1.0, abs=1e-12)
    assert fit.r_squared == pytest.approx(1.0)


def test_recurrence_streaming_state_is_constant_across_history_lengths() -> None:
    batch, width, rank = 3, 6, 5
    model = FixedRankPredictiveRecurrence(width, rank).eval()
    lengths = (1, 7, 31)
    measurements = [
        measure_structural_intermediates(
            model, torch.zeros(batch, length, width)
        )
        for length in lengths
    ]

    expected_elements = batch * rank
    assert [item.streaming_state_elements for item in measurements] == [
        expected_elements
    ] * len(lengths)
    assert [item.streaming_state_bytes for item in measurements] == [
        expected_elements * torch.tensor([], dtype=torch.float32).element_size()
    ] * len(lengths)
    fit = fit_scaling_exponent(
        lengths, [item.streaming_state_elements for item in measurements]
    )
    assert fit.exponent == pytest.approx(0.0, abs=1e-12)
    assert fit.r_squared == pytest.approx(1.0)

    for length in lengths:
        state = model.initial_state(batch)
        with torch.inference_mode():
            for _ in range(length):
                state = model.step(torch.zeros(batch, width), state).state
        assert state.shape == (batch, rank)
        assert state.untyped_storage().nbytes() == expected_elements * state.element_size()


def test_matched_models_have_equal_width_output_and_parameter_accounting() -> None:
    width = 8
    attention, recurrence = build_matched_models(width, heads=2)
    match = parameter_match_accounting(attention, recurrence)
    inputs = torch.randn(2, 9, width)

    with torch.inference_mode():
        attention_output = attention(inputs)
        recurrence_output = recurrence(inputs)
        streamed_outputs = []
        state = recurrence.initial_state(inputs.shape[0])
        for token in inputs.unbind(dim=1):
            step = recurrence.step(token, state)
            state = step.state
            streamed_outputs.append(step.output)

    assert match.input_width == match.output_width == width
    assert match.exact_parameter_match
    assert match.attention_parameter_elements == 4 * width**2
    assert match.recurrence_parameter_elements == 4 * width**2
    assert attention_output.shape == recurrence_output.shape == (2, 9, width)
    torch.testing.assert_close(
        torch.stack(streamed_outputs, dim=1), recurrence_output, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(state, recurrence.forward_with_final_state(inputs).state)


def test_small_benchmark_reports_only_measured_runtime_values() -> None:
    config = ScalingBenchmarkConfig(
        lengths=(2, 4),
        batch_size=1,
        width=4,
        heads=1,
        warmup_runs=0,
        repeats=2,
        iterations_per_sample=1,
        torch_intraop_threads=1,
        seed=17,
    )
    report = run_benchmark(config)

    assert report.parameter_match.exact_parameter_match
    for point in report.points:
        for runtime in (point.attention_runtime, point.recurrence_runtime):
            assert runtime.measured
            assert runtime.timer == "time.perf_counter_ns"
            assert runtime.device == "cpu"
            assert len(runtime.sample_nanoseconds) == config.repeats
            assert all(sample > 0 for sample in runtime.sample_nanoseconds)
            assert runtime.median_seconds > 0

    assert report.fit("attention_runtime_median").source == "measured_cpu_wall_clock"
    assert report.fit("recurrence_runtime_median").source == "measured_cpu_wall_clock"
    assert report.fit("attention_matrix_storage").exponent == pytest.approx(2.0)
    assert report.fit("recurrence_accounted_matmul_work").exponent == pytest.approx(
        1.0
    )
    assert report.fit("recurrence_streaming_state").exponent == pytest.approx(0.0)


def test_parameter_match_rejects_a_different_state_rank() -> None:
    with pytest.raises(ValueError, match="parameter matched"):
        build_matched_models(width=8, heads=2, state_rank=4)

    with pytest.raises(ValueError, match="state_rank == width"):
        ScalingBenchmarkConfig(lengths=(4, 8), width=8, heads=2, state_rank=4)
