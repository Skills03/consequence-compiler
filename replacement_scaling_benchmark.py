"""Matched CPU scaling benchmark for attention and predictive recurrence.

The comparison is deliberately limited to two sequence-mixing operator cores:

* explicit dense causal self-attention, and
* a fixed-rank recurrent predictive state.

Both accept and return ``[batch, length, width]`` tensors.  The recurrent rank
is set equal to the model width in the matched benchmark, giving both models
exactly ``4 * width**2`` bias-free parameters.  Runtime fields are populated
only by ``time.perf_counter_ns`` measurements of PyTorch CPU forwards.
Structural tensor sizes and dense-matmul MAC counts are reported separately;
they are not estimates of elapsed time or process peak memory.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import json
import math
import platform
import statistics
import time
from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor, nn


DEFAULT_LENGTHS = (16, 32, 64, 128, 256, 512)
SUPPORTED_DTYPES = {"float32": torch.float32, "float64": torch.float64}


@dataclass(frozen=True)
class TensorSize:
    """Logical size observed from one or more materialized tensors."""

    name: str
    shape: tuple[int, ...]
    elements: int
    element_size_bytes: int
    logical_bytes: int

    @classmethod
    def from_tensor(cls, name: str, tensor: Tensor) -> "TensorSize":
        elements = tensor.numel()
        element_size = tensor.element_size()
        return cls(
            name=name,
            shape=tuple(tensor.shape),
            elements=elements,
            element_size_bytes=element_size,
            logical_bytes=elements * element_size,
        )

    @classmethod
    def aggregate(
        cls, name: str, tensors: Sequence[Tensor], shape: tuple[int, ...]
    ) -> "TensorSize":
        if not tensors:
            raise ValueError("cannot aggregate an empty tensor sequence")
        element_sizes = {tensor.element_size() for tensor in tensors}
        if len(element_sizes) != 1:
            raise ValueError("aggregated tensors must have one dtype")
        elements = sum(tensor.numel() for tensor in tensors)
        expected = math.prod(shape)
        if elements != expected:
            raise ValueError(
                f"aggregate shape contains {expected} elements, observed {elements}"
            )
        element_size = element_sizes.pop()
        return cls(name, shape, elements, element_size, elements * element_size)


@dataclass(frozen=True)
class StructuralMeasurement:
    """Observed tensor shapes plus explicit operation/state accounting.

    ``intermediates`` contains logical sizes of named tensors materialized by
    an inference forward.  It is intentionally not a claim about allocator
    peak memory: lifetimes, allocator caching, views, and framework overhead
    are outside this measurement.
    """

    operator: str
    device: str
    batch_size: int
    length: int
    input_width: int
    output_width: int
    state_rank: int | None
    heads: int | None
    parameter_elements: int
    parameter_bytes: int
    output: TensorSize
    intermediates: tuple[TensorSize, ...]
    attention_matrix_elements: int
    attention_matrix_bytes: int
    streaming_state_elements: int
    streaming_state_bytes: int
    streaming_state_basis: str
    accounted_matmul_macs: int
    mac_accounting_scope: str
    sequential_recurrent_steps: int

    @property
    def materialized_intermediate_elements(self) -> int:
        return sum(item.elements for item in self.intermediates)

    @property
    def materialized_intermediate_bytes(self) -> int:
        return sum(item.logical_bytes for item in self.intermediates)

    def intermediate(self, name: str) -> TensorSize:
        for item in self.intermediates:
            if item.name == name:
                return item
        raise KeyError(name)

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["materialized_intermediate_elements"] = (
            self.materialized_intermediate_elements
        )
        result["materialized_intermediate_bytes"] = (
            self.materialized_intermediate_bytes
        )
        return result


@dataclass(frozen=True)
class RuntimeMeasurement:
    """Forward runtimes measured on CPU; each sample is per model call."""

    sample_nanoseconds: tuple[float, ...]
    median_seconds: float
    mean_seconds: float
    minimum_seconds: float
    repeats: int
    warmup_runs: int
    iterations_per_sample: int
    timer: str
    device: str
    torch_intraop_threads: int
    sampling: str
    scope: str
    measured: bool = True


@dataclass(frozen=True)
class ScalingFit:
    """Ordinary least-squares fit of ``value = coefficient * length**exponent``."""

    metric: str
    source: str
    unit: str
    exponent: float
    coefficient: float
    r_squared: float
    sample_count: int
    minimum_length: int
    maximum_length: int


@dataclass(frozen=True)
class ParameterMatch:
    input_width: int
    output_width: int
    recurrence_state_rank: int
    attention_parameter_elements: int
    recurrence_parameter_elements: int
    attention_parameter_bytes: int
    recurrence_parameter_bytes: int
    exact_parameter_match: bool
    parameter_scope: str


@dataclass(frozen=True)
class ScalingBenchmarkConfig:
    lengths: tuple[int, ...] = DEFAULT_LENGTHS
    batch_size: int = 1
    width: int = 32
    heads: int = 4
    state_rank: int | None = None
    dtype: str = "float32"
    warmup_runs: int = 3
    repeats: int = 7
    iterations_per_sample: int = 1
    torch_intraop_threads: int = 1
    seed: int = 2027

    def __post_init__(self) -> None:
        lengths = tuple(int(length) for length in self.lengths)
        object.__setattr__(self, "lengths", lengths)
        rank = self.width if self.state_rank is None else self.state_rank
        object.__setattr__(self, "state_rank", rank)

        if len(lengths) < 2:
            raise ValueError("at least two lengths are required for a scaling fit")
        if any(length < 1 for length in lengths):
            raise ValueError("all lengths must be positive")
        if tuple(sorted(set(lengths))) != lengths:
            raise ValueError("lengths must be unique and strictly increasing")
        if self.batch_size < 1 or self.width < 1:
            raise ValueError("batch_size and width must be positive")
        if self.heads < 1 or self.width % self.heads:
            raise ValueError("heads must be positive and divide width")
        if rank != self.width:
            raise ValueError(
                "exact parameter matching requires state_rank == width: "
                "attention has 4*w^2 parameters and recurrence has (w+r)^2"
            )
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {tuple(SUPPORTED_DTYPES)}")
        if self.warmup_runs < 0 or self.repeats < 1:
            raise ValueError("warmup_runs must be non-negative and repeats positive")
        if self.iterations_per_sample < 1:
            raise ValueError("iterations_per_sample must be positive")
        if self.torch_intraop_threads < 1:
            raise ValueError("torch_intraop_threads must be positive")


@dataclass(frozen=True)
class BenchmarkPoint:
    length: int
    attention_structure: StructuralMeasurement
    recurrence_structure: StructuralMeasurement
    attention_runtime: RuntimeMeasurement
    recurrence_runtime: RuntimeMeasurement

    def to_dict(self) -> dict[str, object]:
        return {
            "length": self.length,
            "attention": {
                "structure": self.attention_structure.to_dict(),
                "runtime": asdict(self.attention_runtime),
            },
            "recurrence": {
                "structure": self.recurrence_structure.to_dict(),
                "runtime": asdict(self.recurrence_runtime),
            },
        }


LIMITATIONS = (
    "Runtime covers eager PyTorch inference forwards on this CPU only; input "
    "allocation, training, optimizer state, data loading, and end-to-end latency "
    "are excluded.",
    "The attention implementation explicitly materializes dense score and "
    "probability matrices. Fused or blockwise attention can have different "
    "runtime and allocated-memory behavior.",
    "Structural bytes are logical sizes of named tensors, not process RSS, "
    "allocator-reserved memory, or an autograd peak-memory measurement.",
    "MAC accounting includes dense linear and matrix multiplications only; "
    "masking, softmax, tanh, additions, indexing, and Python dispatch are excluded.",
    "The recurrence uses a Python loop over sequence positions, so measured "
    "runtime includes that implementation's dispatch overhead.",
    "Equal widths, output shapes, and parameter counts do not establish equal "
    "task accuracy or learned-function quality.",
    "The matched parameter scope excludes embeddings, feed-forward blocks, "
    "normalization, losses, gradients, and optimizer state.",
)


@dataclass(frozen=True)
class MatchedScalingReport:
    config: ScalingBenchmarkConfig
    parameter_match: ParameterMatch
    points: tuple[BenchmarkPoint, ...]
    scaling_fits: tuple[ScalingFit, ...]
    runtime_environment: dict[str, object]
    limitations: tuple[str, ...] = LIMITATIONS

    def fit(self, metric: str) -> ScalingFit:
        for item in self.scaling_fits:
            if item.metric == metric:
                return item
        raise KeyError(metric)

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark": "matched_causal_attention_vs_fixed_rank_recurrence",
            "config": asdict(self.config),
            "parameter_match": asdict(self.parameter_match),
            "runtime_environment": self.runtime_environment,
            "points": [point.to_dict() for point in self.points],
            "scaling_fits": [asdict(item) for item in self.scaling_fits],
            "limitations": list(self.limitations),
        }


class RecurrentStep(NamedTuple):
    output: Tensor
    state: Tensor


def _validate_sequence_input(inputs: Tensor, width: int) -> tuple[int, int]:
    if inputs.ndim != 3:
        raise ValueError("input must have shape [batch, length, width]")
    batch, length, observed_width = inputs.shape
    if batch < 1 or length < 1:
        raise ValueError("batch and length dimensions must be positive")
    if observed_width != width:
        raise ValueError(f"expected input width {width}, got {observed_width}")
    if not inputs.is_floating_point():
        raise TypeError("input must use a floating-point dtype")
    return batch, length


class ExplicitCausalSelfAttention(nn.Module):
    """Bias-free dense causal self-attention with explicit attention matrices."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        if heads < 1 or width % heads:
            raise ValueError("heads must be positive and divide width")
        self.width = width
        self.output_width = width
        self.heads = heads
        self.head_width = width // heads
        self.qkv_projection = nn.Linear(width, 3 * width, bias=False)
        self.output_projection = nn.Linear(width, width, bias=False)

    def _run(
        self, inputs: Tensor, capture: bool
    ) -> tuple[Tensor, tuple[TensorSize, ...]]:
        batch, length = _validate_sequence_input(inputs, self.width)
        qkv_projected = self.qkv_projection(inputs)
        qkv = qkv_projected.reshape(
            batch, length, 3, self.heads, self.head_width
        ).permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv.unbind(dim=0)

        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores.mul_(self.head_width**-0.5)
        causal_mask = torch.ones(
            (length, length), dtype=torch.bool, device=inputs.device
        ).triu(diagonal=1)
        scores.masked_fill_(causal_mask, -torch.inf)
        probabilities = torch.softmax(scores, dim=-1)
        per_head_values = torch.matmul(probabilities, values)
        merged_values = per_head_values.transpose(1, 2).reshape(
            batch, length, self.width
        )
        output = self.output_projection(merged_values)

        if not capture:
            return output, ()

        candidates = (
            ("qkv_projection", qkv_projected),
            ("attention_scores", scores),
            ("causal_mask", causal_mask),
            ("attention_probabilities", probabilities),
            ("per_head_values", per_head_values),
            ("merged_values", merged_values),
        )
        records: list[TensorSize] = []
        seen_storages: set[tuple[int, int]] = set()
        for name, tensor in candidates:
            storage = tensor.untyped_storage()
            key = (storage.data_ptr(), storage.nbytes())
            if key in seen_storages:
                continue
            seen_storages.add(key)
            records.append(TensorSize.from_tensor(name, tensor))
        return output, tuple(records)

    def forward(self, inputs: Tensor) -> Tensor:
        output, _ = self._run(inputs, capture=False)
        return output


class FixedRankPredictiveRecurrence(nn.Module):
    """Fixed-size predictive state with per-token width-matched output."""

    def __init__(self, width: int, state_rank: int) -> None:
        super().__init__()
        if width < 1 or state_rank < 1:
            raise ValueError("width and state_rank must be positive")
        self.width = width
        self.output_width = width
        self.state_rank = state_rank
        self.input_to_state = nn.Linear(width, state_rank, bias=False)
        self.state_transition = nn.Linear(state_rank, state_rank, bias=False)
        self.state_to_output = nn.Linear(state_rank, width, bias=False)
        self.input_to_output = nn.Linear(width, width, bias=False)

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        reference = self.input_to_state.weight
        return torch.zeros(
            (batch_size, self.state_rank),
            device=reference.device if device is None else device,
            dtype=reference.dtype if dtype is None else dtype,
        )

    def _validate_state(self, state: Tensor, batch_size: int, inputs: Tensor) -> None:
        expected = (batch_size, self.state_rank)
        if tuple(state.shape) != expected:
            raise ValueError(f"expected state shape {expected}, got {tuple(state.shape)}")
        if state.device != inputs.device or state.dtype != inputs.dtype:
            raise ValueError("state and input must share device and dtype")

    def step(self, inputs: Tensor, state: Tensor) -> RecurrentStep:
        if inputs.ndim != 2 or inputs.shape[1] != self.width:
            raise ValueError(f"step input must have shape [batch, {self.width}]")
        self._validate_state(state, inputs.shape[0], inputs)
        next_state = torch.tanh(
            self.input_to_state(inputs) + self.state_transition(state)
        )
        output = self.state_to_output(next_state) + self.input_to_output(inputs)
        return RecurrentStep(output=output, state=next_state)

    def _run(
        self,
        inputs: Tensor,
        initial_state: Tensor | None,
        capture: bool,
    ) -> tuple[Tensor, Tensor, tuple[TensorSize, ...]]:
        batch, length = _validate_sequence_input(inputs, self.width)
        state = (
            self.initial_state(batch, device=inputs.device, dtype=inputs.dtype)
            if initial_state is None
            else initial_state
        )
        self._validate_state(state, batch, inputs)

        input_drives = self.input_to_state(inputs)
        skip_outputs = self.input_to_output(inputs)
        output_chunks: list[Tensor] = []
        transitioned_state: Tensor | None = None
        projected_state: Tensor | None = None
        for index in range(length):
            transitioned_state = self.state_transition(state)
            state = torch.tanh(input_drives[:, index] + transitioned_state)
            projected_state = self.state_to_output(state)
            output_chunks.append(projected_state + skip_outputs[:, index])
        output = torch.stack(output_chunks, dim=1)

        if not capture:
            return output, state, ()
        assert transitioned_state is not None and projected_state is not None
        records = (
            TensorSize.from_tensor("input_drives", input_drives),
            TensorSize.from_tensor("skip_outputs", skip_outputs),
            TensorSize.aggregate(
                "unstacked_output_chunks",
                output_chunks,
                (batch, length, self.output_width),
            ),
            TensorSize.from_tensor("one_step_transition", transitioned_state),
            TensorSize.from_tensor("one_step_projected_state", projected_state),
        )
        return output, state, records

    def forward(self, inputs: Tensor, initial_state: Tensor | None = None) -> Tensor:
        output, _, _ = self._run(inputs, initial_state, capture=False)
        return output

    def forward_with_final_state(
        self, inputs: Tensor, initial_state: Tensor | None = None
    ) -> RecurrentStep:
        output, state, _ = self._run(inputs, initial_state, capture=False)
        return RecurrentStep(output=output, state=state)

    def streaming_state_elements(self, batch_size: int = 1) -> int:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return batch_size * self.state_rank


def parameter_elements(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_bytes(model: nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )


def build_matched_models(
    width: int,
    heads: int,
    *,
    state_rank: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[ExplicitCausalSelfAttention, FixedRankPredictiveRecurrence]:
    """Build exactly parameter-matched operator cores on CPU.

    For these parameterizations attention has ``4*w^2`` parameters and the
    recurrence has ``(w+r)^2``.  Positive ranks therefore match exactly only
    when ``r == w``.
    """

    rank = width if state_rank is None else state_rank
    attention = ExplicitCausalSelfAttention(width, heads).to(
        device="cpu", dtype=dtype
    )
    recurrence = FixedRankPredictiveRecurrence(width, rank).to(
        device="cpu", dtype=dtype
    )
    attention.eval()
    recurrence.eval()
    if parameter_elements(attention) != parameter_elements(recurrence):
        raise ValueError(
            "models are not parameter matched; use state_rank == width for "
            "this operator parameterization"
        )
    return attention, recurrence


def parameter_match_accounting(
    attention: ExplicitCausalSelfAttention,
    recurrence: FixedRankPredictiveRecurrence,
) -> ParameterMatch:
    if attention.width != recurrence.width:
        raise ValueError("models must have the same input width")
    if attention.output_width != recurrence.output_width:
        raise ValueError("models must have the same output width")
    attention_count = parameter_elements(attention)
    recurrence_count = parameter_elements(recurrence)
    return ParameterMatch(
        input_width=attention.width,
        output_width=attention.output_width,
        recurrence_state_rank=recurrence.state_rank,
        attention_parameter_elements=attention_count,
        recurrence_parameter_elements=recurrence_count,
        attention_parameter_bytes=parameter_bytes(attention),
        recurrence_parameter_bytes=parameter_bytes(recurrence),
        exact_parameter_match=attention_count == recurrence_count,
        parameter_scope=(
            "bias-free sequence-mixing cores only; embeddings, normalization, "
            "feed-forward blocks, and optimizer state excluded"
        ),
    )


def _require_cpu_model(model: nn.Module, inputs: Tensor) -> None:
    if inputs.device.type != "cpu":
        raise ValueError("this benchmark measures CPU tensors only")
    for parameter in model.parameters():
        if parameter.device.type != "cpu":
            raise ValueError("this benchmark measures CPU models only")
        if parameter.dtype != inputs.dtype:
            raise ValueError("model parameters and inputs must share dtype")


@torch.inference_mode()
def measure_structural_intermediates(
    model: ExplicitCausalSelfAttention | FixedRankPredictiveRecurrence,
    inputs: Tensor,
) -> StructuralMeasurement:
    """Run one CPU forward and record named tensor sizes and operation counts."""

    _require_cpu_model(model, inputs)
    batch, length = _validate_sequence_input(inputs, model.width)
    if isinstance(model, ExplicitCausalSelfAttention):
        output, intermediates = model._run(inputs, capture=True)
        by_name = {item.name: item for item in intermediates}
        matrix_names = ("attention_scores", "attention_probabilities")
        attention_elements = sum(by_name[name].elements for name in matrix_names)
        attention_bytes = sum(by_name[name].logical_bytes for name in matrix_names)
        # Exact autoregressive attention needs all prior keys and values.
        stream_elements = 2 * batch * length * model.width
        stream_bytes = stream_elements * inputs.element_size()
        macs = (
            4 * batch * length * model.width * model.width
            + 2 * batch * length * length * model.width
        )
        return StructuralMeasurement(
            operator="explicit_causal_self_attention",
            device="cpu",
            batch_size=batch,
            length=length,
            input_width=model.width,
            output_width=model.output_width,
            state_rank=None,
            heads=model.heads,
            parameter_elements=parameter_elements(model),
            parameter_bytes=parameter_bytes(model),
            output=TensorSize.from_tensor("output", output),
            intermediates=intermediates,
            attention_matrix_elements=attention_elements,
            attention_matrix_bytes=attention_bytes,
            streaming_state_elements=stream_elements,
            streaming_state_bytes=stream_bytes,
            streaming_state_basis=(
                "accounted key/value cache for exact incremental attention; "
                "not materialized by this full-sequence forward"
            ),
            accounted_matmul_macs=macs,
            mac_accounting_scope=(
                "QKV/output projections plus dense QK^T and probability-value "
                "matmuls; non-matmul operations excluded"
            ),
            sequential_recurrent_steps=0,
        )

    if isinstance(model, FixedRankPredictiveRecurrence):
        output, final_state, intermediates = model._run(
            inputs, initial_state=None, capture=True
        )
        width = model.width
        rank = model.state_rank
        per_token_macs = width * rank + rank * rank + rank * width + width * width
        stream = TensorSize.from_tensor("streaming_state", final_state)
        return StructuralMeasurement(
            operator="fixed_rank_predictive_recurrence",
            device="cpu",
            batch_size=batch,
            length=length,
            input_width=width,
            output_width=model.output_width,
            state_rank=rank,
            heads=None,
            parameter_elements=parameter_elements(model),
            parameter_bytes=parameter_bytes(model),
            output=TensorSize.from_tensor("output", output),
            intermediates=intermediates,
            attention_matrix_elements=0,
            attention_matrix_bytes=0,
            streaming_state_elements=stream.elements,
            streaming_state_bytes=stream.logical_bytes,
            streaming_state_basis=(
                "observed final recurrent state tensor; output history is emitted, "
                "not retained as predictive state"
            ),
            accounted_matmul_macs=batch * length * per_token_macs,
            mac_accounting_scope=(
                "input/state, state/state, state/output, and input/output dense "
                "matmuls; tanh and additions excluded"
            ),
            sequential_recurrent_steps=length,
        )
    raise TypeError(f"unsupported model type: {type(model).__name__}")


def fit_scaling_exponent(
    lengths: Sequence[int],
    values: Sequence[int | float],
    *,
    metric: str = "value",
    source: str = "provided_values",
    unit: str = "",
) -> ScalingFit:
    """Fit a power law in log space without external numeric dependencies."""

    if len(lengths) != len(values):
        raise ValueError("lengths and values must have equal sizes")
    if len(lengths) < 2:
        raise ValueError("at least two observations are required")
    if any(length <= 0 for length in lengths):
        raise ValueError("lengths must be positive")
    if len(set(lengths)) != len(lengths):
        raise ValueError("lengths must be unique")
    if any(value <= 0 or not math.isfinite(float(value)) for value in values):
        raise ValueError("values must be finite and positive")

    log_lengths = [math.log(float(length)) for length in lengths]
    log_values = [math.log(float(value)) for value in values]
    mean_x = math.fsum(log_lengths) / len(log_lengths)
    mean_y = math.fsum(log_values) / len(log_values)
    centered_x = [value - mean_x for value in log_lengths]
    centered_y = [value - mean_y for value in log_values]
    denominator = math.fsum(value * value for value in centered_x)
    if denominator == 0.0:
        raise ValueError("lengths do not span a fit interval")
    exponent = math.fsum(
        left * right for left, right in zip(centered_x, centered_y)
    ) / denominator
    intercept = mean_y - exponent * mean_x
    fitted = [intercept + exponent * value for value in log_lengths]
    residual_sum = math.fsum(
        (observed - prediction) ** 2
        for observed, prediction in zip(log_values, fitted)
    )
    total_sum = math.fsum((value - mean_y) ** 2 for value in log_values)
    if total_sum <= 1e-30:
        r_squared = 1.0 if residual_sum <= 1e-30 else 0.0
    else:
        r_squared = 1.0 - residual_sum / total_sum
    return ScalingFit(
        metric=metric,
        source=source,
        unit=unit,
        exponent=exponent,
        coefficient=math.exp(intercept),
        r_squared=max(0.0, min(1.0, r_squared)),
        sample_count=len(lengths),
        minimum_length=min(lengths),
        maximum_length=max(lengths),
    )


@contextmanager
def _temporary_torch_threads(threads: int):
    previous = torch.get_num_threads()
    if previous != threads:
        torch.set_num_threads(threads)
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


def _measurement_from_samples(
    samples_ns: Sequence[float], config: ScalingBenchmarkConfig
) -> RuntimeMeasurement:
    samples = tuple(float(sample) for sample in samples_ns)
    return RuntimeMeasurement(
        sample_nanoseconds=samples,
        median_seconds=statistics.median(samples) / 1e9,
        mean_seconds=statistics.fmean(samples) / 1e9,
        minimum_seconds=min(samples) / 1e9,
        repeats=config.repeats,
        warmup_runs=config.warmup_runs,
        iterations_per_sample=config.iterations_per_sample,
        timer="time.perf_counter_ns",
        device="cpu",
        torch_intraop_threads=config.torch_intraop_threads,
        sampling="paired by length with alternating operator order",
        scope="inference-mode forward only; input allocation excluded",
    )


def _time_one_sample(function: Callable[[], Tensor], iterations: int) -> float:
    started = time.perf_counter_ns()
    result: Tensor | None = None
    for _ in range(iterations):
        result = function()
    elapsed = time.perf_counter_ns() - started
    if result is None:
        raise RuntimeError("timing sample executed no model forwards")
    return elapsed / iterations


def _measure_paired_runtime(
    attention_call: Callable[[], Tensor],
    recurrence_call: Callable[[], Tensor],
    config: ScalingBenchmarkConfig,
) -> tuple[RuntimeMeasurement, RuntimeMeasurement]:
    attention_samples: list[float] = []
    recurrence_samples: list[float] = []
    garbage_collection_was_enabled = gc.isenabled()
    with torch.inference_mode():
        for warmup in range(config.warmup_runs):
            calls = (
                (attention_call, recurrence_call)
                if warmup % 2 == 0
                else (recurrence_call, attention_call)
            )
            for function in calls:
                function()

        if garbage_collection_was_enabled:
            gc.disable()
        try:
            for repeat in range(config.repeats):
                if repeat % 2 == 0:
                    attention_samples.append(
                        _time_one_sample(
                            attention_call, config.iterations_per_sample
                        )
                    )
                    recurrence_samples.append(
                        _time_one_sample(
                            recurrence_call, config.iterations_per_sample
                        )
                    )
                else:
                    recurrence_samples.append(
                        _time_one_sample(
                            recurrence_call, config.iterations_per_sample
                        )
                    )
                    attention_samples.append(
                        _time_one_sample(
                            attention_call, config.iterations_per_sample
                        )
                    )
        finally:
            if garbage_collection_was_enabled:
                gc.enable()
    return (
        _measurement_from_samples(attention_samples, config),
        _measurement_from_samples(recurrence_samples, config),
    )


def _make_scaling_fits(points: Sequence[BenchmarkPoint]) -> tuple[ScalingFit, ...]:
    lengths = [point.length for point in points]

    def fit(
        metric: str,
        values: Sequence[int | float],
        source: str,
        unit: str,
    ) -> ScalingFit:
        return fit_scaling_exponent(
            lengths, values, metric=metric, source=source, unit=unit
        )

    return (
        fit(
            "attention_runtime_median",
            [point.attention_runtime.median_seconds for point in points],
            "measured_cpu_wall_clock",
            "seconds",
        ),
        fit(
            "recurrence_runtime_median",
            [point.recurrence_runtime.median_seconds for point in points],
            "measured_cpu_wall_clock",
            "seconds",
        ),
        fit(
            "attention_matrix_storage",
            [point.attention_structure.attention_matrix_bytes for point in points],
            "observed_tensor_shapes",
            "logical_bytes",
        ),
        fit(
            "attention_materialized_intermediates",
            [
                point.attention_structure.materialized_intermediate_bytes
                for point in points
            ],
            "observed_tensor_shapes",
            "logical_bytes",
        ),
        fit(
            "recurrence_materialized_intermediates",
            [
                point.recurrence_structure.materialized_intermediate_bytes
                for point in points
            ],
            "observed_tensor_shapes",
            "logical_bytes",
        ),
        fit(
            "attention_accounted_matmul_work",
            [point.attention_structure.accounted_matmul_macs for point in points],
            "closed_form_dense_matmul_accounting",
            "MACs",
        ),
        fit(
            "recurrence_accounted_matmul_work",
            [point.recurrence_structure.accounted_matmul_macs for point in points],
            "closed_form_dense_matmul_accounting",
            "MACs",
        ),
        fit(
            "attention_streaming_kv_cache",
            [point.attention_structure.streaming_state_bytes for point in points],
            "exact_kv_cache_shape_accounting",
            "logical_bytes",
        ),
        fit(
            "recurrence_streaming_state",
            [point.recurrence_structure.streaming_state_bytes for point in points],
            "observed_state_tensor_shape",
            "logical_bytes",
        ),
    )


def run_benchmark(
    config: ScalingBenchmarkConfig | None = None,
) -> MatchedScalingReport:
    """Measure matched models across lengths and fit runtime/structure exponents."""

    config = ScalingBenchmarkConfig() if config is None else config
    dtype = SUPPORTED_DTYPES[config.dtype]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        attention, recurrence = build_matched_models(
            config.width,
            config.heads,
            state_rank=config.state_rank,
            dtype=dtype,
        )
        generator = torch.Generator(device="cpu").manual_seed(config.seed + 1)
        points: list[BenchmarkPoint] = []
        with _temporary_torch_threads(config.torch_intraop_threads):
            for length in config.lengths:
                inputs = torch.randn(
                    (config.batch_size, length, config.width),
                    generator=generator,
                    dtype=dtype,
                    device="cpu",
                )
                attention_runtime, recurrence_runtime = _measure_paired_runtime(
                    lambda inputs=inputs: attention(inputs),
                    lambda inputs=inputs: recurrence(inputs),
                    config,
                )
                attention_structure = measure_structural_intermediates(
                    attention, inputs
                )
                recurrence_structure = measure_structural_intermediates(
                    recurrence, inputs
                )
                points.append(
                    BenchmarkPoint(
                        length=length,
                        attention_structure=attention_structure,
                        recurrence_structure=recurrence_structure,
                        attention_runtime=attention_runtime,
                        recurrence_runtime=recurrence_runtime,
                    )
                )

    match = parameter_match_accounting(attention, recurrence)
    if not match.exact_parameter_match:
        raise AssertionError("matched benchmark constructed unequal parameter counts")
    return MatchedScalingReport(
        config=config,
        parameter_match=match,
        points=tuple(points),
        scaling_fits=_make_scaling_fits(points),
        runtime_environment={
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "processor": platform.processor() or "unreported",
            "device": "cpu",
            "torch_intraop_threads": config.torch_intraop_threads,
            "timer": "time.perf_counter_ns",
            "cpu_execution_note": (
                "PyTorch eager CPU operations complete before each timed call returns"
            ),
        },
    )


def run(config: ScalingBenchmarkConfig | None = None) -> MatchedScalingReport:
    """Compatibility entry point for programmatic benchmark execution."""

    return run_benchmark(config)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dtype", choices=tuple(SUPPORTED_DTYPES), default="float32")
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--iterations-per-sample", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--indent", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    config = ScalingBenchmarkConfig(
        lengths=tuple(args.lengths),
        batch_size=args.batch_size,
        width=args.width,
        heads=args.heads,
        state_rank=args.width,
        dtype=args.dtype,
        warmup_runs=args.warmup_runs,
        repeats=args.repeats,
        iterations_per_sample=args.iterations_per_sample,
        torch_intraop_threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(run_benchmark(config).to_dict(), indent=args.indent, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
