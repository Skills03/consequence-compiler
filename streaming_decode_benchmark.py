"""Matched one-token decode benchmark for two sequence-mixing cores.

The benchmark compares:

* causal attention with an explicit key/value cache whose active prefix grows
  by one position per decode step, and
* a fixed-rank predictive recurrence whose retained state has constant shape.

Both operators consume and emit vectors of the same width.  With recurrence
rank equal to that width, both bias-free operator cores contain exactly
``4 * width**2`` parameters.  This parameter match is only an accounting
control; it is not a claim about learned-function or task-quality equivalence.

Decode latency is measured from actual eager PyTorch calls.  CUDA samples use
``torch.cuda.synchronize`` immediately before and after the timed region.
Structural MAC and retained-state fields are exact shape accounting for these
implementations, not runtime or allocator-peak estimates.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import json
import platform
import statistics
import time
from typing import Callable, NamedTuple, Sequence

import torch
from torch import Tensor, nn


DEFAULT_LENGTHS = (16, 32, 64, 128, 256, 512)
SUPPORTED_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
}


def _validate_token_input(inputs: Tensor, width: int) -> int:
    if inputs.ndim != 2:
        raise ValueError("token input must have shape [batch, width]")
    batch_size, observed_width = inputs.shape
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if observed_width != width:
        raise ValueError(f"expected input width {width}, got {observed_width}")
    if not inputs.is_floating_point():
        raise TypeError("input must use a floating-point dtype")
    return batch_size


def _validate_sequence_input(inputs: Tensor, width: int) -> tuple[int, int]:
    if inputs.ndim != 3:
        raise ValueError("input must have shape [batch, total_length, width]")
    batch_size, total_length, observed_width = inputs.shape
    if batch_size < 1 or total_length < 1:
        raise ValueError("batch size and total length must be positive")
    if observed_width != width:
        raise ValueError(f"expected input width {width}, got {observed_width}")
    if not inputs.is_floating_point():
        raise TypeError("input must use a floating-point dtype")
    return batch_size, total_length


def _validate_model_input(model: nn.Module, inputs: Tensor) -> None:
    parameters = tuple(model.parameters())
    if not parameters:
        raise ValueError("model must contain parameters")
    for parameter in parameters:
        if parameter.device != inputs.device:
            raise ValueError("model parameters and input must share a device")
        if parameter.dtype != inputs.dtype:
            raise ValueError("model parameters and input must share a dtype")


class GrowingKVCache:
    """Exact-capacity KV storage with a one-position-at-a-time active prefix.

    Storage is allocated once for an expected total decode length.  ``keys``
    and ``values`` expose only initialized positions, so their sequence extent
    grows after every ``append_`` without repeated ``torch.cat`` copies.
    """

    def __init__(
        self,
        key_storage: Tensor,
        value_storage: Tensor,
        *,
        length: int = 0,
    ) -> None:
        if key_storage.ndim != 4:
            raise ValueError(
                "KV storage must have shape [batch, heads, capacity, head_width]"
            )
        if key_storage.shape != value_storage.shape:
            raise ValueError("key and value storage must have identical shapes")
        if key_storage.device != value_storage.device:
            raise ValueError("key and value storage must share a device")
        if key_storage.dtype != value_storage.dtype:
            raise ValueError("key and value storage must share a dtype")
        if not key_storage.is_floating_point():
            raise TypeError("KV storage must use a floating-point dtype")
        if any(dimension < 1 for dimension in key_storage.shape):
            raise ValueError("all KV storage dimensions must be positive")
        if length < 0 or length > key_storage.shape[2]:
            raise ValueError("cache length must be between zero and capacity")
        self._key_storage = key_storage
        self._value_storage = value_storage
        self.length = int(length)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        heads: int,
        capacity: int,
        head_width: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> "GrowingKVCache":
        if min(batch_size, heads, capacity, head_width) < 1:
            raise ValueError("all KV cache dimensions must be positive")
        shape = (batch_size, heads, capacity, head_width)
        return cls(
            torch.empty(shape, device=device, dtype=dtype),
            torch.empty(shape, device=device, dtype=dtype),
        )

    @property
    def keys(self) -> Tensor:
        return self._key_storage[:, :, : self.length, :]

    @property
    def values(self) -> Tensor:
        return self._value_storage[:, :, : self.length, :]

    @property
    def batch_size(self) -> int:
        return self._key_storage.shape[0]

    @property
    def heads(self) -> int:
        return self._key_storage.shape[1]

    @property
    def capacity(self) -> int:
        return self._key_storage.shape[2]

    @property
    def head_width(self) -> int:
        return self._key_storage.shape[3]

    @property
    def device(self) -> torch.device:
        return self._key_storage.device

    @property
    def dtype(self) -> torch.dtype:
        return self._key_storage.dtype

    @property
    def retained_elements(self) -> int:
        return self.keys.numel() + self.values.numel()

    @property
    def retained_bytes(self) -> int:
        return self.retained_elements * self._key_storage.element_size()

    @property
    def allocated_elements(self) -> int:
        return self._key_storage.numel() + self._value_storage.numel()

    @property
    def allocated_bytes(self) -> int:
        return self.allocated_elements * self._key_storage.element_size()

    @property
    def allocated_shapes(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (tuple(self._key_storage.shape), tuple(self._value_storage.shape))

    def append_(self, key: Tensor, value: Tensor) -> None:
        expected = (self.batch_size, self.heads, self.head_width)
        if tuple(key.shape) != expected or tuple(value.shape) != expected:
            raise ValueError(
                f"key and value must both have shape {expected}, got "
                f"{tuple(key.shape)} and {tuple(value.shape)}"
            )
        if key.device != self.device or value.device != self.device:
            raise ValueError("key, value, and cache must share a device")
        if key.dtype != self.dtype or value.dtype != self.dtype:
            raise ValueError("key, value, and cache must share a dtype")
        if self.length >= self.capacity:
            raise ValueError("KV cache capacity exceeded")
        self._key_storage[:, :, self.length, :].copy_(key)
        self._value_storage[:, :, self.length, :].copy_(value)
        self.length += 1

    def reset_(self) -> None:
        """Reset the logical cache length without reallocating storage."""

        self.length = 0


class AttentionDecodeStep(NamedTuple):
    output: Tensor
    cache: GrowingKVCache


class AttentionDecodeResult(NamedTuple):
    output: Tensor
    cache: GrowingKVCache


class RecurrentDecodeStep(NamedTuple):
    output: Tensor
    state: Tensor


class RecurrentDecodeResult(NamedTuple):
    output: Tensor
    state: Tensor


class ExplicitKVCacheAttention(nn.Module):
    """Bias-free causal attention decoded against an explicit growing KV cache."""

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
        self.scale = self.head_width**-0.5
        self.qkv_projection = nn.Linear(width, 3 * width, bias=False)
        self.output_projection = nn.Linear(width, width, bias=False)

    def initial_cache(
        self,
        batch_size: int,
        max_length: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> GrowingKVCache:
        reference = self.qkv_projection.weight
        return GrowingKVCache.allocate(
            batch_size,
            self.heads,
            max_length,
            self.head_width,
            device=reference.device if device is None else device,
            dtype=reference.dtype if dtype is None else dtype,
        )

    def _validate_cache(
        self, cache: GrowingKVCache, batch_size: int, inputs: Tensor
    ) -> None:
        if cache.batch_size != batch_size:
            raise ValueError("cache and token input must have the same batch size")
        if cache.heads != self.heads or cache.head_width != self.head_width:
            raise ValueError("cache head dimensions do not match the model")
        if cache.device != inputs.device or cache.dtype != inputs.dtype:
            raise ValueError("cache and token input must share device and dtype")

    def _step(self, inputs: Tensor, cache: GrowingKVCache) -> AttentionDecodeStep:
        batch_size = _validate_token_input(inputs, self.width)
        self._validate_cache(cache, batch_size, inputs)

        projected = self.qkv_projection(inputs)
        queries, keys, values = projected.reshape(
            batch_size, 3, self.heads, self.head_width
        ).unbind(dim=1)
        cache.append_(keys, values)

        scores = torch.matmul(
            queries.unsqueeze(-2), cache.keys.transpose(-2, -1)
        )
        scores.mul_(self.scale)
        probabilities = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(probabilities, cache.values)
        merged = mixed.squeeze(-2).reshape(batch_size, self.width)
        output = self.output_projection(merged)
        return AttentionDecodeStep(output=output, cache=cache)

    @torch.inference_mode()
    def step(self, inputs: Tensor, cache: GrowingKVCache) -> AttentionDecodeStep:
        """Decode one token and append its key/value vectors to ``cache``."""

        _validate_model_input(self, inputs)
        return self._step(inputs, cache)

    @torch.inference_mode()
    def decode_with_cache(self, inputs: Tensor) -> AttentionDecodeResult:
        batch_size, total_length = _validate_sequence_input(inputs, self.width)
        _validate_model_input(self, inputs)
        cache = self.initial_cache(
            batch_size,
            total_length,
            device=inputs.device,
            dtype=inputs.dtype,
        )
        outputs = torch.empty(
            (batch_size, total_length, self.output_width),
            device=inputs.device,
            dtype=inputs.dtype,
        )
        for position in range(total_length):
            step = self._step(inputs[:, position, :], cache)
            outputs[:, position, :].copy_(step.output)
        return AttentionDecodeResult(output=outputs, cache=cache)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.decode_with_cache(inputs).output


class FixedRankPredictiveRecurrence(nn.Module):
    """Bias-free recurrence with a fixed-rank state and width-sized output."""

    def __init__(self, width: int, state_rank: int) -> None:
        super().__init__()
        if width < 1 or state_rank < 1:
            raise ValueError("width and state rank must be positive")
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
            raise ValueError("batch size must be positive")
        reference = self.input_to_state.weight
        return torch.zeros(
            (batch_size, self.state_rank),
            device=reference.device if device is None else device,
            dtype=reference.dtype if dtype is None else dtype,
        )

    def _validate_state(self, state: Tensor, batch_size: int, inputs: Tensor) -> None:
        expected = (batch_size, self.state_rank)
        if tuple(state.shape) != expected:
            raise ValueError(
                f"expected state shape {expected}, got {tuple(state.shape)}"
            )
        if state.device != inputs.device or state.dtype != inputs.dtype:
            raise ValueError("state and token input must share device and dtype")

    def _step(self, inputs: Tensor, state: Tensor) -> RecurrentDecodeStep:
        batch_size = _validate_token_input(inputs, self.width)
        self._validate_state(state, batch_size, inputs)
        next_state = torch.tanh(
            self.input_to_state(inputs) + self.state_transition(state)
        )
        output = self.state_to_output(next_state) + self.input_to_output(inputs)
        return RecurrentDecodeStep(output=output, state=next_state)

    @torch.inference_mode()
    def step(self, inputs: Tensor, state: Tensor) -> RecurrentDecodeStep:
        """Decode one token and return the next fixed-shape state."""

        _validate_model_input(self, inputs)
        return self._step(inputs, state)

    @torch.inference_mode()
    def decode_with_state(
        self, inputs: Tensor, initial_state: Tensor | None = None
    ) -> RecurrentDecodeResult:
        batch_size, total_length = _validate_sequence_input(inputs, self.width)
        _validate_model_input(self, inputs)
        state = (
            self.initial_state(
                batch_size, device=inputs.device, dtype=inputs.dtype
            )
            if initial_state is None
            else initial_state
        )
        self._validate_state(state, batch_size, inputs)
        outputs = torch.empty(
            (batch_size, total_length, self.output_width),
            device=inputs.device,
            dtype=inputs.dtype,
        )
        for position in range(total_length):
            step = self._step(inputs[:, position, :], state)
            state = step.state
            outputs[:, position, :].copy_(step.output)
        return RecurrentDecodeResult(output=outputs, state=state)

    def forward(
        self, inputs: Tensor, initial_state: Tensor | None = None
    ) -> Tensor:
        return self.decode_with_state(inputs, initial_state).output


def parameter_elements(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def parameter_bytes(model: nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )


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


def build_matched_models(
    width: int,
    heads: int,
    *,
    state_rank: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[ExplicitKVCacheAttention, FixedRankPredictiveRecurrence]:
    """Construct equal-width, equal-output, exactly parameter-matched cores."""

    rank = width if state_rank is None else state_rank
    attention = ExplicitKVCacheAttention(width, heads).to(device=device, dtype=dtype)
    recurrence = FixedRankPredictiveRecurrence(width, rank).to(
        device=device, dtype=dtype
    )
    attention.eval()
    recurrence.eval()
    if parameter_elements(attention) != parameter_elements(recurrence):
        raise ValueError(
            "models are not parameter matched; state_rank must equal width for "
            "these sequence-mixing parameterizations"
        )
    return attention, recurrence


def parameter_match_accounting(
    attention: ExplicitKVCacheAttention,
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
            "all bias-free parameters in each sequence-mixing operator core; "
            "embeddings, normalization, feed-forward blocks, token sampling, "
            "and optimizer state excluded"
        ),
    )


@dataclass(frozen=True)
class StructuralMeasurement:
    """Exact tensor-shape and dense-matmul accounting for one full decode."""

    operator: str
    device: str
    dtype: str
    batch_size: int
    total_length: int
    input_width: int
    output_width: int
    heads: int | None
    state_rank: int | None
    parameter_elements: int
    parameter_bytes: int
    output_shape: tuple[int, ...]
    decode_steps: int
    attention_query_key_pairs: int
    projection_macs: int
    sequence_mixing_macs: int
    total_matmul_macs: int
    retained_state_kind: str
    retained_state_shapes: tuple[tuple[int, ...], ...]
    retained_state_elements: int
    retained_state_bytes: int
    allocated_state_shapes: tuple[tuple[int, ...], ...]
    allocated_state_elements: int
    allocated_state_bytes: int
    work_source: str
    work_accounting_scope: str
    state_source: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@torch.inference_mode()
def measure_decode_structure(
    model: ExplicitKVCacheAttention | FixedRankPredictiveRecurrence,
    inputs: Tensor,
) -> StructuralMeasurement:
    """Run incremental decode and account for work and final retained state."""

    _validate_model_input(model, inputs)
    batch_size, total_length = _validate_sequence_input(inputs, model.width)
    dtype_name = str(inputs.dtype).removeprefix("torch.")

    if isinstance(model, ExplicitKVCacheAttention):
        result = model.decode_with_cache(inputs)
        cache = result.cache
        if cache.length != total_length:
            raise AssertionError("attention decode did not fill the expected cache")
        query_key_pairs = (
            batch_size
            * model.heads
            * total_length
            * (total_length + 1)
            // 2
        )
        sequence_mixing_macs = 2 * query_key_pairs * model.head_width
        projection_macs = 4 * batch_size * total_length * model.width**2
        return StructuralMeasurement(
            operator="explicit_growing_kv_causal_attention",
            device=str(inputs.device),
            dtype=dtype_name,
            batch_size=batch_size,
            total_length=total_length,
            input_width=model.width,
            output_width=model.output_width,
            heads=model.heads,
            state_rank=None,
            parameter_elements=parameter_elements(model),
            parameter_bytes=parameter_bytes(model),
            output_shape=tuple(result.output.shape),
            decode_steps=total_length,
            attention_query_key_pairs=query_key_pairs,
            projection_macs=projection_macs,
            sequence_mixing_macs=sequence_mixing_macs,
            total_matmul_macs=projection_macs + sequence_mixing_macs,
            retained_state_kind="active_key_value_cache",
            retained_state_shapes=(tuple(cache.keys.shape), tuple(cache.values.shape)),
            retained_state_elements=cache.retained_elements,
            retained_state_bytes=cache.retained_bytes,
            allocated_state_shapes=cache.allocated_shapes,
            allocated_state_elements=cache.allocated_elements,
            allocated_state_bytes=cache.allocated_bytes,
            work_source="exact_dense_matmul_shape_accounting",
            work_accounting_scope=(
                "per-token QKV/output projections, query-key products, and "
                "probability-value products; softmax, scaling, copies, "
                "allocation, indexing, and Python dispatch excluded"
            ),
            state_source=(
                "observed final active KV views and exact-capacity backing "
                "storage; emitted output history excluded"
            ),
        )

    if isinstance(model, FixedRankPredictiveRecurrence):
        result = model.decode_with_state(inputs)
        rank = model.state_rank
        projection_macs = batch_size * total_length * (
            model.width * rank + rank * model.width + model.width**2
        )
        sequence_mixing_macs = batch_size * total_length * rank**2
        state_shape = tuple(result.state.shape)
        state_elements = result.state.numel()
        state_bytes = state_elements * result.state.element_size()
        return StructuralMeasurement(
            operator="fixed_rank_predictive_recurrence",
            device=str(inputs.device),
            dtype=dtype_name,
            batch_size=batch_size,
            total_length=total_length,
            input_width=model.width,
            output_width=model.output_width,
            heads=None,
            state_rank=rank,
            parameter_elements=parameter_elements(model),
            parameter_bytes=parameter_bytes(model),
            output_shape=tuple(result.output.shape),
            decode_steps=total_length,
            attention_query_key_pairs=0,
            projection_macs=projection_macs,
            sequence_mixing_macs=sequence_mixing_macs,
            total_matmul_macs=projection_macs + sequence_mixing_macs,
            retained_state_kind="fixed_rank_recurrent_state",
            retained_state_shapes=(state_shape,),
            retained_state_elements=state_elements,
            retained_state_bytes=state_bytes,
            allocated_state_shapes=(state_shape,),
            allocated_state_elements=state_elements,
            allocated_state_bytes=state_bytes,
            work_source="exact_dense_matmul_shape_accounting",
            work_accounting_scope=(
                "per-token input/state, state/state, state/output, and "
                "input/output products; tanh, additions, allocation, indexing, "
                "copies, and Python dispatch excluded"
            ),
            state_source=(
                "observed final recurrent state tensor; emitted output history "
                "excluded"
            ),
        )

    raise TypeError(f"unsupported model type: {type(model).__name__}")


@dataclass(frozen=True)
class RuntimeMeasurement:
    """Measured wall-clock samples for complete incremental decodes."""

    sample_nanoseconds: tuple[float, ...]
    median_seconds: float
    mean_seconds: float
    minimum_seconds: float
    repeats: int
    warmup_runs: int
    iterations_per_sample: int
    timer: str
    source: str
    device: str
    cuda_synchronized: bool
    synchronization: str
    torch_intraop_threads: int
    sampling: str
    scope: str
    measured: bool = True


@dataclass(frozen=True)
class StreamingDecodeConfig:
    lengths: tuple[int, ...] = DEFAULT_LENGTHS
    batch_size: int = 1
    width: int = 32
    heads: int = 4
    state_rank: int | None = None
    dtype: str = "float32"
    devices: tuple[str, ...] = ("cpu",)
    warmup_runs: int = 3
    repeats: int = 7
    iterations_per_sample: int = 1
    torch_intraop_threads: int = 1
    seed: int = 2029

    def __post_init__(self) -> None:
        lengths = tuple(int(length) for length in self.lengths)
        devices = tuple(_canonical_device_name(device) for device in self.devices)
        rank = self.width if self.state_rank is None else self.state_rank
        object.__setattr__(self, "lengths", lengths)
        object.__setattr__(self, "devices", devices)
        object.__setattr__(self, "state_rank", rank)

        if not lengths or any(length < 1 for length in lengths):
            raise ValueError("at least one positive total length is required")
        if tuple(sorted(set(lengths))) != lengths:
            raise ValueError("lengths must be unique and strictly increasing")
        if not devices or len(set(devices)) != len(devices):
            raise ValueError("devices must be non-empty and unique")
        if self.batch_size < 1 or self.width < 1:
            raise ValueError("batch size and width must be positive")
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
            raise ValueError("warmup runs must be non-negative and repeats positive")
        if self.iterations_per_sample < 1:
            raise ValueError("iterations per sample must be positive")
        if self.torch_intraop_threads < 1:
            raise ValueError("torch intraop threads must be positive")

    @property
    def total_lengths(self) -> tuple[int, ...]:
        return self.lengths


@dataclass(frozen=True)
class BenchmarkPoint:
    device: str
    total_length: int
    attention_structure: StructuralMeasurement
    recurrence_structure: StructuralMeasurement
    attention_runtime: RuntimeMeasurement
    recurrence_runtime: RuntimeMeasurement

    def to_dict(self) -> dict[str, object]:
        return {
            "device": self.device,
            "total_length": self.total_length,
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
    "Equal widths, output shapes, and sequence-mixing parameter counts do not "
    "establish equal task quality, learned functions, or modeling capability.",
    "Reported latency values are raw measurements for the listed device and "
    "configuration; the report encodes no unmeasured speed conclusion.",
    "Timing covers eager PyTorch token-by-token decode, including output and "
    "cache/state tensor allocation, but excluding model construction, input "
    "allocation or transfer, tokenization, sampling, and host application work.",
    "The Python decode loops and framework dispatch are part of measured latency; "
    "compiled, fused, paged, or batched production kernels can behave differently.",
    "Structural MAC fields count dense multiply-accumulates only. They exclude "
    "softmax, nonlinearities, additions, indexing, copies, and memory traffic.",
    "Retained-state bytes are logical tensor bytes, not process RSS, allocator "
    "reserved memory, or peak temporary memory.",
    "CUDA allocation calls occur inside the measured decode, but physical device "
    "allocation can be served by PyTorch's caching allocator after warmup.",
)


@dataclass(frozen=True)
class StreamingDecodeReport:
    config: StreamingDecodeConfig
    parameter_match: ParameterMatch
    points: tuple[BenchmarkPoint, ...]
    runtime_environment: dict[str, object]
    limitations: tuple[str, ...] = LIMITATIONS

    def points_for_device(self, device: str) -> tuple[BenchmarkPoint, ...]:
        canonical = _canonical_device_name(device)
        return tuple(point for point in self.points if point.device == canonical)

    def to_dict(self) -> dict[str, object]:
        return {
            "benchmark": (
                "matched_incremental_causal_attention_kv_vs_fixed_rank_recurrence"
            ),
            "config": asdict(self.config),
            "parameter_match": asdict(self.parameter_match),
            "runtime_environment": self.runtime_environment,
            "points": [point.to_dict() for point in self.points],
            "limitations": list(self.limitations),
        }


def _canonical_device_name(device_name: str) -> str:
    try:
        device = torch.device(str(device_name).strip().lower())
    except (RuntimeError, TypeError) as error:
        raise ValueError(f"invalid device {device_name!r}") from error
    if device.type == "cpu":
        if device.index is not None:
            raise ValueError("indexed CPU devices are not supported")
        return "cpu"
    if device.type == "cuda":
        return f"cuda:{0 if device.index is None else device.index}"
    raise ValueError("only CPU and CUDA devices are supported")


def _require_available_device(device_name: str) -> torch.device:
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {device_name} was requested but CUDA is unavailable"
            )
        assert device.index is not None
        if device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device {device_name} was requested, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are available"
            )
    return device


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


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_one_sample(
    function: Callable[[], Tensor],
    iterations: int,
    device: torch.device,
) -> float:
    _synchronize(device)
    started = time.perf_counter_ns()
    result: Tensor | None = None
    for _ in range(iterations):
        result = function()
    _synchronize(device)
    elapsed = time.perf_counter_ns() - started
    if result is None:
        raise RuntimeError("timing sample executed no decode calls")
    return elapsed / iterations


def _runtime_from_samples(
    samples_ns: Sequence[float],
    config: StreamingDecodeConfig,
    device: torch.device,
) -> RuntimeMeasurement:
    samples = tuple(float(sample) for sample in samples_ns)
    is_cuda = device.type == "cuda"
    return RuntimeMeasurement(
        sample_nanoseconds=samples,
        median_seconds=statistics.median(samples) / 1e9,
        mean_seconds=statistics.fmean(samples) / 1e9,
        minimum_seconds=min(samples) / 1e9,
        repeats=config.repeats,
        warmup_runs=config.warmup_runs,
        iterations_per_sample=config.iterations_per_sample,
        timer="time.perf_counter_ns",
        source=(
            "measured_synchronized_cuda_wall_clock"
            if is_cuda
            else "measured_cpu_wall_clock"
        ),
        device=str(device),
        cuda_synchronized=is_cuda,
        synchronization=(
            "torch.cuda.synchronize(device) before timer start and before timer stop"
            if is_cuda
            else "none; eager PyTorch CPU calls complete synchronously"
        ),
        torch_intraop_threads=config.torch_intraop_threads,
        sampling="paired by length with alternating operator order",
        scope=(
            "one complete token-by-token decode per iteration; cache/state and "
            "output allocation included; model and input allocation excluded"
        ),
    )


def _measure_paired_runtime(
    attention_call: Callable[[], Tensor],
    recurrence_call: Callable[[], Tensor],
    config: StreamingDecodeConfig,
    device: torch.device,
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
                _synchronize(device)

        if garbage_collection_was_enabled:
            gc.disable()
        try:
            for repeat in range(config.repeats):
                if repeat % 2 == 0:
                    attention_samples.append(
                        _time_one_sample(
                            attention_call,
                            config.iterations_per_sample,
                            device,
                        )
                    )
                    recurrence_samples.append(
                        _time_one_sample(
                            recurrence_call,
                            config.iterations_per_sample,
                            device,
                        )
                    )
                else:
                    recurrence_samples.append(
                        _time_one_sample(
                            recurrence_call,
                            config.iterations_per_sample,
                            device,
                        )
                    )
                    attention_samples.append(
                        _time_one_sample(
                            attention_call,
                            config.iterations_per_sample,
                            device,
                        )
                    )
        finally:
            if garbage_collection_was_enabled:
                gc.enable()

    return (
        _runtime_from_samples(attention_samples, config, device),
        _runtime_from_samples(recurrence_samples, config, device),
    )


def _runtime_environment(config: StreamingDecodeConfig) -> dict[str, object]:
    gpu_names = {
        device_name: torch.cuda.get_device_name(torch.device(device_name))
        for device_name in config.devices
        if torch.device(device_name).type == "cuda"
    }
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "processor": platform.processor() or "unreported",
        "devices_measured": list(config.devices),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_names": gpu_names,
        "cpu_timer": "time.perf_counter_ns",
        "cuda_timer": (
            "time.perf_counter_ns with torch.cuda.synchronize before and after"
        ),
        "torch_intraop_threads": config.torch_intraop_threads,
    }


def run_benchmark(
    config: StreamingDecodeConfig | None = None,
) -> StreamingDecodeReport:
    """Measure matched incremental decodes for every configured device/length."""

    config = StreamingDecodeConfig() if config is None else config
    dtype = SUPPORTED_DTYPES[config.dtype]
    points: list[BenchmarkPoint] = []
    shared_match: ParameterMatch | None = None

    with _temporary_torch_threads(config.torch_intraop_threads):
        for device_name in config.devices:
            device = _require_available_device(device_name)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                attention, recurrence = build_matched_models(
                    config.width,
                    config.heads,
                    state_rank=config.state_rank,
                    device=device,
                    dtype=dtype,
                )
                match = parameter_match_accounting(attention, recurrence)
                if not match.exact_parameter_match:
                    raise AssertionError(
                        "matched benchmark constructed unequal parameter counts"
                    )
                if shared_match is None:
                    shared_match = match
                elif shared_match != match:
                    raise AssertionError("parameter accounting changed across devices")

                input_generator = torch.Generator(device="cpu").manual_seed(
                    config.seed + 1
                )
                for total_length in config.lengths:
                    cpu_inputs = torch.randn(
                        (config.batch_size, total_length, config.width),
                        generator=input_generator,
                        device="cpu",
                        dtype=dtype,
                    )
                    inputs = cpu_inputs.to(device=device)
                    attention_runtime, recurrence_runtime = _measure_paired_runtime(
                        lambda inputs=inputs: attention(inputs),
                        lambda inputs=inputs: recurrence(inputs),
                        config,
                        device,
                    )
                    attention_structure = measure_decode_structure(attention, inputs)
                    recurrence_structure = measure_decode_structure(recurrence, inputs)
                    _synchronize(device)
                    points.append(
                        BenchmarkPoint(
                            device=device_name,
                            total_length=total_length,
                            attention_structure=attention_structure,
                            recurrence_structure=recurrence_structure,
                            attention_runtime=attention_runtime,
                            recurrence_runtime=recurrence_runtime,
                        )
                    )

    if shared_match is None:
        raise AssertionError("benchmark produced no parameter accounting")
    return StreamingDecodeReport(
        config=config,
        parameter_match=shared_match,
        points=tuple(points),
        runtime_environment=_runtime_environment(config),
    )


def run(config: StreamingDecodeConfig | None = None) -> StreamingDecodeReport:
    """Programmatic compatibility entry point."""

    return run_benchmark(config)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dtype", choices=tuple(SUPPORTED_DTYPES), default="float32")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=("cpu",),
        help="CPU and/or CUDA devices, for example: cpu cuda:0",
    )
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--iterations-per-sample", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--indent", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    config = StreamingDecodeConfig(
        lengths=tuple(args.lengths),
        batch_size=args.batch_size,
        width=args.width,
        heads=args.heads,
        state_rank=args.width,
        dtype=args.dtype,
        devices=tuple(args.devices),
        warmup_runs=args.warmup_runs,
        repeats=args.repeats,
        iterations_per_sample=args.iterations_per_sample,
        torch_intraop_threads=args.threads,
        seed=args.seed,
    )
    print(
        json.dumps(
            run_benchmark(config).to_dict(), indent=args.indent, sort_keys=True
        )
    )
    return 0


# Descriptive aliases for callers that prefer shorter names.
StreamingCausalAttention = ExplicitKVCacheAttention
DecodeBenchmarkConfig = StreamingDecodeConfig


__all__ = [
    "AttentionDecodeResult",
    "AttentionDecodeStep",
    "BenchmarkPoint",
    "DecodeBenchmarkConfig",
    "ExplicitKVCacheAttention",
    "FixedRankPredictiveRecurrence",
    "GrowingKVCache",
    "LIMITATIONS",
    "ParameterMatch",
    "RecurrentDecodeResult",
    "RecurrentDecodeStep",
    "RuntimeMeasurement",
    "StreamingCausalAttention",
    "StreamingDecodeConfig",
    "StreamingDecodeReport",
    "StructuralMeasurement",
    "build_matched_models",
    "main",
    "measure_decode_structure",
    "parameter_bytes",
    "parameter_elements",
    "parameter_match_accounting",
    "run",
    "run_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
