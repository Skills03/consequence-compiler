"""Train matched sequence models on the controlled predictive-text benchmark.

The training path deliberately receives only observable input tokens and the
sampled next-observation target. Exact target probabilities remain in
``predictive_text_benchmark`` and are read only after every model has finished
training, when oracle KL, Brier score, and expected NLL are computed.

The command-line entry point selects CUDA when it is available. Unit tests can
construct a small ``TrainingBenchmarkConfig`` with ``device="cpu"``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterator, Literal, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from invariant_predictive_model import InvariantPredictiveModel
from minimal_quotient_discovery_test import TerminalTransformer
from predictive_text_benchmark import (
    BenchmarkConfig,
    EVENT_TO_ID,
    RECURRENT_PAD_ID,
    RECURRENT_VOCAB_SIZE,
    TERMINAL_EVENT_CODE_WIDTH,
    TERMINAL_PAD_ID,
    TERMINAL_QUERY_ID,
    TextPredictionExample,
    evaluate_predictions,
    generate_benchmark,
    pack_recurrent,
    pack_terminal_transformer,
    validate_terminal_transformer,
)


INVARIANT_MODEL = "invariant"
TRANSFORMER_MODEL = "terminal_transformer"
GRU_MODEL = "gru"
MODEL_ORDER = (INVARIANT_MODEL, TRANSFORMER_MODEL, GRU_MODEL)

LIMITATIONS = (
    "This is a small synthetic four-state, binary-target task; it does not establish "
    "natural-language or general world-model performance.",
    "A single seeded run has sampled-label noise and no confidence intervals; model "
    "rankings can change with seeds and optimizer settings.",
    "Parameter matching is approximate and does not match FLOPs, optimizer-state "
    "memory, tokenization, or architecture-specific inductive bias.",
    "The imported InvariantPredictiveModel includes a next-symbol head that is counted "
    "but receives no loss on this binary consequence task.",
    "TerminalTransformer uses two bit tokens plus a query per event history, while the "
    "recurrent models use one token per event.",
    "The repository TerminalTransformer has no incremental step API. Its reported "
    "retained memory is only the full-prefix input lower bound, not an attention-activation "
    "or process-RSS measurement.",
    "Recurrent streaming bytes count persistent state tensors only. CUDA peak deltas, "
    "when present, are allocator measurements and exclude already-allocated parameters.",
)

InputEncoding = Literal["event", "terminal_bits"]


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_positive(name: str, value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


@dataclass(frozen=True)
class TrainingBenchmarkConfig:
    """Training, matching, runtime, and dataset settings."""

    seed: int = 1729
    epochs: int = 20
    batch_size: int = 64
    evaluation_batch_size: int = 128
    learning_rate: float = 3e-3
    weight_decay: float = 0.0
    gradient_clip_norm: float = 1.0
    invariant_state_size: int = 32
    parameter_match_tolerance: float = 0.10
    transformer_max_layers: int = 8
    transformer_max_width: int = 128
    gru_max_dimension: int = 128
    streaming_short_tokens: int = 8
    device: str = "auto"
    deterministic: bool = True
    cpu_threads: int | None = None
    dataset_config: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        _positive_int("epochs", self.epochs)
        _positive_int("batch_size", self.batch_size)
        _positive_int("evaluation_batch_size", self.evaluation_batch_size)
        _positive_int("invariant_state_size", self.invariant_state_size)
        _positive_int("transformer_max_layers", self.transformer_max_layers)
        _positive_int("transformer_max_width", self.transformer_max_width)
        _positive_int("gru_max_dimension", self.gru_max_dimension)
        _positive_int("streaming_short_tokens", self.streaming_short_tokens)
        _finite_positive("learning_rate", self.learning_rate)
        _finite_positive("gradient_clip_norm", self.gradient_clip_norm)
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not math.isfinite(self.parameter_match_tolerance) or not (
            0.0 <= self.parameter_match_tolerance < 1.0
        ):
            raise ValueError("parameter_match_tolerance must be in [0, 1)")
        if self.invariant_state_size < 8:
            raise ValueError("invariant_state_size must be at least 8 for viable matching")
        if self.transformer_max_width < 4:
            raise ValueError("transformer_max_width must be at least 4")
        if self.gru_max_dimension < 4:
            raise ValueError("gru_max_dimension must be at least 4")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be one of: auto, cpu, cuda")
        if self.cpu_threads is not None:
            _positive_int("cpu_threads", self.cpu_threads)
        if not isinstance(self.deterministic, bool):
            raise TypeError("deterministic must be a bool")

    @property
    def resolved_dataset_config(self) -> BenchmarkConfig:
        """Use one seed for dataset generation, batching, and initialization."""

        return replace(self.dataset_config, seed=self.seed)


@dataclass(frozen=True)
class ObservableTrainingExample:
    """The complete training-facing record: visible history and sampled target."""

    example_id: str
    input_tokens: tuple[str, ...]
    target_index: int


def observable_training_examples(
    examples: Sequence[TextPredictionExample],
) -> tuple[ObservableTrainingExample, ...]:
    """Strip benchmark examples to fields permitted during optimization."""

    return tuple(
        ObservableTrainingExample(
            example_id=example.example_id,
            input_tokens=example.input_tokens,
            target_index=example.target_index,
        )
        for example in examples
    )


@dataclass(frozen=True)
class RecurrentTrainingBatch:
    tokens: Tensor
    lengths: Tensor
    labels: Tensor
    semantic_token_count: int
    model_token_count: int
    dense_token_count: int


@dataclass(frozen=True)
class TerminalTrainingBatch:
    tokens: Tensor
    query_positions: Tensor
    padding_mask: Tensor
    labels: Tensor
    semantic_token_count: int
    model_token_count: int
    dense_token_count: int


TrainingBatch = RecurrentTrainingBatch | TerminalTrainingBatch


def _require_observable_examples(
    examples: Sequence[ObservableTrainingExample],
) -> Sequence[ObservableTrainingExample]:
    if not examples:
        raise ValueError("at least one observable training example is required")
    return examples


def pack_training_recurrent(
    examples: Sequence[ObservableTrainingExample],
) -> RecurrentTrainingBatch:
    """Pack event tokens without constructing an oracle-probability tensor."""

    examples = _require_observable_examples(examples)
    width = max(len(example.input_tokens) for example in examples)
    tokens = torch.full(
        (len(examples), width), RECURRENT_PAD_ID, dtype=torch.long, device="cpu"
    )
    lengths = torch.empty(len(examples), dtype=torch.long, device="cpu")
    labels = torch.empty(len(examples), dtype=torch.long, device="cpu")
    semantic_tokens = 0
    for row, example in enumerate(examples):
        encoded = [EVENT_TO_ID[token] for token in example.input_tokens]
        length = len(encoded)
        tokens[row, :length] = torch.tensor(encoded, dtype=torch.long)
        lengths[row] = length
        labels[row] = example.target_index
        semantic_tokens += length
    return RecurrentTrainingBatch(
        tokens=tokens,
        lengths=lengths,
        labels=labels,
        semantic_token_count=semantic_tokens,
        model_token_count=semantic_tokens,
        dense_token_count=tokens.numel(),
    )


def _terminal_bits(token: str) -> tuple[int, int]:
    value = EVENT_TO_ID[token]
    return value >> 1, value & 1


def pack_training_terminal(
    examples: Sequence[ObservableTrainingExample],
) -> TerminalTrainingBatch:
    """Match ``pack_terminal_transformer`` without carrying evaluation oracles."""

    examples = _require_observable_examples(examples)
    encoded_lengths = [
        TERMINAL_EVENT_CODE_WIDTH * len(example.input_tokens) for example in examples
    ]
    width = max(encoded_lengths) + 1
    tokens = torch.full(
        (len(examples), width), TERMINAL_PAD_ID, dtype=torch.long, device="cpu"
    )
    padding_mask = torch.ones_like(tokens, dtype=torch.bool)
    query_positions = torch.empty(len(examples), dtype=torch.long, device="cpu")
    labels = torch.empty(len(examples), dtype=torch.long, device="cpu")
    semantic_tokens = 0
    model_tokens = 0
    for row, example in enumerate(examples):
        encoded = [bit for token in example.input_tokens for bit in _terminal_bits(token)]
        length = len(encoded)
        tokens[row, :length] = torch.tensor(encoded, dtype=torch.long)
        tokens[row, length] = TERMINAL_QUERY_ID
        padding_mask[row, : length + 1] = False
        query_positions[row] = length
        labels[row] = example.target_index
        semantic_tokens += len(example.input_tokens)
        model_tokens += length + 1
    return TerminalTrainingBatch(
        tokens=tokens,
        query_positions=query_positions,
        padding_mask=padding_mask,
        labels=labels,
        semantic_token_count=semantic_tokens,
        model_token_count=model_tokens,
        dense_token_count=tokens.numel(),
    )


def _derived_seed(seed: int, purpose: str) -> int:
    digest = sha256(f"predictive-training-v1:{seed}:{purpose}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def observable_fingerprint(examples: Sequence[ObservableTrainingExample]) -> str:
    """Hash only fields that the training path is allowed to inspect."""

    digest = sha256()
    for example in examples:
        record = [example.example_id, list(example.input_tokens), example.target_index]
        digest.update(json.dumps(record, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class BatchSchedule:
    epoch_batches: tuple[tuple[tuple[int, ...], ...], ...]
    fingerprint: str


def build_batch_schedule(
    example_count: int, batch_size: int, epochs: int, seed: int
) -> BatchSchedule:
    """Create one deterministic shuffled schedule shared by all models."""

    _positive_int("example_count", example_count)
    _positive_int("batch_size", batch_size)
    _positive_int("epochs", epochs)
    rng = random.Random(_derived_seed(seed, "batch-order"))
    all_epochs: list[tuple[tuple[int, ...], ...]] = []
    digest = sha256()
    for epoch in range(epochs):
        indices = list(range(example_count))
        rng.shuffle(indices)
        batches = tuple(
            tuple(indices[start : start + batch_size])
            for start in range(0, example_count, batch_size)
        )
        all_epochs.append(batches)
        digest.update(f"epoch:{epoch}:".encode("ascii"))
        digest.update(json.dumps(batches, separators=(",", ":")).encode("ascii"))
    return BatchSchedule(tuple(all_epochs), digest.hexdigest())


class InvariantTextPredictor(nn.Module):
    """Length-aware binary adapter around ``InvariantPredictiveModel``."""

    def __init__(self, state_size: int) -> None:
        super().__init__()
        self.core = InvariantPredictiveModel(
            vocab_size=RECURRENT_VOCAB_SIZE,
            state_size=state_size,
            consequence_size=2,
        )

    def forward(self, tokens: Tensor, lengths: Tensor) -> Tensor:
        output = self.core(tokens)
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        terminal = lengths.to(device=tokens.device) - 1
        return output.consequence_logits[rows, terminal]

    def stream_step(
        self, token: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        output = self.core.step(token, state)
        return output.consequence_logits, output.state


class GRURecurrentBaseline(nn.Module):
    """A conventional packed-sequence GRU with an incremental step API."""

    def __init__(self, embedding_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding_size = _positive_int("embedding_size", embedding_size)
        self.hidden_size = _positive_int("hidden_size", hidden_size)
        self.embedding = nn.Embedding(
            RECURRENT_VOCAB_SIZE, self.embedding_size, padding_idx=RECURRENT_PAD_ID
        )
        self.gru = nn.GRU(self.embedding_size, self.hidden_size, batch_first=True)
        self.output = nn.Linear(self.hidden_size, 2)

    def forward(self, tokens: Tensor, lengths: Tensor) -> Tensor:
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().to(device="cpu"),
            batch_first=True,
            enforce_sorted=False,
        )
        _, state = self.gru(packed)
        return self.output(state[-1])

    def initial_stream_state(self, batch_size: int) -> Tensor:
        _positive_int("batch_size", batch_size)
        reference = self.output.weight
        return torch.zeros(
            1,
            batch_size,
            self.hidden_size,
            device=reference.device,
            dtype=reference.dtype,
        )

    def stream_step(
        self, token: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if token.ndim != 1:
            raise ValueError("token must have shape [batch]")
        if state is None:
            state = self.initial_stream_state(token.shape[0])
        embedded = self.embedding(token).unsqueeze(1)
        _, next_state = self.gru(embedded, state)
        return self.output(next_state[-1]), next_state


@dataclass(frozen=True)
class ArchitectureMatch:
    parameter_count: int
    reference_parameter_count: int
    absolute_difference: int
    relative_difference: float

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model: nn.Module
    input_encoding: InputEncoding
    initialization_seed: int
    architecture: dict[str, int | str]
    match: ArchitectureMatch


def parameter_count(model: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def parameter_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def _transformer_parameter_formula(width: int, layers: int) -> int:
    # TerminalTransformer uses d_ff=2*width, two LayerNorms, and no final norm.
    return layers * (8 * width * width + 11 * width) + 6 * width + 2


def _gru_parameter_formula(embedding_size: int, hidden_size: int) -> int:
    vocabulary = RECURRENT_VOCAB_SIZE
    return (
        vocabulary * embedding_size
        + 3 * hidden_size * embedding_size
        + 3 * hidden_size * hidden_size
        + 8 * hidden_size
        + 2
    )


def _choose_transformer_dimensions(
    target: int, max_width: int, max_layers: int
) -> tuple[int, int]:
    candidates: list[tuple[int, int, int, int]] = []
    for width in range(4, max_width + 1, 4):
        for layers in range(1, max_layers + 1):
            count = _transformer_parameter_formula(width, layers)
            candidates.append((abs(count - target), layers, -width, count))
    if not candidates:
        raise ValueError("no valid TerminalTransformer dimensions are available")
    _, layers, negative_width, _ = min(candidates)
    return -negative_width, layers


def _choose_gru_dimensions(target: int, maximum: int) -> tuple[int, int]:
    candidates: list[tuple[int, int, int, int, int]] = []
    for embedding_size in range(4, maximum + 1):
        for hidden_size in range(4, maximum + 1):
            ratio = embedding_size / hidden_size
            if not 0.5 <= ratio <= 2.0:
                continue
            count = _gru_parameter_formula(embedding_size, hidden_size)
            candidates.append(
                (
                    abs(count - target),
                    abs(embedding_size - hidden_size),
                    -min(embedding_size, hidden_size),
                    embedding_size,
                    hidden_size,
                )
            )
    if not candidates:
        raise ValueError("no balanced GRU dimensions are available")
    _, _, _, embedding_size, hidden_size = min(candidates)
    return embedding_size, hidden_size


def _make_match(count: int, reference: int) -> ArchitectureMatch:
    difference = abs(count - reference)
    return ArchitectureMatch(
        parameter_count=count,
        reference_parameter_count=reference,
        absolute_difference=difference,
        relative_difference=difference / reference,
    )


def _initialized_model(seed: int, factory: Callable[[], nn.Module]) -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return factory()


def build_matched_model_specs(
    config: TrainingBenchmarkConfig,
) -> dict[str, ModelSpec]:
    """Build the imported invariant/transformer models and a matched GRU."""

    invariant_seed = _derived_seed(config.seed, INVARIANT_MODEL)
    invariant = _initialized_model(
        invariant_seed,
        lambda: InvariantTextPredictor(config.invariant_state_size),
    )
    reference = parameter_count(invariant)

    transformer_width, transformer_layers = _choose_transformer_dimensions(
        reference,
        config.transformer_max_width,
        config.transformer_max_layers,
    )
    transformer_seed = _derived_seed(config.seed, TRANSFORMER_MODEL)
    transformer = _initialized_model(
        transformer_seed,
        lambda: TerminalTransformer(
            width=transformer_width,
            layers=transformer_layers,
        ),
    )
    validate_terminal_transformer(transformer)

    gru_embedding, gru_hidden = _choose_gru_dimensions(
        reference, config.gru_max_dimension
    )
    gru_seed = _derived_seed(config.seed, GRU_MODEL)
    gru = _initialized_model(
        gru_seed,
        lambda: GRURecurrentBaseline(gru_embedding, gru_hidden),
    )

    counts = {
        INVARIANT_MODEL: parameter_count(invariant),
        TRANSFORMER_MODEL: parameter_count(transformer),
        GRU_MODEL: parameter_count(gru),
    }
    for name, count in counts.items():
        relative = abs(count - reference) / reference
        if relative > config.parameter_match_tolerance:
            raise ValueError(
                f"{name} parameter mismatch {relative:.3%} exceeds "
                f"tolerance {config.parameter_match_tolerance:.3%}"
            )

    return {
        INVARIANT_MODEL: ModelSpec(
            name=INVARIANT_MODEL,
            model=invariant,
            input_encoding="event",
            initialization_seed=invariant_seed,
            architecture={
                "class": "InvariantPredictiveModel",
                "state_size": config.invariant_state_size,
                "input_vocabulary_size": RECURRENT_VOCAB_SIZE,
                "consequence_size": 2,
            },
            match=_make_match(counts[INVARIANT_MODEL], reference),
        ),
        TRANSFORMER_MODEL: ModelSpec(
            name=TRANSFORMER_MODEL,
            model=transformer,
            input_encoding="terminal_bits",
            initialization_seed=transformer_seed,
            architecture={
                "class": "TerminalTransformer",
                "width": transformer_width,
                "layers": transformer_layers,
                "attention_heads": 4,
            },
            match=_make_match(counts[TRANSFORMER_MODEL], reference),
        ),
        GRU_MODEL: ModelSpec(
            name=GRU_MODEL,
            model=gru,
            input_encoding="event",
            initialization_seed=gru_seed,
            architecture={
                "class": "GRURecurrentBaseline",
                "embedding_size": gru_embedding,
                "hidden_size": gru_hidden,
                "layers": 1,
            },
            match=_make_match(counts[GRU_MODEL], reference),
        ),
    }


def build_models(config: TrainingBenchmarkConfig) -> dict[str, nn.Module]:
    """Convenience API returning the three matched CPU models."""

    return {
        name: spec.model for name, spec in build_matched_model_specs(config).items()
    }


@dataclass
class _TokenAccumulator:
    examples: int = 0
    semantic_tokens: int = 0
    model_input_tokens: int = 0
    dense_padded_tokens: int = 0

    def add(self, batch: TrainingBatch) -> None:
        self.examples += int(batch.labels.numel())
        self.semantic_tokens += batch.semantic_token_count
        self.model_input_tokens += batch.model_token_count
        self.dense_padded_tokens += batch.dense_token_count

    def add_counts(
        self, *, examples: int, semantic: int, model_input: int, dense: int
    ) -> None:
        self.examples += examples
        self.semantic_tokens += semantic
        self.model_input_tokens += model_input
        self.dense_padded_tokens += dense

    def as_dict(self) -> dict[str, int]:
        return {
            "examples": self.examples,
            "semantic_tokens": self.semantic_tokens,
            "model_input_tokens": self.model_input_tokens,
            "dense_padded_tokens": self.dense_padded_tokens,
        }


def _pack_training_batch(
    spec: ModelSpec, examples: Sequence[ObservableTrainingExample]
) -> TrainingBatch:
    if spec.input_encoding == "event":
        return pack_training_recurrent(examples)
    return pack_training_terminal(examples)


def _forward_training_batch(
    spec: ModelSpec, batch: TrainingBatch, device: torch.device
) -> tuple[Tensor, Tensor]:
    if isinstance(batch, RecurrentTrainingBatch):
        tokens = batch.tokens.to(device)
        logits = spec.model(tokens, batch.lengths)
    else:
        tokens = batch.tokens.to(device)
        query_positions = batch.query_positions.to(device)
        padding_mask = batch.padding_mask.to(device)
        logits = spec.model(tokens, query_positions, padding_mask)
    return logits, batch.labels.to(device)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validation_nll(
    spec: ModelSpec,
    examples: Sequence[ObservableTrainingExample],
    batch_size: int,
    device: torch.device,
    tokens: _TokenAccumulator,
) -> float:
    total_loss = 0.0
    count = 0
    spec.model.eval()
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            local = examples[start : start + batch_size]
            batch = _pack_training_batch(spec, local)
            logits, labels = _forward_training_batch(spec, batch, device)
            total_loss += float(F.cross_entropy(logits, labels, reduction="sum").cpu())
            count += labels.numel()
            tokens.add(batch)
    return total_loss / count


def _copy_state_dict_to_cpu(model: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _train_model(
    spec: ModelSpec,
    train_examples: Sequence[ObservableTrainingExample],
    validation_examples: Sequence[ObservableTrainingExample],
    schedule: BatchSchedule,
    config: TrainingBenchmarkConfig,
    device: torch.device,
    train_fingerprint: str,
    validation_fingerprint: str,
) -> dict[str, Any]:
    """Optimize from sampled targets only; exact conditionals are unavailable here."""

    spec.model.to(device)
    optimizer = torch.optim.AdamW(
        spec.model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    train_tokens = _TokenAccumulator()
    validation_tokens = _TokenAccumulator()
    train_nll_by_epoch: list[float] = []
    validation_nll_by_epoch: list[float] = []
    best_validation_nll = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None

    _synchronize(device)
    started = time.perf_counter()
    for epoch_index, epoch_batches in enumerate(schedule.epoch_batches, start=1):
        spec.model.train()
        epoch_loss = 0.0
        epoch_count = 0
        for indices in epoch_batches:
            local = tuple(train_examples[index] for index in indices)
            batch = _pack_training_batch(spec, local)
            logits, labels = _forward_training_batch(spec, batch, device)
            loss = F.cross_entropy(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite {spec.name} training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(spec.model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu()) * labels.numel()
            epoch_count += labels.numel()
            train_tokens.add(batch)
        train_nll_by_epoch.append(epoch_loss / epoch_count)

        validation_nll = _validation_nll(
            spec,
            validation_examples,
            config.evaluation_batch_size,
            device,
            validation_tokens,
        )
        validation_nll_by_epoch.append(validation_nll)
        if validation_nll < best_validation_nll:
            best_validation_nll = validation_nll
            best_epoch = epoch_index
            best_state = _copy_state_dict_to_cpu(spec.model)

    if best_state is None:
        raise RuntimeError(f"{spec.name} did not produce a validation checkpoint")
    spec.model.load_state_dict(best_state)
    spec.model.eval()
    _synchronize(device)
    wall_seconds = time.perf_counter() - started

    return {
        "epochs_requested": config.epochs,
        "epochs_completed": len(train_nll_by_epoch),
        "best_epoch": best_epoch,
        "best_validation_sampled_nll": best_validation_nll,
        "final_epoch_train_sampled_nll": train_nll_by_epoch[-1],
        "train_sampled_nll_by_epoch": train_nll_by_epoch,
        "validation_sampled_nll_by_epoch": validation_nll_by_epoch,
        "train_tokens": train_tokens.as_dict(),
        "validation_tokens": validation_tokens.as_dict(),
        "wall_seconds": wall_seconds,
        "wall_time_scope": (
            "batch encoding, host-to-device transfer, optimization, sampled-label "
            "validation, and best-checkpoint copies"
        ),
        "train_data_sha256": train_fingerprint,
        "validation_data_sha256": validation_fingerprint,
        "batch_order_sha256": schedule.fingerprint,
        "supervision": ["observable_input_tokens", "sampled_target_index"],
        "oracle_probabilities_used": False,
        "hidden_state_labels_used": False,
    }


def _evaluation_token_counts(
    spec: ModelSpec,
    examples: Sequence[TextPredictionExample],
    packed: Any,
) -> tuple[int, int, int]:
    semantic = sum(len(example.input_tokens) for example in examples)
    if spec.input_encoding == "event":
        model_input = int(packed.lengths.sum())
    else:
        model_input = int((~packed.padding_mask).sum())
    return semantic, model_input, packed.tokens.numel()


def _evaluate_split(
    spec: ModelSpec,
    examples: Sequence[TextPredictionExample],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    logits_rows: list[Tensor] = []
    tokens = _TokenAccumulator()
    spec.model.eval()
    _synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            local = examples[start : start + batch_size]
            if spec.input_encoding == "event":
                packed = pack_recurrent(local)
                logits = spec.model(packed.tokens.to(device), packed.lengths)
            else:
                packed = pack_terminal_transformer(local)
                logits = spec.model(
                    packed.tokens.to(device),
                    packed.query_positions.to(device),
                    packed.padding_mask.to(device),
                )
            logits_rows.append(logits.detach().cpu())
            semantic, model_input, dense = _evaluation_token_counts(
                spec, local, packed
            )
            tokens.add_counts(
                examples=len(local),
                semantic=semantic,
                model_input=model_input,
                dense=dense,
            )
    predictions = torch.cat(logits_rows, dim=0)
    metrics = evaluate_predictions(examples, predictions, from_logits=True)
    _synchronize(device)
    wall_seconds = time.perf_counter() - started
    return {
        "count": metrics.count,
        "accuracy": metrics.accuracy,
        "sampled_nll": metrics.sampled_negative_log_likelihood,
        "oracle_nll": metrics.oracle_cross_entropy,
        "oracle_kl": metrics.oracle_kl,
        "oracle_brier": metrics.oracle_brier,
        "oracle_entropy": metrics.oracle_entropy,
        "oracle_expected_accuracy": metrics.oracle_expected_accuracy,
        "tokens": tokens.as_dict(),
        "wall_seconds": wall_seconds,
    }


def _tensor_bytes(tensor: Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _cuda_peak_delta(
    device: torch.device, operation: Callable[[], int]
) -> tuple[int, int | None]:
    if device.type != "cuda":
        return operation(), None
    gc.collect()
    torch.cuda.empty_cache()
    _synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    value = operation()
    _synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    return value, max(0, peak - baseline)


def _event_ids(example: TextPredictionExample) -> list[int]:
    return [EVENT_TO_ID[token] for token in example.input_tokens]


def _measure_recurrent_prefix(
    model: InvariantTextPredictor | GRURecurrentBaseline,
    token_ids: Sequence[int],
    device: torch.device,
) -> int:
    state: Tensor | None = None
    with torch.inference_mode():
        for token_id in token_ids:
            token = torch.tensor([token_id], dtype=torch.long, device=device)
            _, state = model.stream_step(token, state)
    if state is None:
        raise ValueError("streaming measurement requires at least one token")
    return _tensor_bytes(state)


def _terminal_prefix_bytes_and_run(
    model: TerminalTransformer,
    event_tokens: Sequence[str],
    device: torch.device,
) -> int:
    encoded = [bit for token in event_tokens for bit in _terminal_bits(token)]
    encoded.append(TERMINAL_QUERY_ID)
    tokens = torch.tensor([encoded], dtype=torch.long, device=device)
    query_positions = torch.tensor([len(encoded) - 1], dtype=torch.long, device=device)
    padding_mask = torch.zeros_like(tokens, dtype=torch.bool)
    with torch.inference_mode():
        model(tokens, query_positions, padding_mask)
    return _tensor_bytes(tokens) + _tensor_bytes(query_positions) + _tensor_bytes(padding_mask)


def _streaming_memory_report(
    spec: ModelSpec,
    long_example: TextPredictionExample,
    short_tokens: int,
    device: torch.device,
) -> dict[str, Any]:
    event_count = len(long_example.input_tokens)
    short_count = min(short_tokens, event_count)
    _synchronize(device)
    started = time.perf_counter()
    if spec.name in (INVARIANT_MODEL, GRU_MODEL):
        token_ids = _event_ids(long_example)
        model = spec.model
        if not isinstance(model, (InvariantTextPredictor, GRURecurrentBaseline)):
            raise TypeError("recurrent model does not expose the expected step API")
        short_retained, short_peak = _cuda_peak_delta(
            device,
            lambda: _measure_recurrent_prefix(model, token_ids[:short_count], device),
        )
        long_retained, long_peak = _cuda_peak_delta(
            device,
            lambda: _measure_recurrent_prefix(model, token_ids, device),
        )
        report = {
            "supports_incremental_step": True,
            "requires_full_prefix": False,
            "measurement": "persistent recurrent state tensor",
            "short_semantic_tokens": short_count,
            "long_semantic_tokens": event_count,
            "short_model_input_tokens": short_count,
            "long_model_input_tokens": event_count,
            "short_retained_bytes": short_retained,
            "long_retained_bytes": long_retained,
            "persistent_state_bytes": long_retained,
            "constant_with_sequence_length": short_retained == long_retained,
            "short_cuda_peak_increment_bytes": short_peak,
            "long_cuda_peak_increment_bytes": long_peak,
        }
    else:
        model = spec.model
        if not isinstance(model, TerminalTransformer):
            raise TypeError("terminal model does not satisfy the expected class")
        short_history = long_example.input_tokens[:short_count]
        long_history = long_example.input_tokens
        short_retained, short_peak = _cuda_peak_delta(
            device,
            lambda: _terminal_prefix_bytes_and_run(model, short_history, device),
        )
        long_retained, long_peak = _cuda_peak_delta(
            device,
            lambda: _terminal_prefix_bytes_and_run(model, long_history, device),
        )
        report = {
            "supports_incremental_step": False,
            "requires_full_prefix": True,
            "measurement": "full-prefix input tensor lower bound",
            "short_semantic_tokens": short_count,
            "long_semantic_tokens": event_count,
            "short_model_input_tokens": 2 * short_count + 1,
            "long_model_input_tokens": 2 * event_count + 1,
            "short_retained_bytes": short_retained,
            "long_retained_bytes": long_retained,
            "persistent_state_bytes": None,
            "constant_with_sequence_length": short_retained == long_retained,
            "short_cuda_peak_increment_bytes": short_peak,
            "long_cuda_peak_increment_bytes": long_peak,
        }
    _synchronize(device)
    report["wall_seconds"] = time.perf_counter() - started
    return report


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


@contextmanager
def _reproducible_runtime(
    config: TrainingBenchmarkConfig, device: torch.device
) -> Iterator[None]:
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    previous_cudnn_deterministic = torch.backends.cudnn.deterministic
    previous_threads = torch.get_num_threads()
    if device.type == "cuda" and config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(config.deterministic)
    torch.backends.cudnn.benchmark = not config.deterministic
    torch.backends.cudnn.deterministic = config.deterministic
    if config.cpu_threads is not None:
        torch.set_num_threads(config.cpu_threads)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous_deterministic)
        torch.backends.cudnn.benchmark = previous_benchmark
        torch.backends.cudnn.deterministic = previous_cudnn_deterministic
        if torch.get_num_threads() != previous_threads:
            torch.set_num_threads(previous_threads)


def _dataset_report(config: BenchmarkConfig) -> dict[str, Any]:
    return {
        "config": asdict(config),
        "split_roles": {
            "train": "held-out composition excluded; short contexts",
            "validation": "held-out composition excluded; intermediate contexts",
            "test_long": "held-out composition excluded; at least 3x train length",
            "test_composition": "held-out ordered composition; train-range length",
        },
    }


def _aggregate_token_reports(*reports: dict[str, int]) -> dict[str, int]:
    keys = ("examples", "semantic_tokens", "model_input_tokens", "dense_padded_tokens")
    return {key: sum(report[key] for report in reports) for key in keys}


def run_benchmark(
    config: TrainingBenchmarkConfig | None = None,
) -> dict[str, Any]:
    """Train all models, then evaluate exact metrics and resource accounting."""

    config = config or TrainingBenchmarkConfig()
    device = resolve_device(config.device)
    overall_started = time.perf_counter()
    with _reproducible_runtime(config, device):
        dataset_config = config.resolved_dataset_config
        required_sizes = (
            dataset_config.train_size,
            dataset_config.validation_size,
            dataset_config.long_test_size,
            dataset_config.composition_test_size,
        )
        if any(size <= 0 for size in required_sizes):
            raise ValueError("all four dataset splits must be non-empty for training benchmark")
        dataset = generate_benchmark(dataset_config)

        # From this point until every optimization loop is done, only these
        # stripped records are passed to training code.
        train_examples = observable_training_examples(dataset.train)
        validation_examples = observable_training_examples(dataset.validation)
        train_fingerprint = observable_fingerprint(train_examples)
        validation_fingerprint = observable_fingerprint(validation_examples)
        schedule = build_batch_schedule(
            len(train_examples), config.batch_size, config.epochs, config.seed
        )
        specs = build_matched_model_specs(config)

        training_reports: dict[str, dict[str, Any]] = {}
        for name in MODEL_ORDER:
            training_reports[name] = _train_model(
                specs[name],
                train_examples,
                validation_examples,
                schedule,
                config,
                device,
                train_fingerprint,
                validation_fingerprint,
            )

        # Exact probabilities become visible only after all optimization ends.
        model_reports: dict[str, dict[str, Any]] = {}
        longest_example = max(dataset.test_long, key=lambda example: len(example.input_tokens))
        for name in MODEL_ORDER:
            spec = specs[name]
            evaluations = {
                "test_long": _evaluate_split(
                    spec,
                    dataset.test_long,
                    config.evaluation_batch_size,
                    device,
                ),
                "test_composition": _evaluate_split(
                    spec,
                    dataset.test_composition,
                    config.evaluation_batch_size,
                    device,
                ),
            }
            streaming = _streaming_memory_report(
                spec,
                longest_example,
                config.streaming_short_tokens,
                device,
            )
            evaluation_wall = sum(
                split_report["wall_seconds"] for split_report in evaluations.values()
            )
            training_wall = training_reports[name]["wall_seconds"]
            token_sections = {
                "train": training_reports[name]["train_tokens"],
                "validation": training_reports[name]["validation_tokens"],
                "test_long": evaluations["test_long"]["tokens"],
                "test_composition": evaluations["test_composition"]["tokens"],
            }
            model_reports[name] = {
                "model_class": spec.architecture["class"],
                "architecture": spec.architecture,
                "input_encoding": spec.input_encoding,
                "initialization_seed": spec.initialization_seed,
                "parameter_count": parameter_count(spec.model),
                "trainable_parameter_count": parameter_count(
                    spec.model, trainable_only=True
                ),
                "parameter_bytes": parameter_bytes(spec.model),
                "parameter_match": spec.match.as_dict(),
                "training": training_reports[name],
                "evaluation": evaluations,
                "tokens": {
                    **token_sections,
                    "total": _aggregate_token_reports(*token_sections.values()),
                },
                "streaming_memory": streaming,
                "wall_time_seconds": {
                    "training": training_wall,
                    "evaluation": evaluation_wall,
                    "streaming_measurement": streaming["wall_seconds"],
                    "total": training_wall
                    + evaluation_wall
                    + streaming["wall_seconds"],
                },
            }

        all_models_trained = all(
            model_reports[name]["training"]["epochs_completed"] == config.epochs
            for name in MODEL_ORDER
        )
        all_splits_evaluated = all(
            model_reports[name]["evaluation"]["test_long"]["count"]
            == len(dataset.test_long)
            and model_reports[name]["evaluation"]["test_composition"]["count"]
            == len(dataset.test_composition)
            for name in MODEL_ORDER
        )
        shared_examples_verified = all(
            model_reports[name]["training"]["train_data_sha256"] == train_fingerprint
            and model_reports[name]["training"]["validation_data_sha256"]
            == validation_fingerprint
            and model_reports[name]["training"]["batch_order_sha256"]
            == schedule.fingerprint
            for name in MODEL_ORDER
        )
        all_metrics_finite = all(
            math.isfinite(model_reports[name]["evaluation"][split][metric])
            for name in MODEL_ORDER
            for split in ("test_long", "test_composition")
            for metric in ("oracle_nll", "oracle_kl", "oracle_brier", "sampled_nll")
        )
        resource_accounting_reported = all(
            model_reports[name]["parameter_count"] > 0
            and model_reports[name]["tokens"]["total"]["model_input_tokens"] > 0
            and model_reports[name]["wall_time_seconds"]["total"] >= 0.0
            and model_reports[name]["streaming_memory"]["long_retained_bytes"] > 0
            for name in MODEL_ORDER
        )
        completed = (
            all_models_trained
            and all_splits_evaluated
            and shared_examples_verified
            and all_metrics_finite
            and resource_accounting_reported
        )
        if not completed:
            raise RuntimeError("benchmark completion criteria were not satisfied")

        _synchronize(device)
        overall_wall = time.perf_counter() - overall_started
        device_name = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        )
        return {
            "schema_version": "predictive-text-training-benchmark-v1",
            "completed": completed,
            "completion": {
                "all_requested_epochs_completed": all_models_trained,
                "both_test_splits_evaluated": all_splits_evaluated,
                "shared_train_validation_examples_verified": shared_examples_verified,
                "all_required_metrics_finite": all_metrics_finite,
                "resource_accounting_reported": resource_accounting_reported,
                "meaning": (
                    "execution completed, not a claim that any model met a quality threshold"
                ),
            },
            "seed": config.seed,
            "deterministic_algorithms": config.deterministic,
            "device": {
                "requested": config.device,
                "resolved": device.type,
                "name": device_name,
            },
            "dataset": {
                **_dataset_report(dataset_config),
                "train_data_sha256": train_fingerprint,
                "validation_data_sha256": validation_fingerprint,
                "batch_order_sha256": schedule.fingerprint,
                "oracle_probabilities_used_for_training": False,
                "hidden_state_labels_used_for_training": False,
            },
            "training_config": {
                key: value
                for key, value in asdict(config).items()
                if key != "dataset_config"
            },
            "models": model_reports,
            "metric_definitions": {
                "oracle_nll": "mean cross-entropy H(exact conditional, prediction)",
                "oracle_kl": "mean KL(exact conditional || prediction)",
                "oracle_brier": (
                    "mean sum of squared errors across both binary probabilities"
                ),
                "sampled_nll": "mean NLL of the sampled next-observation target",
                "tokens": (
                    "semantic events, non-padding model inputs, and dense padded tensor "
                    "positions are reported separately"
                ),
            },
            "wall_time_seconds": overall_wall,
            "limitations": list(LIMITATIONS),
        }


def _build_parser() -> argparse.ArgumentParser:
    defaults = TrainingBenchmarkConfig()
    dataset_defaults = defaults.dataset_config
    parser = argparse.ArgumentParser(
        description="Train matched predictive-text models and emit a JSON report."
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument(
        "--evaluation-batch-size", type=int, default=defaults.evaluation_batch_size
    )
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--state-size", type=int, default=defaults.invariant_state_size)
    parser.add_argument(
        "--parameter-match-tolerance",
        type=float,
        default=defaults.parameter_match_tolerance,
    )
    parser.add_argument("--train-size", type=int, default=dataset_defaults.train_size)
    parser.add_argument(
        "--validation-size", type=int, default=dataset_defaults.validation_size
    )
    parser.add_argument(
        "--long-test-size", type=int, default=dataset_defaults.long_test_size
    )
    parser.add_argument(
        "--composition-test-size",
        type=int,
        default=dataset_defaults.composition_test_size,
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--output", type=Path)
    return parser


def _failure_payload(seed: int, error: BaseException) -> dict[str, Any]:
    return {
        "schema_version": "predictive-text-training-benchmark-v1",
        "completed": False,
        "seed": seed,
        "error": f"{type(error).__name__}: {error}",
        "limitations": list(LIMITATIONS),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        dataset_config = BenchmarkConfig(
            seed=args.seed,
            train_size=args.train_size,
            validation_size=args.validation_size,
            long_test_size=args.long_test_size,
            composition_test_size=args.composition_test_size,
        )
        config = TrainingBenchmarkConfig(
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            evaluation_batch_size=args.evaluation_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            invariant_state_size=args.state_size,
            parameter_match_tolerance=args.parameter_match_tolerance,
            device=args.device,
            cpu_threads=args.cpu_threads,
            dataset_config=dataset_config,
        )
        payload = run_benchmark(config)
        serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
        if args.output is not None:
            args.output.write_text(serialized + "\n", encoding="utf-8")
        print(serialized)
        return 0
    except KeyboardInterrupt as error:
        print(json.dumps(_failure_payload(args.seed, error), indent=2, sort_keys=True))
        return 130
    except Exception as error:
        print(json.dumps(_failure_payload(args.seed, error), indent=2, sort_keys=True))
        return 1


__all__ = [
    "ArchitectureMatch",
    "BatchSchedule",
    "GRURecurrentBaseline",
    "GRU_MODEL",
    "INVARIANT_MODEL",
    "InvariantTextPredictor",
    "LIMITATIONS",
    "MODEL_ORDER",
    "ModelSpec",
    "ObservableTrainingExample",
    "RecurrentTrainingBatch",
    "TRANSFORMER_MODEL",
    "TerminalTrainingBatch",
    "TrainingBenchmarkConfig",
    "build_batch_schedule",
    "build_matched_model_specs",
    "build_models",
    "main",
    "observable_fingerprint",
    "observable_training_examples",
    "pack_training_recurrent",
    "pack_training_terminal",
    "parameter_count",
    "resolve_device",
    "run_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
