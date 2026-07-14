"""Controlled text prediction benchmark for learning non-local predictive state.

Each example is an observable text history.  ``obs:*`` tokens are noisy
observations and ``do:*`` tokens are interventions.  The final intervention is
part of the input; the following observation is the binary prediction target.
No latent-state trajectory is retained in an example or returned by an
adapter.

The train grammar excludes one ordered pair of interventions.  The long test
split uses the train grammar at substantially longer lengths, while the
composition test uses train-range lengths and requires the excluded pair.
Exact conditional target probabilities are computed with rational filtering,
which permits metrics that do not depend on the sampled target alone.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import math
import random
from typing import Literal, Protocol, Sequence, runtime_checkable

import torch
from torch import Tensor


OBS_LOW = "obs:low"
OBS_HIGH = "obs:high"
DO_ADVANCE = "do:advance"
DO_REFLECT = "do:reflect"

OBSERVATION_TOKENS = (OBS_LOW, OBS_HIGH)
INTERVENTION_TOKENS = (DO_ADVANCE, DO_REFLECT)
EVENT_VOCABULARY = OBSERVATION_TOKENS + INTERVENTION_TOKENS
EVENT_TO_ID = {token: index for index, token in enumerate(EVENT_VOCABULARY)}

# reflect -> advance is never present in train, validation, or length tests.
HELD_OUT_COMPOSITION = (DO_REFLECT, DO_ADVANCE)

RECURRENT_PAD_ID = len(EVENT_VOCABULARY)
RECURRENT_VOCAB_SIZE = RECURRENT_PAD_ID + 1

# TerminalTransformer embeds 0/1 sequence symbols, then QUERY=2 and PAD=3.
TERMINAL_QUERY_ID = 2
TERMINAL_PAD_ID = 3
TERMINAL_EVENT_CODE_WIDTH = 2

SplitName = Literal["train", "validation", "test_long", "test_composition"]
PredictionRows = Sequence[Sequence[float]] | Tensor


@dataclass(frozen=True)
class BenchmarkConfig:
    """Generation sizes and observable context-length ranges.

    A context step consists of one intervention and its observed consequence.
    Every input also has an initial observation and a final query intervention.
    """

    seed: int = 1729
    train_size: int = 512
    validation_size: int = 128
    long_test_size: int = 256
    composition_test_size: int = 256
    train_context_range: tuple[int, int] = (3, 7)
    validation_context_range: tuple[int, int] = (8, 10)
    long_test_context_range: tuple[int, int] = (24, 40)
    composition_test_context_range: tuple[int, int] = (3, 7)
    held_out_composition: tuple[str, str] = HELD_OUT_COMPOSITION

    def __post_init__(self) -> None:
        counts = (
            self.train_size,
            self.validation_size,
            self.long_test_size,
            self.composition_test_size,
        )
        if any(count < 0 for count in counts):
            raise ValueError("split sizes must be non-negative")

        ranges = (
            self.train_context_range,
            self.validation_context_range,
            self.long_test_context_range,
            self.composition_test_context_range,
        )
        if any(low < 1 or high < low for low, high in ranges):
            raise ValueError("context ranges must be positive inclusive ranges")
        if self.validation_context_range[0] <= self.train_context_range[1]:
            raise ValueError("validation contexts must be longer than train contexts")
        if self.long_test_context_range[0] <= self.validation_context_range[1]:
            raise ValueError("long-test contexts must be longer than validation contexts")
        if self.long_test_context_range[0] < 3 * self.train_context_range[1]:
            raise ValueError("long-test contexts must be at least 3x the longest train context")
        comp_low, comp_high = self.composition_test_context_range
        train_low, train_high = self.train_context_range
        if comp_low < train_low or comp_high > train_high:
            raise ValueError("composition-test contexts must stay within the train range")
        if (
            len(self.held_out_composition) != 2
            or any(token not in INTERVENTION_TOKENS for token in self.held_out_composition)
        ):
            raise ValueError("held_out_composition must contain two intervention tokens")


@dataclass(frozen=True)
class TextPredictionExample:
    """One public example; fields intentionally contain no latent-state label."""

    example_id: str
    split: SplitName
    input_tokens: tuple[str, ...]
    target_token: str
    target_probability_one: Fraction

    def __post_init__(self) -> None:
        _validate_input_tokens(self.input_tokens)
        if self.target_token not in OBSERVATION_TOKENS:
            raise ValueError("target_token must be an observation token")
        if not Fraction(0) <= self.target_probability_one <= Fraction(1):
            raise ValueError("target probability must be in [0, 1]")

    @property
    def text(self) -> str:
        return " ".join(self.input_tokens)

    @property
    def target_index(self) -> int:
        return OBSERVATION_TOKENS.index(self.target_token)

    @property
    def oracle_probabilities(self) -> tuple[Fraction, Fraction]:
        return (1 - self.target_probability_one, self.target_probability_one)

    @property
    def intervention_tokens(self) -> tuple[str, ...]:
        return self.input_tokens[1::2]

    @property
    def context_steps(self) -> int:
        return len(self.intervention_tokens) - 1

    def to_record(self) -> dict[str, object]:
        """Return a deterministic, JSON-compatible public record."""

        probability = self.target_probability_one
        return {
            "example_id": self.example_id,
            "split": self.split,
            "input_tokens": list(self.input_tokens),
            "text": self.text,
            "target_token": self.target_token,
            "target_index": self.target_index,
            "target_probability_one": {
                "numerator": probability.numerator,
                "denominator": probability.denominator,
            },
        }


@dataclass(frozen=True)
class PredictiveTextDataset:
    config: BenchmarkConfig
    train: tuple[TextPredictionExample, ...]
    validation: tuple[TextPredictionExample, ...]
    test_long: tuple[TextPredictionExample, ...]
    test_composition: tuple[TextPredictionExample, ...]

    def examples(self, split: SplitName) -> tuple[TextPredictionExample, ...]:
        if split not in ("train", "validation", "test_long", "test_composition"):
            raise KeyError(f"unknown split: {split}")
        return getattr(self, split)

    @property
    def all_examples(self) -> tuple[TextPredictionExample, ...]:
        return self.train + self.validation + self.test_long + self.test_composition


# The mechanism is private to generation/evaluation.  These are not included
# in examples, records, or tensor batches.
_INITIAL_BELIEF = (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 8))
_OBSERVATION_ONE = (Fraction(1, 10), Fraction(1, 4), Fraction(3, 4), Fraction(9, 10))
_TRANSITIONS = {
    DO_ADVANCE: (1, 2, 3, 0),
    DO_REFLECT: (0, 3, 2, 1),
}


def contains_composition(
    interventions: Sequence[str],
    composition: tuple[str, str] = HELD_OUT_COMPOSITION,
) -> bool:
    """Whether an ordered adjacent intervention pair occurs."""

    return any(
        left == composition[0] and right == composition[1]
        for left, right in zip(interventions, interventions[1:])
    )


def _validate_input_tokens(tokens: Sequence[str]) -> None:
    if len(tokens) < 2 or len(tokens) % 2:
        raise ValueError(
            "input must alternate initial observation and interventions, ending in an intervention"
        )
    for index, token in enumerate(tokens):
        expected = OBSERVATION_TOKENS if index % 2 == 0 else INTERVENTION_TOKENS
        if token not in expected:
            role = "observation" if index % 2 == 0 else "intervention"
            raise ValueError(f"token {index} must be an {role}, got {token!r}")


def _transition_belief(
    belief: tuple[Fraction, ...], intervention: str
) -> tuple[Fraction, ...]:
    transition = _TRANSITIONS[intervention]
    result = [Fraction(0) for _ in belief]
    for source, mass in enumerate(belief):
        result[transition[source]] += mass
    return tuple(result)


def _condition_on_observation(
    belief: tuple[Fraction, ...], observation: str
) -> tuple[Fraction, ...]:
    one = observation == OBS_HIGH
    weighted = tuple(
        mass * (probability if one else 1 - probability)
        for mass, probability in zip(belief, _OBSERVATION_ONE)
    )
    evidence = sum(weighted, Fraction(0))
    if evidence == 0:
        raise ValueError("observation history has zero probability")
    return tuple(mass / evidence for mass in weighted)


def exact_target_distribution(tokens: Sequence[str]) -> tuple[Fraction, Fraction]:
    """Return the exact next-observation distribution for a visible history."""

    _validate_input_tokens(tokens)
    belief = _condition_on_observation(_INITIAL_BELIEF, tokens[0])
    for index in range(1, len(tokens) - 1, 2):
        belief = _transition_belief(belief, tokens[index])
        belief = _condition_on_observation(belief, tokens[index + 1])
    belief = _transition_belief(belief, tokens[-1])
    probability_one = sum(
        (mass * probability for mass, probability in zip(belief, _OBSERVATION_ONE)),
        Fraction(0),
    )
    return (1 - probability_one, probability_one)


def _split_rng(seed: int, split: SplitName) -> random.Random:
    digest = sha256(f"predictive-text-v1:{seed}:{split}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _sample_index(rng: random.Random, probabilities: Sequence[Fraction]) -> int:
    denominator = math.lcm(*(probability.denominator for probability in probabilities))
    weights = [probability.numerator * (denominator // probability.denominator) for probability in probabilities]
    total = sum(weights)
    draw = rng.randrange(total)
    cumulative = 0
    for index, weight in enumerate(weights):
        cumulative += weight
        if draw < cumulative:
            return index
    raise AssertionError("categorical sample fell outside its support")


def _sample_observation(rng: random.Random, hidden: int) -> str:
    probability = _OBSERVATION_ONE[hidden]
    is_one = rng.randrange(probability.denominator) < probability.numerator
    return OBS_HIGH if is_one else OBS_LOW


def _sample_interventions(
    rng: random.Random,
    count: int,
    composition: tuple[str, str],
    require_composition: bool,
) -> tuple[str, ...]:
    if require_composition:
        while True:
            result = tuple(rng.choice(INTERVENTION_TOKENS) for _ in range(count))
            if contains_composition(result, composition):
                return result

    result: list[str] = []
    for _ in range(count):
        options = list(INTERVENTION_TOKENS)
        if result and result[-1] == composition[0]:
            options.remove(composition[1])
        result.append(rng.choice(options))
    return tuple(result)


def _sample_example(
    rng: random.Random,
    split: SplitName,
    example_index: int,
    context_range: tuple[int, int],
    composition: tuple[str, str],
    require_composition: bool,
) -> TextPredictionExample:
    context_steps = rng.randint(*context_range)
    interventions = _sample_interventions(
        rng,
        context_steps + 1,
        composition,
        require_composition,
    )

    hidden = _sample_index(rng, _INITIAL_BELIEF)
    input_tokens: list[str] = [_sample_observation(rng, hidden)]
    for intervention in interventions[:-1]:
        hidden = _TRANSITIONS[intervention][hidden]
        input_tokens.extend((intervention, _sample_observation(rng, hidden)))

    final_intervention = interventions[-1]
    hidden = _TRANSITIONS[final_intervention][hidden]
    input_tokens.append(final_intervention)
    target_token = _sample_observation(rng, hidden)
    probability_one = exact_target_distribution(input_tokens)[1]

    return TextPredictionExample(
        example_id=f"{split}-{example_index:06d}",
        split=split,
        input_tokens=tuple(input_tokens),
        target_token=target_token,
        target_probability_one=probability_one,
    )


def _generate_split(
    config: BenchmarkConfig,
    split: SplitName,
    size: int,
    context_range: tuple[int, int],
    require_composition: bool,
) -> tuple[TextPredictionExample, ...]:
    rng = _split_rng(config.seed, split)
    examples: list[TextPredictionExample] = []
    seen_inputs: set[tuple[str, ...]] = set()
    attempts = 0
    max_attempts = max(10_000, size * 500)
    while len(examples) < size:
        attempts += 1
        if attempts > max_attempts:
            raise ValueError(
                f"could not generate {size} unique {split} inputs for {context_range}"
            )
        example = _sample_example(
            rng,
            split,
            len(examples),
            context_range,
            config.held_out_composition,
            require_composition,
        )
        if example.input_tokens in seen_inputs:
            continue
        seen_inputs.add(example.input_tokens)
        examples.append(example)
    return tuple(examples)


def generate_benchmark(config: BenchmarkConfig | None = None) -> PredictiveTextDataset:
    """Generate all splits deterministically using independent RNG streams."""

    config = config or BenchmarkConfig()
    return PredictiveTextDataset(
        config=config,
        train=_generate_split(
            config, "train", config.train_size, config.train_context_range, False
        ),
        validation=_generate_split(
            config,
            "validation",
            config.validation_size,
            config.validation_context_range,
            False,
        ),
        test_long=_generate_split(
            config,
            "test_long",
            config.long_test_size,
            config.long_test_context_range,
            False,
        ),
        test_composition=_generate_split(
            config,
            "test_composition",
            config.composition_test_size,
            config.composition_test_context_range,
            True,
        ),
    )


def generate_dataset(config: BenchmarkConfig | None = None) -> PredictiveTextDataset:
    """Alias with a dataset-oriented name for training pipelines."""

    return generate_benchmark(config)


@dataclass(frozen=True)
class RecurrentBatch:
    """CPU batch for ``model(tokens, lengths) -> [batch, 2]`` contracts."""

    tokens: Tensor
    lengths: Tensor
    padding_mask: Tensor
    labels: Tensor
    oracle_probabilities: Tensor

    @property
    def model_args(self) -> tuple[Tensor, Tensor]:
        return self.tokens, self.lengths


@dataclass(frozen=True)
class TerminalTransformerBatch:
    """CPU batch matching ``TerminalTransformer.forward`` exactly."""

    tokens: Tensor
    query_positions: Tensor
    padding_mask: Tensor
    labels: Tensor
    oracle_probabilities: Tensor

    @property
    def model_args(self) -> tuple[Tensor, Tensor, Tensor]:
        return self.tokens, self.query_positions, self.padding_mask


@runtime_checkable
class RecurrentPredictiveStateModel(Protocol):
    """Minimal recurrent model contract; implementations return binary logits."""

    def __call__(self, tokens: Tensor, lengths: Tensor) -> Tensor: ...


@runtime_checkable
class TerminalTransformerLike(Protocol):
    """Structural contract implemented by the repository's TerminalTransformer."""

    QUERY: int
    PAD: int

    def __call__(
        self,
        tokens: Tensor,
        query_positions: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor: ...


def _require_examples(
    examples: Sequence[TextPredictionExample],
) -> Sequence[TextPredictionExample]:
    if not examples:
        raise ValueError("at least one example is required")
    return examples


def _oracle_tensor(examples: Sequence[TextPredictionExample]) -> Tensor:
    return torch.tensor(
        [[float(value) for value in example.oracle_probabilities] for example in examples],
        dtype=torch.float64,
        device="cpu",
    )


def pack_recurrent(examples: Sequence[TextPredictionExample]) -> RecurrentBatch:
    """Encode visible event tokens for a length-aware recurrent predictor."""

    examples = _require_examples(examples)
    width = max(len(example.input_tokens) for example in examples)
    tokens = torch.full(
        (len(examples), width),
        RECURRENT_PAD_ID,
        dtype=torch.long,
        device="cpu",
    )
    padding_mask = torch.ones_like(tokens, dtype=torch.bool, device="cpu")
    lengths = torch.empty(len(examples), dtype=torch.long, device="cpu")
    labels = torch.empty(len(examples), dtype=torch.long, device="cpu")
    for row, example in enumerate(examples):
        encoded = [EVENT_TO_ID[token] for token in example.input_tokens]
        length = len(encoded)
        tokens[row, :length] = torch.tensor(encoded, dtype=torch.long, device="cpu")
        padding_mask[row, :length] = False
        lengths[row] = length
        labels[row] = example.target_index
    return RecurrentBatch(tokens, lengths, padding_mask, labels, _oracle_tensor(examples))


def _terminal_bits(token: str) -> tuple[int, int]:
    value = EVENT_TO_ID[token]
    return (value >> 1, value & 1)


def pack_terminal_transformer(
    examples: Sequence[TextPredictionExample],
) -> TerminalTransformerBatch:
    """Encode each text event as two bits, then append QUERY and binary labels."""

    examples = _require_examples(examples)
    encoded_lengths = [TERMINAL_EVENT_CODE_WIDTH * len(ex.input_tokens) for ex in examples]
    width = max(encoded_lengths) + 1
    tokens = torch.full(
        (len(examples), width),
        TERMINAL_PAD_ID,
        dtype=torch.long,
        device="cpu",
    )
    padding_mask = torch.ones_like(tokens, dtype=torch.bool, device="cpu")
    query_positions = torch.empty(len(examples), dtype=torch.long, device="cpu")
    labels = torch.empty(len(examples), dtype=torch.long, device="cpu")

    for row, example in enumerate(examples):
        encoded = [bit for token in example.input_tokens for bit in _terminal_bits(token)]
        length = len(encoded)
        tokens[row, :length] = torch.tensor(encoded, dtype=torch.long, device="cpu")
        tokens[row, length] = TERMINAL_QUERY_ID
        padding_mask[row, : length + 1] = False
        query_positions[row] = length
        labels[row] = example.target_index

    return TerminalTransformerBatch(
        tokens,
        query_positions,
        padding_mask,
        labels,
        _oracle_tensor(examples),
    )


def validate_terminal_transformer(model: TerminalTransformerLike) -> None:
    """Fail early when a model does not satisfy the repository adapter contract."""

    if getattr(model, "QUERY", None) != TERMINAL_QUERY_ID:
        raise ValueError(f"TerminalTransformer QUERY must be {TERMINAL_QUERY_ID}")
    if getattr(model, "PAD", None) != TERMINAL_PAD_ID:
        raise ValueError(f"TerminalTransformer PAD must be {TERMINAL_PAD_ID}")
    parameters = getattr(model, "parameters", None)
    if parameters is not None and any(parameter.device.type != "cpu" for parameter in parameters()):
        raise ValueError("this benchmark adapter is CPU-only")


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Empirical metrics plus exact conditional-distribution metrics."""

    count: int
    correct: int
    accuracy: float
    sampled_negative_log_likelihood: float
    oracle_cross_entropy: float
    oracle_entropy: float
    oracle_kl: float
    oracle_brier: float
    oracle_expected_accuracy: float

    def as_dict(self) -> dict[str, int | float]:
        return {
            "count": self.count,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "sampled_negative_log_likelihood": self.sampled_negative_log_likelihood,
            "oracle_cross_entropy": self.oracle_cross_entropy,
            "oracle_entropy": self.oracle_entropy,
            "oracle_kl": self.oracle_kl,
            "oracle_brier": self.oracle_brier,
            "oracle_expected_accuracy": self.oracle_expected_accuracy,
        }


def _rows_on_cpu(predictions: PredictionRows) -> list[list[float]]:
    if isinstance(predictions, Tensor):
        if predictions.device.type != "cpu":
            raise ValueError("metrics are CPU-only")
        if predictions.ndim != 2 or predictions.shape[1] != 2:
            raise ValueError("predictions must have shape [examples, 2]")
        return [[float(value) for value in row] for row in predictions.detach().tolist()]

    rows = [[float(value) for value in row] for row in predictions]
    if any(len(row) != 2 for row in rows):
        raise ValueError("predictions must have shape [examples, 2]")
    return rows


def _probability_rows(predictions: PredictionRows, from_logits: bool) -> list[tuple[float, float]]:
    rows = _rows_on_cpu(predictions)
    probabilities: list[tuple[float, float]] = []
    for row in rows:
        if not all(math.isfinite(value) for value in row):
            raise ValueError("predictions must be finite")
        if from_logits:
            maximum = max(row)
            exp_zero = math.exp(row[0] - maximum)
            exp_one = math.exp(row[1] - maximum)
            total = exp_zero + exp_one
            probabilities.append((exp_zero / total, exp_one / total))
            continue

        if any(value < 0 or value > 1 for value in row):
            raise ValueError("probabilities must be in [0, 1]")
        total = row[0] + row[1]
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-7):
            raise ValueError("each probability row must sum to one")
        probabilities.append((row[0] / total, row[1] / total))
    return probabilities


def _negative_log(probability: float) -> float:
    return math.inf if probability == 0 else -math.log(probability)


def _entropy(probabilities: tuple[float, float]) -> float:
    return sum(
        probability * _negative_log(probability)
        for probability in probabilities
        if probability > 0
    )


def evaluate_predictions(
    examples: Sequence[TextPredictionExample],
    predictions: PredictionRows,
    *,
    from_logits: bool = True,
) -> BenchmarkMetrics:
    """Evaluate binary predictions against samples and exact oracle conditionals.

    ``oracle_brier`` is squared distance between the predicted and exact binary
    distributions.  ``oracle_kl`` therefore reaches zero exactly when the
    supplied probabilities match every example's conditional distribution.
    """

    examples = _require_examples(examples)
    predicted = _probability_rows(predictions, from_logits)
    if len(predicted) != len(examples):
        raise ValueError("prediction count must match example count")

    correct = 0
    sampled_nll = 0.0
    cross_entropy = 0.0
    entropy = 0.0
    brier = 0.0
    expected_accuracy = 0.0
    for example, prediction in zip(examples, predicted):
        oracle = tuple(float(value) for value in example.oracle_probabilities)
        predicted_class = int(prediction[1] > prediction[0])
        correct += int(predicted_class == example.target_index)
        sampled_nll += _negative_log(prediction[example.target_index])
        cross_entropy += sum(
            probability * _negative_log(predicted_probability)
            for probability, predicted_probability in zip(oracle, prediction)
            if probability > 0
        )
        entropy += _entropy(oracle)
        brier += sum((predicted_probability - probability) ** 2 for probability, predicted_probability in zip(oracle, prediction))
        expected_accuracy += oracle[predicted_class]

    count = len(examples)
    mean_cross_entropy = cross_entropy / count
    mean_entropy = entropy / count
    return BenchmarkMetrics(
        count=count,
        correct=correct,
        accuracy=correct / count,
        sampled_negative_log_likelihood=sampled_nll / count,
        oracle_cross_entropy=mean_cross_entropy,
        oracle_entropy=mean_entropy,
        oracle_kl=max(0.0, mean_cross_entropy - mean_entropy),
        oracle_brier=brier / count,
        oracle_expected_accuracy=expected_accuracy / count,
    )


@dataclass(frozen=True)
class NGramDiagnostic:
    """Exact evidence that equal local suffixes require different predictions."""

    order: int
    groups: int
    collision_groups: int
    ambiguous_groups: int
    ambiguous_examples: int
    max_probability_gap: Fraction
    oracle_negative_log_likelihood: float
    best_ngram_negative_log_likelihood: float
    excess_negative_log_likelihood: float


def ngram_diagnostic(
    examples: Sequence[TextPredictionExample], order: int = 4
) -> NGramDiagnostic:
    """Compare an oracle with the optimal predictor keyed only by a suffix."""

    examples = _require_examples(examples)
    if order < 1:
        raise ValueError("n-gram order must be positive")
    grouped: dict[tuple[str, ...], list[TextPredictionExample]] = defaultdict(list)
    for example in examples:
        grouped[example.input_tokens[-order:]].append(example)

    collision_groups = 0
    ambiguous_groups = 0
    ambiguous_examples = 0
    max_gap = Fraction(0)
    oracle_nll = 0.0
    ngram_nll = 0.0
    for group in grouped.values():
        probabilities = [example.target_probability_one for example in group]
        if len(group) > 1:
            collision_groups += 1
        gap = max(probabilities) - min(probabilities)
        if gap > 0:
            ambiguous_groups += 1
            ambiguous_examples += len(group)
            max_gap = max(max_gap, gap)
        local_probability = sum(probabilities, Fraction(0)) / len(probabilities)
        local = (float(1 - local_probability), float(local_probability))
        for probability_one in probabilities:
            oracle = (float(1 - probability_one), float(probability_one))
            oracle_nll += _entropy(oracle)
            ngram_nll += sum(
                probability * _negative_log(predicted)
                for probability, predicted in zip(oracle, local)
                if probability > 0
            )

    count = len(examples)
    oracle_mean = oracle_nll / count
    ngram_mean = ngram_nll / count
    return NGramDiagnostic(
        order=order,
        groups=len(grouped),
        collision_groups=collision_groups,
        ambiguous_groups=ambiguous_groups,
        ambiguous_examples=ambiguous_examples,
        max_probability_gap=max_gap,
        oracle_negative_log_likelihood=oracle_mean,
        best_ngram_negative_log_likelihood=ngram_mean,
        excess_negative_log_likelihood=max(0.0, ngram_mean - oracle_mean),
    )


__all__ = [
    "BenchmarkConfig",
    "BenchmarkMetrics",
    "DO_ADVANCE",
    "DO_REFLECT",
    "EVENT_TO_ID",
    "EVENT_VOCABULARY",
    "HELD_OUT_COMPOSITION",
    "INTERVENTION_TOKENS",
    "NGramDiagnostic",
    "OBSERVATION_TOKENS",
    "OBS_HIGH",
    "OBS_LOW",
    "PredictiveTextDataset",
    "RECURRENT_PAD_ID",
    "RECURRENT_VOCAB_SIZE",
    "RecurrentBatch",
    "RecurrentPredictiveStateModel",
    "TERMINAL_EVENT_CODE_WIDTH",
    "TERMINAL_PAD_ID",
    "TERMINAL_QUERY_ID",
    "TerminalTransformerBatch",
    "TerminalTransformerLike",
    "TextPredictionExample",
    "contains_composition",
    "evaluate_predictions",
    "exact_target_distribution",
    "generate_benchmark",
    "generate_dataset",
    "ngram_diagnostic",
    "pack_recurrent",
    "pack_terminal_transformer",
    "validate_terminal_transformer",
]
