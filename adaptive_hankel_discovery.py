"""Information-directed controlled-Hankel discovery on a finite probe pool.

The learner sees only confidence intervals for scalar terminal probabilities.  It
does not receive hidden states, state labels, transition matrices, or a target
rank.  Rank grows one Schur-complement pivot at a time while unobserved probes
are ordered by their leverage under the current realization.

The returned certificate is intentionally local.  It covers every directly
observed word in an explicit, finite prefix/suffix candidate pool; it is not a
universal equivalence certificate over all words.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from typing import Callable, Iterable, Protocol, Sequence

import torch


Word = tuple[int, ...]

FINITE_POOL_LIMITATION = (
    "A finite candidate-pool certificate is not universal equivalence: a "
    "mechanism may agree on every certified probe and differ on a word outside "
    "the pool."
)

LIMITATIONS = (
    FINITE_POOL_LIMITATION,
    "The oracle must support resettable interventions and simultaneous valid "
    "confidence intervals for scalar terminal probabilities.",
    "The local one-step prefix/suffix frontier can miss delayed predictive "
    "directions that appear only beyond the configured horizon.",
    "The implementation requires a confidence-resolved nonzero empty-word "
    "pivot; it does not search for an alternative initial pivot.",
    "Schur interval propagation is first-order, and both pivots and spectral "
    "operators remain sensitive to an ill-conditioned Hankel core.",
    "Query count measures distinct intervention words, not Bernoulli trials or "
    "primitive action cost.",
)


def ordered_words(items: Iterable[Word]) -> tuple[Word, ...]:
    """Return words in deterministic shortlex order."""
    return tuple(sorted(set(items), key=lambda item: (len(item), item)))


def enumerate_words(horizon: int, alphabet: Sequence[int] = (0, 1)) -> tuple[Word, ...]:
    """Enumerate the exhaustive comparison set through ``horizon``."""
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    symbols = _validate_alphabet(alphabet)
    return tuple(
        word
        for length in range(horizon + 1)
        for word in product(symbols, repeat=length)
    )


def exhaustive_word_count(horizon: int, alphabet: Sequence[int] = (0, 1)) -> int:
    """Count all words through ``horizon``, including the empty word."""
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    width = len(_validate_alphabet(alphabet))
    return sum(width**length for length in range(horizon + 1))


def _validate_alphabet(alphabet: Sequence[int]) -> tuple[int, ...]:
    symbols = tuple(alphabet)
    if not symbols:
        raise ValueError("alphabet must not be empty")
    if len(set(symbols)) != len(symbols):
        raise ValueError("alphabet symbols must be unique")
    return symbols


@dataclass(frozen=True)
class ProbabilityObservation:
    """A scalar estimate and a simultaneous confidence radius."""

    mean: float
    radius: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.mean) or not 0.0 <= self.mean <= 1.0:
            raise ValueError("observation mean must be a finite probability")
        if not math.isfinite(self.radius) or self.radius < 0.0:
            raise ValueError("observation radius must be finite and non-negative")


class ProbabilityOracle(Protocol):
    """The complete interface visible to discovery."""

    def observe(self, word: Word) -> ProbabilityObservation:
        """Return a confidence interval for one intervention word."""


class OpaqueProbabilityOracle:
    """Expose a probability callback only through the scalar oracle protocol."""

    __slots__ = ("__probability", "__radius")

    def __init__(
        self,
        probability: Callable[[Word], float],
        *,
        radius: float = 0.0,
    ) -> None:
        if radius < 0.0 or not math.isfinite(radius):
            raise ValueError("radius must be finite and non-negative")
        self.__probability = probability
        self.__radius = float(radius)

    def observe(self, word: Word) -> ProbabilityObservation:
        return ProbabilityObservation(
            float(self.__probability(tuple(word))), self.__radius
        )


@dataclass(frozen=True)
class QueryEvent:
    word: Word
    reason: str
    score: float
    rank: int


@dataclass(frozen=True)
class RankRefinement:
    rank_before: int
    rank_after: int
    prefix: Word
    suffix: Word
    witness: Word
    schur_residual: float
    confidence_adjusted_disagreement: float


@dataclass(frozen=True)
class AdaptiveHankelModel:
    """A learned weighted-automaton realization in Hankel basis coordinates."""

    alphabet: tuple[int, ...]
    rank: int
    initial: torch.Tensor
    operators: tuple[torch.Tensor, ...]
    terminal: torch.Tensor
    singular_values: tuple[float, ...]
    core_condition: float

    def predict(self, word: Sequence[int]) -> float:
        state = self.initial
        operator_by_symbol = dict(zip(self.alphabet, self.operators))
        for symbol in word:
            try:
                operator = operator_by_symbol[symbol]
            except KeyError as error:
                raise ValueError(
                    f"symbol {symbol!r} is outside the alphabet"
                ) from error
            state = state @ operator
        return float(state @ self.terminal)


@dataclass(frozen=True)
class FinitePoolCertificate:
    """Direct confidence coverage for one explicit local candidate pool."""

    complete: bool
    universal_equivalence: bool
    alphabet: tuple[int, ...]
    horizon: int
    epsilon: float
    prefix_candidates: tuple[Word, ...]
    suffix_candidates: tuple[Word, ...]
    candidate_words: tuple[Word, ...]
    queried_words: tuple[Word, ...]
    missing_words: tuple[Word, ...]
    max_confidence_error: float
    worst_word: Word | None
    statement: str


@dataclass(frozen=True)
class AdaptiveHankelDiscovery:
    model: AdaptiveHankelModel
    prefixes: tuple[Word, ...]
    suffixes: tuple[Word, ...]
    refinements: tuple[RankRefinement, ...]
    query_trace: tuple[QueryEvent, ...]
    query_count: int
    exhaustive_query_count: int
    certificate: FinitePoolCertificate
    limitations: tuple[str, ...] = LIMITATIONS


class CandidatePoolNotCertified(RuntimeError):
    """Raised instead of returning an uncertified adaptive model."""


class _ObservationStore:
    def __init__(self, oracle: ProbabilityOracle, alphabet: tuple[int, ...]) -> None:
        self._oracle = oracle
        self._alphabet = set(alphabet)
        self.cache: dict[Word, ProbabilityObservation] = {}
        self.trace: list[QueryEvent] = []

    def observe(
        self, word: Word, *, reason: str, score: float, rank: int
    ) -> ProbabilityObservation:
        word = tuple(word)
        if any(symbol not in self._alphabet for symbol in word):
            raise ValueError(f"word {word!r} contains a symbol outside the alphabet")
        if word not in self.cache:
            observation = self._oracle.observe(word)
            if not isinstance(observation, ProbabilityObservation):
                raise TypeError("oracle.observe must return ProbabilityObservation")
            self.cache[word] = observation
            self.trace.append(QueryEvent(word, reason, float(score), rank))
        return self.cache[word]

    def value(self, word: Word) -> float:
        return self.cache[word].mean


class _IncrementalBasis:
    """A square Hankel core whose inverse receives rank-one block updates."""

    def __init__(self, root: ProbabilityObservation, pivot_tolerance: float) -> None:
        if abs(root.mean) <= pivot_tolerance:
            raise CandidatePoolNotCertified(
                "the empty-word Hankel pivot is unresolved; rank-zero series are unsupported"
            )
        self.prefixes: list[Word] = [()]
        self.suffixes: list[Word] = [()]
        self.core = torch.tensor([[root.mean]], dtype=torch.float64)
        self.inverse = torch.tensor([[1.0 / root.mean]], dtype=torch.float64)

    @property
    def rank(self) -> int:
        return len(self.prefixes)

    def add_pivot(
        self,
        prefix: Word,
        suffix: Word,
        row: torch.Tensor,
        column: torch.Tensor,
        cross: float,
        *,
        pivot_tolerance: float,
    ) -> float:
        if prefix in self.prefixes or suffix in self.suffixes:
            raise ValueError("an incremental pivot must add one prefix and one suffix")
        right = self.inverse @ column
        left = row @ self.inverse
        schur = float(cross - row @ right)
        if abs(schur) <= pivot_tolerance:
            raise CandidatePoolNotCertified(
                "selected Hankel pivot is numerically singular"
            )

        old_rank = self.rank
        updated_inverse = torch.empty((old_rank + 1, old_rank + 1), dtype=torch.float64)
        updated_inverse[:old_rank, :old_rank] = (
            self.inverse + torch.outer(right, left) / schur
        )
        updated_inverse[:old_rank, old_rank] = -right / schur
        updated_inverse[old_rank, :old_rank] = -left / schur
        updated_inverse[old_rank, old_rank] = 1.0 / schur

        updated_core = torch.empty((old_rank + 1, old_rank + 1), dtype=torch.float64)
        updated_core[:old_rank, :old_rank] = self.core
        updated_core[old_rank, :old_rank] = row
        updated_core[:old_rank, old_rank] = column
        updated_core[old_rank, old_rank] = cross

        identity_error = torch.linalg.matrix_norm(
            updated_core @ updated_inverse
            - torch.eye(old_rank + 1, dtype=torch.float64),
            ord=float("inf"),
        )
        if float(identity_error) > 1e-7:
            updated_inverse = torch.linalg.inv(updated_core)

        self.prefixes.append(prefix)
        self.suffixes.append(suffix)
        self.core = updated_core
        self.inverse = updated_inverse
        return schur


@dataclass(frozen=True)
class _PivotCandidate:
    prefix: Word
    suffix: Word


@dataclass(frozen=True)
class _PivotMetrics:
    candidate: _PivotCandidate
    schur: float
    schur_lower_bound: float
    direct_disagreement: float

    @property
    def score(self) -> float:
        return max(self.schur_lower_bound, self.direct_disagreement)


def _basis_words(
    basis: _IncrementalBasis,
    alphabet: tuple[int, ...],
) -> set[Word]:
    return {
        prefix + middle + suffix
        for prefix in basis.prefixes
        for suffix in basis.suffixes
        for middle in ((), *((symbol,) for symbol in alphabet))
    }


def _candidate_frontiers(
    basis: _IncrementalBasis,
    alphabet: tuple[int, ...],
    horizon: int,
) -> tuple[tuple[Word, ...], tuple[Word, ...], tuple[_PivotCandidate, ...]]:
    prefix_basis = set(basis.prefixes)
    suffix_basis = set(basis.suffixes)
    prefixes = ordered_words(
        prefix + (symbol,)
        for prefix in basis.prefixes
        for symbol in alphabet
        if prefix + (symbol,) not in prefix_basis
    )
    suffixes = ordered_words(
        (symbol,) + suffix
        for suffix in basis.suffixes
        for symbol in alphabet
        if (symbol,) + suffix not in suffix_basis
    )

    pairs: list[_PivotCandidate] = []
    for prefix in prefixes:
        for suffix in suffixes:
            new_prefix_length = max(
                len(prefix), *(len(item) for item in basis.prefixes)
            )
            new_suffix_length = max(
                len(suffix), *(len(item) for item in basis.suffixes)
            )
            # A promoted pair must leave room for every one-action shifted core.
            if new_prefix_length + new_suffix_length + 1 <= horizon:
                pairs.append(_PivotCandidate(prefix, suffix))
    return prefixes, suffixes, tuple(pairs)


def _candidate_pool(
    basis: _IncrementalBasis,
    alphabet: tuple[int, ...],
    pairs: Sequence[_PivotCandidate],
) -> set[Word]:
    pool = _basis_words(basis, alphabet)
    for candidate in pairs:
        pool.add(candidate.prefix + candidate.suffix)
        pool.update(candidate.prefix + suffix for suffix in basis.suffixes)
        pool.update(prefix + candidate.suffix for prefix in basis.prefixes)
    return pool


def _ensure_basis_observations(
    basis: _IncrementalBasis,
    store: _ObservationStore,
    alphabet: tuple[int, ...],
) -> None:
    for word in ordered_words(_basis_words(basis, alphabet)):
        store.observe(word, reason="basis", score=math.inf, rank=basis.rank)


def _build_model(
    basis: _IncrementalBasis,
    store: _ObservationStore,
    alphabet: tuple[int, ...],
) -> AdaptiveHankelModel:
    _ensure_basis_observations(basis, store, alphabet)
    rank = basis.rank
    shifted: list[torch.Tensor] = []
    for symbol in alphabet:
        shifted.append(
            torch.tensor(
                [
                    [
                        store.value(prefix + (symbol,) + suffix)
                        for suffix in basis.suffixes
                    ]
                    for prefix in basis.prefixes
                ],
                dtype=torch.float64,
            )
        )

    initial_row = torch.tensor(
        [store.value(suffix) for suffix in basis.suffixes], dtype=torch.float64
    )
    terminal = torch.tensor(
        [store.value(prefix) for prefix in basis.prefixes], dtype=torch.float64
    )
    singular_values = torch.linalg.svdvals(basis.core)
    smallest = float(singular_values[-1])
    condition = math.inf if smallest == 0.0 else float(singular_values[0]) / smallest
    return AdaptiveHankelModel(
        alphabet=alphabet,
        rank=rank,
        initial=initial_row @ basis.inverse,
        operators=tuple(matrix @ basis.inverse for matrix in shifted),
        terminal=terminal,
        singular_values=tuple(float(value) for value in singular_values),
        core_condition=condition,
    )


def _word_leverage(model: AdaptiveHankelModel, word: Word) -> float:
    """Maximum two-sided state norm over all splits of a candidate word."""
    operator_by_symbol = dict(zip(model.alphabet, model.operators))
    left_states = [model.initial]
    for symbol in word:
        left_states.append(left_states[-1] @ operator_by_symbol[symbol])

    right_states: list[torch.Tensor] = [model.terminal]
    for symbol in reversed(word):
        right_states.append(operator_by_symbol[symbol] @ right_states[-1])
    right_states.reverse()

    return max(
        math.sqrt(
            (1.0 + float(torch.linalg.vector_norm(left)) ** 2)
            * (1.0 + float(torch.linalg.vector_norm(right)) ** 2)
        )
        for left, right in zip(left_states, right_states)
    )


def _prerequisites(candidate: _PivotCandidate, basis: _IncrementalBasis) -> set[Word]:
    return {
        candidate.prefix + candidate.suffix,
        *(candidate.prefix + suffix for suffix in basis.suffixes),
        *(prefix + candidate.suffix for prefix in basis.prefixes),
    }


def _pivot_metrics(
    candidate: _PivotCandidate,
    basis: _IncrementalBasis,
    store: _ObservationStore,
    model: AdaptiveHankelModel,
) -> _PivotMetrics | None:
    required = _prerequisites(candidate, basis)
    if not required.issubset(store.cache):
        return None

    row_observations = [
        store.cache[candidate.prefix + suffix] for suffix in basis.suffixes
    ]
    column_observations = [
        store.cache[prefix + candidate.suffix] for prefix in basis.prefixes
    ]
    cross = store.cache[candidate.prefix + candidate.suffix]
    row = torch.tensor([item.mean for item in row_observations], dtype=torch.float64)
    column = torch.tensor(
        [item.mean for item in column_observations], dtype=torch.float64
    )
    right = basis.inverse @ column
    left = row @ basis.inverse
    schur = float(cross.mean - row @ right)

    # First-order interval propagation around the observed core.  The stopping
    # certificate below does not rely on this approximation: every certified
    # word is compared directly with its own confidence interval.
    uncertainty = cross.radius
    uncertainty += sum(
        abs(float(right[index])) * observation.radius
        for index, observation in enumerate(row_observations)
    )
    uncertainty += sum(
        abs(float(left[index])) * observation.radius
        for index, observation in enumerate(column_observations)
    )
    for row_index, prefix in enumerate(basis.prefixes):
        for column_index, suffix in enumerate(basis.suffixes):
            core_radius = store.cache[prefix + suffix].radius
            uncertainty += (
                abs(float(left[row_index] * right[column_index])) * core_radius
            )

    direct_error = abs(cross.mean - model.predict(candidate.prefix + candidate.suffix))
    return _PivotMetrics(
        candidate=candidate,
        schur=schur,
        schur_lower_bound=max(0.0, abs(schur) - uncertainty),
        direct_disagreement=max(0.0, direct_error - cross.radius),
    )


def _best_ready_pivot(
    pairs: Sequence[_PivotCandidate],
    basis: _IncrementalBasis,
    store: _ObservationStore,
    model: AdaptiveHankelModel,
) -> _PivotMetrics | None:
    ready = [
        metrics
        for candidate in pairs
        if (metrics := _pivot_metrics(candidate, basis, store, model)) is not None
    ]
    if not ready:
        return None
    return max(
        ready,
        key=lambda item: (
            item.score,
            item.schur_lower_bound,
            -len(item.candidate.prefix + item.candidate.suffix),
            tuple(-symbol for symbol in item.candidate.prefix + item.candidate.suffix),
        ),
    )


def _select_leverage_query(
    pool: set[Word],
    pairs: Sequence[_PivotCandidate],
    basis: _IncrementalBasis,
    store: _ObservationStore,
    model: AdaptiveHankelModel,
) -> tuple[Word, float] | None:
    unresolved = [word for word in ordered_words(pool) if word not in store.cache]
    if not unresolved:
        return None
    # Shared border observations unlock several Schur tests.  Counting them in
    # the score is an information-gain tie breaker, not an extra oracle signal.
    prerequisite_sets = tuple(_prerequisites(candidate, basis) for candidate in pairs)
    counts = {word: 0 for word in unresolved}
    for required in prerequisite_sets:
        for word in required:
            if word in counts:
                counts[word] += 1
    scores = {
        word: _word_leverage(model, word) * math.sqrt(1.0 + counts[word])
        for word in unresolved
    }
    selected = max(
        unresolved,
        key=lambda word: (
            scores[word],
            -len(word),
            tuple(-symbol for symbol in word),
        ),
    )
    return selected, scores[selected]


def _certificate(
    *,
    model: AdaptiveHankelModel,
    store: _ObservationStore,
    pool: set[Word],
    prefix_candidates: tuple[Word, ...],
    suffix_candidates: tuple[Word, ...],
    alphabet: tuple[int, ...],
    horizon: int,
    epsilon: float,
) -> FinitePoolCertificate:
    candidate_words = ordered_words(pool)
    missing = tuple(word for word in candidate_words if word not in store.cache)
    errors: list[tuple[float, Word]] = []
    for word in candidate_words:
        if word in store.cache:
            observation = store.cache[word]
            errors.append(
                (abs(model.predict(word) - observation.mean) + observation.radius, word)
            )
    worst_error, worst_word = max(
        errors, default=(math.inf, None), key=lambda item: item[0]
    )
    complete = not missing and worst_error <= epsilon
    return FinitePoolCertificate(
        complete=complete,
        universal_equivalence=False,
        alphabet=alphabet,
        horizon=horizon,
        epsilon=epsilon,
        prefix_candidates=prefix_candidates,
        suffix_candidates=suffix_candidates,
        candidate_words=candidate_words,
        queried_words=ordered_words(store.cache),
        missing_words=missing,
        max_confidence_error=float(worst_error),
        worst_word=worst_word,
        statement=FINITE_POOL_LIMITATION,
    )


def discover_adaptive_hankel(
    oracle: ProbabilityOracle,
    verification_horizon: int,
    *,
    alphabet: Sequence[int] = (0, 1),
    epsilon: float = 1e-8,
    pivot_tolerance: float = 1e-9,
    max_rank: int | None = None,
) -> AdaptiveHankelDiscovery:
    """Discover a controlled Hankel realization without exhaustive verification.

    The active pool consists of the current core, its one-action shifts, and
    all bordered Hankel probes formed from one-step prefix/suffix frontiers.
    Observed confidence-adjusted disagreements promote the strongest Schur
    pivot.  Otherwise, the unobserved word with greatest leverage is queried.
    """
    if verification_horizon < 2:
        raise ValueError("verification_horizon must be at least two")
    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    if pivot_tolerance <= 0.0 or not math.isfinite(pivot_tolerance):
        raise ValueError("pivot_tolerance must be finite and positive")
    if max_rank is not None and max_rank < 1:
        raise ValueError("max_rank must be positive when supplied")

    symbols = _validate_alphabet(alphabet)
    store = _ObservationStore(oracle, symbols)
    root = store.observe((), reason="seed", score=math.inf, rank=0)
    basis = _IncrementalBasis(root, pivot_tolerance)
    refinements: list[RankRefinement] = []
    encountered_words: set[Word] = {()}

    while True:
        model = _build_model(basis, store, symbols)
        prefix_candidates, suffix_candidates, pairs = _candidate_frontiers(
            basis, symbols, verification_horizon
        )
        current_pool = _candidate_pool(basis, symbols, pairs)
        if any(len(word) > verification_horizon for word in current_pool):
            raise AssertionError("candidate-pool construction exceeded the horizon")
        encountered_words.update(store.cache)

        promoted = False
        while True:
            best = _best_ready_pivot(pairs, basis, store, model)
            rank_allowed = max_rank is None or basis.rank < max_rank
            if (
                best is not None
                and best.schur_lower_bound > pivot_tolerance
                and rank_allowed
            ):
                candidate = best.candidate
                row = torch.tensor(
                    [
                        store.value(candidate.prefix + suffix)
                        for suffix in basis.suffixes
                    ],
                    dtype=torch.float64,
                )
                column = torch.tensor(
                    [
                        store.value(prefix + candidate.suffix)
                        for prefix in basis.prefixes
                    ],
                    dtype=torch.float64,
                )
                cross = store.value(candidate.prefix + candidate.suffix)
                rank_before = basis.rank
                schur = basis.add_pivot(
                    candidate.prefix,
                    candidate.suffix,
                    row,
                    column,
                    cross,
                    pivot_tolerance=pivot_tolerance,
                )
                refinements.append(
                    RankRefinement(
                        rank_before=rank_before,
                        rank_after=basis.rank,
                        prefix=candidate.prefix,
                        suffix=candidate.suffix,
                        witness=candidate.prefix + candidate.suffix,
                        schur_residual=schur,
                        confidence_adjusted_disagreement=best.score,
                    )
                )
                promoted = True
                break

            selection = _select_leverage_query(current_pool, pairs, basis, store, model)
            if selection is None:
                break
            word, score = selection
            store.observe(word, reason="leverage", score=score, rank=basis.rank)
            encountered_words.add(word)

        if promoted:
            continue

        model = _build_model(basis, store, symbols)
        final_pool = encountered_words | current_pool | set(store.cache)
        certificate = _certificate(
            model=model,
            store=store,
            pool=final_pool,
            prefix_candidates=prefix_candidates,
            suffix_candidates=suffix_candidates,
            alphabet=symbols,
            horizon=verification_horizon,
            epsilon=epsilon,
        )
        if not certificate.complete:
            max_rank_message = (
                " (the configured max_rank was reached)"
                if max_rank is not None and basis.rank >= max_rank
                else ""
            )
            raise CandidatePoolNotCertified(
                "finite candidate pool was exhausted without a certificate: "
                f"worst confidence error={certificate.max_confidence_error:.6g} "
                f"at {certificate.worst_word!r}{max_rank_message}"
            )
        return AdaptiveHankelDiscovery(
            model=model,
            prefixes=tuple(basis.prefixes),
            suffixes=tuple(basis.suffixes),
            refinements=tuple(refinements),
            query_trace=tuple(store.trace),
            query_count=len(store.cache),
            exhaustive_query_count=exhaustive_word_count(verification_horizon, symbols),
            certificate=certificate,
        )


# Kept as a descriptive alias for callers replacing the controlled-Hankel phase.
discover_controlled_hankel_adaptively = discover_adaptive_hankel


@dataclass(frozen=True)
class BenchmarkResult:
    case_index: int
    state_labels_exposed: bool
    discovered_rank: int
    adaptive_queries: int
    exhaustive_queries: int
    query_fraction: float
    exhaustive_pool_max_error: float
    certificate_pool_size: int
    certificate_complete: bool
    universal_equivalence: bool
    limitation: str


def _linear_probability(
    initial: Sequence[float],
    operators: Sequence[Sequence[Sequence[float]]],
    terminal: Sequence[float],
) -> Callable[[Word], float]:
    initial_tensor = torch.tensor(initial, dtype=torch.float64)
    operator_tensors = tuple(
        torch.tensor(operator, dtype=torch.float64) for operator in operators
    )
    terminal_tensor = torch.tensor(terminal, dtype=torch.float64)
    width = len(initial)
    if any(operator.shape != (width, width) for operator in operator_tensors):
        raise ValueError("mechanism operators must be square and share one width")
    if terminal_tensor.shape != (width,):
        raise ValueError("terminal probabilities must match the hidden width")

    def probability(word: Word) -> float:
        state = initial_tensor
        for symbol in word:
            state = state @ operator_tensors[symbol]
        value = float(state @ terminal_tensor)
        return min(1.0, max(0.0, value))

    return probability


def _hidden_benchmark_probabilities() -> tuple[Callable[[Word], float], ...]:
    """Opaque finite-rank stochastic worlds used only by the benchmark harness."""
    return (
        _linear_probability(
            (1.0,),
            (
                ((1.0,),),
                ((1.0,),),
            ),
            (0.37,),
        ),
        _linear_probability(
            (1.0, 0.0),
            (
                ((1.0, 0.0), (0.7, 0.3)),
                ((0.3, 0.7), (0.0, 1.0)),
            ),
            (0.9, 0.1),
        ),
        _linear_probability(
            (0.80, 0.15, 0.05),
            (
                (
                    (0.75, 0.20, 0.05),
                    (0.10, 0.70, 0.20),
                    (0.25, 0.15, 0.60),
                ),
                (
                    (0.20, 0.65, 0.15),
                    (0.55, 0.15, 0.30),
                    (0.10, 0.25, 0.65),
                ),
            ),
            (0.90, 0.45, 0.08),
        ),
    )


def benchmark_hidden_mechanisms(
    *,
    verification_horizon: int = 8,
) -> tuple[BenchmarkResult, ...]:
    """Compare adaptive distinct-word queries with exhaustive enumeration.

    Discovery receives a fresh ``OpaqueProbabilityOracle`` for each case.  The
    hidden realization is used only after discovery to score predictions and is
    never passed through the learner interface.
    """
    exhaustive_words = enumerate_words(verification_horizon)
    results: list[BenchmarkResult] = []
    for case_index, probability in enumerate(
        _hidden_benchmark_probabilities(), start=1
    ):
        oracle = OpaqueProbabilityOracle(probability)
        discovery = discover_adaptive_hankel(
            oracle,
            verification_horizon,
            epsilon=1e-8,
            pivot_tolerance=1e-9,
        )
        max_error = max(
            abs(discovery.model.predict(word) - probability(word))
            for word in exhaustive_words
        )
        results.append(
            BenchmarkResult(
                case_index=case_index,
                state_labels_exposed=False,
                discovered_rank=discovery.model.rank,
                adaptive_queries=discovery.query_count,
                exhaustive_queries=len(exhaustive_words),
                query_fraction=discovery.query_count / len(exhaustive_words),
                exhaustive_pool_max_error=max_error,
                certificate_pool_size=len(discovery.certificate.candidate_words),
                certificate_complete=discovery.certificate.complete,
                universal_equivalence=discovery.certificate.universal_equivalence,
                limitation=discovery.certificate.statement,
            )
        )
    return tuple(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=8)
    args = parser.parse_args()
    payload = {
        "comparison": [
            asdict(result)
            for result in benchmark_hidden_mechanisms(verification_horizon=args.horizon)
        ],
        "limitations": LIMITATIONS,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
