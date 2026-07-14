"""Positive controlled observable-operator realizations on a simplex.

The model uses row-vector states ``q`` and action-observation operators
``M[a, o]``.  Every source-state row is a joint distribution over the next
observation and next state, so

    sum_o M[a, o] @ 1 = 1

for every action.  Consequently ``P(o | q, a) = q @ M[a, o] @ 1`` is a
probability distribution and the Bayesian update

    q' = q @ M[a, o] / P(o | q, a)

stays on the simplex.  A row-stochastic readout maps the state to categorical
consequence probabilities.  All arrays are NumPy float64 arrays and fitting is
CPU-only.

``fit`` uses scaled Baum-Welch on observed action/output sequences.  The
component coordinates are internal to the realization; no hidden-state labels
are accepted or required.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


FloatArray = np.ndarray


class ImpossibleObservationError(ValueError):
    """Raised when conditioning on a zero-probability model output."""


@dataclass(frozen=True)
class BayesianUpdate:
    """A normalized posterior state and the conditioned output probability."""

    state: FloatArray
    probability: float


@dataclass(frozen=True)
class FilterResult:
    """States and conditional probabilities from one normalized sequence scan."""

    states: FloatArray
    observation_probabilities: FloatArray
    consequence_probabilities: FloatArray | None
    log_likelihood: float

    @property
    def final_state(self) -> FloatArray:
        return self.states[-1].copy()


@dataclass(frozen=True)
class FitDiagnostics:
    """Diagnostics for the selected unsupervised fit restart."""

    log_likelihood_history: tuple[float, ...]
    converged: bool
    iterations: int
    restarts: int
    sequence_count: int
    event_count: int

    @property
    def initial_log_likelihood(self) -> float:
        return self.log_likelihood_history[0]

    @property
    def final_log_likelihood(self) -> float:
        return self.log_likelihood_history[-1]


@dataclass(frozen=True)
class NumericalCertificate:
    """Floating-point residuals for the realization's structural guarantees.

    ``power_bounded`` uses the induced infinity norm.  Each nonnegative
    sub-operator has row sum at most one, hence every finite product has
    infinity norm at most one by submultiplicativity.  ``long_product`` is an
    additional deterministic numerical stress check, not the basis of that
    structural argument.
    """

    minimum_operator_entry: float
    minimum_initial_entry: float
    minimum_readout_entry: float
    mass_residual: float
    initial_mass_residual: float
    readout_residual: float
    maximum_suboperator_infinity_norm: float
    long_product_infinity_norm: float
    checked_product_length: int
    nonnegative: bool
    mass_preserving: bool
    initial_simplex: bool
    readout_normalized: bool
    power_bounded: bool

    @property
    def valid(self) -> bool:
        return (
            self.nonnegative
            and self.mass_preserving
            and self.initial_simplex
            and self.readout_normalized
            and self.power_bounded
        )

    @property
    def passed(self) -> bool:
        return self.valid


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_array(value: object, name: str, ndim: int) -> FloatArray:
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc
    if result.ndim != ndim or any(size == 0 for size in result.shape):
        raise ValueError(f"{name} must be a non-empty rank-{ndim} array")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(result < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return result.copy()


def _readonly(value: FloatArray) -> FloatArray:
    result = np.asarray(value, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


def _is_integer_label(value: object) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


def _label_sequence(value: object, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        raw = value
    else:
        try:
            raw = np.asarray(list(value))  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError(f"{name} must be an iterable of integer labels") from exc
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    labels = raw.tolist()
    if any(not _is_integer_label(item) for item in labels):
        raise TypeError(f"{name} must contain integer labels")
    result = np.asarray(labels, dtype=np.int64)
    if np.any(result < 0):
        raise ValueError(f"{name} labels must be nonnegative")
    return result


def _sequence_collection(value: object, name: str) -> tuple[np.ndarray, ...]:
    """Accept either one label sequence or a collection of label sequences."""

    if isinstance(value, np.ndarray):
        if value.ndim == 1:
            return (_label_sequence(value, name),)
        if value.ndim == 2:
            return tuple(
                _label_sequence(row, f"{name}[{index}]")
                for index, row in enumerate(value)
            )
        raise ValueError(f"{name} must be one- or two-dimensional")

    try:
        items = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable") from exc
    if not items:
        raise ValueError(f"{name} must not be empty")
    if all(_is_integer_label(item) for item in items):
        return (_label_sequence(items, name),)
    return tuple(
        _label_sequence(item, f"{name}[{index}]")
        for index, item in enumerate(items)
    )


def _category_count(
    sequences: tuple[np.ndarray, ...], supplied: int | None, name: str
) -> int:
    maximum = max((int(sequence.max()) for sequence in sequences if sequence.size), default=-1)
    if supplied is None:
        if maximum < 0:
            raise ValueError(f"cannot infer {name} from empty sequences")
        return maximum + 1
    count = _positive_integer(supplied, name)
    if maximum >= count:
        raise ValueError(f"{name}={count} does not include observed label {maximum}")
    return count


class PositivePredictiveRealization:
    """A finite positive controlled observable-operator model.

    Parameters are interpreted as nonnegative weights and normalized on
    construction.  ``operators`` has shape ``[A, O, S, S]`` with source state
    on the penultimate axis and destination state on the final axis.
    ``readout`` has shape ``[S, C]``.  Omitting ``initial`` uses a uniform
    simplex state; omitting ``readout`` creates one certain consequence.
    """

    def __init__(
        self,
        operators: object,
        initial: object | None = None,
        readout: object | None = None,
    ) -> None:
        operator_weights = _nonnegative_array(operators, "operators", 4)
        action_count, observation_count, source_count, destination_count = (
            operator_weights.shape
        )
        if source_count != destination_count:
            raise ValueError("operators must be square in their final two axes")

        row_mass = operator_weights.sum(axis=(1, 3))
        if np.any(row_mass <= 0.0):
            raise ValueError(
                "each action/source-state operator row must have positive total mass"
            )
        normalized_operators = operator_weights / row_mass[:, None, :, None]

        if initial is None:
            initial_weights = np.ones(source_count, dtype=np.float64)
        else:
            initial_weights = _nonnegative_array(initial, "initial", 1)
            if initial_weights.shape != (source_count,):
                raise ValueError(f"initial must have shape ({source_count},)")
        initial_mass = float(initial_weights.sum())
        if initial_mass <= 0.0:
            raise ValueError("initial must have positive total mass")
        normalized_initial = initial_weights / initial_mass

        if readout is None:
            readout_weights = np.ones((source_count, 1), dtype=np.float64)
        else:
            readout_weights = _nonnegative_array(readout, "readout", 2)
            if readout_weights.shape[0] != source_count:
                raise ValueError(
                    f"readout must have shape ({source_count}, consequence_count)"
                )
        readout_mass = readout_weights.sum(axis=1)
        if np.any(readout_mass <= 0.0):
            raise ValueError("each readout row must have positive total mass")
        normalized_readout = readout_weights / readout_mass[:, None]

        self._operators = _readonly(normalized_operators)
        self._initial = _readonly(normalized_initial)
        self._readout = _readonly(normalized_readout)
        self.action_count = action_count
        self.observation_count = observation_count
        self.state_count = source_count
        self.consequence_count = normalized_readout.shape[1]
        self._fit_diagnostics: FitDiagnostics | None = None

    @property
    def rank(self) -> int:
        return self.state_count

    @property
    def backend(self) -> str:
        return "numpy-cpu"

    @property
    def operators(self) -> FloatArray:
        return self._operators.copy()

    @property
    def M(self) -> FloatArray:
        """A copy of the action-observation operator tensor."""

        return self.operators

    @property
    def initial(self) -> FloatArray:
        return self._initial.copy()

    @property
    def readout(self) -> FloatArray:
        return self._readout.copy()

    @property
    def fit_diagnostics(self) -> FitDiagnostics | None:
        return self._fit_diagnostics

    def initial_state(self) -> FloatArray:
        return self._initial.copy()

    def _index(self, value: object, size: int, name: str) -> int:
        if not _is_integer_label(value):
            raise TypeError(f"{name} must be an integer index")
        index = int(value)
        if not 0 <= index < size:
            raise IndexError(f"{name} {index} is outside [0, {size})")
        return index

    def normalize_state(self, state: object | None = None) -> FloatArray:
        """Normalize nonnegative state weights into this model's simplex."""

        if state is None:
            return self.initial_state()
        weights = _nonnegative_array(state, "state", 1)
        if weights.shape != (self.state_count,):
            raise ValueError(f"state must have shape ({self.state_count},)")
        mass = float(weights.sum())
        if mass <= 0.0:
            raise ValueError("state must have positive total mass")
        return weights / mass

    def observation_probabilities(
        self, state: object | None, action: int
    ) -> FloatArray:
        """Return ``P(observation | state, action)`` for every observation."""

        current = self.normalize_state(state)
        action_index = self._index(action, self.action_count, "action")
        probabilities = np.einsum(
            "i,oij->o", current, self._operators[action_index], optimize=True
        )
        # Renormalization removes the last ulp of aggregate summation error.
        probabilities /= probabilities.sum()
        return probabilities

    def predict_observations(
        self, action: int, state: object | None = None
    ) -> FloatArray:
        return self.observation_probabilities(state, action)

    def bayesian_update(
        self, state: object | None, action: int, observation: int
    ) -> BayesianUpdate:
        """Condition on one action-observation pair and normalize the state."""

        current = self.normalize_state(state)
        action_index = self._index(action, self.action_count, "action")
        observation_index = self._index(
            observation, self.observation_count, "observation"
        )
        unnormalized = current @ self._operators[action_index, observation_index]
        probability = float(unnormalized.sum())
        if probability <= 0.0 or not math.isfinite(probability):
            raise ImpossibleObservationError(
                f"observation {observation_index} has zero probability under action "
                f"{action_index}"
            )
        posterior = unnormalized / probability
        posterior /= posterior.sum()
        return BayesianUpdate(state=posterior, probability=probability)

    def update(
        self, state: object | None, action: int, observation: int
    ) -> FloatArray:
        """Return only the normalized state from :meth:`bayesian_update`."""

        return self.bayesian_update(state, action, observation).state

    def consequence_probabilities(
        self, state: object | None = None
    ) -> FloatArray:
        """Return the normalized categorical readout distribution."""

        probabilities = self.normalize_state(state) @ self._readout
        probabilities /= probabilities.sum()
        return probabilities

    def consequence_probability(
        self, consequence: int, state: object | None = None
    ) -> float:
        index = self._index(consequence, self.consequence_count, "consequence")
        return float(self.consequence_probabilities(state)[index])

    def condition_consequence(
        self, state: object | None, consequence: int
    ) -> BayesianUpdate:
        """Bayes-condition a state on one categorical readout value."""

        current = self.normalize_state(state)
        index = self._index(consequence, self.consequence_count, "consequence")
        unnormalized = current * self._readout[:, index]
        probability = float(unnormalized.sum())
        if probability <= 0.0 or not math.isfinite(probability):
            raise ImpossibleObservationError(
                f"consequence {index} has zero probability in the supplied state"
            )
        posterior = unnormalized / probability
        posterior /= posterior.sum()
        return BayesianUpdate(state=posterior, probability=probability)

    def filter(
        self,
        actions: Iterable[int],
        observations: Iterable[int],
        initial_state: object | None = None,
        *,
        consequences: Iterable[int] | None = None,
    ) -> FilterResult:
        """Filter a sequence with per-step scaling, optionally including readouts."""

        action_labels = _label_sequence(actions, "actions")
        observation_labels = _label_sequence(observations, "observations")
        if action_labels.size != observation_labels.size:
            raise ValueError("actions and observations must have equal length")
        consequence_labels = None
        if consequences is not None:
            consequence_labels = _label_sequence(consequences, "consequences")
            if consequence_labels.size != action_labels.size:
                raise ValueError("consequences must have the same length as actions")

        state = self.normalize_state(initial_state)
        states = np.empty((action_labels.size + 1, self.state_count), dtype=np.float64)
        observation_probabilities = np.empty(action_labels.size, dtype=np.float64)
        consequence_probabilities = (
            np.empty(action_labels.size, dtype=np.float64)
            if consequence_labels is not None
            else None
        )
        states[0] = state
        log_likelihood = 0.0

        for step, (action, observation) in enumerate(
            zip(action_labels, observation_labels)
        ):
            update = self.bayesian_update(state, int(action), int(observation))
            state = update.state
            observation_probabilities[step] = update.probability
            log_likelihood += math.log(update.probability)
            if consequence_labels is not None:
                consequence_update = self.condition_consequence(
                    state, int(consequence_labels[step])
                )
                state = consequence_update.state
                consequence_probabilities[step] = consequence_update.probability
                log_likelihood += math.log(consequence_update.probability)
            states[step + 1] = state

        return FilterResult(
            states=states,
            observation_probabilities=observation_probabilities,
            consequence_probabilities=consequence_probabilities,
            log_likelihood=log_likelihood,
        )

    def log_likelihood(
        self,
        actions: Iterable[int],
        observations: Iterable[int],
        initial_state: object | None = None,
        *,
        consequences: Iterable[int] | None = None,
    ) -> float:
        return self.filter(
            actions,
            observations,
            initial_state,
            consequences=consequences,
        ).log_likelihood

    def operator_product(
        self, actions: Iterable[int], observations: Iterable[int]
    ) -> FloatArray:
        """Return ``M[a0,o0] ... M[aT,oT]`` in filtering order."""

        action_labels = _label_sequence(actions, "actions")
        observation_labels = _label_sequence(observations, "observations")
        if action_labels.size != observation_labels.size:
            raise ValueError("actions and observations must have equal length")
        product = np.eye(self.state_count, dtype=np.float64)
        for action, observation in zip(action_labels, observation_labels):
            action_index = self._index(int(action), self.action_count, "action")
            observation_index = self._index(
                int(observation), self.observation_count, "observation"
            )
            product = product @ self._operators[action_index, observation_index]
        return product

    def word_probability(
        self, actions: Iterable[int], observations: Iterable[int]
    ) -> float:
        return float((self._initial @ self.operator_product(actions, observations)).sum())

    def certify(
        self, *, tolerance: float = 1.0e-12, product_horizon: int = 512
    ) -> NumericalCertificate:
        """Return numerical residuals and a deterministic long-product check."""

        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        if (
            isinstance(product_horizon, bool)
            or not isinstance(product_horizon, (int, np.integer))
            or product_horizon < 0
        ):
            raise ValueError("product_horizon must be a nonnegative integer")

        total_operators = self._operators.sum(axis=1)
        mass_residual = float(
            np.max(np.abs(total_operators.sum(axis=2) - 1.0))
        )
        initial_mass_residual = abs(float(self._initial.sum()) - 1.0)
        readout_residual = float(np.max(np.abs(self._readout.sum(axis=1) - 1.0)))
        suboperator_norm = float(np.max(self._operators.sum(axis=3)))

        product = np.eye(self.state_count, dtype=np.float64)
        pair_count = self.action_count * self.observation_count
        for step in range(int(product_horizon)):
            pair = step % pair_count
            action = pair // self.observation_count
            observation = pair % self.observation_count
            product = product @ self._operators[action, observation]
        long_product_norm = float(np.linalg.norm(product, ord=np.inf))

        minimum_operator = float(np.min(self._operators))
        minimum_initial = float(np.min(self._initial))
        minimum_readout = float(np.min(self._readout))
        nonnegative = min(
            minimum_operator, minimum_initial, minimum_readout
        ) >= -tolerance
        return NumericalCertificate(
            minimum_operator_entry=minimum_operator,
            minimum_initial_entry=minimum_initial,
            minimum_readout_entry=minimum_readout,
            mass_residual=mass_residual,
            initial_mass_residual=initial_mass_residual,
            readout_residual=readout_residual,
            maximum_suboperator_infinity_norm=suboperator_norm,
            long_product_infinity_norm=long_product_norm,
            checked_product_length=int(product_horizon),
            nonnegative=nonnegative,
            mass_preserving=mass_residual <= tolerance,
            initial_simplex=initial_mass_residual <= tolerance,
            readout_normalized=readout_residual <= tolerance,
            power_bounded=(
                suboperator_norm <= 1.0 + tolerance
                and math.isfinite(long_product_norm)
                and long_product_norm <= 1.0 + tolerance
            ),
        )

    def numerical_certificates(
        self, *, tolerance: float = 1.0e-12, product_horizon: int = 512
    ) -> NumericalCertificate:
        return self.certify(tolerance=tolerance, product_horizon=product_horizon)

    @classmethod
    def fit(
        cls,
        actions: object,
        observations: object,
        state_count: int | None = None,
        *,
        rank: int | None = None,
        consequences: object | None = None,
        action_count: int | None = None,
        observation_count: int | None = None,
        consequence_count: int | None = None,
        max_iterations: int = 100,
        tolerance: float = 1.0e-7,
        pseudocount: float = 1.0e-3,
        restarts: int = 3,
        seed: int = 0,
    ) -> "PositivePredictiveRealization":
        """Fit from observed action/output sequences with no state labels.

        ``actions`` and ``observations`` may each be one integer sequence or a
        collection of sequences.  Optional consequences are categorical
        readouts at the post-observation state.  ``state_count`` is selected by
        the caller; ``rank`` is accepted as an equivalent spelling.
        """

        if state_count is None:
            state_count = rank
        elif rank is not None and int(rank) != int(state_count):
            raise ValueError("state_count and rank must agree when both are supplied")
        if state_count is None:
            raise TypeError("state_count is required")
        states = _positive_integer(state_count, "state_count")
        iterations = _positive_integer(max_iterations, "max_iterations")
        restart_count = _positive_integer(restarts, "restarts")
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        if not math.isfinite(pseudocount) or pseudocount <= 0.0:
            raise ValueError("pseudocount must be positive and finite")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an integer")

        action_sequences = _sequence_collection(actions, "actions")
        observation_sequences = _sequence_collection(observations, "observations")
        if len(action_sequences) != len(observation_sequences):
            raise ValueError("actions and observations need the same sequence count")
        if any(
            action.size != observation.size
            for action, observation in zip(action_sequences, observation_sequences)
        ):
            raise ValueError("each action sequence must match its observation sequence")
        event_count = sum(sequence.size for sequence in action_sequences)
        if event_count == 0:
            raise ValueError("fitting requires at least one observed event")

        actions_total = _category_count(action_sequences, action_count, "action_count")
        observations_total = _category_count(
            observation_sequences, observation_count, "observation_count"
        )

        consequence_sequences: tuple[np.ndarray, ...] | None = None
        if consequences is not None:
            consequence_sequences = _sequence_collection(consequences, "consequences")
            if len(consequence_sequences) != len(action_sequences):
                raise ValueError("consequences need the same sequence count as actions")
            if any(
                consequence.size != action.size
                for consequence, action in zip(consequence_sequences, action_sequences)
            ):
                raise ValueError("each consequence sequence must match its action sequence")
            consequences_total = _category_count(
                consequence_sequences, consequence_count, "consequence_count"
            )
        else:
            consequences_total = (
                1
                if consequence_count is None
                else _positive_integer(consequence_count, "consequence_count")
            )

        data = tuple(
            (
                action,
                observation,
                None if consequence_sequences is None else consequence_sequences[index],
            )
            for index, (action, observation) in enumerate(
                zip(action_sequences, observation_sequences)
            )
        )
        generator = np.random.default_rng(int(seed))
        best: tuple[
            float,
            FloatArray,
            FloatArray,
            FloatArray,
            tuple[float, ...],
            bool,
        ] | None = None

        for _restart in range(restart_count):
            operator_weights = generator.gamma(
                shape=1.0,
                scale=1.0,
                size=(actions_total, observations_total, states, states),
            )
            # A modest diagonal bias helps persistent processes while random
            # weights still break component permutation symmetry.
            diagonal = np.arange(states)
            operator_weights[:, :, diagonal, diagonal] += 1.0
            operators = _normalize_operators(operator_weights)
            initial = generator.dirichlet(np.ones(states, dtype=np.float64))
            if consequence_sequences is None:
                readout = np.full(
                    (states, consequences_total),
                    1.0 / consequences_total,
                    dtype=np.float64,
                )
            else:
                readout = _normalize_readout(
                    generator.gamma(
                        shape=1.0,
                        scale=1.0,
                        size=(states, consequences_total),
                    )
                )

            current_likelihood = _data_log_likelihood(
                operators, initial, readout, data
            )
            history = [current_likelihood]
            converged = False

            for _iteration in range(iterations):
                operator_counts, initial_counts, readout_counts = _expected_counts(
                    operators,
                    initial,
                    readout,
                    data,
                    pseudocount=float(pseudocount),
                    fit_readout=consequence_sequences is not None,
                )
                candidate_operators = _normalize_operators(operator_counts)
                candidate_initial = initial_counts / initial_counts.sum()
                candidate_readout = (
                    _normalize_readout(readout_counts)
                    if consequence_sequences is not None
                    else readout
                )
                candidate_likelihood = _data_log_likelihood(
                    candidate_operators,
                    candidate_initial,
                    candidate_readout,
                    data,
                )

                # Tiny pseudocount priors can trade an insignificant amount of
                # data likelihood for strict positivity.  Retain the previous
                # iterate if that trade is numerically resolved.
                likelihood_slack = 1.0e-10 * (1.0 + abs(current_likelihood))
                if candidate_likelihood < current_likelihood - likelihood_slack:
                    converged = True
                    break

                operators = candidate_operators
                initial = candidate_initial
                readout = candidate_readout
                history.append(candidate_likelihood)
                improvement = candidate_likelihood - current_likelihood
                current_likelihood = candidate_likelihood
                if improvement <= tolerance * (1.0 + abs(current_likelihood)):
                    converged = True
                    break

            candidate = (
                current_likelihood,
                operators,
                initial,
                readout,
                tuple(history),
                converged,
            )
            if best is None or candidate[0] > best[0]:
                best = candidate

        assert best is not None
        model = cls(best[1], best[2], best[3])
        model._fit_diagnostics = FitDiagnostics(
            log_likelihood_history=best[4],
            converged=best[5],
            iterations=len(best[4]) - 1,
            restarts=restart_count,
            sequence_count=len(data),
            event_count=event_count,
        )
        return model


def _normalize_operators(weights: FloatArray) -> FloatArray:
    mass = weights.sum(axis=(1, 3))
    return weights / mass[:, None, :, None]


def _normalize_readout(weights: FloatArray) -> FloatArray:
    return weights / weights.sum(axis=1, keepdims=True)


def _effective_operator(
    operators: FloatArray,
    readout: FloatArray,
    action: int,
    observation: int,
    consequence: int | None,
) -> FloatArray:
    operator = operators[action, observation]
    if consequence is None:
        return operator
    return operator * readout[:, consequence][None, :]


def _forward_scaled(
    operators: FloatArray,
    initial: FloatArray,
    readout: FloatArray,
    actions: np.ndarray,
    observations: np.ndarray,
    consequences: np.ndarray | None,
) -> tuple[FloatArray, FloatArray, list[FloatArray]]:
    states = np.empty((actions.size + 1, initial.size), dtype=np.float64)
    scales = np.empty(actions.size, dtype=np.float64)
    effective_operators: list[FloatArray] = []
    states[0] = initial
    for step, (action, observation) in enumerate(zip(actions, observations)):
        consequence = None if consequences is None else int(consequences[step])
        effective = _effective_operator(
            operators, readout, int(action), int(observation), consequence
        )
        effective_operators.append(effective)
        unnormalized = states[step] @ effective
        scale = float(unnormalized.sum())
        if scale <= 0.0 or not math.isfinite(scale):
            raise RuntimeError("strictly positive fitting parameters produced zero mass")
        scales[step] = scale
        states[step + 1] = unnormalized / scale
    return states, scales, effective_operators


def _data_log_likelihood(
    operators: FloatArray,
    initial: FloatArray,
    readout: FloatArray,
    data: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
) -> float:
    total = 0.0
    for actions, observations, consequences in data:
        _, scales, _ = _forward_scaled(
            operators, initial, readout, actions, observations, consequences
        )
        total += float(np.log(scales).sum())
    return total


def _expected_counts(
    operators: FloatArray,
    initial: FloatArray,
    readout: FloatArray,
    data: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    pseudocount: float,
    fit_readout: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    operator_counts = np.full_like(operators, pseudocount)
    initial_counts = np.full_like(initial, pseudocount)
    readout_counts = np.full_like(readout, pseudocount)

    for actions, observations, consequences in data:
        forward, scales, effective_operators = _forward_scaled(
            operators, initial, readout, actions, observations, consequences
        )
        backward = np.ones_like(forward)
        for step in range(actions.size - 1, -1, -1):
            backward[step] = (
                effective_operators[step] @ backward[step + 1]
            ) / scales[step]

        initial_posterior = forward[0] * backward[0]
        initial_counts += initial_posterior / initial_posterior.sum()

        for step, (action, observation) in enumerate(zip(actions, observations)):
            joint = effective_operators[step] * np.outer(
                forward[step], backward[step + 1]
            )
            joint_mass = float(joint.sum())
            if joint_mass <= 0.0 or not math.isfinite(joint_mass):
                raise RuntimeError("non-finite posterior transition mass during fitting")
            joint /= joint_mass
            operator_counts[int(action), int(observation)] += joint

            if fit_readout:
                assert consequences is not None
                state_posterior = forward[step + 1] * backward[step + 1]
                state_posterior /= state_posterior.sum()
                readout_counts[:, int(consequences[step])] += state_posterior

    return operator_counts, initial_counts, readout_counts


def fit_observable_process(
    actions: object,
    observations: object,
    state_count: int | None = None,
    **kwargs: object,
) -> PositivePredictiveRealization:
    """Functional wrapper for :meth:`PositivePredictiveRealization.fit`."""

    return PositivePredictiveRealization.fit(
        actions, observations, state_count=state_count, **kwargs
    )


ControlledObservableOperatorRealization = PositivePredictiveRealization
PositiveObservableOperatorModel = PositivePredictiveRealization


__all__ = [
    "BayesianUpdate",
    "ControlledObservableOperatorRealization",
    "FilterResult",
    "FitDiagnostics",
    "ImpossibleObservationError",
    "NumericalCertificate",
    "PositiveObservableOperatorModel",
    "PositivePredictiveRealization",
    "fit_observable_process",
]
