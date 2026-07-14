"""Bounded-memory online predictive-state learning.

The learner in this module is deliberately small.  It predicts each
consequence with recursive least squares (RLS), tests whether consecutive
prediction residuals contain a statistically resolved low-rank signal, and
adds state coordinates only when that test requires them.

Inference uses the current state and fixed-size model arrays.  Training folds
each sample into those same arrays and never retains or replays a trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, pi, sqrt
from typing import Iterable, Iterator, Sequence

import numpy as np


FloatArray = np.ndarray


@dataclass(frozen=True)
class PredictiveStateUpdate:
    """Diagnostics returned by one streaming update.

    Arrays are snapshots, so a later update cannot change an earlier result.
    ``prediction`` and ``residual`` are measured before fitting the current
    consequence.  ``state`` is the state available to the next prediction.
    """

    prediction: FloatArray
    residual: FloatArray
    state: FloatArray
    residual_norm: float
    dimension: int
    certified_rank: int
    confidence_radius: float
    expanded: bool

    @property
    def predictive_residual_detected(self) -> bool:
        """Whether at least one residual direction has a positive certificate."""

        return self.certified_rank > 0

    @property
    def residual_detected(self) -> bool:
        """Short alias for ``predictive_residual_detected``."""

        return self.predictive_residual_detected


class OnlinePredictiveState:
    """A non-resettable, bounded-memory streaming predictive-state learner.

    Parameters
    ----------
    observation_dim, action_dim, consequence_dim:
        Flat dimensions of one observation, action, and consequence.
    max_dimension:
        Hard state-size bound.  Residual rank cannot exceed
        ``consequence_dim``, even when this value is larger.
    confidence:
        Confidence used by the residual-rank lower bound.
    min_residual_samples:
        Number of non-overlapping residual pairs required before expansion.
    residual_clip:
        L2 bound applied only to residuals used by the rank certificate.
    rank_tolerance:
        A singular-value lower bound must exceed this value to count as rank.
        By default it is five percent of ``residual_clip ** 2``.
    state_clip:
        Hard L2 bound on the predictive state.
    feature_clip:
        L2 bound applied separately to observations and actions before RLS.
    ridge:
        Positive RLS ridge regularization.
    forgetting:
        RLS forgetting factor in ``(0, 1]``.  The default retains all model
        evidence while still using constant memory.

    Notes
    -----
    The confidence radius is a time-uniform, bounded-mean concentration
    radius.  Its usual statistical interpretation assumes the non-overlapping
    residual pairs are independent under the no-predictive-residual null.
    State dimension is monotone: evidence can add a coordinate but can never
    remove one or reset the learner.
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        consequence_dim: int,
        *,
        max_dimension: int | None = None,
        initial_dimension: int = 0,
        confidence: float = 0.99,
        min_residual_samples: int = 32,
        residual_clip: float = 1.0,
        rank_tolerance: float | None = None,
        state_clip: float = 5.0,
        feature_clip: float = 10.0,
        ridge: float = 1.0e-3,
        forgetting: float = 1.0,
    ) -> None:
        self.observation_dim = self._checked_dimension(
            observation_dim, "observation_dim", allow_zero=True
        )
        self.action_dim = self._checked_dimension(
            action_dim, "action_dim", allow_zero=True
        )
        self.consequence_dim = self._checked_dimension(
            consequence_dim, "consequence_dim", allow_zero=False
        )

        if max_dimension is None:
            max_dimension = self.consequence_dim
        self.max_dimension = self._checked_dimension(
            max_dimension, "max_dimension", allow_zero=True
        )
        initial_dimension = self._checked_dimension(
            initial_dimension, "initial_dimension", allow_zero=True
        )
        rank_limit = min(self.max_dimension, self.consequence_dim)
        if initial_dimension > rank_limit:
            raise ValueError(
                "initial_dimension cannot exceed max_dimension or consequence_dim"
            )
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be strictly between zero and one")
        if isinstance(min_residual_samples, bool) or not isinstance(
            min_residual_samples, (int, np.integer)
        ):
            raise TypeError("min_residual_samples must be an integer")
        if min_residual_samples < 2:
            raise ValueError("min_residual_samples must be at least two")
        self._require_positive_finite(residual_clip, "residual_clip")
        self._require_positive_finite(state_clip, "state_clip")
        self._require_positive_finite(feature_clip, "feature_clip")
        self._require_positive_finite(ridge, "ridge")
        if not np.isfinite(forgetting) or not 0.0 < forgetting <= 1.0:
            raise ValueError("forgetting must be finite and in (0, 1]")

        if rank_tolerance is None:
            rank_tolerance = 0.05 * float(residual_clip) ** 2
        if not np.isfinite(rank_tolerance) or rank_tolerance < 0.0:
            raise ValueError("rank_tolerance must be finite and non-negative")

        self.confidence = float(confidence)
        self.min_residual_samples = int(min_residual_samples)
        self.residual_clip = float(residual_clip)
        self.rank_tolerance = float(rank_tolerance)
        self.state_clip = float(state_clip)
        self.feature_clip = float(feature_clip)
        self.ridge = float(ridge)
        self.forgetting = float(forgetting)

        feature_dim = (
            1 + self.observation_dim + self.action_dim + self.max_dimension
        )
        self._weights = np.zeros(
            (self.consequence_dim, feature_dim), dtype=np.float64
        )
        self._rls_covariance = np.eye(feature_dim, dtype=np.float64) / self.ridge

        self._basis = np.zeros(
            (self.consequence_dim, self.max_dimension), dtype=np.float64
        )
        if initial_dimension:
            self._basis[:initial_dimension, :initial_dimension] = np.eye(
                initial_dimension, dtype=np.float64
            )
        self._state = np.zeros(self.max_dimension, dtype=np.float64)
        self._dimension = initial_dimension

        certificate_shape = (self.consequence_dim, self.consequence_dim)
        self._lag_residual_moment = np.zeros(certificate_shape, dtype=np.float64)
        self._pending_residual = np.zeros(self.consequence_dim, dtype=np.float64)
        self._has_pending_residual = False
        self._residual_singular_values = np.zeros(
            self.consequence_dim, dtype=np.float64
        )
        self._residual_lower_bounds = np.zeros(
            self.consequence_dim, dtype=np.float64
        )
        self._confidence_radius = float("inf")
        self._certified_rank = 0
        self._residual_samples = 0

        self._steps_seen = 0

    @staticmethod
    def _checked_dimension(value: int, name: str, *, allow_zero: bool) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        value = int(value)
        minimum = 0 if allow_zero else 1
        if value < minimum:
            qualifier = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} must be {qualifier}")
        return value

    @staticmethod
    def _require_positive_finite(value: float, name: str) -> None:
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive and finite")

    @staticmethod
    def _as_vector(value: object, size: int, name: str) -> FloatArray:
        if value is None and size == 0:
            return np.empty(0, dtype=np.float64)
        try:
            vector = np.asarray(value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be numeric") from exc
        if vector.size != size:
            raise ValueError(f"{name} must contain exactly {size} values")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain only finite values")
        return vector

    @staticmethod
    def _clip_l2(vector: FloatArray, limit: float) -> FloatArray:
        """Return an L2-clipped copy without overflowing on large inputs."""

        if vector.size == 0:
            return vector.copy()
        scale = float(np.max(np.abs(vector)))
        if scale == 0.0:
            return vector.copy()
        norm = scale * float(np.linalg.norm(vector / scale))
        if norm <= limit:
            return vector.copy()
        return vector * (limit / norm)

    def _feature(self, observation: FloatArray, action: FloatArray) -> FloatArray:
        feature = np.zeros(self._weights.shape[1], dtype=np.float64)
        feature[0] = 1.0
        cursor = 1
        observation_end = cursor + self.observation_dim
        feature[cursor:observation_end] = self._clip_l2(
            observation, self.feature_clip
        )
        cursor = observation_end
        action_end = cursor + self.action_dim
        feature[cursor:action_end] = self._clip_l2(action, self.feature_clip)
        cursor = action_end
        feature[cursor : cursor + self._dimension] = self._state[
            : self._dimension
        ]
        return feature

    def predict(self, observation: object, action: object) -> FloatArray:
        """Predict from the compact current state without changing the learner."""

        observation_vector = self._as_vector(
            observation, self.observation_dim, "observation"
        )
        action_vector = self._as_vector(action, self.action_dim, "action")
        feature = self._feature(observation_vector, action_vector)
        return (self._weights @ feature).copy()

    def update(
        self, observation: object, action: object, consequence: object
    ) -> PredictiveStateUpdate:
        """Consume exactly one observation/action/consequence triple."""

        observation_vector = self._as_vector(
            observation, self.observation_dim, "observation"
        )
        action_vector = self._as_vector(action, self.action_dim, "action")
        consequence_vector = self._as_vector(
            consequence, self.consequence_dim, "consequence"
        )

        feature = self._feature(observation_vector, action_vector)
        prediction = self._weights @ feature
        residual = consequence_vector - prediction
        memoryless_end = 1 + self.observation_dim + self.action_dim
        # State should retain only what the current observation/action cannot
        # explain without memory.
        memoryless_prediction = (
            self._weights[:, :memoryless_end] @ feature[:memoryless_end]
        )
        state_signal = consequence_vector - memoryless_prediction

        self._update_predictor(feature, residual)
        dimension_before = self._dimension
        self._update_residual_certificate(residual)
        self._expand_if_certified()

        self._steps_seen += 1
        self._update_state(state_signal)

        return PredictiveStateUpdate(
            prediction=prediction.copy(),
            residual=residual.copy(),
            state=self.state,
            residual_norm=float(np.linalg.norm(residual)),
            dimension=self._dimension,
            certified_rank=self._certified_rank,
            confidence_radius=self._confidence_radius,
            expanded=self._dimension > dimension_before,
        )

    def update_many(
        self, stream: Iterable[Sequence[object]]
    ) -> Iterator[PredictiveStateUpdate]:
        """Lazily consume a one-pass stream without collecting its results."""

        for triple in stream:
            try:
                observation, action, consequence = triple
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "each stream item must be an observation/action/consequence triple"
                ) from exc
            yield self.update(observation, action, consequence)

    def _update_predictor(self, feature: FloatArray, residual: FloatArray) -> None:
        covariance_feature = self._rls_covariance @ feature
        denominator = self.forgetting + float(feature @ covariance_feature)
        gain = covariance_feature / denominator
        self._weights += np.outer(residual, gain)
        self._rls_covariance = (
            self._rls_covariance - np.outer(gain, covariance_feature)
        ) / self.forgetting
        # Roundoff can otherwise slowly make a theoretically symmetric matrix
        # asymmetric over a long stream.
        self._rls_covariance = 0.5 * (
            self._rls_covariance + self._rls_covariance.T
        )

    def _update_residual_certificate(self, residual: FloatArray) -> None:
        bounded_residual = self._clip_l2(residual, self.residual_clip)
        if not self._has_pending_residual:
            self._pending_residual[:] = bounded_residual
            self._has_pending_residual = True
            return

        lag_product = np.outer(bounded_residual, self._pending_residual)
        self._residual_samples += 1
        self._lag_residual_moment += (
            lag_product - self._lag_residual_moment
        ) / self._residual_samples
        self._pending_residual.fill(0.0)
        self._has_pending_residual = False
        self._refresh_certificate()

    def _refresh_certificate(self) -> None:
        sample_count = self._residual_samples
        singular_values = np.linalg.svd(
            self._lag_residual_moment, compute_uv=False
        )
        self._residual_singular_values[:] = singular_values

        # Allocate failure probability as 6*delta/(pi^2*(n+1)^2).  The sum
        # over all n is below delta, so repeated rank checks remain covered.
        failure_probability = 1.0 - self.confidence
        allocated_failure = (
            6.0 * failure_probability / (pi**2 * (sample_count + 1) ** 2)
        )
        matrix_dimension = max(1, 2 * self.consequence_dim)
        logarithm = log(matrix_dimension / allocated_failure)
        self._confidence_radius = self.residual_clip**2 * sqrt(
            2.0 * logarithm / sample_count
        )
        self._residual_lower_bounds[:] = np.maximum(
            singular_values - self._confidence_radius, 0.0
        )

        if sample_count < self.min_residual_samples:
            self._certified_rank = 0
            return
        self._certified_rank = int(
            np.count_nonzero(self._residual_lower_bounds > self.rank_tolerance)
        )

    def _expand_if_certified(self) -> None:
        rank_limit = min(self.max_dimension, self.consequence_dim)
        target_dimension = min(self._certified_rank, rank_limit)
        if target_dimension <= self._dimension:
            return

        _, _, right_vectors = np.linalg.svd(
            self._lag_residual_moment, full_matrices=False
        )
        for candidate in right_vectors[: self._certified_rank]:
            if self._dimension >= target_dimension:
                break
            direction = candidate.copy()
            if self._dimension:
                active_basis = self._basis[:, : self._dimension]
                direction -= active_basis @ (active_basis.T @ direction)
            norm = float(np.linalg.norm(direction))
            if norm <= 1.0e-10:
                continue
            self._basis[:, self._dimension] = direction / norm
            self._dimension += 1

    def _update_state(self, state_signal: FloatArray) -> None:
        self._state.fill(0.0)
        if not self._dimension:
            return
        projected = self._basis[:, : self._dimension].T @ state_signal
        self._state[: self._dimension] = self._clip_l2(
            projected, self.state_clip
        )

    @property
    def state(self) -> FloatArray:
        """A copy of the active compact state."""

        return self._state[: self._dimension].copy()

    @property
    def basis(self) -> FloatArray:
        """A copy of the certified consequence-to-state basis."""

        return self._basis[:, : self._dimension].copy()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def state_dimension(self) -> int:
        return self._dimension

    @property
    def steps_seen(self) -> int:
        return self._steps_seen

    @property
    def residual_samples(self) -> int:
        """Number of non-overlapping lagged residual pairs summarized."""

        return self._residual_samples

    @property
    def certified_residual_rank(self) -> int:
        return self._certified_rank

    @property
    def predictive_residual_detected(self) -> bool:
        return self._certified_rank > 0

    @property
    def confidence_radius(self) -> float:
        return self._confidence_radius

    @property
    def residual_singular_values(self) -> FloatArray:
        return self._residual_singular_values.copy()

    @property
    def residual_lower_bounds(self) -> FloatArray:
        return self._residual_lower_bounds.copy()

    @property
    def allocated_bytes(self) -> int:
        """Bytes in retained NumPy arrays; independent of stream length."""

        return sum(
            value.nbytes
            for value in vars(self).values()
            if isinstance(value, np.ndarray)
        )


# Descriptive aliases keep imports readable without introducing another API.
OnlinePredictiveStateLearner = OnlinePredictiveState
StreamingPredictiveState = OnlinePredictiveState
UpdateResult = PredictiveStateUpdate


__all__ = [
    "OnlinePredictiveState",
    "OnlinePredictiveStateLearner",
    "PredictiveStateUpdate",
    "StreamingPredictiveState",
    "UpdateResult",
]
