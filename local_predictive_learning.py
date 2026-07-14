"""A minimal local, two-phase rule for a linear predictive state model.

The model is

    state[t] = transition @ state[t - 1] + drive[t]
    prediction = readout @ state[T]

with terminal squared-error loss.  A trajectory is also the free minimum of

    E = 0.5 * sum_t ||state[t] - transition @ state[t - 1] - drive[t]||^2.

The nudged phase minimizes ``E + beta * loss`` by local state relaxation.  In
the limit ``beta -> 0``, the difference between free and nudged derivatives of
``E`` is the exact transition gradient.  Each derivative is a sum of local
residual/state outer products, so the learning rule never differentiates
through the rollout.  The readout gradient is the ordinary local output delta;
because the state dynamics do not depend on the readout, it is exact at the
free state and does not need relaxation.

Assumptions and limits
----------------------
* The initial state and all drives are clamped during both phases.
* ``||transition||_2 < 1``.  This sufficient contraction assumption is
  stronger than merely requiring spectral radius below one.
* Feedback during relaxation uses the exact transpose of the transition and
  readout weights.  Approximate or learned feedback is outside this module.
* The phase must reach equilibrium and ``beta`` must be small.  A finite beta
  has truncation bias, while incomplete relaxation error is divided by beta.
* The whole trajectory is stored.  This removes backpropagation through time,
  not the O(T * state_size) trajectory memory or offline relaxation.
* All tensors are finite CPU floating-point tensors of one dtype.  Float64 is
  recommended when checking the small-beta gradient numerically.
* The dynamics are linear and the loss is terminal.  Nonlinear recurrent
  models need a corresponding energy and symmetric local derivatives.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RelaxationResult:
    """State and convergence information for the nudged phase."""

    states: Tensor
    steps: int
    gradient_norm: float
    converged: bool
    step_size: float


@dataclass(frozen=True)
class LocalGradientResult:
    """Local parameter gradients and the two states used to obtain them."""

    transition_gradient: Tensor
    readout_gradient: Tensor
    free_states: Tensor
    nudged_phase: RelaxationResult
    beta: float


def _check_tensor(name: str, value: Tensor, rank: int) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{name} must be on CPU")
    if not torch.is_floating_point(value):
        raise TypeError(f"{name} must have a floating-point dtype")
    if value.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got {value.ndim}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_model(
    transition: Tensor,
    drives: Tensor,
    initial_state: Tensor,
    readout: Tensor,
    target: Tensor,
) -> tuple[int, int, float, float]:
    _check_tensor("transition", transition, 2)
    _check_tensor("drives", drives, 2)
    _check_tensor("initial_state", initial_state, 1)
    _check_tensor("readout", readout, 2)
    _check_tensor("target", target, 1)

    state_size = transition.shape[0]
    if state_size == 0 or transition.shape[1] != state_size:
        raise ValueError("transition must be a non-empty square matrix")
    if drives.shape[0] == 0 or drives.shape[1] != state_size:
        raise ValueError("drives must have shape [positive_horizon, state_size]")
    if initial_state.shape != (state_size,):
        raise ValueError("initial_state does not match transition")
    if readout.shape[1] != state_size or readout.shape[0] == 0:
        raise ValueError("readout must have shape [output_size, state_size]")
    if target.shape != (readout.shape[0],):
        raise ValueError("target does not match readout")

    tensors = (transition, drives, initial_state, readout, target)
    if len({tensor.dtype for tensor in tensors}) != 1:
        raise TypeError("all tensors must have the same dtype")

    transition_norm = float(
        torch.linalg.matrix_norm(transition.detach(), ord=2).item()
    )
    if transition_norm >= 1.0:
        raise ValueError("transition must satisfy ||transition||_2 < 1")
    readout_norm = float(torch.linalg.matrix_norm(readout.detach(), ord=2).item())
    return drives.shape[0], state_size, transition_norm, readout_norm


def predictive_rollout(
    transition: Tensor,
    drives: Tensor,
    initial_state: Tensor,
) -> Tensor:
    """Return states ``[state[0], ..., state[T]]``.

    This plain rollout intentionally preserves autograd when its inputs require
    gradients.  ``local_two_phase_gradients`` calls it under ``torch.no_grad``.
    """

    _check_tensor("transition", transition, 2)
    _check_tensor("drives", drives, 2)
    _check_tensor("initial_state", initial_state, 1)
    state_size = transition.shape[0]
    if transition.shape != (state_size, state_size):
        raise ValueError("transition must be square")
    if drives.ndim != 2 or drives.shape[1] != state_size:
        raise ValueError("drives do not match transition")
    if initial_state.shape != (state_size,):
        raise ValueError("initial_state does not match transition")
    if not (transition.dtype == drives.dtype == initial_state.dtype):
        raise TypeError("transition, drives, and initial_state need one dtype")

    states = [initial_state]
    for drive in drives:
        states.append(transition @ states[-1] + drive)
    return torch.stack(states)


def terminal_squared_error(states: Tensor, readout: Tensor, target: Tensor) -> Tensor:
    """Return ``0.5 * ||readout @ states[-1] - target||^2``."""

    error = readout @ states[-1] - target
    return 0.5 * error.square().sum()


def _sequence_residuals(
    states: Tensor,
    transition: Tensor,
    drives: Tensor,
) -> Tensor:
    return states[1:] - states[:-1] @ transition.T - drives


def _state_gradient(
    states: Tensor,
    transition: Tensor,
    drives: Tensor,
    readout: Tensor,
    target: Tensor,
    beta: float,
) -> Tensor:
    residuals = _sequence_residuals(states, transition, drives)
    gradient = torch.zeros_like(states)
    gradient[1:] += residuals
    gradient[:-1] -= residuals @ transition
    output_error = readout @ states[-1] - target
    gradient[-1] += beta * (readout.T @ output_error)
    gradient[0].zero_()
    return gradient


def _transition_energy_gradient(
    states: Tensor,
    transition: Tensor,
    drives: Tensor,
) -> Tensor:
    residuals = _sequence_residuals(states, transition, drives)
    return -(residuals.T @ states[:-1])


@torch.no_grad()
def local_two_phase_gradients(
    transition: Tensor,
    drives: Tensor,
    initial_state: Tensor,
    readout: Tensor,
    target: Tensor,
    *,
    beta: float = 1e-4,
    max_steps: int = 10_000,
    tolerance: float = 1e-12,
    step_size: float | None = None,
    require_convergence: bool = True,
) -> LocalGradientResult:
    """Estimate transition and readout gradients without sequence autograd.

    State relaxation uses only each transition residual and its two adjacent
    states.  If ``require_convergence`` is true, an exhausted relaxation budget
    raises instead of silently returning a potentially misleading update.
    """

    _, _, transition_norm, readout_norm = _validate_model(
        transition, drives, initial_state, readout, target
    )
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    smoothness_bound = (1.0 + transition_norm) ** 2 + beta * readout_norm**2
    if step_size is None:
        relaxation_step = 1.0 / smoothness_bound
    else:
        relaxation_step = float(step_size)
        if not 0.0 < relaxation_step < 2.0 / smoothness_bound:
            raise ValueError("step_size must be in (0, 2 / smoothness_bound)")

    free_states = predictive_rollout(transition, drives, initial_state)
    nudged_states = free_states.clone()
    final_norm = float("inf")
    converged = False
    steps = 0

    for steps in range(max_steps + 1):
        state_gradient = _state_gradient(
            nudged_states, transition, drives, readout, target, beta
        )
        final_norm = float(torch.linalg.vector_norm(state_gradient[1:]).item())
        if final_norm <= tolerance:
            converged = True
            break
        if steps < max_steps:
            nudged_states[1:] -= relaxation_step * state_gradient[1:]

    phase = RelaxationResult(
        states=nudged_states,
        steps=steps,
        gradient_norm=final_norm,
        converged=converged,
        step_size=relaxation_step,
    )
    if require_convergence and not converged:
        raise RuntimeError(
            "nudged phase did not converge: "
            f"gradient norm {final_norm:.3e} after {max_steps} steps"
        )

    free_energy_gradient = _transition_energy_gradient(
        free_states, transition, drives
    )
    nudged_energy_gradient = _transition_energy_gradient(
        nudged_states, transition, drives
    )
    transition_gradient = (
        nudged_energy_gradient - free_energy_gradient
    ) / beta

    output_error = readout @ free_states[-1] - target
    readout_gradient = torch.outer(output_error, free_states[-1])
    return LocalGradientResult(
        transition_gradient=transition_gradient,
        readout_gradient=readout_gradient,
        free_states=free_states,
        nudged_phase=phase,
        beta=beta,
    )


@torch.no_grad()
def temporal_hessian_condition_number(
    transition: Tensor,
    readout: Tensor,
    horizon: int,
    *,
    beta: float,
) -> float:
    """Return the exact nudged-state Hessian condition number.

    This diagnostic materializes a ``(horizon * state_size)^2`` matrix and is
    intended only for tiny systems and tests, not for the learning path.
    """

    _check_tensor("transition", transition, 2)
    _check_tensor("readout", readout, 2)
    state_size = transition.shape[0]
    if transition.shape != (state_size, state_size) or state_size == 0:
        raise ValueError("transition must be a non-empty square matrix")
    if readout.shape[1] != state_size or readout.shape[0] == 0:
        raise ValueError("readout does not match transition")
    if transition.dtype != readout.dtype:
        raise TypeError("transition and readout need one dtype")
    transition_norm = float(torch.linalg.matrix_norm(transition, ord=2).item())
    if transition_norm >= 1.0:
        raise ValueError("transition must satisfy ||transition||_2 < 1")
    if not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if beta <= 0.0:
        raise ValueError("beta must be positive")

    size = horizon * state_size
    residual_jacobian = torch.zeros(
        (size, size), dtype=transition.dtype, device=transition.device
    )
    identity = torch.eye(state_size, dtype=transition.dtype)
    for time in range(horizon):
        current = slice(time * state_size, (time + 1) * state_size)
        residual_jacobian[current, current] = identity
        if time > 0:
            previous = slice((time - 1) * state_size, time * state_size)
            residual_jacobian[current, previous] = -transition

    hessian = residual_jacobian.T @ residual_jacobian
    hessian[-state_size:, -state_size:] += beta * (readout.T @ readout)
    return float(torch.linalg.cond(hessian).item())


__all__ = [
    "LocalGradientResult",
    "RelaxationResult",
    "local_two_phase_gradients",
    "predictive_rollout",
    "temporal_hessian_condition_number",
    "terminal_squared_error",
]
