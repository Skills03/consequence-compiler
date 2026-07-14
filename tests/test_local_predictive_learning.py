from __future__ import annotations

import unittest

import torch

from local_predictive_learning import (
    local_two_phase_gradients,
    predictive_rollout,
    temporal_hessian_condition_number,
    terminal_squared_error,
)


DTYPE = torch.float64


def exact_autograd_gradients(
    transition: torch.Tensor,
    drives: torch.Tensor,
    initial_state: torch.Tensor,
    readout: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    transition_reference = transition.detach().clone().requires_grad_()
    readout_reference = readout.detach().clone().requires_grad_()
    states = predictive_rollout(
        transition_reference, drives, initial_state
    )
    loss = terminal_squared_error(states, readout_reference, target)
    return torch.autograd.grad(loss, (transition_reference, readout_reference))


class LocalPredictiveLearningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.transition = torch.tensor(
            [[0.35, -0.12], [0.08, 0.42]], dtype=DTYPE
        )
        self.drives = torch.tensor(
            [
                [0.20, -0.10],
                [0.05, 0.15],
                [-0.08, 0.04],
                [0.12, -0.03],
            ],
            dtype=DTYPE,
        )
        self.initial_state = torch.tensor([0.10, -0.20], dtype=DTYPE)
        self.readout = torch.tensor(
            [[0.70, -0.25], [-0.15, 0.50]], dtype=DTYPE
        )
        self.target = torch.tensor([0.30, -0.40], dtype=DTYPE)

    def test_two_phase_gradient_matches_exact_sequence_autograd(self) -> None:
        local = local_two_phase_gradients(
            self.transition,
            self.drives,
            self.initial_state,
            self.readout,
            self.target,
            beta=1e-5,
            max_steps=10_000,
            tolerance=1e-14,
        )
        exact_transition, exact_readout = exact_autograd_gradients(
            self.transition,
            self.drives,
            self.initial_state,
            self.readout,
            self.target,
        )

        self.assertTrue(local.nudged_phase.converged)
        self.assertLess(local.nudged_phase.steps, 200)
        torch.testing.assert_close(
            local.transition_gradient,
            exact_transition,
            rtol=5e-5,
            atol=5e-7,
        )
        torch.testing.assert_close(
            local.readout_gradient,
            exact_readout,
            rtol=0.0,
            atol=0.0,
        )
        self.assertFalse(local.transition_gradient.requires_grad)
        self.assertFalse(local.readout_gradient.requires_grad)
        self.assertIsNone(local.transition_gradient.grad_fn)

    def test_one_local_update_reduces_prediction_loss(self) -> None:
        local = local_two_phase_gradients(
            self.transition,
            self.drives,
            self.initial_state,
            self.readout,
            self.target,
            beta=1e-5,
            tolerance=1e-14,
        )
        old_loss = terminal_squared_error(
            predictive_rollout(
                self.transition, self.drives, self.initial_state
            ),
            self.readout,
            self.target,
        )

        learning_rate = 1.0
        new_transition = (
            self.transition - learning_rate * local.transition_gradient
        )
        new_readout = self.readout - learning_rate * local.readout_gradient
        new_loss = terminal_squared_error(
            predictive_rollout(new_transition, self.drives, self.initial_state),
            new_readout,
            self.target,
        )

        self.assertLess(float(new_loss), float(old_loss))
        self.assertLess(
            float(torch.linalg.matrix_norm(new_transition, ord=2)), 1.0
        )

    def test_long_horizon_exposes_conditioning_and_relaxation_limit(self) -> None:
        transition = torch.tensor([[0.99]], dtype=DTYPE)
        initial_state = torch.ones(1, dtype=DTYPE)
        readout = torch.ones((1, 1), dtype=DTYPE)
        target = torch.tensor([-1.0], dtype=DTYPE)
        beta = 1e-4

        def run(horizon: int):
            drives = torch.zeros((horizon, 1), dtype=DTYPE)
            local = local_two_phase_gradients(
                transition,
                drives,
                initial_state,
                readout,
                target,
                beta=beta,
                max_steps=1_000,
                tolerance=1e-7,
                require_convergence=False,
            )
            exact_transition, _ = exact_autograd_gradients(
                transition, drives, initial_state, readout, target
            )
            relative_error = float(
                torch.linalg.vector_norm(
                    local.transition_gradient - exact_transition
                )
                / torch.linalg.vector_norm(exact_transition)
            )
            condition_number = temporal_hessian_condition_number(
                transition, readout, horizon, beta=beta
            )
            return local, relative_error, condition_number

        short, short_error, short_condition = run(8)
        long, long_error, long_condition = run(128)

        self.assertTrue(short.nudged_phase.converged)
        self.assertFalse(long.nudged_phase.converged)
        self.assertLess(short_error, 0.01)
        self.assertGreater(long_error, 0.50)
        self.assertGreater(long_condition, 50.0 * short_condition)


if __name__ == "__main__":
    unittest.main()
