"""The minimal controlled predictive-state machine."""

from __future__ import annotations

import torch
from torch import nn


class AxiomMachine(nn.Module):
    """Actions move state; observations condition it.

    T[a] is row-stochastic and E[i] is an outcome distribution. Therefore
    M[a,o,i,j] = T[a,i,j] E[j,o] is positive and complete.

    prediction: p(o | z, a) = z M[a,o] 1
    update:     z' = z M[a,o] / p(o | z,a)
    """

    def __init__(self, rank: int, actions: int, outcomes: int) -> None:
        super().__init__()
        if min(rank, actions, outcomes) < 1:
            raise ValueError("rank, actions, and outcomes must be positive")
        self.rank = rank
        self.actions = actions
        self.outcomes = outcomes
        self.initial_logits = nn.Parameter(torch.zeros(rank))
        self.transition_logits = nn.Parameter(torch.randn(actions, rank, rank) * 0.05)
        self.emission_logits = nn.Parameter(torch.randn(rank, outcomes) * 0.05)

    @property
    def transitions(self) -> torch.Tensor:
        return self.transition_logits.softmax(dim=-1)

    @property
    def emissions(self) -> torch.Tensor:
        return self.emission_logits.softmax(dim=-1)

    @property
    def kernels(self) -> torch.Tensor:
        return (
            self.transitions[:, None, :, :]
            * self.emissions.T[None, :, None, :]
        )

    def start(self, batch: int) -> torch.Tensor:
        return self.initial_logits.softmax(dim=0).expand(batch, -1)

    def act(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.bmm(
            state.unsqueeze(1), self.transitions[action]
        ).squeeze(1)

    def condition(
        self, state: torch.Tensor, outcome: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        likelihood = self.emissions.T[outcome]
        unnormalized = state * likelihood
        evidence = unnormalized.sum(dim=1)
        return unnormalized / evidence.unsqueeze(1), evidence

    def predict(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.act(state, action) @ self.emissions

    def step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        outcome: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.condition(self.act(state, action), outcome)

    def scan(
        self,
        actions: torch.Tensor,
        outcomes: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if actions.shape != outcomes.shape or actions.ndim != 2:
            raise ValueError("actions and outcomes must have shape [batch, time]")
        state = self.start(actions.shape[0]) if state is None else state
        for action, outcome in zip(actions.unbind(1), outcomes.unbind(1)):
            state, _ = self.step(state, action, outcome)
        return state

    def surprise(
        self, state: torch.Tensor, action: torch.Tensor, outcome: torch.Tensor
    ) -> torch.Tensor:
        probability = self.predict(state, action).gather(1, outcome[:, None])
        return -probability.clamp_min(1e-12).log().mean()


__all__ = ["AxiomMachine"]
