"""A minimal invariant predictive sequence core.

For token ``x_t`` and row-vector state ``s_t``, the recurrence is

    s_{t + 1} = s_t P[x_t]

where every learned token operator ``P[x]`` is row stochastic.  Consequently,
all operators share the right invariant vector of ones, simplex mass is
conserved, and L1 distances cannot grow.  The state has fixed size and is the
only value needed by :meth:`InvariantPredictiveModel.step`, giving linear time
and constant inference memory with respect to sequence length.

The stochastic constraint is structural rather than a loss: unconstrained
operator logits are mapped through a row-wise softmax on every use.  The whole
scan remains differentiable and trains with ordinary backpropagation.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class PredictiveOutput(NamedTuple):
    """Predictions and persistent state returned by a step or sequence scan.

    ``next_symbol_logits`` and ``consequence_logits`` have shape ``[B, D]``
    for :meth:`step` and ``[B, T, D]`` for :meth:`forward`.  ``state`` always
    has the fixed shape ``[B, state_size]`` and is the state after the consumed
    token or, for a sequence scan, after the final token.
    """

    next_symbol_logits: Tensor
    consequence_logits: Tensor
    state: Tensor


class InvariantPredictiveModel(nn.Module):
    """Token-conditioned predictive-state model without self-attention.

    Args:
        vocab_size: Number of input and next-symbol classes.
        state_size: Width of the persistent probability-simplex state.
        consequence_size: Number of consequence logits emitted per step.
        identity_bias: Initial logit bias on operator diagonals.  A modest
            identity bias preserves information early in training while all
            transitions remain learnable.

    ``forward`` materializes per-token predictions because callers request
    them.  Autoregressive inference should use ``step`` under
    ``torch.inference_mode()`` and retain only the returned state.
    """

    def __init__(
        self,
        vocab_size: int,
        state_size: int,
        consequence_size: int,
        *,
        identity_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.vocab_size = self._positive_int("vocab_size", vocab_size)
        self.state_size = self._positive_int("state_size", state_size)
        self.consequence_size = self._positive_int(
            "consequence_size", consequence_size
        )
        if not math.isfinite(identity_bias) or identity_bias < 0.0:
            raise ValueError("identity_bias must be finite and non-negative")
        self.identity_bias = float(identity_bias)

        self.operator_logits = nn.Parameter(
            torch.empty(self.vocab_size, self.state_size, self.state_size)
        )
        self.initial_logits = nn.Parameter(torch.empty(self.state_size))
        self.next_symbol_head = nn.Linear(self.state_size, self.vocab_size)
        self.consequence_head = nn.Linear(
            self.state_size, self.consequence_size
        )

        # Unit length makes residual magnitudes comparable across state sizes.
        self.register_buffer(
            "invariant",
            torch.full(
                (self.state_size,), 1.0 / math.sqrt(self.state_size)
            ),
        )
        self.reset_parameters()

    @staticmethod
    def _positive_int(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value

    def reset_parameters(self) -> None:
        """Reset unconstrained parameters while starting near stable memory."""

        nn.init.normal_(self.operator_logits, mean=0.0, std=0.05)
        with torch.no_grad():
            self.operator_logits.diagonal(dim1=-2, dim2=-1).add_(
                self.identity_bias
            )
        nn.init.normal_(self.initial_logits, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.next_symbol_head.weight)
        nn.init.zeros_(self.next_symbol_head.bias)
        nn.init.xavier_uniform_(self.consequence_head.weight)
        nn.init.zeros_(self.consequence_head.bias)

    def transition_operators(self) -> Tensor:
        """Return all row-stochastic token operators as ``[V, S, S]``."""

        return F.softmax(self.operator_logits, dim=-1)

    def conservation_error(self) -> Tensor:
        """Return each operator's residual on the shared invariant vector."""

        return self.transition_operators() @ self.invariant - self.invariant

    def initial_state(self, batch_size: int) -> Tensor:
        """Return the learned initial simplex state for ``batch_size`` streams."""

        batch_size = self._positive_int("batch_size", batch_size)
        state = F.softmax(self.initial_logits, dim=-1)
        return state.unsqueeze(0).expand(batch_size, -1)

    def _validate_state(self, state: Tensor, batch_size: int) -> None:
        expected = (batch_size, self.state_size)
        if tuple(state.shape) != expected:
            raise ValueError(
                f"state must have shape {expected}, got {tuple(state.shape)}"
            )
        if not state.is_floating_point():
            raise TypeError("state must be a floating-point tensor")

    @staticmethod
    def _validate_token_dtype(tokens: Tensor) -> None:
        if tokens.dtype not in (torch.int32, torch.int64):
            raise TypeError("tokens must contain int32 or int64 token indices")

    @staticmethod
    def _advance(state: Tensor, operators: Tensor) -> Tensor:
        return torch.bmm(state.unsqueeze(1), operators).squeeze(1)

    def step(
        self, token: Tensor, state: Tensor | None = None
    ) -> PredictiveOutput:
        """Consume one token per stream and return predictions plus next state.

        Args:
            token: Integer tensor with shape ``[batch]``.
            state: Optional prior state with shape ``[batch, state_size]``.
                Omitting it starts each stream from the learned initial state.
        """

        if token.ndim != 1:
            raise ValueError(
                f"token must have shape [batch], got {tuple(token.shape)}"
            )
        self._validate_token_dtype(token)
        batch_size = token.shape[0]
        if batch_size == 0:
            raise ValueError("step requires at least one stream")
        if state is None:
            state = self.initial_state(batch_size)
        else:
            self._validate_state(state, batch_size)

        operators = F.softmax(self.operator_logits[token], dim=-1)
        next_state = self._advance(state, operators)
        return PredictiveOutput(
            next_symbol_logits=self.next_symbol_head(next_state),
            consequence_logits=self.consequence_head(next_state),
            state=next_state,
        )

    def forward(
        self, tokens: Tensor, state: Tensor | None = None
    ) -> PredictiveOutput:
        """Causally scan a batch of token sequences.

        Args:
            tokens: Integer tensor with shape ``[batch, time]``.
            state: Optional state from an earlier scan, shaped
                ``[batch, state_size]``.

        The recurrence is deliberately sequential.  It performs one fixed-size
        matrix-vector update per token and never constructs a ``T x T`` object.
        """

        if tokens.ndim != 2:
            raise ValueError(
                f"tokens must have shape [batch, time], got {tuple(tokens.shape)}"
            )
        self._validate_token_dtype(tokens)
        batch_size, time_steps = tokens.shape
        if batch_size == 0:
            raise ValueError("forward requires at least one stream")
        if state is None:
            state = self.initial_state(batch_size)
        else:
            self._validate_state(state, batch_size)

        if time_steps == 0:
            return PredictiveOutput(
                next_symbol_logits=state.new_empty(
                    (batch_size, 0, self.vocab_size)
                ),
                consequence_logits=state.new_empty(
                    (batch_size, 0, self.consequence_size)
                ),
                state=state,
            )

        all_operators = self.transition_operators()
        next_symbol_logits: list[Tensor] = []
        consequence_logits: list[Tensor] = []
        for token in tokens.unbind(dim=1):
            state = self._advance(state, all_operators[token])
            next_symbol_logits.append(self.next_symbol_head(state))
            consequence_logits.append(self.consequence_head(state))

        return PredictiveOutput(
            next_symbol_logits=torch.stack(next_symbol_logits, dim=1),
            consequence_logits=torch.stack(consequence_logits, dim=1),
            state=state,
        )


__all__ = ["InvariantPredictiveModel", "PredictiveOutput"]
