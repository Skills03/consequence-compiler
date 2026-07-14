"""Parameter-free geometric transport for action-karma."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch


Tensor = torch.Tensor


def _matrix(value: Tensor, name: str) -> Tensor:
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty square matrix")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")
    return value


def skew_connection(value: Tensor) -> Tensor:
    """Project coordinates onto a metric-compatible connection."""

    value = _matrix(value, "value")
    return (value - value.T) / 2


def edge_transport(connection: Tensor, distance: float = 1.0) -> Tensor:
    """Parallel transport across one local action edge."""

    connection = _matrix(connection, "connection")
    if not math.isfinite(distance):
        raise ValueError("distance must be finite")
    return torch.matrix_exp(-distance * connection)


def compose(transports: Sequence[Tensor]) -> Tensor:
    """Compose chronological edge transports into one path transport."""

    if not transports:
        raise ValueError("at least one transport is required")
    first = _matrix(transports[0], "transports[0]")
    result = torch.eye(first.shape[0], dtype=first.dtype, device=first.device)
    for index, transport in enumerate(transports):
        transport = _matrix(transport, f"transports[{index}]")
        if transport.shape != first.shape:
            raise ValueError("all transports must have the same shape")
        result = transport @ result
    return result


def gauge_transform_edges(
    transports: Sequence[Tensor], frames: Sequence[Tensor]
) -> tuple[Tensor, ...]:
    """Change local coordinates independently at every path vertex."""

    if len(frames) != len(transports) + 1:
        raise ValueError("one frame is required at every path vertex")
    return tuple(
        _matrix(frames[index + 1], f"frames[{index + 1}]")
        @ _matrix(transport, f"transports[{index}]")
        @ torch.linalg.inv(_matrix(frames[index], f"frames[{index}]"))
        for index, transport in enumerate(transports)
    )


def curvature(
    connection_a: Tensor,
    connection_b: Tensor,
    derivative_a_b: Tensor | None = None,
    derivative_b_a: Tensor | None = None,
) -> Tensor:
    """F_ab = partial_a A_b - partial_b A_a + [A_a, A_b]."""

    connection_a = _matrix(connection_a, "connection_a")
    connection_b = _matrix(connection_b, "connection_b")
    if connection_a.shape != connection_b.shape:
        raise ValueError("connections must have the same shape")
    zero = torch.zeros_like(connection_a)
    derivative_a_b = zero if derivative_a_b is None else derivative_a_b
    derivative_b_a = zero if derivative_b_a is None else derivative_b_a
    return (
        _matrix(derivative_a_b, "derivative_a_b")
        - _matrix(derivative_b_a, "derivative_b_a")
        + connection_a @ connection_b
        - connection_b @ connection_a
    )


def propagate_karma(future_transport: Tensor, local_effect: Tensor) -> Tensor:
    """Transport a local counterfactual effect through all later actions."""

    future_transport = _matrix(future_transport, "future_transport")
    local_effect = _matrix(local_effect, "local_effect")
    if future_transport.shape != local_effect.shape:
        raise ValueError("future transport and local effect must have the same shape")
    return future_transport @ local_effect @ torch.linalg.inv(future_transport)


def measure(vector: Tensor, covector: Tensor) -> Tensor:
    """Coordinate-invariant pairing of geometric state and observation."""

    if vector.ndim != 1 or covector.ndim != 1 or vector.shape != covector.shape:
        raise ValueError("vector and covector must be equal non-empty vectors")
    if vector.numel() == 0 or not bool(torch.isfinite(vector).all()):
        raise ValueError("vector must be finite and non-empty")
    if not bool(torch.isfinite(covector).all()):
        raise ValueError("covector must be finite")
    return covector @ vector


@dataclass(frozen=True)
class GeometricState:
    """Current fiber state and fixed-size accumulated transport."""

    vector: Tensor
    transport: Tensor

    @classmethod
    def start(cls, vector: Tensor) -> "GeometricState":
        if vector.ndim != 1 or vector.numel() == 0:
            raise ValueError("vector must be non-empty and one-dimensional")
        if not bool(torch.isfinite(vector).all()):
            raise ValueError("vector must be finite")
        identity = torch.eye(vector.numel(), dtype=vector.dtype, device=vector.device)
        return cls(vector, identity)

    def step(self, connection: Tensor, distance: float = 1.0) -> "GeometricState":
        edge = edge_transport(connection, distance)
        if edge.shape[0] != self.vector.numel():
            raise ValueError("connection dimension must match the state")
        return GeometricState(edge @ self.vector, edge @ self.transport)


__all__ = [
    "GeometricState",
    "compose",
    "curvature",
    "edge_transport",
    "gauge_transform_edges",
    "measure",
    "propagate_karma",
    "skew_connection",
]
