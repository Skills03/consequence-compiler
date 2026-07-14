from __future__ import annotations

import torch

from geometric_action_karma import (
    GeometricState,
    compose,
    curvature,
    edge_transport,
    gauge_transform_edges,
    measure,
    propagate_karma,
    skew_connection,
)


DTYPE = torch.float64


def _orthogonal(seed: int, dimension: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    matrix = torch.randn(dimension, dimension, generator=generator, dtype=DTYPE)
    return torch.linalg.qr(matrix).Q


def test_metric_compatible_transport_preserves_geometry() -> None:
    generator = torch.Generator().manual_seed(1)
    connection = skew_connection(torch.randn(5, 5, generator=generator, dtype=DTYPE))
    edge = edge_transport(connection, 0.7)
    torch.testing.assert_close(edge.T @ edge, torch.eye(5, dtype=DTYPE))


def test_streaming_state_equals_path_composition() -> None:
    generator = torch.Generator().manual_seed(2)
    vector = torch.randn(4, generator=generator, dtype=DTYPE)
    connections = [
        skew_connection(torch.randn(4, 4, generator=generator, dtype=DTYPE))
        for _ in range(32)
    ]
    edges = [edge_transport(connection, 0.1) for connection in connections]
    state = GeometricState.start(vector)
    for connection in connections:
        state = state.step(connection, 0.1)
    total = compose(edges)
    torch.testing.assert_close(state.transport, total)
    torch.testing.assert_close(state.vector, total @ vector)
    assert state.vector.shape == (4,)
    assert state.transport.shape == (4, 4)


def test_parallel_transport_is_gauge_covariant() -> None:
    generator = torch.Generator().manual_seed(3)
    edges = tuple(
        edge_transport(
            skew_connection(torch.randn(4, 4, generator=generator, dtype=DTYPE)),
            0.2,
        )
        for _ in range(6)
    )
    frames = tuple(_orthogonal(100 + index, 4) for index in range(7))
    transformed = gauge_transform_edges(edges, frames)
    expected = frames[-1] @ compose(edges) @ frames[0].T
    torch.testing.assert_close(compose(transformed), expected, atol=1e-12, rtol=1e-12)


def test_observation_is_independent_of_coordinates() -> None:
    vector = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=DTYPE)
    covector = torch.tensor([0.2, 0.7, -0.3, 1.1], dtype=DTYPE)
    frame = _orthogonal(200, 4)
    torch.testing.assert_close(
        measure(frame @ vector, frame @ covector), measure(vector, covector)
    )


def test_curvature_is_infinitesimal_loop_karma() -> None:
    connection_a = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=DTYPE,
    )
    connection_b = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=DTYPE,
    )
    epsilon = 1e-4
    loop = compose(
        (
            edge_transport(connection_a, epsilon),
            edge_transport(connection_b, epsilon),
            edge_transport(connection_a, -epsilon),
            edge_transport(connection_b, -epsilon),
        )
    )
    estimate = (torch.eye(3, dtype=DTYPE) - loop) / epsilon**2
    torch.testing.assert_close(
        estimate,
        curvature(connection_a, connection_b),
        atol=2e-4,
        rtol=2e-4,
    )


def test_later_actions_transport_earlier_karma() -> None:
    generator = torch.Generator().manual_seed(4)
    future = compose(
        tuple(
            edge_transport(
                skew_connection(torch.randn(4, 4, generator=generator, dtype=DTYPE)),
                0.2,
            )
            for _ in range(5)
        )
    )
    local = skew_connection(torch.randn(4, 4, generator=generator, dtype=DTYPE))
    expected_tangent = propagate_karma(future, local)
    epsilon = 1e-6
    relative_effect = (
        future @ torch.matrix_exp(epsilon * local) @ torch.linalg.inv(future)
    )
    observed_tangent = (relative_effect - torch.eye(4, dtype=DTYPE)) / epsilon
    torch.testing.assert_close(
        observed_tangent, expected_tangent, atol=3e-6, rtol=3e-6
    )
