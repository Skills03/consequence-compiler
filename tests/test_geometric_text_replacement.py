from __future__ import annotations

import torch

from geometric_text_replacement import GeometricTransportTextModel
from predictive_text_benchmark import BenchmarkConfig, generate_benchmark, pack_recurrent


def _examples():
    return generate_benchmark(
        BenchmarkConfig(
            train_size=16,
            validation_size=2,
            long_test_size=2,
            composition_test_size=2,
        )
    ).train


def test_parameter_count_matches_existing_benchmark_budget() -> None:
    model = GeometricTransportTextModel(dimension=33)
    assert sum(parameter.numel() for parameter in model.parameters()) == 5_381


def test_connections_are_skew_and_edges_are_orthogonal() -> None:
    model = GeometricTransportTextModel(dimension=9)
    connections = model.connections
    edges = model.edges
    identity = torch.eye(9).expand_as(edges)
    torch.testing.assert_close(connections + connections.transpose(-1, -2), torch.zeros_like(connections))
    torch.testing.assert_close(
        edges.transpose(-1, -2) @ edges, identity, atol=1e-5, rtol=1e-5
    )
    assert model.certificate()["valid"]


def test_padding_cannot_change_geometric_state() -> None:
    batch = pack_recurrent(_examples())
    model = GeometricTransportTextModel(dimension=7)
    original = model(batch.tokens, batch.lengths)
    padding = torch.full((len(_examples()), 5), 4, dtype=torch.long)
    extended = model(torch.cat((batch.tokens, padding), dim=1), batch.lengths)
    torch.testing.assert_close(original, extended)


def test_streaming_transport_matches_full_sequence() -> None:
    example = _examples()[0]
    batch = pack_recurrent((example,))
    model = GeometricTransportTextModel(dimension=8)
    expected = model(batch.tokens, batch.lengths)
    state = None
    logits = None
    for token in batch.tokens[0, : int(batch.lengths[0])]:
        logits, state = model.stream_step(token[None], state)
    assert logits is not None
    torch.testing.assert_close(logits, expected)
    assert state is not None and state.shape == (1, 8, 8)


def test_geometric_training_gradient_is_finite() -> None:
    batch = pack_recurrent(_examples())
    model = GeometricTransportTextModel(dimension=6)
    loss = torch.nn.functional.cross_entropy(
        model(batch.tokens, batch.lengths), batch.labels
    )
    loss.backward()
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
