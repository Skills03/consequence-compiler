from __future__ import annotations

import math

import torch

from multiscale_process_text import MultiscaleProcessLM


def test_all_process_maps_are_positive_and_complete() -> None:
    torch.manual_seed(1)
    model = MultiscaleProcessLM(states=7, vocabulary=11)
    torch.testing.assert_close(model.leaves.sum(1), torch.ones(11))
    torch.testing.assert_close(model.merge_tensor.sum(0), torch.ones(7, 7))
    torch.testing.assert_close(model.measurement.sum(1), torch.ones(7))
    assert model.certificate()["valid"]


def test_composition_and_measurement_remain_normalized() -> None:
    torch.manual_seed(2)
    model = MultiscaleProcessLM(states=7, vocabulary=11)
    left = torch.rand(13, 7)
    right = torch.rand(13, 7)
    left /= left.sum(1, keepdim=True)
    right /= right.sum(1, keepdim=True)
    merged = model.merge_states(left, right, model.merge_tensor)
    torch.testing.assert_close(merged.sum(1), torch.ones(13))
    assert float(merged.min()) >= 0.0
    torch.testing.assert_close(model.distribution(merged).sum(1), torch.ones(13))


def test_streaming_stack_depth_is_logarithmic() -> None:
    model = MultiscaleProcessLM(states=7, vocabulary=11)
    for length in range(1, 129):
        assert model.maximum_stack_blocks(length) == length.bit_length()
        assert model.maximum_stack_blocks(length) <= math.ceil(math.log2(length)) + 1


def test_loss_has_finite_gradients_and_matched_parameter_count() -> None:
    torch.manual_seed(3)
    model = MultiscaleProcessLM()
    loss = model.sequence_nll(torch.randint(0, 256, (4, 17)))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == 33_507


def test_prediction_is_causal_and_deterministic() -> None:
    torch.manual_seed(4)
    model = MultiscaleProcessLM(states=7, vocabulary=11)
    prefix = torch.randint(0, 11, (3, 13))
    first = torch.cat((prefix, torch.zeros(3, 5, dtype=torch.long)), dim=1)
    second = torch.cat((prefix, torch.ones(3, 5, dtype=torch.long)), dim=1)
    torch.testing.assert_close(model.predict(first[:, :13]), model.predict(second[:, :13]))
    torch.testing.assert_close(model.predict(prefix), model.predict(prefix))
