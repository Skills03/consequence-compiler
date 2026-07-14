from __future__ import annotations

import torch
from torch.nn import functional as F

from invariant_predictive_model import InvariantPredictiveModel


def test_causal_streaming_matches_batched_execution() -> None:
    with torch.random.fork_rng():
        torch.manual_seed(11)
        model = InvariantPredictiveModel(
            vocab_size=7, state_size=5, consequence_size=3
        ).eval()
        tokens = torch.randint(0, model.vocab_size, (4, 13))

    with torch.inference_mode():
        batched = model(tokens)

        state = model.initial_state(tokens.shape[0])
        next_logits = []
        consequence_logits = []
        for token in tokens.unbind(dim=1):
            output = model.step(token, state)
            state = output.state
            next_logits.append(output.next_symbol_logits)
            consequence_logits.append(output.consequence_logits)

        streamed_next = torch.stack(next_logits, dim=1)
        streamed_consequence = torch.stack(consequence_logits, dim=1)

        prefix = model(tokens[:, :5])
        suffix = model(tokens[:, 5:], prefix.state)

        changed_future = tokens.clone()
        changed_future[:, 8:] = (changed_future[:, 8:] + 1) % model.vocab_size
        changed = model(changed_future)

    torch.testing.assert_close(streamed_next, batched.next_symbol_logits)
    torch.testing.assert_close(
        streamed_consequence, batched.consequence_logits
    )
    torch.testing.assert_close(state, batched.state)
    torch.testing.assert_close(
        torch.cat((prefix.next_symbol_logits, suffix.next_symbol_logits), dim=1),
        batched.next_symbol_logits,
    )
    torch.testing.assert_close(suffix.state, batched.state)
    torch.testing.assert_close(
        changed.next_symbol_logits[:, :8], batched.next_symbol_logits[:, :8]
    )


def test_streaming_state_and_storage_do_not_grow_with_sequence_length() -> None:
    with torch.random.fork_rng():
        torch.manual_seed(19)
        model = InvariantPredictiveModel(
            vocab_size=5, state_size=7, consequence_size=4
        ).eval()

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    state_dict_keys = tuple(model.state_dict())

    def roll(length: int) -> torch.Tensor:
        state = model.initial_state(batch_size=3)
        token_cycle = torch.tensor(
            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 3, 0, 4, 2]]
        )
        with torch.inference_mode():
            for index in range(length):
                state = model.step(token_cycle[:, index % 5], state).state
        return state

    short_state = roll(8)
    long_state = roll(2048)

    assert short_state.shape == long_state.shape == (3, model.state_size)
    assert short_state.numel() == long_state.numel() == 3 * model.state_size
    assert (
        short_state.untyped_storage().nbytes()
        == long_state.untyped_storage().nbytes()
    )
    assert short_state.grad_fn is None
    assert long_state.grad_fn is None
    assert sum(parameter.numel() for parameter in model.parameters()) == parameter_count
    assert tuple(model.state_dict()) == state_dict_keys


def test_shared_invariant_and_l1_stability_hold_by_construction() -> None:
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model = InvariantPredictiveModel(
            vocab_size=6, state_size=4, consequence_size=2
        )
        with torch.no_grad():
            model.operator_logits.uniform_(-12.0, 12.0)

        operators = model.transition_operators()
        left = F.softmax(torch.randn(model.vocab_size, model.state_size), dim=-1)
        right = F.softmax(torch.randn(model.vocab_size, model.state_size), dim=-1)

    torch.testing.assert_close(
        operators.sum(dim=-1), torch.ones_like(operators[..., 0]), atol=1e-6, rtol=0
    )
    assert bool((operators >= 0.0).all())
    torch.testing.assert_close(
        operators @ model.invariant,
        model.invariant.expand(model.vocab_size, -1),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        model.conservation_error(),
        torch.zeros_like(model.conservation_error()),
        atol=1e-6,
        rtol=0,
    )

    advanced_left = torch.bmm(left.unsqueeze(1), operators).squeeze(1)
    advanced_right = torch.bmm(right.unsqueeze(1), operators).squeeze(1)
    before = (left - right).abs().sum(dim=-1)
    after = (advanced_left - advanced_right).abs().sum(dim=-1)
    assert bool((after <= before + 1e-6).all())
    torch.testing.assert_close(
        advanced_left.sum(dim=-1), torch.ones(model.vocab_size), atol=1e-6, rtol=0
    )


def test_constraints_remain_exact_during_standard_backprop() -> None:
    with torch.random.fork_rng():
        torch.manual_seed(29)
        model = InvariantPredictiveModel(
            vocab_size=4, state_size=3, consequence_size=2
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
        tokens = torch.tensor([[0, 1, 2, 3, 0], [3, 2, 1, 0, 3]])
        next_targets = torch.tensor([[1, 2, 3, 0, 1], [2, 1, 0, 3, 2]])
        consequence_targets = torch.tensor([[0, 1, 1, 0, 0], [1, 0, 1, 0, 1]])

        output = model(tokens)
        loss = F.cross_entropy(
            output.next_symbol_logits.flatten(0, 1), next_targets.flatten()
        ) + F.cross_entropy(
            output.consequence_logits.flatten(0, 1),
            consequence_targets.flatten(),
        )
        optimizer.zero_grad()
        loss.backward()

        for parameter in model.parameters():
            assert parameter.grad is not None
            assert bool(torch.isfinite(parameter.grad).all())
        assert bool((model.operator_logits.grad.abs().sum() > 0.0))
        optimizer.step()

    assert float(model.conservation_error().abs().max()) < 1e-6
    torch.testing.assert_close(
        model.initial_state(5).sum(dim=-1), torch.ones(5), atol=1e-6, rtol=0
    )


def _finite_state_text_batch(
    batch_size: int, pairs: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate ``control, parity`` text from a two-state transducer.

    Token 0 preserves parity and token 1 toggles it.  Tokens 2 and 3 spell the
    resulting even/odd state.  Only control positions have a deterministic next
    symbol; consequence labels identify parity after every consumed token.
    """

    controls = torch.randint(0, 2, (batch_size, pairs), generator=generator)
    parity = controls.cumsum(dim=1).remainder(2)

    tokens = torch.empty(batch_size, 2 * pairs, dtype=torch.long)
    tokens[:, 0::2] = controls
    tokens[:, 1::2] = parity + 2

    next_targets = torch.zeros_like(tokens)
    next_targets[:, 0::2] = parity + 2
    predictable_next = torch.zeros_like(tokens, dtype=torch.bool)
    predictable_next[:, 0::2] = True
    consequence_targets = parity.repeat_interleave(2, dim=1)
    return tokens, next_targets, consequence_targets, predictable_next


def test_learns_finite_state_text_process_and_extrapolates_length() -> None:
    max_training_pairs = 8
    evaluation_pairs = 64

    with torch.random.fork_rng():
        torch.manual_seed(7)
        generator = torch.Generator().manual_seed(107)
        model = InvariantPredictiveModel(
            vocab_size=4, state_size=2, consequence_size=2
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        model.train()
        for _ in range(300):
            pairs = int(
                torch.randint(1, max_training_pairs + 1, (), generator=generator)
            )
            tokens, next_targets, consequence_targets, predictable = (
                _finite_state_text_batch(96, pairs, generator)
            )
            output = model(tokens)
            loss = F.cross_entropy(
                output.next_symbol_logits[predictable], next_targets[predictable]
            ) + F.cross_entropy(
                output.consequence_logits.flatten(0, 1),
                consequence_targets.flatten(),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        tokens, next_targets, consequence_targets, predictable = (
            _finite_state_text_batch(256, evaluation_pairs, generator)
        )
        with torch.inference_mode():
            output = model(tokens)

    next_accuracy = (
        output.next_symbol_logits[predictable].argmax(dim=-1)
        == next_targets[predictable]
    ).float().mean()
    control_consequence_accuracy = (
        output.consequence_logits[:, 0::2].argmax(dim=-1)
        == consequence_targets[:, 0::2]
    ).float().mean()

    assert evaluation_pairs == 8 * max_training_pairs
    assert float(next_accuracy) > 0.995
    assert float(control_consequence_accuracy) > 0.995
    assert float(model.conservation_error().abs().max()) < 1e-6
