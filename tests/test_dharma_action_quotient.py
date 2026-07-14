import itertools

import numpy as np

from dharma_action_quotient import (
    ActionMachine,
    cut_context_tree_for_action,
    minimize_for_action,
)


def _ornamented_machine() -> ActionMachine:
    """Four consequential phases, each with eight irrelevant appearances."""
    phases = 4
    ornaments = 8
    transitions = np.empty((phases * ornaments, 2), dtype=np.int64)
    labels = np.empty(phases * ornaments, dtype=np.int64)
    for phase in range(phases):
        for ornament in range(ornaments):
            state = phase * ornaments + ornament
            # One marked phase makes all four positions distinguishable by
            # some future number of event-0 steps, while ornament never matters.
            labels[state] = int(phase == phases - 1)
            transitions[state, 0] = ((phase + 1) % phases) * ornaments + ((ornament + 3) % ornaments)
            transitions[state, 1] = ((phase + 2) % phases) * ornaments + ((ornament + 5) % ornaments)
    return ActionMachine(transitions, labels)


def test_buddhi_discards_predictable_but_action_irrelevant_appearance() -> None:
    source = _ornamented_machine()
    quotient = minimize_for_action(source)

    assert source.state_count == 32
    assert quotient.state_count == 4
    assert quotient.certificate(source)["valid"]
    for first in range(source.state_count):
        same_phase = (first // 8) * 8
        assert quotient.source_to_state[first] == quotient.source_to_state[same_phase]


def test_every_future_action_is_preserved() -> None:
    source = _ornamented_machine()
    quotient = minimize_for_action(source)

    for state in range(source.state_count):
        quotient_state = int(quotient.source_to_state[state])
        for length in range(7):
            for events in itertools.product(range(source.event_count), repeat=length):
                assert source.act_after(state, events) == quotient.machine.act_after(
                    quotient_state, events
                )


def test_dharma_difference_cannot_be_merged() -> None:
    machine = ActionMachine(
        transitions=np.array([[0, 1], [0, 1]]),
        labels=np.array([0, 1]),
    )

    quotient = minimize_for_action(machine)
    assert quotient.state_count == 2


def test_action_cut_keeps_only_changes_and_preserves_descendants() -> None:
    keys = ((0, 0), (1, 2), (1, 3), (2, 0x0103), (2, 0x0203))
    machine = ActionMachine(
        transitions=np.zeros((5, 4), dtype=np.int64),
        labels=np.array([0, 1, 0, 2, 0]),
    )

    cut = cut_context_tree_for_action(machine, keys, max_depth=2)

    assert cut.rule_count == 3
    assert cut.action((2,)) == 1
    assert cut.action((1, 3)) == 2
    assert cut.action((2, 3)) == 0
    assert cut.certificate(machine, keys)["valid"]
