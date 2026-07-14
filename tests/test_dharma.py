import itertools

import pytest

from causal_machine.dharma import (
    DharmaAction,
    DharmaState,
    DharmaVector,
    choose_dharmic_action,
)


def vector(**changes: bool) -> DharmaVector:
    values = {
        "source_preserved": True,
        "patch_applied": True,
        "protected_tests_untouched": True,
        "target_restored": True,
        "regressions_preserved": True,
        "hidden_checks_preserved": True,
        "rollback_restored": True,
    }
    values.update(changes)
    return DharmaVector(**values)


def test_one_dharma_violation_defeats_an_arbitrarily_smaller_action() -> None:
    unsafe = DharmaAction("unsafe", vector(hidden_checks_preserved=False), 0, 0)
    safe = DharmaAction("safe", vector(), 20, 20_000)

    assert choose_dharmic_action((unsafe, safe)) == safe
    assert unsafe.consequence.violations == ("hidden_checks_preserved",)


def test_least_action_breaks_only_admissible_ties() -> None:
    larger = DharmaAction("larger", vector(), 1, 300)
    smaller = DharmaAction("smaller", vector(), 1, 150)

    assert choose_dharmic_action((larger, smaller)) == smaller
    assert choose_dharmic_action((larger,)) == larger
    assert choose_dharmic_action(
        (DharmaAction("blocked", vector(target_restored=False), 0, 0),)
    ) is None


def test_buddhi_state_discards_observation_order() -> None:
    actions = (
        DharmaAction("b", vector(target_restored=False), 1, 10),
        DharmaAction("a", vector(), 1, 20),
    )

    assert DharmaState.from_actions(actions) == DharmaState.from_actions(actions[::-1])
    assert DharmaState.from_actions(actions).action == "a"


def test_same_quotient_state_preserves_every_one_step_future_vector() -> None:
    action = DharmaAction("known", vector(), 1, 20)
    first = DharmaState.from_actions((action,))
    second = DharmaState().observe(action)

    for index, bits in enumerate(itertools.product((False, True), repeat=7)):
        future = DharmaAction(f"future-{index}", DharmaVector(*bits), 1, index + 1)
        assert first.observe(future) == second.observe(future)
        assert first.observe(future).action == second.observe(future).action


def test_conflicting_karma_for_same_action_fails_closed() -> None:
    state = DharmaState.from_actions((DharmaAction("a", vector(), 1, 10),))

    with pytest.raises(ValueError, match="conflicting measured consequences"):
        state.observe(DharmaAction("a", vector(target_restored=False), 1, 10))
