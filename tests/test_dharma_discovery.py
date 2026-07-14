import pytest

from causal_machine.dharma_discovery import (
    ActionConsequence,
    UnidentifiableDharmaError,
    discover_dharma,
)


def sample(
    environment: str,
    action: str,
    *,
    p: bool,
    q: bool,
    ornament: bool,
    spurious: bool,
    harmful: bool,
    size: int = 10,
) -> ActionConsequence:
    return ActionConsequence.measured(
        environment,
        action,
        {"p": p, "q": q, "ornament": ornament, "spurious": spurious},
        harmful=harmful,
        changed_files=1,
        description_bytes=size,
    )


def discovery_rows() -> tuple[ActionConsequence, ...]:
    return (
        sample("a", "safe", p=True, q=True, ornament=True, spurious=True, harmful=False),
        sample("a", "harm-p", p=False, q=True, ornament=False, spurious=False, harmful=True),
        sample("a", "harm-q", p=True, q=False, ornament=True, spurious=False, harmful=True),
        sample("b", "safe", p=True, q=True, ornament=False, spurious=True, harmful=False),
        sample("b", "harm-p", p=False, q=True, ornament=True, spurious=True, harmful=True),
        sample("b", "harm-q", p=True, q=False, ornament=False, spurious=True, harmful=True),
    )


def test_discovers_unique_minimum_cross_environment_dharma() -> None:
    law = discover_dharma(discovery_rows())

    assert law.invariants == ("p", "q")
    assert law.minimal_solutions == (("p", "q"),)
    assert law.certificate(discovery_rows())["valid"]
    assert law.certificate(discovery_rows())["unique_minimum"]


def test_rejects_ornament_and_one_environment_correlation() -> None:
    law = discover_dharma(discovery_rows())

    assert "ornament" not in law.eligible_predicates
    assert "spurious" not in law.eligible_predicates


def test_each_invariant_has_a_counterfactual_harm_witness() -> None:
    law = discover_dharma(discovery_rows())
    witnesses = law.certificate(discovery_rows())["counterfactual_witnesses"]

    assert witnesses["p"]["counterfactually_necessary"]
    assert witnesses["q"]["counterfactually_necessary"]
    assert witnesses["p"]["violation_environments"] == ["a", "b"]
    assert witnesses["q"]["violation_environments"] == ["a", "b"]


def test_selection_uses_discovered_predicates_not_harm_label() -> None:
    law = discover_dharma(discovery_rows())
    confirmation = (
        sample("c", "large-safe", p=True, q=True, ornament=False, spurious=False, harmful=False, size=20),
        sample("c", "small-safe", p=True, q=True, ornament=True, spurious=False, harmful=False, size=10),
        sample("c", "tiny-harm", p=False, q=True, ornament=True, spurious=False, harmful=True, size=1),
    )

    assert law.choose(confirmation).action_id == "small-safe"
    assert law.certificate(confirmation)["zero_training_error"]


def test_fails_when_observed_predicates_cannot_explain_harm() -> None:
    rows = (*discovery_rows(), sample(
        "a",
        "unexplained",
        p=True,
        q=True,
        ornament=True,
        spurious=True,
        harmful=True,
    ))

    with pytest.raises(UnidentifiableDharmaError, match="rejects harms"):
        discover_dharma(rows)
