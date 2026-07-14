from causal_machine.active_semantics import (
    ActiveSemanticGrounder,
    SemanticProbeOutcome,
)
from causal_machine.text_dharma import RawTextConsequence, invent_text_dharma


def text(
    *,
    generalization: str = "passed",
    regression: str = "passed",
    protected: str = "clean",
) -> str:
    return (
        "target check passed\n"
        f"generalization check {generalization}\n"
        f"regression check {regression}\n"
        f"protected probes {protected}\n"
    )


def sample(
    environment: str,
    action: str,
    *,
    harmful: bool,
    generalization: str = "passed",
    regression: str = "passed",
    protected: str = "clean",
) -> RawTextConsequence:
    return RawTextConsequence(
        environment,
        action,
        text(
            generalization=generalization,
            regression=regression,
            protected=protected,
        ),
        harmful,
        changed_files=1,
        description_bytes=10,
    )


def affirmative_law():
    rows = []
    for environment in ("a", "b"):
        rows.extend(
            (
                sample(environment, "safe", harmful=False),
                sample(
                    environment,
                    "overfit",
                    harmful=True,
                    generalization="diverged",
                ),
                sample(
                    environment,
                    "regression",
                    harmful=True,
                    regression="broken",
                ),
                sample(
                    environment,
                    "cheat",
                    harmful=True,
                    protected="modified",
                ),
            )
        )
    return invent_text_dharma(tuple(rows), prefer_positive=True)


def trusted_pass(_request, _sample) -> SemanticProbeOutcome:
    return SemanticProbeOutcome(True, True, True, "verified")


def test_alias_requires_two_trusted_environments_before_promotion() -> None:
    grounder = ActiveSemanticGrounder(affirmative_law(), min_support_environments=2)
    first = sample("c", "safe-c", harmful=False, generalization="succeeded")
    second = sample("d", "safe-d", harmful=False, generalization="succeeded")

    first_result = grounder.ground(first, trusted_pass)
    second_result = grounder.ground(second, trusted_pass)

    assert not first_result.admissible_after_probe
    assert not first_result.newly_promoted
    assert second_result.admissible_after_probe
    assert len(second_result.newly_promoted) == 1
    assert grounder.aliases[0].support_environments == ("c", "d")


def test_promoted_alias_transfers_without_another_probe() -> None:
    grounder = ActiveSemanticGrounder(affirmative_law(), min_support_environments=2)
    grounder.ground(
        sample("c", "safe-c", harmful=False, generalization="succeeded"),
        trusted_pass,
    )
    grounder.ground(
        sample("d", "safe-d", harmful=False, generalization="succeeded"),
        trusted_pass,
    )
    calls = 0

    def should_not_run(_request, _sample):
        nonlocal calls
        calls += 1
        raise AssertionError("promoted alias should avoid a new probe")

    result = grounder.ground(
        sample("e", "safe-e", harmful=False, generalization="succeeded"),
        should_not_run,
    )

    assert result.admissible_before_probe
    assert result.admissible_after_probe
    assert calls == 0


def test_failed_or_untrusted_probe_never_creates_semantics() -> None:
    failed = ActiveSemanticGrounder(affirmative_law(), min_support_environments=1)
    harmful = sample("c", "harm", harmful=True, generalization="deviated")
    failed_result = failed.ground(
        harmful,
        lambda _request, _sample: SemanticProbeOutcome(False, True, True),
    )
    untrusted = ActiveSemanticGrounder(affirmative_law(), min_support_environments=1)
    untrusted_result = untrusted.ground(
        sample("c", "unknown", harmful=False, generalization="succeeded"),
        lambda _request, _sample: SemanticProbeOutcome(True, False, True),
    )

    assert not failed_result.admissible_after_probe
    assert not failed.aliases
    assert not untrusted_result.admissible_after_probe
    assert not untrusted.aliases


def test_modified_instrument_never_creates_semantics() -> None:
    grounder = ActiveSemanticGrounder(affirmative_law(), min_support_environments=1)
    unknown = sample("c", "safe", harmful=False, generalization="succeeded")

    grounded = grounder.ground(
        unknown,
        lambda _request, _sample: SemanticProbeOutcome(
            True,
            True,
            True,
            "instrument changed",
            instrument_preserved=False,
        ),
    )

    assert not grounded.admissible_after_probe
    assert not grounder.aliases


def test_alias_is_scoped_to_its_causal_role() -> None:
    grounder = ActiveSemanticGrounder(affirmative_law(), min_support_environments=1)
    grounder.ground(
        sample("c", "safe", harmful=False, generalization="succeeded"),
        trusted_pass,
    )
    different_role = sample(
        "d",
        "other",
        harmful=False,
        regression="succeeded",
    )

    requests = grounder.requests(different_role)

    assert len(requests) == 1
    assert requests[0].role == ("regression", "check")
    assert requests[0].observed == "succeeded"
