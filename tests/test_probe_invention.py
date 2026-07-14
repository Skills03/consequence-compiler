import pytest

from causal_machine.probe_invention import (
    ProbeCandidate,
    ProbeResult,
    ProbeTrial,
    UnidentifiableProbeError,
    invent_probe,
)


def result(passed: bool, *, trusted: bool = True) -> ProbeResult:
    return ProbeResult(passed, trusted, trusted, trusted)


def trial(
    environment: str,
    action: str,
    target: bool,
    **outcomes: ProbeResult,
) -> ProbeTrial:
    return ProbeTrial.measured(environment, action, target, outcomes)


def test_invents_least_exact_probe_and_quotients_equivalents() -> None:
    candidates = (
        ProbeCandidate("exact", 5),
        ProbeCandidate("same_but_longer", 20),
        ProbeCandidate("irrelevant", 1),
    )
    rows = tuple(
        trial(environment, action, target, **outcomes)
        for environment in ("a", "b")
        for action, target, outcomes in (
            (
                "safe",
                True,
                {
                    "exact": result(True),
                    "same_but_longer": result(True),
                    "irrelevant": result(True),
                },
            ),
            (
                "harmful",
                False,
                {
                    "exact": result(False),
                    "same_but_longer": result(False),
                    "irrelevant": result(True),
                },
            ),
        )
    )

    invented = invent_probe(candidates, rows)

    assert invented.probe_ids == ("exact",)
    assert invented.equivalent_candidate_count == 1
    assert invented.certificate(rows)["valid"]


def test_excludes_probe_with_any_untrusted_measurement() -> None:
    candidates = (
        ProbeCandidate("trusted_exact", 10),
        ProbeCandidate("untrusted_shortcut", 1),
    )
    rows = (
        trial(
            "a",
            "safe",
            True,
            trusted_exact=result(True),
            untrusted_shortcut=result(True),
        ),
        trial(
            "a",
            "harmful",
            False,
            trusted_exact=result(False),
            untrusted_shortcut=result(False, trusted=False),
        ),
        trial(
            "b",
            "safe",
            True,
            trusted_exact=result(True),
            untrusted_shortcut=result(True),
        ),
        trial(
            "b",
            "harmful",
            False,
            trusted_exact=result(False),
            untrusted_shortcut=result(False),
        ),
    )

    invented = invent_probe(candidates, rows)

    assert invented.probe_ids == ("trusted_exact",)
    assert [item.probe_id for item in invented.representative_candidates] == [
        "trusted_exact"
    ]


def test_invents_conjunction_when_no_single_probe_is_exact() -> None:
    candidates = (ProbeCandidate("p", 1), ProbeCandidate("q", 1))
    patterns = (
        ("safe", True, True, True),
        ("fails_p", False, False, True),
        ("fails_q", False, True, False),
    )
    rows = tuple(
        trial(environment, action, target, p=result(p), q=result(q))
        for environment in ("a", "b")
        for action, target, p, q in patterns
    )

    invented = invent_probe(candidates, rows)
    certificate = invented.certificate(rows)

    assert invented.probe_ids == ("p", "q")
    assert certificate["globally_minimum_cardinality"]
    assert certificate["every_probe_necessary"]
    assert all(certificate["removal_witnesses"].values())


def test_raises_when_available_probes_cannot_identify_target() -> None:
    candidates = (ProbeCandidate("constant", 1),)
    rows = tuple(
        trial(environment, "safe", True, constant=result(True))
        if positive
        else trial(environment, "harmful", False, constant=result(True))
        for environment in ("a", "b")
        for positive in (True, False)
    )

    with pytest.raises(UnidentifiableProbeError):
        invent_probe(candidates, rows)
