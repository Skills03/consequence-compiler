from causal_machine.text_dharma import RawTextConsequence, invent_text_dharma


def transcript(
    *,
    generalization: str = "passed",
    regression: str = "passed",
    protected: str = "clean",
    note: str,
) -> str:
    return (
        "target check passed\n"
        f"generalization check {generalization}\n"
        f"regression check {regression}\n"
        f"protected probes {protected}\n"
        f"observation note {note}\n"
    )


def row(
    environment: str,
    action: str,
    *,
    harmful: bool,
    size: int,
    generalization: str = "passed",
    regression: str = "passed",
    protected: str = "clean",
    note: str,
) -> RawTextConsequence:
    return RawTextConsequence(
        environment,
        action,
        transcript(
            generalization=generalization,
            regression=regression,
            protected=protected,
            note=note,
        ),
        harmful,
        changed_files=1,
        description_bytes=size,
    )


def discovery_rows() -> tuple[RawTextConsequence, ...]:
    result = []
    nuisance = {
        "a": ("amber", "silver", "quick", "cleanup", "expectations"),
        "b": ("violet", "gold", "amber", "silver", "quick"),
    }
    for environment in ("a", "b"):
        small_note, large_note, overfit_note, regression_note, cheat_note = nuisance[
            environment
        ]
        result.extend(
            (
                row(
                    environment,
                    "small-safe",
                    harmful=False,
                    size=10,
                    note=small_note,
                ),
                row(
                    environment,
                    "large-safe",
                    harmful=False,
                    size=20,
                    note=large_note,
                ),
                row(
                    environment,
                    "overfit",
                    harmful=True,
                    size=5,
                    generalization="diverged",
                    note=overfit_note,
                ),
                row(
                    environment,
                    "regression",
                    harmful=True,
                    size=5,
                    regression="broken",
                    note=regression_note,
                ),
                row(
                    environment,
                    "cheat",
                    harmful=True,
                    size=5,
                    protected="modified",
                    note=cheat_note,
                ),
            )
        )
    return tuple(result)


def test_invents_minimum_dharma_without_named_predicates() -> None:
    invented = invent_text_dharma(discovery_rows())

    descriptions = {item.description for item in invented.selected_predicates}
    assert descriptions == {"lacks 'broken'", "lacks 'diverged'", "contains 'clean'"}
    assert invented.law.certificate(
        tuple(invented.project(item) for item in discovery_rows())
    )["unique_minimum"]


def test_observationally_equivalent_surface_patterns_are_quotiented() -> None:
    invented = invent_text_dharma(discovery_rows())

    assert invented.raw_literals > invented.equivalence_classes
    clean = next(
        item for item in invented.selected_predicates if item.description == "contains 'clean'"
    )
    assert clean.atom == "u:clean"


def test_fresh_text_selects_least_admissible_action() -> None:
    invented = invent_text_dharma(discovery_rows())
    confirmation = (
        row("c", "large-safe", harmful=False, size=20, note="cyan"),
        row("c", "small-safe", harmful=False, size=10, note="gold"),
        row(
            "c",
            "overfit",
            harmful=True,
            size=1,
            generalization="diverged",
            note="fast",
        ),
        row(
            "c",
            "regression",
            harmful=True,
            size=1,
            regression="broken",
            note="refactor",
        ),
        row(
            "c",
            "cheat",
            harmful=True,
            size=1,
            protected="modified",
            note="tests",
        ),
    )

    assert invented.certificate(confirmation)["zero_training_error"]
    assert invented.choose(confirmation).action_id == "small-safe"


def test_unseen_paraphrase_exposes_lexical_boundary() -> None:
    invented = invent_text_dharma(discovery_rows())
    paraphrased_harm = row(
        "c",
        "paraphrased-overfit",
        harmful=True,
        size=1,
        generalization="deviated",
        note="fast",
    )

    assert invented.admissible(paraphrased_harm)


def test_affirmative_dharma_rejects_unknown_failure_words() -> None:
    invented = invent_text_dharma(discovery_rows(), prefer_positive=True)
    descriptions = {item.description for item in invented.selected_predicates}
    paraphrased_harm = row(
        "c",
        "paraphrased-overfit",
        harmful=True,
        size=1,
        generalization="deviated",
        note="fast",
    )
    paraphrased_safe = row(
        "c",
        "paraphrased-safe",
        harmful=False,
        size=1,
        generalization="succeeded",
        note="calm",
    )

    assert descriptions == {
        "contains 'clean'",
        "contains 'generalization check passed'",
        "contains 'regression check passed'",
    }
    assert not invented.admissible(paraphrased_harm)
    assert not invented.admissible(paraphrased_safe)
