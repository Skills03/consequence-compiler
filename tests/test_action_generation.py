import pytest

from causal_machine.action_generation import (
    IntegerObjectiveExample,
    choose_discriminating_input,
    generate_arithmetic_actions,
)


def source(expression: str) -> str:
    return (
        "def transform(value: int) -> int:\n"
        f"    return {expression}\n\n\n"
        "def identity(value: int) -> int:\n"
        "    return value\n"
    )


@pytest.mark.parametrize(
    ("baseline", "examples", "expected"),
    (
        (
            "value - 1",
            (
                IntegerObjectiveExample(1, 2),
                IntegerObjectiveExample(-3, -2),
            ),
            "value + 1",
        ),
        (
            "value + 2",
            (
                IntegerObjectiveExample(3, 6),
                IntegerObjectiveExample(-2, -4),
            ),
            "value * 2",
        ),
    ),
)
def test_generates_unique_exact_action(
    baseline: str,
    examples: tuple[IntegerObjectiveExample, ...],
    expected: str,
) -> None:
    actions = generate_arithmetic_actions(
        path="subject.py",
        source=source(baseline),
        function="transform",
        examples=examples,
    )

    exact = [item for item in actions if item.exact_on_examples]
    assert [item.expression_source for item in exact] == [expected]
    assert f"+    return {expected}\n" in exact[0].patch
    assert all(item.matched_examples for item in actions)


def test_disagreement_query_refines_ambiguous_squaring_examples() -> None:
    examples = (
        IntegerObjectiveExample(3, 9),
        IntegerObjectiveExample(-2, 4),
    )
    initial = generate_arithmetic_actions(
        path="subject.py",
        source=source("value * 2"),
        function="transform",
        examples=examples,
    )
    exact_initial = [item.expression_source for item in initial if item.exact_on_examples]

    query = choose_discriminating_input(initial, examples)
    refined = generate_arithmetic_actions(
        path="subject.py",
        source=source("value * 2"),
        function="transform",
        examples=(*examples, IntegerObjectiveExample(query, 0)),
    )
    exact_refined = [item.expression_source for item in refined if item.exact_on_examples]

    assert exact_initial == ["value + 6", "value * value"]
    assert query == 0
    assert exact_refined == ["value * value"]


def test_rejects_duplicate_inputs_and_complex_target_body() -> None:
    repeated = (
        IntegerObjectiveExample(1, 2),
        IntegerObjectiveExample(1, 4),
    )
    with pytest.raises(ValueError):
        generate_arithmetic_actions(
            path="subject.py",
            source=source("value - 1"),
            function="transform",
            examples=repeated,
        )

    complex_source = source("value - 1").replace(
        "    return value - 1",
        "    adjusted = value - 1\n    return adjusted",
    )
    with pytest.raises(ValueError):
        generate_arithmetic_actions(
            path="subject.py",
            source=complex_source,
            function="transform",
            examples=(IntegerObjectiveExample(1, 2),),
        )
