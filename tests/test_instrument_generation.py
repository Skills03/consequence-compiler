import ast

import pytest

from causal_machine.instrument_generation import (
    IntegerCounterexample,
    UnaryEqualityInstrument,
    generate_counterexample_instruments,
)


SOURCE = """\
def transform(value: int) -> int:
    return value - 1

def identity(value: int) -> int:
    return value

def text(value: str) -> str:
    return value

def optional(value: int = 1) -> int:
    return value

class Hidden:
    def method(self, value: int) -> int:
        return value
"""


def test_generates_only_top_level_unary_integer_interfaces() -> None:
    instruments = generate_counterexample_instruments(
        {"subject.py": SOURCE, "nested/ignored.py": SOURCE, "notes.txt": SOURCE}
    )

    assert [item.instrument_id for item in instruments] == [
        "call-equality:subject:identity",
        "call-equality:subject:transform",
    ]


def test_instrument_is_deterministic_one_rule_program() -> None:
    instrument = UnaryEqualityInstrument("subject", "transform")
    counterexample = IntegerCounterexample(-3, -4, -2)

    source = instrument.render(counterexample)

    assert source == (
        "from subject import transform as observed_function\n\n"
        "def check() -> bool:\n"
        "    return observed_function(-3) == -2\n"
    )
    ast.parse(source)
    assert instrument.description_cost == 18


def test_generation_depends_on_interface_not_function_body() -> None:
    changed_body = SOURCE.replace("return value - 1", "return value * value")

    before = generate_counterexample_instruments({"subject.py": SOURCE})
    after = generate_counterexample_instruments({"subject.py": changed_body})

    assert before == after


def test_rejects_non_counterexample_and_boolean_values() -> None:
    with pytest.raises(ValueError):
        IntegerCounterexample(1, 2, 2)
    with pytest.raises(TypeError):
        IntegerCounterexample(True, 0, 1)
