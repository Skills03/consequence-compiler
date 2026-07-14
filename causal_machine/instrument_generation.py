"""Generate minimal executable instruments from interfaces and counterexamples."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from typing import Mapping, Sequence


IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class IntegerCounterexample:
    input_value: int
    observed_value: int
    expected_value: int

    def __post_init__(self) -> None:
        values = (self.input_value, self.observed_value, self.expected_value)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("counterexample values must be integers")
        if self.observed_value == self.expected_value:
            raise ValueError("a counterexample must disagree with the expected value")


@dataclass(frozen=True)
class UnaryEqualityInstrument:
    module: str
    function: str

    def __post_init__(self) -> None:
        if IDENTIFIER.fullmatch(self.module) is None:
            raise ValueError("instrument module must be a top-level Python identifier")
        if IDENTIFIER.fullmatch(self.function) is None:
            raise ValueError("instrument function must be a Python identifier")

    @property
    def instrument_id(self) -> str:
        return f"call-equality:{self.module}:{self.function}"

    @property
    def description_cost(self) -> int:
        # One call, one equality, and the two names; numeric data belongs to the task.
        return 2 + len(self.module) + len(self.function)

    def render(self, counterexample: IntegerCounterexample) -> str:
        return self.render_values(
            counterexample.input_value,
            counterexample.expected_value,
        )

    def render_values(self, input_value: int, expected_value: int) -> str:
        values = (input_value, expected_value)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("instrument values must be integers")
        source = (
            f"from {self.module} import {self.function} as observed_function\n\n"
            "def check() -> bool:\n"
            f"    return observed_function({input_value!r}) == {expected_value!r}\n"
        )
        ast.parse(source)
        return source


def _is_int(annotation: ast.expr | None) -> bool:
    return isinstance(annotation, ast.Name) and annotation.id == "int"


def _is_unary_integer_interface(node: ast.FunctionDef) -> bool:
    positional = (*node.args.posonlyargs, *node.args.args)
    return (
        not node.name.startswith("_")
        and not node.decorator_list
        and len(positional) == 1
        and _is_int(positional[0].annotation)
        and _is_int(node.returns)
        and not node.args.defaults
        and not node.args.kwonlyargs
        and node.args.vararg is None
        and node.args.kwarg is None
    )


def generate_counterexample_instruments(
    sources: Mapping[str, str],
) -> tuple[UnaryEqualityInstrument, ...]:
    """Generate one equality-check schema per observable unary integer function."""
    instruments = []
    for raw_path, source in sorted(sources.items()):
        path = raw_path.replace("\\", "/")
        if "/" in path or not path.endswith(".py"):
            continue
        module = path.removesuffix(".py")
        if IDENTIFIER.fullmatch(module) is None:
            continue
        tree = ast.parse(source, filename=path)
        instruments.extend(
            UnaryEqualityInstrument(module, node.name)
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and _is_unary_integer_interface(node)
        )
    result = tuple(sorted(instruments, key=lambda item: item.instrument_id))
    identifiers = tuple(item.instrument_id for item in result)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("observable interfaces generated duplicate instruments")
    return result


__all__: Sequence[str] = (
    "IntegerCounterexample",
    "UnaryEqualityInstrument",
    "generate_counterexample_instruments",
)
