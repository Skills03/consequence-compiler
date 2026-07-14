"""Generate minimal arithmetic source interventions from objective examples."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import difflib
from typing import Literal, Sequence



@dataclass(frozen=True)
class IntegerObjectiveExample:
    input_value: int
    expected_value: int

    def __post_init__(self) -> None:
        values = (self.input_value, self.expected_value)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            raise TypeError("objective example values must be integers")


@dataclass(frozen=True)
class ArithmeticExpression:
    kind: Literal["constant", "add", "multiply", "square"]
    constant: int | None = None

    def __post_init__(self) -> None:
        if self.kind == "square":
            if self.constant is not None:
                raise ValueError("square expressions have no constant")
        elif isinstance(self.constant, bool) or not isinstance(self.constant, int):
            raise ValueError(f"{self.kind} expressions require an integer constant")

    @property
    def description_cost(self) -> int:
        return 1 if self.kind == "constant" else 3

    def source(self, variable: str) -> str:
        if self.kind == "constant":
            return repr(self.constant)
        if self.kind == "add":
            return f"{variable} + {self.constant!r}"
        if self.kind == "multiply":
            return f"{variable} * {self.constant!r}"
        return f"{variable} * {variable}"

    def evaluate(self, value: int) -> int:
        if self.kind == "constant":
            assert self.constant is not None
            return self.constant
        if self.kind == "add":
            assert self.constant is not None
            return value + self.constant
        if self.kind == "multiply":
            assert self.constant is not None
            return value * self.constant
        return value * value


@dataclass(frozen=True)
class GeneratedAction:
    expression: ArithmeticExpression
    expression_source: str
    patch: str
    matched_examples: tuple[int, ...]
    total_examples: int

    @property
    def exact_on_examples(self) -> bool:
        return len(self.matched_examples) == self.total_examples

    @property
    def description_cost(self) -> int:
        return self.expression.description_cost


def _derived_constants(examples: Sequence[IntegerObjectiveExample]) -> tuple[int, ...]:
    constants = {-1, 0, 1}
    for example in examples:
        constants.add(example.expected_value)
        constants.add(example.expected_value - example.input_value)
        if (
            example.input_value != 0
            and example.expected_value % example.input_value == 0
        ):
            constants.add(example.expected_value // example.input_value)
    return tuple(sorted(constants))


def _expression_grammar(
    examples: Sequence[IntegerObjectiveExample],
) -> tuple[ArithmeticExpression, ...]:
    constants = _derived_constants(examples)
    expressions = [
        *(ArithmeticExpression("constant", value) for value in constants),
        *(ArithmeticExpression("add", value) for value in constants),
        *(ArithmeticExpression("multiply", value) for value in constants),
        ArithmeticExpression("square"),
    ]
    return tuple(expressions)


def _target_return(
    source: str,
    function: str,
) -> tuple[ast.FunctionDef, ast.Return]:
    tree = ast.parse(source)
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function
    ]
    if len(matches) != 1:
        raise ValueError("target function must be a unique top-level function")
    target = matches[0]
    if len(target.body) != 1 or not isinstance(target.body[0], ast.Return):
        raise ValueError("target function must contain exactly one return statement")
    returned = target.body[0]
    if returned.value is None or returned.value.lineno != returned.value.end_lineno:
        raise ValueError("target return expression must occupy one source line")
    return target, returned


def _replace_return_expression(
    source: str,
    returned: ast.Return,
    expression_source: str,
) -> str:
    assert returned.value is not None
    lines = source.splitlines(keepends=True)
    index = returned.value.lineno - 1
    line = lines[index]
    lines[index] = (
        line[: returned.value.col_offset]
        + expression_source
        + line[returned.value.end_col_offset :]
    )
    result = "".join(lines)
    ast.parse(result)
    return result


def _unified_patch(path: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def generate_arithmetic_actions(
    *,
    path: str,
    source: str,
    function: str,
    examples: Sequence[IntegerObjectiveExample],
) -> tuple[GeneratedAction, ...]:
    """Generate every one-rule arithmetic patch matching at least one example."""
    rows = tuple(examples)
    if not rows:
        raise ValueError("at least one objective example is required")
    if len({item.input_value for item in rows}) != len(rows):
        raise ValueError("objective examples must have distinct inputs")
    target, returned = _target_return(source, function)
    positional = (*target.args.posonlyargs, *target.args.args)
    if len(positional) != 1:
        raise ValueError("target function must have exactly one positional argument")
    variable = positional[0].arg
    original = ast.get_source_segment(source, returned.value)
    actions = []
    seen_sources = set()
    for expression in _expression_grammar(rows):
        expression_source = expression.source(variable)
        if expression_source == original or expression_source in seen_sources:
            continue
        matched = tuple(
            index
            for index, example in enumerate(rows)
            if expression.evaluate(example.input_value) == example.expected_value
        )
        if not matched:
            continue
        seen_sources.add(expression_source)
        modified = _replace_return_expression(source, returned, expression_source)
        patch = _unified_patch(path, source, modified)
        if not patch:
            continue
        actions.append(
            GeneratedAction(
                expression,
                expression_source,
                patch,
                matched,
                len(rows),
            )
        )
    result = tuple(
        sorted(
            actions,
            key=lambda item: (
                item.description_cost,
                len(item.patch.encode("utf-8")),
                item.expression_source,
            ),
        )
    )
    if not result:
        raise ValueError("arithmetic grammar generated no relevant action")
    return result


def choose_discriminating_input(
    actions: Sequence[GeneratedAction],
    examples: Sequence[IntegerObjectiveExample],
    *,
    max_absolute_value: int = 32,
) -> int:
    """Choose the least-magnitude unseen input on which exact actions disagree."""
    if max_absolute_value < 0:
        raise ValueError("max_absolute_value must be nonnegative")
    exact = tuple(item for item in actions if item.exact_on_examples)
    if len(exact) < 2:
        raise ValueError("at least two exact actions are required for discrimination")
    used = {item.input_value for item in examples}
    search = [0]
    for magnitude in range(1, max_absolute_value + 1):
        search.extend((magnitude, -magnitude))
    for value in search:
        if value in used:
            continue
        predictions = {item.expression.evaluate(value) for item in exact}
        if len(predictions) > 1:
            return value
    raise ValueError("bounded search found no discriminating input")


__all__: Sequence[str] = (
    "ArithmeticExpression",
    "GeneratedAction",
    "IntegerObjectiveExample",
    "choose_discriminating_input",
    "generate_arithmetic_actions",
)
