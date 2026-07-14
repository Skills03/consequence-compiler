"""A safe, typed, executable DSL for object-scoped causal processes.

Programs are data, not source code. Conditions and effects are represented by
small, closed dataclass hierarchies and interpreted by :class:`Simulator`.
This keeps execution inspectable, serializable, and free from dynamic code
evaluation.

The central types are:

* :class:`Variable` for bool, discrete, int, and float state declarations;
* condition nodes such as :class:`Compare`, :class:`AllOf`, and :class:`Not`;
* deterministic, stochastic, delayed, and hierarchical effect nodes;
* :class:`ProcessProgram` for a validated process library; and
* :class:`Simulator` for seeded execution, time advancement, and rollouts.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from random import Random
from typing import Any, Iterable, Mapping, Sequence, TypeAlias


Scalar: TypeAlias = bool | int | float | str
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_FORMAT_NAME = "causal-process-dsl"
_FORMAT_VERSION = 1


class DSLValidationError(ValueError):
    """Raised when a process program is structurally or type invalid."""

    def __init__(self, errors: str | Iterable[str]) -> None:
        if isinstance(errors, str):
            normalized = (errors,)
        else:
            normalized = tuple(str(error) for error in errors)
        self.errors = normalized or ("invalid process program",)
        message = "invalid process program:\n" + "\n".join(
            f"- {error}" for error in self.errors
        )
        super().__init__(message)


class SimulationError(RuntimeError):
    """Raised when a valid program cannot be applied to a supplied state."""


class ValueType(str, Enum):
    BOOL = "bool"
    DISCRETE = "discrete"
    INT = "int"
    FLOAT = "float"


class CompareOp(str, Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


_COMPARE_ALIASES = {
    "==": CompareOp.EQ,
    "!=": CompareOp.NE,
    "<": CompareOp.LT,
    "<=": CompareOp.LE,
    ">": CompareOp.GT,
    ">=": CompareOp.GE,
}


def _valid_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(_IDENTIFIER.fullmatch(value))


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _validate_scalar(value: object, path: str = "value") -> None:
    if type(value) not in (bool, int, float, str):
        raise DSLValidationError(f"{path} must be a JSON scalar")
    if type(value) is float and not math.isfinite(value):
        raise DSLValidationError(f"{path} must be finite")


@dataclass(frozen=True)
class Variable:
    """Declare one state variable shared by every object scope.

    Discrete variables use string ``choices``. Numeric bounds are inclusive.
    Latent variables remain executable but are hidden by ``Simulator.observe``
    unless explicitly requested.
    """

    name: str
    kind: ValueType
    default: Scalar
    choices: tuple[str, ...] = ()
    minimum: int | float | None = None
    maximum: int | float | None = None
    latent: bool = False

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not _valid_identifier(self.name):
            errors.append(f"variable name {self.name!r} is not a valid identifier")
        try:
            kind = self.kind if isinstance(self.kind, ValueType) else ValueType(self.kind)
            object.__setattr__(self, "kind", kind)
        except (TypeError, ValueError):
            errors.append(f"variable {self.name!r} has unknown type {self.kind!r}")
            kind = None

        object.__setattr__(self, "choices", tuple(self.choices))
        if type(self.latent) is not bool:
            errors.append(f"variable {self.name!r} latent flag must be bool")

        if kind is ValueType.BOOL:
            if type(self.default) is not bool:
                errors.append(f"bool variable {self.name!r} requires a bool default")
            if self.choices or self.minimum is not None or self.maximum is not None:
                errors.append(
                    f"bool variable {self.name!r} cannot define choices or bounds"
                )
        elif kind is ValueType.DISCRETE:
            if not self.choices:
                errors.append(f"discrete variable {self.name!r} requires choices")
            if any(not isinstance(choice, str) for choice in self.choices):
                errors.append(f"discrete variable {self.name!r} choices must be strings")
            if len(set(self.choices)) != len(self.choices):
                errors.append(f"discrete variable {self.name!r} choices must be unique")
            if self.default not in self.choices:
                errors.append(
                    f"default for discrete variable {self.name!r} is outside choices"
                )
            if self.minimum is not None or self.maximum is not None:
                errors.append(f"discrete variable {self.name!r} cannot define bounds")
        elif kind is ValueType.INT:
            if not _is_int(self.default):
                errors.append(f"int variable {self.name!r} requires an int default")
            if self.choices:
                errors.append(f"int variable {self.name!r} cannot define choices")
            for label, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
                if bound is not None and not _is_int(bound):
                    errors.append(f"{label} for int variable {self.name!r} must be int")
        elif kind is ValueType.FLOAT:
            if not _is_number(self.default):
                errors.append(f"float variable {self.name!r} requires a finite default")
            if self.choices:
                errors.append(f"float variable {self.name!r} cannot define choices")
            for label, bound in (("minimum", self.minimum), ("maximum", self.maximum)):
                if bound is not None and not _is_number(bound):
                    errors.append(
                        f"{label} for float variable {self.name!r} must be finite"
                    )
            if _is_number(self.default):
                object.__setattr__(self, "default", float(self.default))
            if self.minimum is not None and _is_number(self.minimum):
                object.__setattr__(self, "minimum", float(self.minimum))
            if self.maximum is not None and _is_number(self.maximum):
                object.__setattr__(self, "maximum", float(self.maximum))

        if (
            self.minimum is not None
            and self.maximum is not None
            and _is_number(self.minimum)
            and _is_number(self.maximum)
            and self.minimum > self.maximum
        ):
            errors.append(f"variable {self.name!r} minimum exceeds maximum")
        if kind is not None and not errors:
            try:
                self.validate_value(self.default)
            except ValueError as error:
                errors.append(str(error))
        if errors:
            raise DSLValidationError(errors)

    @property
    def value_type(self) -> ValueType:
        return self.kind

    def normalize_value(self, value: Scalar) -> Scalar:
        self.validate_value(value)
        if self.kind is ValueType.FLOAT:
            return float(value)
        return value

    def validate_value(self, value: object) -> None:
        if self.kind is ValueType.BOOL:
            valid = type(value) is bool
        elif self.kind is ValueType.DISCRETE:
            valid = isinstance(value, str) and value in self.choices
        elif self.kind is ValueType.INT:
            valid = _is_int(value)
        else:
            valid = _is_number(value)
        if not valid:
            raise ValueError(
                f"value {value!r} is invalid for {self.kind.value} variable {self.name!r}"
            )
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"value for variable {self.name!r} is below minimum")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"value for variable {self.name!r} is above maximum")


VariableSpec = Variable


class OperandNode:
    """Marker base class for safe value operands."""


@dataclass(frozen=True)
class Literal(OperandNode):
    value: Scalar

    def __post_init__(self) -> None:
        _validate_scalar(self.value, "literal")


@dataclass(frozen=True)
class Ref(OperandNode):
    """Reference a variable through a process object parameter."""

    variable: str
    object_ref: str = "self"

    def __post_init__(self) -> None:
        errors = []
        if not _valid_identifier(self.variable):
            errors.append(f"reference variable {self.variable!r} is invalid")
        if not _valid_identifier(self.object_ref):
            errors.append(f"object reference {self.object_ref!r} is invalid")
        if errors:
            raise DSLValidationError(errors)


VariableRef = Ref
Operand: TypeAlias = Literal | Ref


def _as_operand(value: Operand | Scalar) -> Operand:
    if isinstance(value, (Literal, Ref)):
        return value
    return Literal(value)


class ConditionNode:
    """Marker base class for closed condition nodes."""


@dataclass(frozen=True)
class Always(ConditionNode):
    pass


@dataclass(frozen=True)
class IsTrue(ConditionNode):
    ref: Ref
    expected: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.ref, Ref):
            raise DSLValidationError("IsTrue.ref must be a Ref")
        if type(self.expected) is not bool:
            raise DSLValidationError("IsTrue.expected must be bool")


@dataclass(frozen=True)
class Compare(ConditionNode):
    left: Operand | Scalar
    op: CompareOp
    right: Operand | Scalar

    def __post_init__(self) -> None:
        object.__setattr__(self, "left", _as_operand(self.left))
        object.__setattr__(self, "right", _as_operand(self.right))
        try:
            if isinstance(self.op, CompareOp):
                operator = self.op
            elif str(self.op) in _COMPARE_ALIASES:
                operator = _COMPARE_ALIASES[str(self.op)]
            else:
                operator = CompareOp(self.op)
            object.__setattr__(self, "op", operator)
        except (TypeError, ValueError):
            raise DSLValidationError(f"unknown comparison operator {self.op!r}") from None


@dataclass(frozen=True)
class AllOf(ConditionNode):
    conditions: tuple[ConditionNode, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "conditions", tuple(self.conditions))
        if not self.conditions:
            raise DSLValidationError("AllOf requires at least one condition")
        if any(not isinstance(item, ConditionNode) for item in self.conditions):
            raise DSLValidationError("AllOf accepts only condition nodes")


@dataclass(frozen=True)
class AnyOf(ConditionNode):
    conditions: tuple[ConditionNode, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "conditions", tuple(self.conditions))
        if not self.conditions:
            raise DSLValidationError("AnyOf requires at least one condition")
        if any(not isinstance(item, ConditionNode) for item in self.conditions):
            raise DSLValidationError("AnyOf accepts only condition nodes")


@dataclass(frozen=True)
class Not(ConditionNode):
    condition: ConditionNode

    def __post_init__(self) -> None:
        if not isinstance(self.condition, ConditionNode):
            raise DSLValidationError("Not.condition must be a condition node")


Condition: TypeAlias = Always | IsTrue | Compare | AllOf | AnyOf | Not
And = AllOf
Or = AnyOf
ComparisonOperator = CompareOp


class EffectNode:
    """Marker base class for closed effect nodes."""


@dataclass(frozen=True)
class SetEffect(EffectNode):
    target: Ref
    value: Operand | Scalar

    def __post_init__(self) -> None:
        if not isinstance(self.target, Ref):
            raise DSLValidationError("SetEffect.target must be a Ref")
        object.__setattr__(self, "value", _as_operand(self.value))


@dataclass(frozen=True)
class IncrementEffect(EffectNode):
    target: Ref
    amount: Operand | int | float

    def __post_init__(self) -> None:
        if not isinstance(self.target, Ref):
            raise DSLValidationError("IncrementEffect.target must be a Ref")
        object.__setattr__(self, "amount", _as_operand(self.amount))


@dataclass(frozen=True)
class ToggleEffect(EffectNode):
    target: Ref

    def __post_init__(self) -> None:
        if not isinstance(self.target, Ref):
            raise DSLValidationError("ToggleEffect.target must be a Ref")


@dataclass(frozen=True)
class ConditionalEffect(EffectNode):
    condition: ConditionNode
    then_effects: tuple[EffectNode, ...]
    else_effects: tuple[EffectNode, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "then_effects", tuple(self.then_effects))
        object.__setattr__(self, "else_effects", tuple(self.else_effects))
        if not isinstance(self.condition, ConditionNode):
            raise DSLValidationError("ConditionalEffect.condition must be a condition")
        if not self.then_effects and not self.else_effects:
            raise DSLValidationError("ConditionalEffect requires at least one effect")
        if any(
            not isinstance(effect, EffectNode)
            for effect in self.then_effects + self.else_effects
        ):
            raise DSLValidationError("ConditionalEffect accepts only effect nodes")


@dataclass(frozen=True)
class WeightedOutcome:
    weight: float
    effects: tuple[EffectNode, ...] = ()
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "effects", tuple(self.effects))
        if not _is_number(self.weight) or float(self.weight) <= 0.0:
            raise DSLValidationError("stochastic outcome weight must be finite and positive")
        object.__setattr__(self, "weight", float(self.weight))
        if not isinstance(self.label, str):
            raise DSLValidationError("stochastic outcome label must be a string")
        if any(not isinstance(effect, EffectNode) for effect in self.effects):
            raise DSLValidationError("stochastic outcomes accept only effect nodes")


@dataclass(frozen=True)
class StochasticEffect(EffectNode):
    outcomes: tuple[WeightedOutcome, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        if not self.outcomes:
            raise DSLValidationError("StochasticEffect requires at least one outcome")
        if any(not isinstance(outcome, WeightedOutcome) for outcome in self.outcomes):
            raise DSLValidationError("StochasticEffect accepts only WeightedOutcome values")


@dataclass(frozen=True)
class DelayedEffect(EffectNode):
    delay: int
    effects: tuple[EffectNode, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "effects", tuple(self.effects))
        if not _is_int(self.delay) or self.delay <= 0:
            raise DSLValidationError("DelayedEffect.delay must be a positive integer")
        if not self.effects:
            raise DSLValidationError("DelayedEffect requires at least one effect")
        if any(not isinstance(effect, EffectNode) for effect in self.effects):
            raise DSLValidationError("DelayedEffect accepts only effect nodes")


@dataclass(frozen=True)
class ParameterBinding:
    """Bind a callee parameter to a parameter in the calling process."""

    parameter: str
    object_ref: str

    def __post_init__(self) -> None:
        if not _valid_identifier(self.parameter):
            raise DSLValidationError(f"callee parameter {self.parameter!r} is invalid")
        if not _valid_identifier(self.object_ref):
            raise DSLValidationError(f"caller object reference {self.object_ref!r} is invalid")


@dataclass(frozen=True)
class CallEffect(EffectNode):
    process: str
    bindings: tuple[ParameterBinding, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", tuple(self.bindings))
        if not _valid_identifier(self.process):
            raise DSLValidationError(f"called process name {self.process!r} is invalid")
        if any(not isinstance(binding, ParameterBinding) for binding in self.bindings):
            raise DSLValidationError("CallEffect accepts only ParameterBinding values")


Effect: TypeAlias = (
    SetEffect
    | IncrementEffect
    | ToggleEffect
    | ConditionalEffect
    | StochasticEffect
    | DelayedEffect
    | CallEffect
)
Set = SetEffect
Increment = IncrementEffect
Toggle = ToggleEffect
Choose = StochasticEffect
Delay = DelayedEffect
Call = CallEffect


@dataclass(frozen=True)
class Process:
    """An executable guarded process over named object parameters."""

    name: str
    effects: tuple[EffectNode, ...] = ()
    condition: ConditionNode = field(default_factory=Always)
    parameters: tuple[str, ...] = ("self",)

    def __post_init__(self) -> None:
        object.__setattr__(self, "effects", tuple(self.effects))
        object.__setattr__(self, "parameters", tuple(self.parameters))
        errors = []
        if not _valid_identifier(self.name):
            errors.append(f"process name {self.name!r} is invalid")
        if any(not _valid_identifier(parameter) for parameter in self.parameters):
            errors.append(f"process {self.name!r} has an invalid parameter")
        if len(set(self.parameters)) != len(self.parameters):
            errors.append(f"process {self.name!r} has duplicate parameters")
        if not isinstance(self.condition, ConditionNode):
            errors.append(f"process {self.name!r} condition is invalid")
        if any(not isinstance(effect, EffectNode) for effect in self.effects):
            errors.append(f"process {self.name!r} contains an invalid effect")
        if errors:
            raise DSLValidationError(errors)


@dataclass(frozen=True)
class ComplexityReport:
    variable_bits: float
    condition_bits: float
    effect_bits: float
    process_bits: float
    hierarchy_bits: float
    total_bits: float


@dataclass(frozen=True)
class MDLReport:
    model_bits: float
    data_bits: float
    total_bits: float


@dataclass(frozen=True)
class ProcessProgram:
    """A validated, serializable collection of typed processes."""

    variables: tuple[Variable, ...]
    processes: tuple[Process, ...]
    name: str = "causal_process"
    entrypoint: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", tuple(self.variables))
        object.__setattr__(self, "processes", tuple(self.processes))
        self.validate()

    @property
    def variable_map(self) -> dict[str, Variable]:
        return {variable.name: variable for variable in self.variables}

    @property
    def process_map(self) -> dict[str, Process]:
        return {process.name: process for process in self.processes}

    def validate(self) -> None:
        _ProgramValidator(self).validate()

    def complexity(self) -> ComplexityReport:
        return _complexity(self)

    @property
    def description_length_bits(self) -> float:
        return self.complexity().total_bits

    def mdl(self, data_bits: float = 0.0) -> MDLReport:
        if not _is_number(data_bits) or float(data_bits) < 0.0:
            raise ValueError("data_bits must be finite and non-negative")
        model_bits = self.description_length_bits
        return MDLReport(
            model_bits=model_bits,
            data_bits=float(data_bits),
            total_bits=model_bits + float(data_bits),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _FORMAT_NAME,
            "version": _FORMAT_VERSION,
            "name": self.name,
            "entrypoint": self.entrypoint,
            "variables": [_variable_to_data(variable) for variable in self.variables],
            "processes": [_process_to_data(process) for process in self.processes],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ProcessProgram:
        data = _mapping(payload, "program")
        _keys(
            data,
            required={"format", "version", "name", "entrypoint", "variables", "processes"},
            path="program",
        )
        if data["format"] != _FORMAT_NAME:
            raise DSLValidationError("unsupported process DSL format")
        if data["version"] != _FORMAT_VERSION:
            raise DSLValidationError("unsupported process DSL version")
        variables_data = _list(data["variables"], "program.variables")
        processes_data = _list(data["processes"], "program.processes")
        return cls(
            variables=tuple(
                _variable_from_data(item, f"program.variables[{index}]")
                for index, item in enumerate(variables_data)
            ),
            processes=tuple(
                _process_from_data(item, f"program.processes[{index}]")
                for index, item in enumerate(processes_data)
            ),
            name=data["name"],
            entrypoint=data["entrypoint"],
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, payload: str) -> ProcessProgram:
        if not isinstance(payload, str):
            raise TypeError("JSON payload must be a string")
        try:
            data = json.loads(payload, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as error:
            raise DSLValidationError(f"invalid JSON: {error}") from error
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ProcessProgram:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


Program = ProcessProgram
CausalProcessProgram = ProcessProgram


class _ProgramValidator:
    def __init__(self, program: ProcessProgram) -> None:
        self.program = program
        self.variables: dict[str, Variable] = {}
        self.processes: dict[str, Process] = {}
        self.errors: list[str] = []

    def validate(self) -> None:
        if not _valid_identifier(self.program.name):
            self.errors.append(f"program name {self.program.name!r} is invalid")
        for variable in self.program.variables:
            if not isinstance(variable, Variable):
                self.errors.append("program variables must be Variable values")
                continue
            if variable.name in self.variables:
                self.errors.append(f"duplicate variable {variable.name!r}")
            self.variables[variable.name] = variable
        for process in self.program.processes:
            if not isinstance(process, Process):
                self.errors.append("program processes must be Process values")
                continue
            if process.name in self.processes:
                self.errors.append(f"duplicate process {process.name!r}")
            self.processes[process.name] = process
        if not self.program.variables:
            self.errors.append("program must declare at least one variable")
        if not self.program.processes:
            self.errors.append("program must declare at least one process")
        if self.program.entrypoint is not None:
            if not isinstance(self.program.entrypoint, str):
                self.errors.append("program entrypoint must be a process name or null")
            elif self.program.entrypoint not in self.processes:
                self.errors.append(
                    f"entrypoint {self.program.entrypoint!r} is not a declared process"
                )

        for process in self.processes.values():
            self._condition(process.condition, process, f"process {process.name}.condition")
            self._effects(process.effects, process, f"process {process.name}.effects")
        self._cycles()
        if self.errors:
            raise DSLValidationError(self.errors)

    def _ref(self, ref: Ref, process: Process, path: str) -> Variable | None:
        if ref.object_ref not in process.parameters:
            self.errors.append(
                f"{path} uses undeclared object parameter {ref.object_ref!r}"
            )
        variable = self.variables.get(ref.variable)
        if variable is None:
            self.errors.append(f"{path} references unknown variable {ref.variable!r}")
        return variable

    def _operand(
        self, operand: Operand, process: Process, path: str
    ) -> tuple[ValueType | None, Variable | None]:
        if isinstance(operand, Ref):
            variable = self._ref(operand, process, path)
            return (variable.kind if variable else None, variable)
        if isinstance(operand, Literal):
            if type(operand.value) is bool:
                return ValueType.BOOL, None
            if type(operand.value) is int:
                return ValueType.INT, None
            if type(operand.value) is float:
                return ValueType.FLOAT, None
            return ValueType.DISCRETE, None
        self.errors.append(f"{path} is not an operand")
        return None, None

    def _condition(self, condition: ConditionNode, process: Process, path: str) -> None:
        if isinstance(condition, Always):
            return
        if isinstance(condition, IsTrue):
            variable = self._ref(condition.ref, process, f"{path}.ref")
            if variable is not None and variable.kind is not ValueType.BOOL:
                self.errors.append(f"{path} requires a bool variable")
            return
        if isinstance(condition, Compare):
            left_kind, left_variable = self._operand(
                condition.left, process, f"{path}.left"
            )
            right_kind, right_variable = self._operand(
                condition.right, process, f"{path}.right"
            )
            if left_variable is not None and isinstance(condition.right, Literal):
                self._literal_for_variable(condition.right, left_variable, f"{path}.right")
            if right_variable is not None and isinstance(condition.left, Literal):
                self._literal_for_variable(condition.left, right_variable, f"{path}.left")
            numeric = {ValueType.INT, ValueType.FLOAT}
            compatible = left_kind == right_kind or (
                left_kind in numeric and right_kind in numeric
            )
            if left_kind is not None and right_kind is not None and not compatible:
                self.errors.append(f"{path} compares incompatible operand types")
            if condition.op not in (CompareOp.EQ, CompareOp.NE):
                if left_kind not in numeric or right_kind not in numeric:
                    self.errors.append(f"{path} ordered comparison requires numeric operands")
            return
        if isinstance(condition, (AllOf, AnyOf)):
            for index, child in enumerate(condition.conditions):
                self._condition(child, process, f"{path}[{index}]")
            return
        if isinstance(condition, Not):
            self._condition(condition.condition, process, f"{path}.not")
            return
        self.errors.append(f"{path} has an unknown condition node")

    def _literal_for_variable(
        self, literal: Literal, variable: Variable, path: str
    ) -> None:
        try:
            variable.validate_value(literal.value)
        except ValueError as error:
            self.errors.append(f"{path}: {error}")

    def _assignment(
        self,
        target: Ref,
        value: Operand,
        process: Process,
        path: str,
    ) -> None:
        target_variable = self._ref(target, process, f"{path}.target")
        source_kind, _ = self._operand(value, process, f"{path}.value")
        if target_variable is None or source_kind is None:
            return
        if isinstance(value, Literal):
            self._literal_for_variable(value, target_variable, f"{path}.value")
            return
        numeric = {ValueType.INT, ValueType.FLOAT}
        compatible = target_variable.kind == source_kind or (
            target_variable.kind is ValueType.FLOAT and source_kind in numeric
        )
        if not compatible:
            self.errors.append(f"{path} assigns an incompatible value type")

    def _effects(
        self, effects: Sequence[EffectNode], process: Process, path: str
    ) -> None:
        for index, effect in enumerate(effects):
            effect_path = f"{path}[{index}]"
            if isinstance(effect, SetEffect):
                self._assignment(
                    effect.target, effect.value, process, effect_path
                )
            elif isinstance(effect, IncrementEffect):
                target = self._ref(effect.target, process, f"{effect_path}.target")
                amount_kind, _ = self._operand(
                    effect.amount, process, f"{effect_path}.amount"
                )
                if target is not None and target.kind not in (
                    ValueType.INT,
                    ValueType.FLOAT,
                ):
                    self.errors.append(f"{effect_path} target must be numeric")
                if amount_kind not in (None, ValueType.INT, ValueType.FLOAT):
                    self.errors.append(f"{effect_path} amount must be numeric")
                if (
                    target is not None
                    and target.kind is ValueType.INT
                    and amount_kind is ValueType.FLOAT
                ):
                    self.errors.append(f"{effect_path} cannot add float to int")
            elif isinstance(effect, ToggleEffect):
                target = self._ref(effect.target, process, f"{effect_path}.target")
                if target is not None and target.kind is not ValueType.BOOL:
                    self.errors.append(f"{effect_path} target must be bool")
            elif isinstance(effect, ConditionalEffect):
                self._condition(effect.condition, process, f"{effect_path}.condition")
                self._effects(effect.then_effects, process, f"{effect_path}.then")
                self._effects(effect.else_effects, process, f"{effect_path}.else")
            elif isinstance(effect, StochasticEffect):
                for outcome_index, outcome in enumerate(effect.outcomes):
                    self._effects(
                        outcome.effects,
                        process,
                        f"{effect_path}.outcomes[{outcome_index}]",
                    )
            elif isinstance(effect, DelayedEffect):
                self._effects(effect.effects, process, f"{effect_path}.delayed")
            elif isinstance(effect, CallEffect):
                callee = self.processes.get(effect.process)
                if callee is None:
                    self.errors.append(
                        f"{effect_path} calls unknown process {effect.process!r}"
                    )
                    continue
                bindings = effect.bindings or tuple(
                    ParameterBinding(parameter, parameter)
                    for parameter in callee.parameters
                    if parameter in process.parameters
                )
                names = [binding.parameter for binding in bindings]
                if len(names) != len(set(names)):
                    self.errors.append(f"{effect_path} has duplicate callee bindings")
                if set(names) != set(callee.parameters):
                    self.errors.append(
                        f"{effect_path} must bind exactly {callee.parameters!r}"
                    )
                for binding in bindings:
                    if binding.object_ref not in process.parameters:
                        self.errors.append(
                            f"{effect_path} uses unknown caller parameter "
                            f"{binding.object_ref!r}"
                        )
            else:
                self.errors.append(f"{effect_path} has an unknown effect node")

    def _cycles(self) -> None:
        graph = {
            name: set(_called_processes(process.effects))
            for name, process in self.processes.items()
        }
        visiting: list[str] = []
        complete: set[str] = set()

        def visit(name: str) -> None:
            if name in complete:
                return
            if name in visiting:
                start = visiting.index(name)
                cycle = visiting[start:] + [name]
                self.errors.append(
                    "hierarchical process cycle: " + " -> ".join(cycle)
                )
                return
            visiting.append(name)
            for child in sorted(graph.get(name, ())):
                if child in self.processes:
                    visit(child)
            visiting.pop()
            complete.add(name)

        for process_name in sorted(self.processes):
            visit(process_name)


def _called_processes(effects: Sequence[EffectNode]) -> Iterable[str]:
    for effect in effects:
        if isinstance(effect, CallEffect):
            yield effect.process
        elif isinstance(effect, ConditionalEffect):
            yield from _called_processes(effect.then_effects)
            yield from _called_processes(effect.else_effects)
        elif isinstance(effect, StochasticEffect):
            for outcome in effect.outcomes:
                yield from _called_processes(outcome.effects)
        elif isinstance(effect, DelayedEffect):
            yield from _called_processes(effect.effects)


def _identifier_bits(value: str) -> float:
    return 4.0 + 8.0 * len(value.encode("utf-8"))


def _literal_bits(value: Scalar) -> float:
    if type(value) is bool:
        return 1.0
    if type(value) is int:
        return 2.0 + math.ceil(math.log2(abs(value) + 2.0))
    if type(value) is float:
        return 64.0
    return _identifier_bits(value)


def _operand_bits(operand: Operand) -> float:
    if isinstance(operand, Literal):
        return 1.0 + _literal_bits(operand.value)
    return 1.0 + _identifier_bits(operand.variable) + _identifier_bits(operand.object_ref)


def _condition_bits(condition: ConditionNode) -> float:
    if isinstance(condition, Always):
        return 1.0
    if isinstance(condition, IsTrue):
        return 2.0 + _operand_bits(condition.ref) + 1.0
    if isinstance(condition, Compare):
        return 4.0 + _operand_bits(condition.left) + _operand_bits(condition.right)
    if isinstance(condition, (AllOf, AnyOf)):
        return 3.0 + sum(_condition_bits(child) for child in condition.conditions)
    if isinstance(condition, Not):
        return 2.0 + _condition_bits(condition.condition)
    return 0.0


def _effect_costs(effects: Sequence[EffectNode]) -> tuple[float, float]:
    effect_bits = 0.0
    hierarchy_bits = 0.0
    for effect in effects:
        if isinstance(effect, SetEffect):
            effect_bits += 3.0 + _operand_bits(effect.target) + _operand_bits(effect.value)
        elif isinstance(effect, IncrementEffect):
            effect_bits += 3.0 + _operand_bits(effect.target) + _operand_bits(effect.amount)
        elif isinstance(effect, ToggleEffect):
            effect_bits += 3.0 + _operand_bits(effect.target)
        elif isinstance(effect, ConditionalEffect):
            effect_bits += 4.0 + _condition_bits(effect.condition)
            nested_effects, nested_hierarchy = _effect_costs(
                effect.then_effects + effect.else_effects
            )
            effect_bits += nested_effects
            hierarchy_bits += nested_hierarchy
        elif isinstance(effect, StochasticEffect):
            effect_bits += 4.0
            for outcome in effect.outcomes:
                effect_bits += 64.0 + _identifier_bits(outcome.label)
                nested_effects, nested_hierarchy = _effect_costs(outcome.effects)
                effect_bits += nested_effects
                hierarchy_bits += nested_hierarchy
        elif isinstance(effect, DelayedEffect):
            effect_bits += 4.0 + _literal_bits(effect.delay)
            nested_effects, nested_hierarchy = _effect_costs(effect.effects)
            effect_bits += nested_effects
            hierarchy_bits += nested_hierarchy
        elif isinstance(effect, CallEffect):
            effect_bits += 3.0
            hierarchy_bits += _identifier_bits(effect.process)
            hierarchy_bits += sum(
                _identifier_bits(binding.parameter)
                + _identifier_bits(binding.object_ref)
                for binding in effect.bindings
            )
    return effect_bits, hierarchy_bits


def _complexity(program: ProcessProgram) -> ComplexityReport:
    variable_bits = 0.0
    for variable in program.variables:
        variable_bits += 5.0 + _identifier_bits(variable.name)
        variable_bits += _literal_bits(variable.default)
        variable_bits += sum(_literal_bits(choice) for choice in variable.choices)
        if variable.minimum is not None:
            variable_bits += _literal_bits(variable.minimum)
        if variable.maximum is not None:
            variable_bits += _literal_bits(variable.maximum)
        variable_bits += 1.0

    process_bits = _identifier_bits(program.name)
    condition_bits = 0.0
    effect_bits = 0.0
    hierarchy_bits = 0.0
    for process in program.processes:
        process_bits += 4.0 + _identifier_bits(process.name)
        process_bits += sum(_identifier_bits(item) for item in process.parameters)
        condition_bits += _condition_bits(process.condition)
        effects, hierarchy = _effect_costs(process.effects)
        effect_bits += effects
        hierarchy_bits += hierarchy
    total = variable_bits + condition_bits + effect_bits + process_bits + hierarchy_bits
    return ComplexityReport(
        variable_bits=variable_bits,
        condition_bits=condition_bits,
        effect_bits=effect_bits,
        process_bits=process_bits,
        hierarchy_bits=hierarchy_bits,
        total_bits=total,
    )


@dataclass
class ObjectState:
    """Mutable values for one object identity; simulators copy before writing."""

    object_id: str
    values: dict[str, Scalar]

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id:
            raise ValueError("object_id must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise TypeError("ObjectState.values must be a mapping")
        self.values = dict(self.values)
        for name, value in self.values.items():
            if not isinstance(name, str):
                raise ValueError("object state variable names must be strings")
            _validate_scalar(value, f"object {self.object_id}.{name}")

    def clone(self) -> ObjectState:
        return ObjectState(self.object_id, dict(self.values))


@dataclass(frozen=True)
class ObjectBinding:
    parameter: str
    object_id: str

    def __post_init__(self) -> None:
        if not _valid_identifier(self.parameter):
            raise ValueError(f"invocation parameter {self.parameter!r} is invalid")
        if not isinstance(self.object_id, str) or not self.object_id:
            raise ValueError("bound object_id must be a non-empty string")


@dataclass(frozen=True)
class ScheduledEffect:
    due_time: int
    sequence: int
    process: str
    effects: tuple[EffectNode, ...]
    bindings: tuple[ObjectBinding, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "effects", tuple(self.effects))
        object.__setattr__(self, "bindings", tuple(self.bindings))
        if not _is_int(self.due_time) or self.due_time < 0:
            raise ValueError("scheduled due_time must be a non-negative integer")
        if not _is_int(self.sequence) or self.sequence < 0:
            raise ValueError("scheduled sequence must be a non-negative integer")
        if not _valid_identifier(self.process):
            raise ValueError("scheduled process name is invalid")
        if any(not isinstance(effect, EffectNode) for effect in self.effects):
            raise ValueError("scheduled effects must be effect nodes")
        if any(not isinstance(binding, ObjectBinding) for binding in self.bindings):
            raise ValueError("scheduled bindings must be ObjectBinding values")


@dataclass
class WorldState:
    """A simulation snapshot, including its deterministic temporal queue."""

    objects: dict[str, ObjectState]
    time: int = 0
    pending: list[ScheduledEffect] = field(default_factory=list)
    next_sequence: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.objects, Mapping):
            raise TypeError("WorldState.objects must be a mapping")
        normalized: dict[str, ObjectState] = {}
        for object_id, state in self.objects.items():
            if isinstance(state, ObjectState):
                item = state.clone()
            elif isinstance(state, Mapping):
                item = ObjectState(object_id, dict(state))
            else:
                raise TypeError("world objects must be ObjectState values or mappings")
            if item.object_id != object_id:
                raise ValueError("world object key must match ObjectState.object_id")
            normalized[object_id] = item
        self.objects = normalized
        self.pending = list(self.pending)
        if not _is_int(self.time) or self.time < 0:
            raise ValueError("world time must be a non-negative integer")
        if not _is_int(self.next_sequence) or self.next_sequence < 0:
            raise ValueError("next_sequence must be a non-negative integer")
        if any(not isinstance(item, ScheduledEffect) for item in self.pending):
            raise ValueError("pending queue accepts only ScheduledEffect values")

    def clone(self) -> WorldState:
        return WorldState(
            objects={name: state.clone() for name, state in self.objects.items()},
            time=self.time,
            pending=list(self.pending),
            next_sequence=self.next_sequence,
        )

    def get(self, object_id: str, variable: str) -> Scalar:
        try:
            return self.objects[object_id].values[variable]
        except KeyError as error:
            raise KeyError(f"unknown state location {object_id}.{variable}") from error

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _FORMAT_NAME + "-state",
            "version": _FORMAT_VERSION,
            "time": self.time,
            "next_sequence": self.next_sequence,
            "objects": [
                {
                    "object_id": object_id,
                    "values": {
                        name: state.values[name] for name in sorted(state.values)
                    },
                }
                for object_id, state in sorted(self.objects.items())
            ],
            "pending": [_scheduled_to_data(item) for item in self.pending],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WorldState:
        data = _mapping(payload, "state")
        _keys(
            data,
            required={
                "format",
                "version",
                "time",
                "next_sequence",
                "objects",
                "pending",
            },
            path="state",
        )
        if data["format"] != _FORMAT_NAME + "-state":
            raise DSLValidationError("unsupported process state format")
        if data["version"] != _FORMAT_VERSION:
            raise DSLValidationError("unsupported process state version")
        objects: dict[str, ObjectState] = {}
        for index, raw_object in enumerate(_list(data["objects"], "state.objects")):
            path = f"state.objects[{index}]"
            item = _mapping(raw_object, path)
            _keys(item, required={"object_id", "values"}, path=path)
            values = _mapping(item["values"], f"{path}.values")
            object_state = ObjectState(item["object_id"], dict(values))
            if object_state.object_id in objects:
                raise DSLValidationError(f"duplicate object {object_state.object_id!r}")
            objects[object_state.object_id] = object_state
        pending = tuple(
            _scheduled_from_data(item, f"state.pending[{index}]")
            for index, item in enumerate(_list(data["pending"], "state.pending"))
        )
        return cls(
            objects=objects,
            time=data["time"],
            pending=list(pending),
            next_sequence=data["next_sequence"],
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, sort_keys=True, allow_nan=False
        )

    @classmethod
    def from_json(cls, payload: str) -> WorldState:
        try:
            data = json.loads(payload, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as error:
            raise DSLValidationError(f"invalid state JSON: {error}") from error
        return cls.from_dict(data)


@dataclass(frozen=True)
class ProcessInvocation:
    process: str
    bindings: tuple[ObjectBinding, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", tuple(self.bindings))
        if not _valid_identifier(self.process):
            raise ValueError(f"invoked process name {self.process!r} is invalid")
        if any(not isinstance(binding, ObjectBinding) for binding in self.bindings):
            raise TypeError("invocation bindings must be ObjectBinding values")
        names = [binding.parameter for binding in self.bindings]
        if len(names) != len(set(names)):
            raise ValueError("invocation contains duplicate parameter bindings")

    @classmethod
    def bind(cls, process: str, **bindings: str) -> ProcessInvocation:
        return cls(
            process,
            tuple(ObjectBinding(name, object_id) for name, object_id in bindings.items()),
        )


@dataclass(frozen=True)
class TraceEvent:
    time: int
    kind: str
    process: str
    object_id: str | None = None
    variable: str | None = None
    before: Scalar | None = None
    after: Scalar | None = None
    detail: str = ""


@dataclass(frozen=True)
class SimulationResult:
    state: WorldState
    trace: tuple[TraceEvent, ...]
    fired: bool


@dataclass(frozen=True)
class RolloutResult:
    states: tuple[WorldState, ...]
    trace: tuple[TraceEvent, ...]

    @property
    def final_state(self) -> WorldState:
        return self.states[-1]


class Simulator:
    """Interpret a validated program with deterministic seeded randomness.

    Public execution methods never mutate their input state. A delayed effect
    scheduled at time ``t`` with delay ``n`` is applied when the world advances
    to ``t + n``. Events due at the same time execute in scheduling order.
    """

    def __init__(self, program: ProcessProgram, *, seed: int = 0) -> None:
        if not isinstance(program, ProcessProgram):
            raise TypeError("program must be a ProcessProgram")
        if not _is_int(seed):
            raise TypeError("seed must be an integer")
        program.validate()
        self.program = program
        self.random = Random(seed)
        self.seed = seed
        self._variables = program.variable_map
        self._processes = program.process_map

    def initial_state(
        self,
        objects: Mapping[str, Mapping[str, Scalar] | ObjectState],
        *,
        time: int = 0,
    ) -> WorldState:
        if not isinstance(objects, Mapping):
            raise TypeError("objects must be a mapping")
        normalized: dict[str, ObjectState] = {}
        for object_id, raw_state in objects.items():
            if isinstance(raw_state, ObjectState):
                if raw_state.object_id != object_id:
                    raise SimulationError("object key does not match ObjectState.object_id")
                supplied = raw_state.values
            elif isinstance(raw_state, Mapping):
                supplied = raw_state
            else:
                raise TypeError("object values must be mappings or ObjectState values")
            unknown = set(supplied) - set(self._variables)
            if unknown:
                raise SimulationError(
                    f"object {object_id!r} has unknown variables {sorted(unknown)!r}"
                )
            values = {
                name: variable.normalize_value(supplied.get(name, variable.default))
                for name, variable in self._variables.items()
            }
            normalized[object_id] = ObjectState(object_id, values)
        state = WorldState(normalized, time=time)
        self.validate_state(state)
        return state

    def validate_state(self, state: WorldState) -> None:
        if not isinstance(state, WorldState):
            raise TypeError("state must be a WorldState")
        errors: list[str] = []
        expected_variables = set(self._variables)
        for object_id, object_state in state.objects.items():
            actual_variables = set(object_state.values)
            missing = expected_variables - actual_variables
            unknown = actual_variables - expected_variables
            if missing:
                errors.append(f"object {object_id!r} is missing {sorted(missing)!r}")
            if unknown:
                errors.append(f"object {object_id!r} has unknown {sorted(unknown)!r}")
            for name in expected_variables & actual_variables:
                try:
                    self._variables[name].validate_value(object_state.values[name])
                except ValueError as error:
                    errors.append(f"object {object_id!r}: {error}")
        sequences: set[int] = set()
        for item in state.pending:
            if item.sequence in sequences:
                errors.append(f"duplicate pending sequence {item.sequence}")
            sequences.add(item.sequence)
            if item.due_time < state.time:
                errors.append(f"pending event {item.sequence} is overdue")
            process = self._processes.get(item.process)
            if process is None:
                errors.append(f"pending event calls unknown process {item.process!r}")
                continue
            binding_names = {binding.parameter for binding in item.bindings}
            if binding_names != set(process.parameters):
                errors.append(f"pending event {item.sequence} has invalid bindings")
            for binding in item.bindings:
                if binding.object_id not in state.objects:
                    errors.append(
                        f"pending event {item.sequence} references unknown object "
                        f"{binding.object_id!r}"
                    )
        if state.pending and state.next_sequence <= max(sequences):
            errors.append("next_sequence must exceed all pending event sequences")
        if errors:
            raise SimulationError("invalid world state:\n- " + "\n- ".join(errors))

    def observe(
        self,
        state: WorldState,
        *,
        include_latent: bool = False,
        object_ids: Iterable[str] | None = None,
    ) -> dict[str, dict[str, Scalar]]:
        self.validate_state(state)
        selected = tuple(state.objects) if object_ids is None else tuple(object_ids)
        observation: dict[str, dict[str, Scalar]] = {}
        for object_id in selected:
            if object_id not in state.objects:
                raise SimulationError(f"unknown observed object {object_id!r}")
            observation[object_id] = {
                name: value
                for name, value in state.objects[object_id].values.items()
                if include_latent or not self._variables[name].latent
            }
        return observation

    def execute(
        self,
        state: WorldState,
        process: str | ProcessInvocation | None = None,
        bindings: Mapping[str, str] | None = None,
    ) -> SimulationResult:
        self.validate_state(state)
        invocation = self._invocation(state, process, bindings)
        working = state.clone()
        trace: list[TraceEvent] = []
        resolved = {binding.parameter: binding.object_id for binding in invocation.bindings}
        fired = self._run_process(
            working,
            invocation.process,
            resolved,
            trace,
            call_stack=(),
        )
        return SimulationResult(working, tuple(trace), fired)

    def advance(self, state: WorldState, ticks: int = 1) -> SimulationResult:
        self.validate_state(state)
        if not _is_int(ticks) or ticks < 0:
            raise ValueError("ticks must be a non-negative integer")
        working = state.clone()
        trace: list[TraceEvent] = []
        fired = False
        for _ in range(ticks):
            working.time += 1
            working.pending.sort(key=lambda item: (item.due_time, item.sequence))
            while working.pending and working.pending[0].due_time <= working.time:
                item = working.pending.pop(0)
                resolved = {
                    binding.parameter: binding.object_id for binding in item.bindings
                }
                self._apply_effects(
                    working,
                    item.effects,
                    item.process,
                    resolved,
                    trace,
                    call_stack=(item.process,),
                )
                fired = True
        return SimulationResult(working, tuple(trace), fired)

    def rollout(
        self,
        state: WorldState,
        invocations: Sequence[ProcessInvocation | str],
        *,
        ticks_per_step: int = 1,
        final_ticks: int = 0,
    ) -> RolloutResult:
        if not _is_int(ticks_per_step) or ticks_per_step < 0:
            raise ValueError("ticks_per_step must be a non-negative integer")
        if not _is_int(final_ticks) or final_ticks < 0:
            raise ValueError("final_ticks must be a non-negative integer")
        self.validate_state(state)
        current = state.clone()
        states = [current.clone()]
        trace: list[TraceEvent] = []
        for invocation in invocations:
            result = self.execute(current, invocation)
            current = result.state
            trace.extend(result.trace)
            if ticks_per_step:
                result = self.advance(current, ticks_per_step)
                current = result.state
                trace.extend(result.trace)
            states.append(current.clone())
        if final_ticks:
            result = self.advance(current, final_ticks)
            current = result.state
            trace.extend(result.trace)
            states.append(current.clone())
        return RolloutResult(tuple(states), tuple(trace))

    simulate = rollout

    def _invocation(
        self,
        state: WorldState,
        process: str | ProcessInvocation | None,
        bindings: Mapping[str, str] | None,
    ) -> ProcessInvocation:
        if process is None:
            if self.program.entrypoint is None:
                raise SimulationError("no process or program entrypoint was supplied")
            process_name = self.program.entrypoint
            invocation_bindings: tuple[ObjectBinding, ...] = ()
        elif isinstance(process, ProcessInvocation):
            if bindings is not None:
                raise ValueError("bindings cannot accompany a ProcessInvocation")
            process_name = process.process
            invocation_bindings = process.bindings
        elif isinstance(process, str):
            process_name = process
            invocation_bindings = ()
        else:
            raise TypeError("process must be a name, ProcessInvocation, or None")
        definition = self._processes.get(process_name)
        if definition is None:
            raise SimulationError(f"unknown process {process_name!r}")

        if bindings is not None:
            if not isinstance(bindings, Mapping):
                raise TypeError("bindings must be a mapping")
            invocation_bindings = tuple(
                ObjectBinding(parameter, object_id)
                for parameter, object_id in bindings.items()
            )
        if not invocation_bindings:
            if not definition.parameters:
                invocation_bindings = ()
            elif definition.parameters == ("self",) and len(state.objects) == 1:
                invocation_bindings = (
                    ObjectBinding("self", next(iter(state.objects))),
                )
            elif all(parameter in state.objects for parameter in definition.parameters):
                invocation_bindings = tuple(
                    ObjectBinding(parameter, parameter)
                    for parameter in definition.parameters
                )
        names = [binding.parameter for binding in invocation_bindings]
        if set(names) != set(definition.parameters) or len(names) != len(set(names)):
            raise SimulationError(
                f"process {process_name!r} requires bindings {definition.parameters!r}"
            )
        for binding in invocation_bindings:
            if binding.object_id not in state.objects:
                raise SimulationError(f"unknown bound object {binding.object_id!r}")
        return ProcessInvocation(process_name, invocation_bindings)

    def _run_process(
        self,
        state: WorldState,
        process_name: str,
        bindings: Mapping[str, str],
        trace: list[TraceEvent],
        call_stack: tuple[str, ...],
    ) -> bool:
        if len(call_stack) > len(self._processes):
            raise SimulationError("hierarchical process depth exceeded")
        process = self._processes[process_name]
        if not self._condition_holds(process.condition, state, bindings):
            trace.append(
                TraceEvent(
                    time=state.time,
                    kind="guard_false",
                    process=process_name,
                )
            )
            return False
        self._apply_effects(
            state,
            process.effects,
            process_name,
            bindings,
            trace,
            call_stack + (process_name,),
        )
        return True

    def _apply_effects(
        self,
        state: WorldState,
        effects: Sequence[EffectNode],
        process_name: str,
        bindings: Mapping[str, str],
        trace: list[TraceEvent],
        call_stack: tuple[str, ...],
    ) -> None:
        for effect in effects:
            if isinstance(effect, SetEffect):
                value = self._resolve_operand(effect.value, state, bindings)
                self._write(
                    state, effect.target, value, process_name, bindings, trace, "set"
                )
            elif isinstance(effect, IncrementEffect):
                before = self._resolve_operand(effect.target, state, bindings)
                amount = self._resolve_operand(effect.amount, state, bindings)
                if not _is_number(before) or not _is_number(amount):
                    raise SimulationError("increment operands must be numeric")
                self._write(
                    state,
                    effect.target,
                    before + amount,
                    process_name,
                    bindings,
                    trace,
                    "increment",
                )
            elif isinstance(effect, ToggleEffect):
                before = self._resolve_operand(effect.target, state, bindings)
                if type(before) is not bool:
                    raise SimulationError("toggle target must be bool")
                self._write(
                    state,
                    effect.target,
                    not before,
                    process_name,
                    bindings,
                    trace,
                    "toggle",
                )
            elif isinstance(effect, ConditionalEffect):
                branch = (
                    effect.then_effects
                    if self._condition_holds(effect.condition, state, bindings)
                    else effect.else_effects
                )
                self._apply_effects(
                    state,
                    branch,
                    process_name,
                    bindings,
                    trace,
                    call_stack,
                )
            elif isinstance(effect, StochasticEffect):
                outcome = self._sample(effect.outcomes)
                trace.append(
                    TraceEvent(
                        time=state.time,
                        kind="stochastic",
                        process=process_name,
                        detail=outcome.label,
                    )
                )
                self._apply_effects(
                    state,
                    outcome.effects,
                    process_name,
                    bindings,
                    trace,
                    call_stack,
                )
            elif isinstance(effect, DelayedEffect):
                item = ScheduledEffect(
                    due_time=state.time + effect.delay,
                    sequence=state.next_sequence,
                    process=process_name,
                    effects=effect.effects,
                    bindings=tuple(
                        ObjectBinding(parameter, object_id)
                        for parameter, object_id in bindings.items()
                    ),
                )
                state.next_sequence += 1
                state.pending.append(item)
                trace.append(
                    TraceEvent(
                        time=state.time,
                        kind="scheduled",
                        process=process_name,
                        detail=str(item.due_time),
                    )
                )
            elif isinstance(effect, CallEffect):
                callee = self._processes[effect.process]
                parameter_bindings = effect.bindings or tuple(
                    ParameterBinding(parameter, parameter)
                    for parameter in callee.parameters
                )
                resolved = {
                    binding.parameter: bindings[binding.object_ref]
                    for binding in parameter_bindings
                }
                self._run_process(
                    state,
                    effect.process,
                    resolved,
                    trace,
                    call_stack,
                )
            else:
                raise SimulationError(f"unsupported effect {type(effect).__name__}")

    def _resolve_operand(
        self,
        operand: Operand,
        state: WorldState,
        bindings: Mapping[str, str],
    ) -> Scalar:
        if isinstance(operand, Literal):
            return operand.value
        try:
            object_id = bindings[operand.object_ref]
            return state.objects[object_id].values[operand.variable]
        except KeyError as error:
            raise SimulationError(f"unresolved reference {operand!r}") from error

    def _condition_holds(
        self,
        condition: ConditionNode,
        state: WorldState,
        bindings: Mapping[str, str],
    ) -> bool:
        if isinstance(condition, Always):
            return True
        if isinstance(condition, IsTrue):
            return self._resolve_operand(condition.ref, state, bindings) is condition.expected
        if isinstance(condition, Compare):
            left = self._resolve_operand(condition.left, state, bindings)
            right = self._resolve_operand(condition.right, state, bindings)
            if condition.op is CompareOp.EQ:
                return type(left) is type(right) and left == right or (
                    _is_number(left) and _is_number(right) and left == right
                )
            if condition.op is CompareOp.NE:
                return not (
                    type(left) is type(right) and left == right
                    or (_is_number(left) and _is_number(right) and left == right)
                )
            if condition.op is CompareOp.LT:
                return left < right
            if condition.op is CompareOp.LE:
                return left <= right
            if condition.op is CompareOp.GT:
                return left > right
            return left >= right
        if isinstance(condition, AllOf):
            return all(
                self._condition_holds(child, state, bindings)
                for child in condition.conditions
            )
        if isinstance(condition, AnyOf):
            return any(
                self._condition_holds(child, state, bindings)
                for child in condition.conditions
            )
        if isinstance(condition, Not):
            return not self._condition_holds(condition.condition, state, bindings)
        raise SimulationError(f"unsupported condition {type(condition).__name__}")

    def _write(
        self,
        state: WorldState,
        target: Ref,
        value: Scalar,
        process_name: str,
        bindings: Mapping[str, str],
        trace: list[TraceEvent],
        kind: str,
    ) -> None:
        object_id = bindings[target.object_ref]
        variable = self._variables[target.variable]
        try:
            normalized = variable.normalize_value(value)
        except ValueError as error:
            raise SimulationError(str(error)) from error
        before = state.objects[object_id].values[target.variable]
        state.objects[object_id].values[target.variable] = normalized
        trace.append(
            TraceEvent(
                time=state.time,
                kind=kind,
                process=process_name,
                object_id=object_id,
                variable=target.variable,
                before=before,
                after=normalized,
            )
        )

    def _sample(self, outcomes: Sequence[WeightedOutcome]) -> WeightedOutcome:
        total = sum(outcome.weight for outcome in outcomes)
        threshold = self.random.random() * total
        cumulative = 0.0
        for outcome in outcomes:
            cumulative += outcome.weight
            if threshold < cumulative:
                return outcome
        return outcomes[-1]


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _mapping(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise DSLValidationError(f"{path} must be a JSON object")
    return value


def _list(value: object, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise DSLValidationError(f"{path} must be a JSON array")
    return value


def _keys(
    data: Mapping[str, Any],
    *,
    required: set[str],
    path: str,
) -> None:
    missing = required - set(data)
    unknown = set(data) - required
    errors = []
    if missing:
        errors.append(f"{path} is missing keys {sorted(missing)!r}")
    if unknown:
        errors.append(f"{path} has unknown keys {sorted(unknown)!r}")
    if errors:
        raise DSLValidationError(errors)


def _variable_to_data(variable: Variable) -> dict[str, Any]:
    return {
        "name": variable.name,
        "type": variable.kind.value,
        "default": variable.default,
        "choices": list(variable.choices),
        "minimum": variable.minimum,
        "maximum": variable.maximum,
        "latent": variable.latent,
    }


def _variable_from_data(value: object, path: str) -> Variable:
    data = _mapping(value, path)
    _keys(
        data,
        required={"name", "type", "default", "choices", "minimum", "maximum", "latent"},
        path=path,
    )
    return Variable(
        name=data["name"],
        kind=data["type"],
        default=data["default"],
        choices=tuple(_list(data["choices"], f"{path}.choices")),
        minimum=data["minimum"],
        maximum=data["maximum"],
        latent=data["latent"],
    )


def _operand_to_data(operand: Operand) -> dict[str, Any]:
    if isinstance(operand, Literal):
        return {"kind": "literal", "value": operand.value}
    return {
        "kind": "ref",
        "variable": operand.variable,
        "object_ref": operand.object_ref,
    }


def _operand_from_data(value: object, path: str) -> Operand:
    data = _mapping(value, path)
    kind = data.get("kind")
    if kind == "literal":
        _keys(data, required={"kind", "value"}, path=path)
        return Literal(data["value"])
    if kind == "ref":
        _keys(data, required={"kind", "variable", "object_ref"}, path=path)
        return Ref(data["variable"], data["object_ref"])
    raise DSLValidationError(f"{path} has unknown operand kind {kind!r}")


def _condition_to_data(condition: ConditionNode) -> dict[str, Any]:
    if isinstance(condition, Always):
        return {"kind": "always"}
    if isinstance(condition, IsTrue):
        return {
            "kind": "is_true",
            "ref": _operand_to_data(condition.ref),
            "expected": condition.expected,
        }
    if isinstance(condition, Compare):
        return {
            "kind": "compare",
            "left": _operand_to_data(condition.left),
            "op": condition.op.value,
            "right": _operand_to_data(condition.right),
        }
    if isinstance(condition, AllOf):
        return {
            "kind": "all",
            "conditions": [_condition_to_data(item) for item in condition.conditions],
        }
    if isinstance(condition, AnyOf):
        return {
            "kind": "any",
            "conditions": [_condition_to_data(item) for item in condition.conditions],
        }
    if isinstance(condition, Not):
        return {"kind": "not", "condition": _condition_to_data(condition.condition)}
    raise TypeError(f"unsupported condition {type(condition).__name__}")


def _condition_from_data(value: object, path: str) -> ConditionNode:
    data = _mapping(value, path)
    kind = data.get("kind")
    if kind == "always":
        _keys(data, required={"kind"}, path=path)
        return Always()
    if kind == "is_true":
        _keys(data, required={"kind", "ref", "expected"}, path=path)
        ref = _operand_from_data(data["ref"], f"{path}.ref")
        if not isinstance(ref, Ref):
            raise DSLValidationError(f"{path}.ref must be a reference")
        return IsTrue(ref, data["expected"])
    if kind == "compare":
        _keys(data, required={"kind", "left", "op", "right"}, path=path)
        return Compare(
            _operand_from_data(data["left"], f"{path}.left"),
            data["op"],
            _operand_from_data(data["right"], f"{path}.right"),
        )
    if kind in ("all", "any"):
        _keys(data, required={"kind", "conditions"}, path=path)
        children = tuple(
            _condition_from_data(item, f"{path}.conditions[{index}]")
            for index, item in enumerate(_list(data["conditions"], f"{path}.conditions"))
        )
        return AllOf(children) if kind == "all" else AnyOf(children)
    if kind == "not":
        _keys(data, required={"kind", "condition"}, path=path)
        return Not(_condition_from_data(data["condition"], f"{path}.condition"))
    raise DSLValidationError(f"{path} has unknown condition kind {kind!r}")


def _binding_to_data(binding: ParameterBinding) -> dict[str, str]:
    return {"parameter": binding.parameter, "object_ref": binding.object_ref}


def _binding_from_data(value: object, path: str) -> ParameterBinding:
    data = _mapping(value, path)
    _keys(data, required={"parameter", "object_ref"}, path=path)
    return ParameterBinding(data["parameter"], data["object_ref"])


def _effect_to_data(effect: EffectNode) -> dict[str, Any]:
    if isinstance(effect, SetEffect):
        return {
            "kind": "set",
            "target": _operand_to_data(effect.target),
            "value": _operand_to_data(effect.value),
        }
    if isinstance(effect, IncrementEffect):
        return {
            "kind": "increment",
            "target": _operand_to_data(effect.target),
            "amount": _operand_to_data(effect.amount),
        }
    if isinstance(effect, ToggleEffect):
        return {"kind": "toggle", "target": _operand_to_data(effect.target)}
    if isinstance(effect, ConditionalEffect):
        return {
            "kind": "conditional",
            "condition": _condition_to_data(effect.condition),
            "then": [_effect_to_data(item) for item in effect.then_effects],
            "else": [_effect_to_data(item) for item in effect.else_effects],
        }
    if isinstance(effect, StochasticEffect):
        return {
            "kind": "stochastic",
            "outcomes": [
                {
                    "weight": outcome.weight,
                    "label": outcome.label,
                    "effects": [_effect_to_data(item) for item in outcome.effects],
                }
                for outcome in effect.outcomes
            ],
        }
    if isinstance(effect, DelayedEffect):
        return {
            "kind": "delayed",
            "delay": effect.delay,
            "effects": [_effect_to_data(item) for item in effect.effects],
        }
    if isinstance(effect, CallEffect):
        return {
            "kind": "call",
            "process": effect.process,
            "bindings": [_binding_to_data(item) for item in effect.bindings],
        }
    raise TypeError(f"unsupported effect {type(effect).__name__}")


def _effect_from_data(value: object, path: str) -> EffectNode:
    data = _mapping(value, path)
    kind = data.get("kind")
    if kind == "set":
        _keys(data, required={"kind", "target", "value"}, path=path)
        target = _operand_from_data(data["target"], f"{path}.target")
        if not isinstance(target, Ref):
            raise DSLValidationError(f"{path}.target must be a reference")
        return SetEffect(target, _operand_from_data(data["value"], f"{path}.value"))
    if kind == "increment":
        _keys(data, required={"kind", "target", "amount"}, path=path)
        target = _operand_from_data(data["target"], f"{path}.target")
        if not isinstance(target, Ref):
            raise DSLValidationError(f"{path}.target must be a reference")
        return IncrementEffect(
            target, _operand_from_data(data["amount"], f"{path}.amount")
        )
    if kind == "toggle":
        _keys(data, required={"kind", "target"}, path=path)
        target = _operand_from_data(data["target"], f"{path}.target")
        if not isinstance(target, Ref):
            raise DSLValidationError(f"{path}.target must be a reference")
        return ToggleEffect(target)
    if kind == "conditional":
        _keys(data, required={"kind", "condition", "then", "else"}, path=path)
        return ConditionalEffect(
            condition=_condition_from_data(data["condition"], f"{path}.condition"),
            then_effects=tuple(
                _effect_from_data(item, f"{path}.then[{index}]")
                for index, item in enumerate(_list(data["then"], f"{path}.then"))
            ),
            else_effects=tuple(
                _effect_from_data(item, f"{path}.else[{index}]")
                for index, item in enumerate(_list(data["else"], f"{path}.else"))
            ),
        )
    if kind == "stochastic":
        _keys(data, required={"kind", "outcomes"}, path=path)
        outcomes = []
        for index, raw_outcome in enumerate(
            _list(data["outcomes"], f"{path}.outcomes")
        ):
            outcome_path = f"{path}.outcomes[{index}]"
            outcome = _mapping(raw_outcome, outcome_path)
            _keys(outcome, required={"weight", "label", "effects"}, path=outcome_path)
            outcomes.append(
                WeightedOutcome(
                    outcome["weight"],
                    tuple(
                        _effect_from_data(item, f"{outcome_path}.effects[{effect_index}]")
                        for effect_index, item in enumerate(
                            _list(outcome["effects"], f"{outcome_path}.effects")
                        )
                    ),
                    outcome["label"],
                )
            )
        return StochasticEffect(tuple(outcomes))
    if kind == "delayed":
        _keys(data, required={"kind", "delay", "effects"}, path=path)
        return DelayedEffect(
            data["delay"],
            tuple(
                _effect_from_data(item, f"{path}.effects[{index}]")
                for index, item in enumerate(_list(data["effects"], f"{path}.effects"))
            ),
        )
    if kind == "call":
        _keys(data, required={"kind", "process", "bindings"}, path=path)
        return CallEffect(
            data["process"],
            tuple(
                _binding_from_data(item, f"{path}.bindings[{index}]")
                for index, item in enumerate(
                    _list(data["bindings"], f"{path}.bindings")
                )
            ),
        )
    raise DSLValidationError(f"{path} has unknown effect kind {kind!r}")


def _process_to_data(process: Process) -> dict[str, Any]:
    return {
        "name": process.name,
        "parameters": list(process.parameters),
        "condition": _condition_to_data(process.condition),
        "effects": [_effect_to_data(effect) for effect in process.effects],
    }


def _process_from_data(value: object, path: str) -> Process:
    data = _mapping(value, path)
    _keys(data, required={"name", "parameters", "condition", "effects"}, path=path)
    return Process(
        name=data["name"],
        parameters=tuple(_list(data["parameters"], f"{path}.parameters")),
        condition=_condition_from_data(data["condition"], f"{path}.condition"),
        effects=tuple(
            _effect_from_data(item, f"{path}.effects[{index}]")
            for index, item in enumerate(_list(data["effects"], f"{path}.effects"))
        ),
    )


def _scheduled_to_data(item: ScheduledEffect) -> dict[str, Any]:
    return {
        "due_time": item.due_time,
        "sequence": item.sequence,
        "process": item.process,
        "effects": [_effect_to_data(effect) for effect in item.effects],
        "bindings": [
            {"parameter": binding.parameter, "object_id": binding.object_id}
            for binding in item.bindings
        ],
    }


def _scheduled_from_data(value: object, path: str) -> ScheduledEffect:
    data = _mapping(value, path)
    _keys(
        data,
        required={"due_time", "sequence", "process", "effects", "bindings"},
        path=path,
    )
    bindings = []
    for index, raw_binding in enumerate(_list(data["bindings"], f"{path}.bindings")):
        binding_path = f"{path}.bindings[{index}]"
        binding = _mapping(raw_binding, binding_path)
        _keys(binding, required={"parameter", "object_id"}, path=binding_path)
        bindings.append(ObjectBinding(binding["parameter"], binding["object_id"]))
    return ScheduledEffect(
        due_time=data["due_time"],
        sequence=data["sequence"],
        process=data["process"],
        effects=tuple(
            _effect_from_data(item, f"{path}.effects[{index}]")
            for index, item in enumerate(_list(data["effects"], f"{path}.effects"))
        ),
        bindings=tuple(bindings),
    )


__all__ = [
    "AllOf",
    "Always",
    "And",
    "AnyOf",
    "Call",
    "CallEffect",
    "CausalProcessProgram",
    "Choose",
    "Compare",
    "CompareOp",
    "ComparisonOperator",
    "ComplexityReport",
    "Condition",
    "ConditionalEffect",
    "DSLValidationError",
    "Delay",
    "DelayedEffect",
    "Effect",
    "Increment",
    "IncrementEffect",
    "IsTrue",
    "Literal",
    "MDLReport",
    "Not",
    "ObjectBinding",
    "ObjectState",
    "Or",
    "ParameterBinding",
    "Process",
    "ProcessInvocation",
    "ProcessProgram",
    "Program",
    "Ref",
    "RolloutResult",
    "ScheduledEffect",
    "Set",
    "SetEffect",
    "SimulationError",
    "SimulationResult",
    "Simulator",
    "StochasticEffect",
    "Toggle",
    "ToggleEffect",
    "TraceEvent",
    "ValueType",
    "Variable",
    "VariableRef",
    "VariableSpec",
    "WeightedOutcome",
    "WorldState",
]
