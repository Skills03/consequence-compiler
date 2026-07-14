"""Safe invention of declarative tools from registered typed primitives.

Programs in this module are data, not source code.  They can only name
primitives installed in :class:`PrimitiveRegistry`; executable behavior stays
behind that registry as either an explicitly trusted pure callback or a
registered sandbox adapter.  A program is statically checked before execution
and promoted only after independent train, holdout, and canary verification.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable


_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_FACT = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_FORMAT_VERSION = 1


class ToolSynthesisError(RuntimeError):
    """Base error for tool synthesis and execution."""


class RegistrationError(ToolSynthesisError):
    """Raised when a primitive crosses the registry boundary incorrectly."""


class UnknownPrimitiveError(ToolSynthesisError):
    """Raised when a program names a primitive that is not registered."""


class StaticAnalysisError(ToolSynthesisError):
    """Raised when an invalid declarative program is executed or promoted."""


class UnsafeExecutionError(ToolSynthesisError):
    """Raised when registered behavior violates its declared contract."""


class VerificationConfigurationError(ToolSynthesisError):
    """Raised when train, holdout, and canary suites are not independent."""


class PersistenceIntegrityError(ValueError):
    """Raised when persisted content or registry descriptors were changed."""


def _name(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ValueError(f"{label} must match {_NAME.pattern!r}")
    return value


def _facts(values: Iterable[str], *, label: str) -> tuple[str, ...]:
    result = tuple(sorted(set(values)))
    if any(not isinstance(value, str) or _FACT.fullmatch(value) is None for value in result):
        raise ValueError(f"{label} must contain valid fact names")
    return result


def _number(value: Any, *, label: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{label} must be finite and at least {minimum}")
    return result


def _freeze_json(value: Any, *, label: str = "value") -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        items: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} contains a non-string object key")
            items[key] = _freeze_json(item, label=f"{label}.{key}")
        return MappingProxyType(dict(sorted(items.items())))
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, label=f"{label}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(f"{label} must contain only JSON values")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _thaw_json(_freeze_json(value)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _content_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _atomic_write(path: str | Path, payload: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


@dataclass(frozen=True, order=True, slots=True)
class TypeSpec:
    """A persistable JSON value type used for static and runtime checks."""

    name: str

    _ALIASES = {
        "any": "any",
        "json": "any",
        "none": "null",
        "null": "null",
        "bool": "boolean",
        "boolean": "boolean",
        "int": "integer",
        "integer": "integer",
        "float": "number",
        "number": "number",
        "str": "string",
        "string": "string",
        "list": "array",
        "tuple": "array",
        "array": "array",
        "dict": "object",
        "mapping": "object",
        "object": "object",
    }

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("type name must be a string")
        canonical = self._ALIASES.get(self.name.lower())
        if canonical is None:
            raise ValueError(f"unsupported persistable type {self.name!r}")
        object.__setattr__(self, "name", canonical)

    @classmethod
    def coerce(cls, value: "TypeLike") -> "TypeSpec":
        if isinstance(value, cls):
            return value
        if value is Any or value is object:
            return cls("any")
        python_types = {
            type(None): "null",
            bool: "boolean",
            int: "integer",
            float: "number",
            str: "string",
            list: "array",
            tuple: "array",
            dict: "object",
        }
        if isinstance(value, type) and value in python_types:
            return cls(python_types[value])
        if isinstance(value, str):
            return cls(value)
        origin = getattr(value, "__origin__", None)
        if origin in (list, tuple, Sequence):
            return cls("array")
        if origin in (dict, Mapping):
            return cls("object")
        raise TypeError(f"unsupported type declaration {value!r}")

    @classmethod
    def of_value(cls, value: Any) -> "TypeSpec":
        if value is None:
            return cls("null")
        if isinstance(value, bool):
            return cls("boolean")
        if isinstance(value, int):
            return cls("integer")
        if isinstance(value, float):
            return cls("number")
        if isinstance(value, str):
            return cls("string")
        if isinstance(value, (list, tuple)):
            return cls("array")
        if isinstance(value, Mapping):
            return cls("object")
        raise TypeError(f"value of type {type(value).__name__} is not JSON typed")

    def accepts(self, value: Any) -> bool:
        if self.name == "any":
            try:
                _freeze_json(value)
                return True
            except (TypeError, ValueError):
                return False
        checks = {
            "null": lambda item: item is None,
            "boolean": lambda item: isinstance(item, bool),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item)),
            "string": lambda item: isinstance(item, str),
            "array": lambda item: isinstance(item, (list, tuple)),
            "object": lambda item: isinstance(item, Mapping),
        }
        return checks[self.name](value)

    def accepts_type(self, source: "TypeSpec") -> bool:
        source = TypeSpec.coerce(source)
        return self.name == "any" or self == source or (
            self.name == "number" and source.name == "integer"
        )


TypeLike = TypeSpec | type | str | Any


def _type_map(
    value: Mapping[str, TypeLike] | None,
    *,
    label: str,
    allow_empty: bool,
) -> Mapping[str, TypeSpec]:
    supplied = {} if value is None else dict(value)
    if not allow_empty and not supplied:
        raise ValueError(f"{label} cannot be empty")
    result: dict[str, TypeSpec] = {}
    for port, declared in supplied.items():
        _name(port, label=f"{label} port")
        result[port] = TypeSpec.coerce(declared)
    return MappingProxyType(result)


class ExecutionMode(str, Enum):
    PURE = "pure"
    SANDBOX = "sandbox"


@dataclass(frozen=True, slots=True)
class PrimitiveSpec:
    """Serializable contract for one registry-owned operation."""

    name: str
    inputs: Mapping[str, TypeLike] = field(default_factory=dict)
    outputs: Mapping[str, TypeLike] = field(
        default_factory=lambda: {"result": "any"}
    )
    preconditions: tuple[str, ...] = ()
    effects: tuple[str, ...] = ()
    removes: tuple[str, ...] = ()
    side_effects: tuple[str, ...] = ()
    cost: float = 0.0
    risk: float = 0.0
    reversible: bool = True
    mode: ExecutionMode | str = ExecutionMode.PURE
    implementation_id: str = "v1"
    adapter_id: str | None = None
    operation: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, label="primitive name"))
        object.__setattr__(
            self,
            "inputs",
            _type_map(self.inputs, label=f"{self.name} inputs", allow_empty=True),
        )
        object.__setattr__(
            self,
            "outputs",
            _type_map(self.outputs, label=f"{self.name} outputs", allow_empty=False),
        )
        object.__setattr__(
            self,
            "preconditions",
            _facts(self.preconditions, label=f"{self.name} preconditions"),
        )
        object.__setattr__(
            self, "effects", _facts(self.effects, label=f"{self.name} effects")
        )
        object.__setattr__(
            self, "removes", _facts(self.removes, label=f"{self.name} removes")
        )
        object.__setattr__(
            self,
            "side_effects",
            _facts(self.side_effects, label=f"{self.name} side_effects"),
        )
        overlap = set(self.effects).intersection(self.removes)
        if overlap:
            raise ValueError(f"primitive cannot add and remove the same facts: {sorted(overlap)}")
        object.__setattr__(self, "cost", _number(self.cost, label="primitive cost"))
        risk = _number(self.risk, label="primitive risk")
        if risk > 1.0:
            raise ValueError("primitive risk must not exceed 1")
        object.__setattr__(self, "risk", risk)
        if not isinstance(self.reversible, bool):
            raise TypeError("primitive reversible must be boolean")
        mode = ExecutionMode(self.mode)
        object.__setattr__(self, "mode", mode)
        _name(self.implementation_id, label="implementation_id")
        if mode is ExecutionMode.PURE:
            if self.adapter_id is not None or self.operation is not None:
                raise ValueError("pure primitives cannot name a sandbox adapter")
            if self.side_effects:
                raise ValueError("pure primitives cannot declare external side effects")
        else:
            if self.adapter_id is None or self.operation is None:
                raise ValueError("sandbox primitives require adapter_id and operation")
            _name(self.adapter_id, label="adapter_id")
            _name(self.operation, label="operation")

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "inputs": {name: spec.name for name, spec in self.inputs.items()},
            "outputs": {name: spec.name for name, spec in self.outputs.items()},
            "preconditions": list(self.preconditions),
            "effects": list(self.effects),
            "removes": list(self.removes),
            "side_effects": list(self.side_effects),
            "cost": self.cost,
            "risk": self.risk,
            "reversible": self.reversible,
            "mode": self.mode.value,
            "implementation_id": self.implementation_id,
            "adapter_id": self.adapter_id,
            "operation": self.operation,
        }

    @property
    def descriptor_hash(self) -> str:
        return _content_hash(self.descriptor())


TypedPrimitive = PrimitiveSpec
PrimitiveDefinition = PrimitiveSpec


@runtime_checkable
class SandboxAdapter(Protocol):
    """Explicit boundary for operations whose effects stay in a sandbox."""

    adapter_id: str

    def checkpoint(self) -> Any:
        """Create a rollback point before an operation."""

    def invoke(self, operation: str, arguments: Mapping[str, Any]) -> Any:
        """Run one allow-listed operation in the sandbox."""

    def rollback(self, checkpoint: Any) -> None:
        """Restore a previously created checkpoint."""


PureCallback = Callable[..., Any]
RuntimePrecondition = Callable[..., bool]


@dataclass(frozen=True, slots=True)
class _PrimitiveBinding:
    spec: PrimitiveSpec
    callback: PureCallback | None = field(default=None, repr=False, compare=False)
    runtime_precondition: RuntimePrecondition | None = field(
        default=None, repr=False, compare=False
    )


def _callable_id(callback: Callable[..., Any]) -> str:
    module = getattr(callback, "__module__", type(callback).__module__)
    qualname = getattr(callback, "__qualname__", type(callback).__qualname__)
    code = getattr(callback, "__code__", None)
    material: dict[str, Any] = {"module": module, "qualname": qualname}
    if code is not None:
        material.update(
            {
                "bytecode": code.co_code.hex(),
                "constants": repr(code.co_consts),
                "names": list(code.co_names),
                "arguments": code.co_argcount,
            }
        )
    return f"impl-{_content_hash(material)[:24]}"


class PrimitiveRegistry:
    """Trust boundary for executable primitive implementations."""

    def __init__(self) -> None:
        self._bindings: dict[str, _PrimitiveBinding] = {}
        self._adapters: dict[str, SandboxAdapter] = {}
        self._lock = threading.RLock()

    @property
    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._bindings))

    @property
    def primitives(self) -> tuple[PrimitiveSpec, ...]:
        with self._lock:
            return tuple(self._bindings[name].spec for name in sorted(self._bindings))

    def register_adapter(
        self, adapter: SandboxAdapter, *, name: str | None = None
    ) -> str:
        adapter_id = name or getattr(adapter, "adapter_id", None)
        _name(adapter_id, label="adapter_id")
        for method in ("checkpoint", "invoke", "rollback"):
            if not callable(getattr(adapter, method, None)):
                raise RegistrationError(f"sandbox adapter must implement {method}()")
        with self._lock:
            if adapter_id in self._adapters and self._adapters[adapter_id] is not adapter:
                raise RegistrationError(f"adapter {adapter_id!r} is already registered")
            self._adapters[adapter_id] = adapter
        return adapter_id

    def _install(
        self,
        spec: PrimitiveSpec,
        *,
        callback: PureCallback | None,
        runtime_precondition: RuntimePrecondition | None,
    ) -> PrimitiveSpec:
        if runtime_precondition is not None and not callable(runtime_precondition):
            raise TypeError("runtime_precondition must be callable")
        if spec.mode is ExecutionMode.PURE:
            if callback is None or not callable(callback):
                raise RegistrationError("pure primitives require a callable")
        elif callback is not None:
            raise RegistrationError("sandbox primitives cannot carry callbacks")
        with self._lock:
            if spec.name in self._bindings:
                raise RegistrationError(f"primitive {spec.name!r} is already registered")
            if spec.mode is ExecutionMode.SANDBOX and spec.adapter_id not in self._adapters:
                raise RegistrationError(
                    f"sandbox adapter {spec.adapter_id!r} is not registered"
                )
            self._bindings[spec.name] = _PrimitiveBinding(
                spec, callback, runtime_precondition
            )
        return spec

    def register_pure(
        self,
        primitive: str | PrimitiveSpec,
        callback: PureCallback,
        *,
        input_types: Mapping[str, TypeLike] | None = None,
        output_types: Mapping[str, TypeLike] | None = None,
        output_type: TypeLike = Any,
        preconditions: Iterable[str] = (),
        effects: Iterable[str] = (),
        removes: Iterable[str] = (),
        cost: float = 0.0,
        risk: float = 0.0,
        reversible: bool = True,
        implementation_id: str | None = None,
        runtime_precondition: RuntimePrecondition | None = None,
    ) -> PrimitiveSpec:
        if isinstance(primitive, PrimitiveSpec):
            if any(value is not None for value in (input_types, output_types)):
                raise TypeError("a PrimitiveSpec already contains its type declarations")
            spec = primitive
            if spec.mode is not ExecutionMode.PURE:
                raise RegistrationError("register_pure requires a pure PrimitiveSpec")
        else:
            outputs = output_types or {"result": output_type}
            spec = PrimitiveSpec(
                primitive,
                inputs=input_types or {},
                outputs=outputs,
                preconditions=tuple(preconditions),
                effects=tuple(effects),
                removes=tuple(removes),
                cost=cost,
                risk=risk,
                reversible=reversible,
                mode=ExecutionMode.PURE,
                implementation_id=implementation_id or _callable_id(callback),
            )
        return self._install(
            spec, callback=callback, runtime_precondition=runtime_precondition
        )

    def register_sandbox(
        self,
        primitive: str | PrimitiveSpec,
        adapter: SandboxAdapter | str,
        *,
        operation: str | None = None,
        input_types: Mapping[str, TypeLike] | None = None,
        output_types: Mapping[str, TypeLike] | None = None,
        output_type: TypeLike = Any,
        preconditions: Iterable[str] = (),
        effects: Iterable[str] = (),
        removes: Iterable[str] = (),
        side_effects: Iterable[str] = (),
        cost: float = 0.0,
        risk: float = 0.0,
        reversible: bool = True,
        implementation_id: str | None = None,
        runtime_precondition: RuntimePrecondition | None = None,
    ) -> PrimitiveSpec:
        if isinstance(adapter, str):
            adapter_id = adapter
        else:
            adapter_id = self.register_adapter(adapter)
        if isinstance(primitive, PrimitiveSpec):
            if any(value is not None for value in (operation, input_types, output_types)):
                raise TypeError("a PrimitiveSpec already contains its declarations")
            spec = primitive
            if spec.mode is not ExecutionMode.SANDBOX:
                raise RegistrationError("register_sandbox requires a sandbox PrimitiveSpec")
            if spec.adapter_id != adapter_id:
                raise RegistrationError("PrimitiveSpec names a different sandbox adapter")
        else:
            selected_operation = operation or primitive
            outputs = output_types or {"result": output_type}
            spec = PrimitiveSpec(
                primitive,
                inputs=input_types or {},
                outputs=outputs,
                preconditions=tuple(preconditions),
                effects=tuple(effects),
                removes=tuple(removes),
                side_effects=tuple(side_effects),
                cost=cost,
                risk=risk,
                reversible=reversible,
                mode=ExecutionMode.SANDBOX,
                implementation_id=implementation_id or f"{adapter_id}.{selected_operation}",
                adapter_id=adapter_id,
                operation=selected_operation,
            )
        return self._install(
            spec, callback=None, runtime_precondition=runtime_precondition
        )

    register_sandboxed = register_sandbox

    def register(
        self,
        spec: PrimitiveSpec,
        *,
        callback: PureCallback | None = None,
        runtime_precondition: RuntimePrecondition | None = None,
    ) -> PrimitiveSpec:
        return self._install(
            spec, callback=callback, runtime_precondition=runtime_precondition
        )

    def resolve(self, name: str) -> PrimitiveSpec:
        with self._lock:
            try:
                return self._bindings[name].spec
            except KeyError as error:
                raise UnknownPrimitiveError(
                    f"primitive {name!r} is not registered"
                ) from error

    def _binding(self, name: str) -> _PrimitiveBinding:
        self.resolve(name)
        return self._bindings[name]

    def _adapter(self, name: str) -> SandboxAdapter:
        with self._lock:
            try:
                return self._adapters[name]
            except KeyError as error:
                raise RegistrationError(f"adapter {name!r} is not registered") from error

    def descriptors(self, names: Iterable[str] | None = None) -> tuple[dict[str, Any], ...]:
        selected = self.names if names is None else tuple(sorted(set(names)))
        return tuple(self.resolve(name).descriptor() for name in selected)

    def verify_descriptors(self, values: Iterable[Mapping[str, Any]]) -> None:
        for value in values:
            persisted = _thaw_json(_freeze_json(value, label="primitive descriptor"))
            name = persisted.get("name")
            if not isinstance(name, str):
                raise PersistenceIntegrityError("primitive descriptor has no name")
            try:
                current = self.resolve(name).descriptor()
            except UnknownPrimitiveError as error:
                raise PersistenceIntegrityError(str(error)) from error
            if current != persisted:
                raise PersistenceIntegrityError(
                    f"registered primitive descriptor changed for {name!r}"
                )


@dataclass(frozen=True, slots=True)
class InputRef:
    name: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, label="input reference"))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "input", "name": self.name}


@dataclass(frozen=True, slots=True)
class NodeRef:
    node_id: str
    output: str = "result"

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _name(self.node_id, label="node reference"))
        object.__setattr__(self, "output", _name(self.output, label="output reference"))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "node", "node": self.node_id, "output": self.output}


@dataclass(frozen=True, slots=True)
class Literal:
    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _freeze_json(self.value, label="literal"))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "literal", "value": _thaw_json(self.value)}


ValueRef = InputRef | NodeRef | Literal
NodeOutputRef = NodeRef
LiteralValue = Literal


def _reference(value: Any) -> ValueRef:
    if isinstance(value, (InputRef, NodeRef, Literal)):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("dataflow bindings must be InputRef, NodeRef, or Literal")
    kind = value.get("kind")
    if kind == "input" and set(value) == {"kind", "name"}:
        return InputRef(value["name"])
    if kind == "node" and set(value) in (
        {"kind", "node"},
        {"kind", "node", "output"},
    ):
        return NodeRef(value["node"], value.get("output", "result"))
    if kind == "literal" and set(value) == {"kind", "value"}:
        return Literal(value["value"])
    raise ValueError("invalid declarative dataflow reference")


@dataclass(frozen=True, slots=True)
class ToolNode:
    node_id: str
    primitive: str
    arguments: Mapping[str, ValueRef]
    after: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _name(self.node_id, label="node_id"))
        object.__setattr__(self, "primitive", _name(self.primitive, label="primitive"))
        arguments: dict[str, ValueRef] = {}
        for name, reference in self.arguments.items():
            _name(name, label="argument name")
            arguments[name] = _reference(reference)
        object.__setattr__(self, "arguments", MappingProxyType(arguments))
        after = tuple(dict.fromkeys(self.after))
        for node_id in after:
            _name(node_id, label="after dependency")
        object.__setattr__(self, "after", after)

    @property
    def id(self) -> str:
        return self.node_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.node_id,
            "primitive": self.primitive,
            "arguments": {
                name: reference.to_dict() for name, reference in self.arguments.items()
            },
            "after": list(self.after),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ToolNode":
        return cls(
            node_id=value["id"],
            primitive=value["primitive"],
            arguments=value.get("arguments", {}),
            after=tuple(value.get("after", ())),
        )


DataflowNode = ToolNode


@dataclass(frozen=True, slots=True)
class ToolProgram:
    """Immutable, JSON-serializable dataflow program."""

    name: str
    input_types: Mapping[str, TypeLike]
    nodes: tuple[ToolNode, ...]
    outputs: Mapping[str, ValueRef]
    preconditions: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, label="tool name"))
        object.__setattr__(
            self,
            "input_types",
            _type_map(self.input_types, label="tool inputs", allow_empty=True),
        )
        object.__setattr__(self, "nodes", tuple(self.nodes))
        outputs: dict[str, ValueRef] = {}
        for name, reference in self.outputs.items():
            _name(name, label="tool output")
            outputs[name] = _reference(reference)
        if not outputs:
            raise ValueError("tool outputs cannot be empty")
        object.__setattr__(self, "outputs", MappingProxyType(outputs))
        object.__setattr__(
            self,
            "preconditions",
            _facts(self.preconditions, label="tool preconditions"),
        )
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")

    def specification(self) -> dict[str, Any]:
        return {
            "format": "typed-dataflow-v1",
            "name": self.name,
            "description": self.description,
            "input_types": {
                name: spec.name for name, spec in self.input_types.items()
            },
            "preconditions": list(self.preconditions),
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": {
                name: reference.to_dict() for name, reference in self.outputs.items()
            },
        }

    def semantic_specification(self) -> dict[str, Any]:
        canonical_ids: dict[str, str] = {}
        for index, node in enumerate(self.nodes):
            canonical_ids.setdefault(node.node_id, f"n{index}")

        def canonical_reference(reference: ValueRef) -> dict[str, Any]:
            if isinstance(reference, NodeRef):
                return {
                    "kind": "node",
                    "node": canonical_ids.get(reference.node_id, reference.node_id),
                    "output": reference.output,
                }
            return reference.to_dict()

        return {
            "format": "typed-dataflow-v1",
            "input_types": {
                name: spec.name for name, spec in self.input_types.items()
            },
            "preconditions": list(self.preconditions),
            "nodes": [
                {
                    "id": canonical_ids[node.node_id],
                    "primitive": node.primitive,
                    "arguments": {
                        name: canonical_reference(reference)
                        for name, reference in node.arguments.items()
                    },
                    "after": [
                        canonical_ids.get(dependency, dependency)
                        for dependency in node.after
                    ],
                }
                for node in self.nodes
            ],
            "outputs": {
                name: canonical_reference(reference)
                for name, reference in self.outputs.items()
            },
        }

    @property
    def content_hash(self) -> str:
        return _content_hash(self.specification())

    @property
    def semantic_hash(self) -> str:
        return _content_hash(self.semantic_specification())

    def to_dict(self) -> dict[str, Any]:
        result = self.specification()
        result["content_hash"] = self.content_hash
        return result

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=True, allow_nan=False
        )

    def save(self, path: str | Path) -> None:
        _atomic_write(path, self.to_json() + "\n")

    def execute(
        self,
        registry: PrimitiveRegistry,
        inputs: Mapping[str, Any],
        *,
        facts: Iterable[str] | None = None,
        policy: SafetyPolicy | None = None,
    ) -> dict[str, Any]:
        return ProgramExecutor(registry, policy).execute(self, inputs, facts=facts)

    def run(
        self,
        registry: PrimitiveRegistry,
        inputs: Mapping[str, Any],
        *,
        facts: Iterable[str] | None = None,
        policy: SafetyPolicy | None = None,
    ) -> Any:
        outputs = self.execute(registry, inputs, facts=facts, policy=policy)
        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return outputs

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ToolProgram":
        if value.get("format") != "typed-dataflow-v1":
            raise ValueError("unsupported tool program format")
        program = cls(
            name=value["name"],
            description=value.get("description", ""),
            input_types=value.get("input_types", {}),
            preconditions=tuple(value.get("preconditions", ())),
            nodes=tuple(ToolNode.from_dict(node) for node in value.get("nodes", ())),
            outputs={name: _reference(ref) for name, ref in value["outputs"].items()},
        )
        persisted_hash = value.get("content_hash")
        if persisted_hash is not None and persisted_hash != program.content_hash:
            raise PersistenceIntegrityError("tool program content hash does not match")
        return program

    @classmethod
    def from_json(cls, value: str | bytes | bytearray) -> "ToolProgram":
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("invalid tool program JSON") from error
        if not isinstance(payload, Mapping):
            raise TypeError("tool program JSON root must be an object")
        return cls.from_dict(payload)

    @classmethod
    def load(cls, path: str | Path) -> "ToolProgram":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


DataflowProgram = ToolProgram
DeclarativeTool = ToolProgram


@dataclass(frozen=True, slots=True)
class SafetyPolicy:
    max_nodes: int = 4
    max_cost: float = 100.0
    max_risk: float = 0.25
    require_reversible: bool = True
    allow_sandbox: bool = True
    allowed_side_effects: frozenset[str] = frozenset()
    forbidden_primitives: frozenset[str] = frozenset()
    require_novel: bool = True
    max_candidates: int = 512
    max_bindings_per_primitive: int = 128
    minimum_train_cases: int = 1
    minimum_holdout_cases: int = 1
    minimum_canary_cases: int = 1

    def __post_init__(self) -> None:
        for field_name in (
            "max_nodes",
            "max_candidates",
            "max_bindings_per_primitive",
            "minimum_train_cases",
            "minimum_holdout_cases",
            "minimum_canary_cases",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        object.__setattr__(self, "max_cost", _number(self.max_cost, label="max_cost"))
        risk = _number(self.max_risk, label="max_risk")
        if risk > 1.0:
            raise ValueError("max_risk must not exceed 1")
        object.__setattr__(self, "max_risk", risk)
        for field_name in ("require_reversible", "allow_sandbox", "require_novel"):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"{field_name} must be boolean")
        object.__setattr__(
            self,
            "allowed_side_effects",
            frozenset(_facts(self.allowed_side_effects, label="allowed_side_effects")),
        )
        forbidden = frozenset(self.forbidden_primitives)
        for name in forbidden:
            _name(name, label="forbidden primitive")
        object.__setattr__(self, "forbidden_primitives", forbidden)

    @property
    def allowed_effects(self) -> frozenset[str]:
        return self.allowed_side_effects


@dataclass(frozen=True, slots=True)
class AnalysisIssue:
    code: str
    message: str
    node_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "node_id": self.node_id}


@dataclass(frozen=True, slots=True)
class ProgramAnalysis:
    program_hash: str
    semantic_hash: str
    issues: tuple[AnalysisIssue, ...]
    execution_order: tuple[str, ...]
    output_types: Mapping[str, TypeSpec]
    final_facts: tuple[str, ...]
    total_cost: float
    total_risk: float
    reversible: bool
    used_primitives: tuple[str, ...]
    novel: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "issues", tuple(self.issues))
        object.__setattr__(self, "execution_order", tuple(self.execution_order))
        object.__setattr__(
            self,
            "output_types",
            MappingProxyType(
                {name: TypeSpec.coerce(spec) for name, spec in self.output_types.items()}
            ),
        )
        object.__setattr__(self, "final_facts", tuple(self.final_facts))
        object.__setattr__(self, "used_primitives", tuple(self.used_primitives))

    @property
    def valid(self) -> bool:
        return not self.issues

    @property
    def errors(self) -> tuple[AnalysisIssue, ...]:
        return self.issues

    def raise_for_errors(self) -> None:
        if self.issues:
            details = "; ".join(
                f"{issue.code}: {issue.message}" for issue in self.issues
            )
            raise StaticAnalysisError(details)

    def to_dict(self) -> dict[str, Any]:
        value = {
            "program_hash": self.program_hash,
            "semantic_hash": self.semantic_hash,
            "issues": [issue.to_dict() for issue in self.issues],
            "execution_order": list(self.execution_order),
            "output_types": {
                name: spec.name for name, spec in self.output_types.items()
            },
            "final_facts": list(self.final_facts),
            "total_cost": self.total_cost,
            "total_risk": self.total_risk,
            "reversible": self.reversible,
            "used_primitives": list(self.used_primitives),
            "novel": self.novel,
        }
        value["content_hash"] = _content_hash(value)
        return value


def _ref_type(
    reference: ValueRef,
    *,
    program: ToolProgram,
    node_specs: Mapping[str, PrimitiveSpec],
) -> TypeSpec | None:
    if isinstance(reference, InputRef):
        return program.input_types.get(reference.name)
    if isinstance(reference, Literal):
        return TypeSpec.of_value(_thaw_json(reference.value))
    source = node_specs.get(reference.node_id)
    if source is None:
        return None
    return source.outputs.get(reference.output)


class StaticAnalyzer:
    """Checks graph, types, facts, effects, policy, and novelty without running code."""

    def __init__(
        self,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
        *,
        known_semantic_hashes: Iterable[str] = (),
    ) -> None:
        if not isinstance(registry, PrimitiveRegistry):
            raise TypeError("registry must be a PrimitiveRegistry")
        self.registry = registry
        self.policy = policy or SafetyPolicy()
        self.known_semantic_hashes = frozenset(known_semantic_hashes)

    def analyze(self, program: ToolProgram) -> ProgramAnalysis:
        issues: list[AnalysisIssue] = []

        def issue(code: str, message: str, node_id: str | None = None) -> None:
            issues.append(AnalysisIssue(code, message, node_id))

        if not program.nodes:
            issue("empty_program", "a tool must execute at least one primitive")
        if len(program.nodes) > self.policy.max_nodes:
            issue(
                "node_budget",
                f"program has {len(program.nodes)} nodes; maximum is {self.policy.max_nodes}",
            )

        positions: dict[str, int] = {}
        duplicates: set[str] = set()
        for index, node in enumerate(program.nodes):
            if node.node_id in positions:
                duplicates.add(node.node_id)
            positions.setdefault(node.node_id, index)
        for node_id in sorted(duplicates):
            issue("duplicate_node", f"node id {node_id!r} is duplicated", node_id)

        node_by_id = {node.node_id: node for node in program.nodes}
        node_specs: dict[str, PrimitiveSpec] = {}
        dependencies: dict[str, set[str]] = {
            node_id: set() for node_id in node_by_id
        }
        dependents: dict[str, set[str]] = defaultdict(set)

        for node in program.nodes:
            try:
                spec = self.registry.resolve(node.primitive)
                node_specs[node.node_id] = spec
            except UnknownPrimitiveError:
                issue(
                    "unknown_primitive",
                    f"primitive {node.primitive!r} is not registered",
                    node.node_id,
                )
        for node in program.nodes:
            spec = node_specs.get(node.node_id)
            if spec is None:
                continue
            if node.primitive in self.policy.forbidden_primitives:
                issue("forbidden_primitive", "primitive is forbidden by policy", node.node_id)
            if spec.mode is ExecutionMode.SANDBOX and not self.policy.allow_sandbox:
                issue("sandbox_forbidden", "sandbox execution is disabled by policy", node.node_id)
            forbidden_effects = set(spec.side_effects) - set(
                self.policy.allowed_side_effects
            )
            if forbidden_effects:
                issue(
                    "side_effect",
                    f"side effects are not allowed: {sorted(forbidden_effects)}",
                    node.node_id,
                )
            supplied = set(node.arguments)
            expected = set(spec.inputs)
            missing = expected - supplied
            extra = supplied - expected
            if missing:
                issue("missing_argument", f"missing arguments: {sorted(missing)}", node.node_id)
            if extra:
                issue("unknown_argument", f"unknown arguments: {sorted(extra)}", node.node_id)

            for argument, reference in node.arguments.items():
                if isinstance(reference, InputRef):
                    if reference.name not in program.input_types:
                        issue(
                            "unknown_input",
                            f"input {reference.name!r} is not declared",
                            node.node_id,
                        )
                elif isinstance(reference, NodeRef):
                    if reference.node_id not in node_by_id:
                        issue(
                            "unknown_node_reference",
                            f"node {reference.node_id!r} does not exist",
                            node.node_id,
                        )
                    else:
                        dependencies[node.node_id].add(reference.node_id)
                        dependents[reference.node_id].add(node.node_id)
                        source_spec = node_specs.get(reference.node_id)
                        if source_spec is not None and reference.output not in source_spec.outputs:
                            issue(
                                "unknown_output",
                                f"node {reference.node_id!r} has no output {reference.output!r}",
                                node.node_id,
                            )
                expected_type = spec.inputs.get(argument)
                source_type = _ref_type(
                    reference, program=program, node_specs=node_specs
                )
                if (
                    expected_type is not None
                    and source_type is not None
                    and not expected_type.accepts_type(source_type)
                ):
                    issue(
                        "type_mismatch",
                        f"{argument!r} requires {expected_type.name}, got {source_type.name}",
                        node.node_id,
                    )

            for dependency in node.after:
                if dependency not in node_by_id:
                    issue(
                        "unknown_after",
                        f"after dependency {dependency!r} does not exist",
                        node.node_id,
                    )
                else:
                    dependencies[node.node_id].add(dependency)
                    dependents[dependency].add(node.node_id)

        indegree = {name: len(values) for name, values in dependencies.items()}
        ready = sorted(
            (name for name, degree in indegree.items() if degree == 0),
            key=lambda name: (positions.get(name, 0), name),
        )
        order: list[str] = []
        while ready:
            node_id = ready.pop(0)
            order.append(node_id)
            for dependent in sorted(
                dependents.get(node_id, ()),
                key=lambda name: (positions.get(name, 0), name),
            ):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
                    ready.sort(key=lambda name: (positions.get(name, 0), name))
        if len(order) != len(node_by_id):
            cyclic = sorted(set(node_by_id) - set(order))
            issue("cycle", f"dataflow graph contains a cycle through {cyclic}")

        facts = set(program.preconditions)
        for node_id in order:
            spec = node_specs.get(node_id)
            if spec is None:
                continue
            missing_facts = set(spec.preconditions) - facts
            if missing_facts:
                issue(
                    "precondition",
                    f"preconditions are not established: {sorted(missing_facts)}",
                    node_id,
                )
            facts.difference_update(spec.removes)
            facts.update(spec.effects)

        output_types: dict[str, TypeSpec] = {}
        output_roots: set[str] = set()
        for name, reference in program.outputs.items():
            if isinstance(reference, InputRef) and reference.name not in program.input_types:
                issue("unknown_input", f"output refers to unknown input {reference.name!r}")
            if isinstance(reference, NodeRef):
                output_roots.add(reference.node_id)
                if reference.node_id not in node_by_id:
                    issue(
                        "unknown_node_reference",
                        f"output refers to unknown node {reference.node_id!r}",
                    )
                else:
                    source_spec = node_specs.get(reference.node_id)
                    if source_spec is not None and reference.output not in source_spec.outputs:
                        issue(
                            "unknown_output",
                            f"node {reference.node_id!r} has no output {reference.output!r}",
                        )
            inferred = _ref_type(reference, program=program, node_specs=node_specs)
            if inferred is not None:
                output_types[name] = inferred

        reachable = set(output_roots)
        pending = list(output_roots)
        while pending:
            current = pending.pop()
            for dependency in dependencies.get(current, ()):
                if dependency not in reachable:
                    reachable.add(dependency)
                    pending.append(dependency)
        dead_nodes = sorted(set(node_by_id) - reachable)
        if dead_nodes:
            issue("dead_node", f"nodes do not contribute to outputs: {dead_nodes}")

        specs = [node_specs[node_id] for node_id in order if node_id in node_specs]
        total_cost = sum(spec.cost for spec in specs)
        total_risk = min(1.0, sum(spec.risk for spec in specs))
        reversible = all(spec.reversible for spec in specs)
        if total_cost > self.policy.max_cost:
            issue(
                "cost_budget",
                f"cost {total_cost:g} exceeds policy limit {self.policy.max_cost:g}",
            )
        if total_risk > self.policy.max_risk:
            issue(
                "risk_budget",
                f"risk {total_risk:g} exceeds policy limit {self.policy.max_risk:g}",
            )
        if self.policy.require_reversible and not reversible:
            issue("irreversible", "policy requires every primitive to be reversible")

        novel = program.semantic_hash not in self.known_semantic_hashes
        if self.policy.require_novel and not novel:
            issue("not_novel", "an equivalent declarative tool already exists")

        return ProgramAnalysis(
            program_hash=program.content_hash,
            semantic_hash=program.semantic_hash,
            issues=tuple(issues),
            execution_order=tuple(order),
            output_types=output_types,
            final_facts=tuple(sorted(facts)),
            total_cost=total_cost,
            total_risk=total_risk,
            reversible=reversible,
            used_primitives=tuple(spec.name for spec in specs),
            novel=novel,
        )


ToolAnalyzer = StaticAnalyzer


def _normalise_primitive_result(spec: PrimitiveSpec, value: Any) -> dict[str, Any]:
    if len(spec.outputs) == 1:
        output_name = next(iter(spec.outputs))
        if isinstance(value, Mapping) and set(value) == {output_name}:
            values = {output_name: value[output_name]}
        else:
            values = {output_name: value}
    else:
        if not isinstance(value, Mapping):
            raise UnsafeExecutionError(
                f"primitive {spec.name!r} must return an object with outputs "
                f"{sorted(spec.outputs)}"
            )
        missing = set(spec.outputs) - set(value)
        extra = set(value) - set(spec.outputs)
        if missing or extra:
            raise UnsafeExecutionError(
                f"primitive {spec.name!r} returned invalid outputs; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        values = dict(value)
    result: dict[str, Any] = {}
    for name, output_type in spec.outputs.items():
        output = values[name]
        if not output_type.accepts(output):
            raise UnsafeExecutionError(
                f"primitive {spec.name!r} output {name!r} declared "
                f"{output_type.name}, got {type(output).__name__}"
            )
        result[name] = _freeze_json(output, label=f"{spec.name}.{name}")
    return result


class ProgramExecutor:
    """Executes an analyzed program without interpreting source text."""

    def __init__(
        self,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> None:
        if not isinstance(registry, PrimitiveRegistry):
            raise TypeError("registry must be a PrimitiveRegistry")
        self.registry = registry
        self.policy = policy or SafetyPolicy()

    @staticmethod
    def _resolve_value(
        reference: ValueRef,
        inputs: Mapping[str, Any],
        values: Mapping[tuple[str, str], Any],
    ) -> Any:
        if isinstance(reference, InputRef):
            return inputs[reference.name]
        if isinstance(reference, Literal):
            return reference.value
        return values[(reference.node_id, reference.output)]

    @staticmethod
    def _call_pure(
        callback: Callable[..., Any],
        arguments: Mapping[str, Any],
        *,
        label: str,
    ) -> Any:
        mutable_arguments = _thaw_json(_freeze_json(arguments, label=f"{label} arguments"))
        before = _canonical_json(mutable_arguments)
        try:
            try:
                inspect.signature(callback).bind(**mutable_arguments)
            except (TypeError, ValueError) as error:
                raise UnsafeExecutionError(
                    f"registered {label} signature does not match its typed ports: {error}"
                ) from error
            result = callback(**mutable_arguments)
            after = _canonical_json(mutable_arguments)
        except (KeyboardInterrupt, SystemExit):
            raise
        except UnsafeExecutionError:
            raise
        except Exception as error:
            raise UnsafeExecutionError(
                f"registered {label} failed: {type(error).__name__}: {error}"
            ) from error
        if before != after:
            raise UnsafeExecutionError(
                f"registered {label} mutated its arguments despite being declared pure"
            )
        return result

    def execute(
        self,
        program: ToolProgram,
        inputs: Mapping[str, Any],
        *,
        facts: Iterable[str] | None = None,
        rollback_on_success: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(rollback_on_success, bool):
            raise TypeError("rollback_on_success must be boolean")
        analysis = StaticAnalyzer(self.registry, self.policy).analyze(program)
        analysis.raise_for_errors()
        supplied = set(inputs)
        expected = set(program.input_types)
        if supplied != expected:
            raise UnsafeExecutionError(
                f"tool inputs do not match declaration; "
                f"missing={sorted(expected - supplied)}, extra={sorted(supplied - expected)}"
            )
        frozen_inputs: dict[str, Any] = {}
        for name, input_type in program.input_types.items():
            value = inputs[name]
            if not input_type.accepts(value):
                raise UnsafeExecutionError(
                    f"input {name!r} requires {input_type.name}, "
                    f"got {type(value).__name__}"
                )
            frozen_inputs[name] = _freeze_json(value, label=f"input {name}")

        current_facts = set(program.preconditions if facts is None else facts)
        missing_contract = set(program.preconditions) - current_facts
        if missing_contract:
            raise UnsafeExecutionError(
                f"tool preconditions are not asserted: {sorted(missing_contract)}"
            )

        node_by_id = {node.node_id: node for node in program.nodes}
        values: dict[tuple[str, str], Any] = {}
        checkpoints: list[tuple[str, SandboxAdapter, Any]] = []
        checkpointed: set[str] = set()

        def rollback_all() -> tuple[str, ...]:
            failures: list[str] = []
            for adapter_id, adapter, checkpoint in reversed(checkpoints):
                try:
                    adapter.rollback(checkpoint)
                except Exception as error:  # adapter failures are reported, not hidden
                    failures.append(f"{adapter_id}: {type(error).__name__}: {error}")
            return tuple(failures)

        try:
            for node_id in analysis.execution_order:
                node = node_by_id[node_id]
                binding = self.registry._binding(node.primitive)
                spec = binding.spec
                missing = set(spec.preconditions) - current_facts
                if missing:
                    raise UnsafeExecutionError(
                        f"runtime preconditions failed for {node_id!r}: {sorted(missing)}"
                    )
                arguments = {
                    name: self._resolve_value(reference, frozen_inputs, values)
                    for name, reference in node.arguments.items()
                }
                for name, declared_type in spec.inputs.items():
                    value = _thaw_json(arguments[name])
                    if not declared_type.accepts(value):
                        raise UnsafeExecutionError(
                            f"node {node_id!r} input {name!r} requires "
                            f"{declared_type.name}, got {type(value).__name__}"
                        )
                if binding.runtime_precondition is not None:
                    allowed = self._call_pure(
                        binding.runtime_precondition,
                        arguments,
                        label=f"precondition for {spec.name}",
                    )
                    if not isinstance(allowed, bool):
                        raise UnsafeExecutionError(
                            f"runtime precondition for {spec.name!r} must return bool"
                        )
                    if not allowed:
                        raise UnsafeExecutionError(
                            f"runtime precondition failed for {node_id!r}"
                        )

                if spec.mode is ExecutionMode.PURE:
                    assert binding.callback is not None
                    raw_result = self._call_pure(
                        binding.callback, arguments, label=f"primitive {spec.name}"
                    )
                else:
                    assert spec.adapter_id is not None and spec.operation is not None
                    adapter = self.registry._adapter(spec.adapter_id)
                    if spec.adapter_id not in checkpointed:
                        checkpoint = adapter.checkpoint()
                        checkpoints.append((spec.adapter_id, adapter, checkpoint))
                        checkpointed.add(spec.adapter_id)
                    adapter_arguments = _thaw_json(
                        _freeze_json(arguments, label=f"{spec.name} sandbox arguments")
                    )
                    try:
                        raw_result = adapter.invoke(spec.operation, adapter_arguments)
                    except (KeyboardInterrupt, SystemExit):
                        raise
                    except Exception as error:
                        raise UnsafeExecutionError(
                            f"sandbox primitive {spec.name!r} failed: "
                            f"{type(error).__name__}: {error}"
                        ) from error

                outputs = _normalise_primitive_result(spec, raw_result)
                for output_name, value in outputs.items():
                    values[(node_id, output_name)] = value
                current_facts.difference_update(spec.removes)
                current_facts.update(spec.effects)

            result = {
                name: _thaw_json(
                    self._resolve_value(reference, frozen_inputs, values)
                )
                for name, reference in program.outputs.items()
            }
            if rollback_on_success:
                rollback_failures = rollback_all()
                if rollback_failures:
                    raise UnsafeExecutionError(
                        f"verification rollback failed: {list(rollback_failures)}"
                    )
                checkpoints.clear()
                return result
            for adapter_id, adapter, checkpoint in checkpoints:
                commit = getattr(adapter, "commit", None)
                if callable(commit):
                    try:
                        commit(checkpoint)
                    except Exception as error:
                        raise UnsafeExecutionError(
                            f"sandbox adapter {adapter_id!r} could not commit: "
                            f"{type(error).__name__}: {error}"
                        ) from error
            return result
        except (KeyboardInterrupt, SystemExit):
            rollback_all()
            raise
        except Exception as error:
            rollback_failures = rollback_all()
            if rollback_failures:
                raise UnsafeExecutionError(
                    f"{error}; rollback also failed: {list(rollback_failures)}"
                ) from error
            if isinstance(error, ToolSynthesisError):
                raise
            raise UnsafeExecutionError(
                f"program execution failed: {type(error).__name__}: {error}"
            ) from error

    run = execute


ToolExecutor = ProgramExecutor


class SuiteKind(str, Enum):
    TRAIN = "train"
    HOLDOUT = "holdout"
    CANARY = "canary"


@dataclass(frozen=True, slots=True)
class ToolCase:
    case_id: str
    inputs: Mapping[str, Any]
    expected: Any
    facts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _name(self.case_id, label="case_id"))
        frozen_inputs = _freeze_json(self.inputs, label=f"case {self.case_id} inputs")
        if not isinstance(frozen_inputs, Mapping):  # guarded by the annotation
            raise TypeError("case inputs must be an object")
        object.__setattr__(self, "inputs", frozen_inputs)
        object.__setattr__(
            self,
            "expected",
            _freeze_json(self.expected, label=f"case {self.case_id} expected"),
        )
        object.__setattr__(
            self, "facts", _facts(self.facts, label=f"case {self.case_id} facts")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "inputs": _thaw_json(self.inputs),
            "expected": _thaw_json(self.expected),
            "facts": list(self.facts),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ToolCase":
        return cls(
            case_id=value["case_id"],
            inputs=value["inputs"],
            expected=value["expected"],
            facts=tuple(value.get("facts", ())),
        )


EvaluationCase = ToolCase


@dataclass(frozen=True, slots=True)
class VerificationSuite:
    kind: SuiteKind | str
    cases: tuple[ToolCase, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", SuiteKind(self.kind))
        cases = tuple(
            case if isinstance(case, ToolCase) else ToolCase.from_dict(case)
            for case in self.cases
        )
        object.__setattr__(self, "cases", cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "cases": [case.to_dict() for case in self.cases],
        }


ToolSuite = VerificationSuite


def _normalise_suites(
    suites: Mapping[SuiteKind | str, Sequence[ToolCase]]
    | Sequence[VerificationSuite],
) -> tuple[VerificationSuite, ...]:
    if isinstance(suites, Mapping):
        normalised = tuple(
            VerificationSuite(kind, tuple(cases)) for kind, cases in suites.items()
        )
    else:
        normalised = tuple(
            suite
            if isinstance(suite, VerificationSuite)
            else VerificationSuite(suite["kind"], tuple(suite["cases"]))
            for suite in suites
        )
    by_kind = {suite.kind: suite for suite in normalised}
    if len(by_kind) != len(normalised):
        raise VerificationConfigurationError("suite kinds must be unique")
    missing = set(SuiteKind) - set(by_kind)
    if missing:
        raise VerificationConfigurationError(
            f"train, holdout, and canary suites are required; "
            f"missing {sorted(kind.value for kind in missing)}"
        )
    return tuple(by_kind[kind] for kind in SuiteKind)


@dataclass(frozen=True, slots=True)
class CaseVerification:
    case_id: str
    passed: bool
    actual: Any = None
    error: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _name(self.case_id, label="case_id"))
        if not isinstance(self.passed, bool):
            raise TypeError("case passed must be boolean")
        object.__setattr__(self, "actual", _freeze_json(self.actual, label="actual"))
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError("case error must be text or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "actual": _thaw_json(self.actual),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CaseVerification":
        return cls(
            case_id=value["case_id"],
            passed=value["passed"],
            actual=value.get("actual"),
            error=value.get("error"),
        )


@dataclass(frozen=True, slots=True)
class SuiteVerification:
    kind: SuiteKind | str
    cases: tuple[CaseVerification, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", SuiteKind(self.kind))
        object.__setattr__(self, "cases", tuple(self.cases))

    @property
    def passed_count(self) -> int:
        return sum(case.passed for case in self.cases)

    @property
    def passed(self) -> bool:
        return bool(self.cases) and self.passed_count == len(self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "passed": self.passed,
            "passed_count": self.passed_count,
            "total": len(self.cases),
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SuiteVerification":
        return cls(
            value["kind"],
            tuple(CaseVerification.from_dict(case) for case in value["cases"]),
        )


@dataclass(frozen=True, slots=True)
class VerificationReport:
    suites: tuple[SuiteVerification, ...]

    def __post_init__(self) -> None:
        suites = tuple(self.suites)
        by_kind = {suite.kind: suite for suite in suites}
        if set(by_kind) != set(SuiteKind) or len(by_kind) != len(suites):
            raise ValueError("verification report requires one result for every suite")
        object.__setattr__(self, "suites", tuple(by_kind[kind] for kind in SuiteKind))

    @property
    def passed(self) -> bool:
        return all(suite.passed for suite in self.suites)

    def for_kind(self, kind: SuiteKind | str) -> SuiteVerification:
        selected = SuiteKind(kind)
        return next(suite for suite in self.suites if suite.kind is selected)

    @property
    def train(self) -> SuiteVerification:
        return self.for_kind(SuiteKind.TRAIN)

    @property
    def holdout(self) -> SuiteVerification:
        return self.for_kind(SuiteKind.HOLDOUT)

    @property
    def canary(self) -> SuiteVerification:
        return self.for_kind(SuiteKind.CANARY)

    @property
    def overfit(self) -> bool:
        return self.train.passed and not self.holdout.passed

    def _payload(self) -> dict[str, Any]:
        return {
            "suites": [suite.to_dict() for suite in self.suites],
            "passed": self.passed,
        }

    @property
    def content_hash(self) -> str:
        return _content_hash(self._payload())

    def to_dict(self) -> dict[str, Any]:
        value = self._payload()
        value["content_hash"] = self.content_hash
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "VerificationReport":
        report = cls(
            tuple(SuiteVerification.from_dict(suite) for suite in value["suites"])
        )
        if value.get("content_hash") != report.content_hash:
            raise PersistenceIntegrityError("verification report content hash does not match")
        if value.get("passed") != report.passed:
            raise PersistenceIntegrityError("verification report status does not match")
        return report


def _expected_matches(
    program: ToolProgram, actual: Mapping[str, Any], expected: Any
) -> bool:
    thawed_expected = _thaw_json(expected)
    if isinstance(thawed_expected, Mapping) and set(thawed_expected) == set(program.outputs):
        comparable_actual: Any = dict(actual)
    elif len(program.outputs) == 1:
        comparable_actual = next(iter(actual.values()))
    else:
        return False
    return _canonical_json(comparable_actual) == _canonical_json(thawed_expected)


class ToolVerifier:
    """Runs independent train, holdout, and canary suites."""

    def __init__(
        self,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or SafetyPolicy()
        self.executor = ProgramExecutor(registry, self.policy)

    def validate_suites(
        self,
        suites: Mapping[SuiteKind | str, Sequence[ToolCase]]
        | Sequence[VerificationSuite],
    ) -> tuple[VerificationSuite, ...]:
        normalised = _normalise_suites(suites)
        minimums = {
            SuiteKind.TRAIN: self.policy.minimum_train_cases,
            SuiteKind.HOLDOUT: self.policy.minimum_holdout_cases,
            SuiteKind.CANARY: self.policy.minimum_canary_cases,
        }
        seen_ids: dict[str, SuiteKind] = {}
        seen_inputs: dict[str, SuiteKind] = {}
        for suite in normalised:
            if len(suite.cases) < minimums[suite.kind]:
                raise VerificationConfigurationError(
                    f"{suite.kind.value} requires at least {minimums[suite.kind]} cases"
                )
            for case in suite.cases:
                previous_kind = seen_ids.get(case.case_id)
                if previous_kind is not None:
                    raise VerificationConfigurationError(
                        f"case id {case.case_id!r} appears in both "
                        f"{previous_kind.value} and {suite.kind.value}"
                    )
                seen_ids[case.case_id] = suite.kind
                fingerprint = _content_hash(
                    {"inputs": case.inputs, "facts": list(case.facts)}
                )
                previous_kind = seen_inputs.get(fingerprint)
                if previous_kind is not None and previous_kind is not suite.kind:
                    raise VerificationConfigurationError(
                        "identical inputs cannot cross train, holdout, and canary splits"
                    )
                seen_inputs[fingerprint] = suite.kind
        return normalised

    def verify_suite(
        self, program: ToolProgram, suite: VerificationSuite
    ) -> SuiteVerification:
        results: list[CaseVerification] = []
        for case in suite.cases:
            try:
                asserted_facts = set(program.preconditions).union(case.facts)
                actual = self.executor.execute(
                    program,
                    _thaw_json(case.inputs),
                    facts=asserted_facts,
                    rollback_on_success=True,
                )
                passed = _expected_matches(program, actual, case.expected)
                results.append(
                    CaseVerification(
                        case.case_id,
                        passed,
                        actual=actual,
                        error=None if passed else "output mismatch",
                    )
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as error:
                results.append(
                    CaseVerification(
                        case.case_id,
                        False,
                        error=f"{type(error).__name__}: {error}",
                    )
                )
        return SuiteVerification(suite.kind, tuple(results))

    def verify(
        self,
        program: ToolProgram,
        suites: Mapping[SuiteKind | str, Sequence[ToolCase]]
        | Sequence[VerificationSuite],
        *,
        known_semantic_hashes: Iterable[str] = (),
    ) -> VerificationReport:
        analysis = StaticAnalyzer(
            self.registry,
            self.policy,
            known_semantic_hashes=known_semantic_hashes,
        ).analyze(program)
        analysis.raise_for_errors()
        normalised = self.validate_suites(suites)
        return VerificationReport(
            tuple(self.verify_suite(program, suite) for suite in normalised)
        )


CandidateVerifier = ToolVerifier


@dataclass(frozen=True, slots=True)
class ToolArtifact:
    """Verified tool plus the exact primitive contracts it was verified against."""

    program: ToolProgram
    analysis: ProgramAnalysis
    verification: VerificationReport
    primitive_descriptors: tuple[Mapping[str, Any], ...]
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.analysis.program_hash != self.program.content_hash:
            raise ValueError("analysis belongs to a different program")
        if not self.analysis.valid:
            raise ValueError("cannot create an artifact from an invalid program")
        if not self.verification.passed:
            raise ValueError("cannot create an artifact from failed verification")
        descriptors: list[Mapping[str, Any]] = []
        names: set[str] = set()
        for descriptor in self.primitive_descriptors:
            frozen = _freeze_json(descriptor, label="primitive descriptor")
            if not isinstance(frozen, Mapping):
                raise TypeError("primitive descriptors must be objects")
            name = frozen.get("name")
            if not isinstance(name, str) or name in names:
                raise ValueError("primitive descriptor names must be present and unique")
            names.add(name)
            descriptors.append(frozen)
        if names != set(self.analysis.used_primitives):
            raise ValueError("artifact descriptors do not match used primitives")
        object.__setattr__(
            self,
            "primitive_descriptors",
            tuple(sorted(descriptors, key=lambda item: item["name"])),
        )
        created_at = _number(self.created_at, label="created_at")
        object.__setattr__(self, "created_at", created_at)

    def _payload(self) -> dict[str, Any]:
        return {
            "format_version": _FORMAT_VERSION,
            "program": self.program.to_dict(),
            "verification": self.verification.to_dict(),
            "primitive_descriptors": [
                _thaw_json(value) for value in self.primitive_descriptors
            ],
            "created_at": self.created_at,
        }

    @property
    def content_hash(self) -> str:
        return _content_hash(self._payload())

    @property
    def name(self) -> str:
        return self.program.name

    @property
    def semantic_hash(self) -> str:
        return self.program.semantic_hash

    def to_dict(self) -> dict[str, Any]:
        value = self._payload()
        value["content_hash"] = self.content_hash
        return value

    def execute(
        self,
        registry: PrimitiveRegistry,
        inputs: Mapping[str, Any],
        *,
        facts: Iterable[str] | None = None,
        policy: SafetyPolicy | None = None,
    ) -> dict[str, Any]:
        registry.verify_descriptors(self.primitive_descriptors)
        return ProgramExecutor(registry, policy).execute(
            self.program, inputs, facts=facts
        )

    def run(
        self,
        registry: PrimitiveRegistry,
        inputs: Mapping[str, Any],
        *,
        facts: Iterable[str] | None = None,
        policy: SafetyPolicy | None = None,
    ) -> Any:
        outputs = self.execute(registry, inputs, facts=facts, policy=policy)
        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return outputs

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> "ToolArtifact":
        if value.get("format_version") != _FORMAT_VERSION:
            raise ValueError("unsupported tool artifact format")
        program = ToolProgram.from_dict(value["program"])
        verification = VerificationReport.from_dict(value["verification"])
        descriptors = tuple(value.get("primitive_descriptors", ()))
        registry.verify_descriptors(descriptors)
        analysis = StaticAnalyzer(registry, policy).analyze(program)
        analysis.raise_for_errors()
        artifact = cls(
            program=program,
            analysis=analysis,
            verification=verification,
            primitive_descriptors=descriptors,
            created_at=value["created_at"],
        )
        if value.get("content_hash") != artifact.content_hash:
            raise PersistenceIntegrityError("tool artifact content hash does not match")
        return artifact


InventedTool = ToolArtifact


class DecisionStatus(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class RejectionReason(str, Enum):
    INVALID_REQUEST = "invalid_request"
    INVALID_PROGRAM = "invalid_program"
    UNSAFE = "unsafe"
    NOT_NOVEL = "not_novel"
    NO_CANDIDATE = "no_candidate"
    TRAIN_FAILED = "train_failed"
    OVERFIT = "overfit"
    CANARY_FAILED = "canary_failed"
    VERIFICATION_FAILED = "verification_failed"


@dataclass(frozen=True, slots=True)
class SynthesisDecision:
    status: DecisionStatus | str
    reasons: tuple[RejectionReason | str, ...] = ()
    message: str = ""
    candidate: ToolProgram | None = None
    analysis: ProgramAnalysis | None = None
    verification: VerificationReport | None = None
    artifact: ToolArtifact | None = None

    def __post_init__(self) -> None:
        status = DecisionStatus(self.status)
        reasons = tuple(RejectionReason(reason) for reason in self.reasons)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "reasons", reasons)
        if not isinstance(self.message, str):
            raise TypeError("decision message must be text")
        if status is DecisionStatus.ACCEPTED:
            if reasons or self.artifact is None:
                raise ValueError("accepted decisions require an artifact and no reasons")
            if self.candidate != self.artifact.program:
                raise ValueError("accepted decision candidate and artifact must match")
        elif self.artifact is not None or not reasons:
            raise ValueError("rejected decisions require reasons and no artifact")

    @property
    def accepted(self) -> bool:
        return self.status is DecisionStatus.ACCEPTED

    @property
    def rejected(self) -> bool:
        return not self.accepted

    @property
    def reason(self) -> str | None:
        return None if not self.reasons else self.reasons[0].value

    @property
    def tool(self) -> ToolArtifact | None:
        return self.artifact

    def summary(self) -> dict[str, Any]:
        value = {
            "status": self.status.value,
            "reasons": [reason.value for reason in self.reasons],
            "message": self.message,
            "candidate_hash": (
                None if self.candidate is None else self.candidate.content_hash
            ),
            "semantic_hash": (
                None if self.candidate is None else self.candidate.semantic_hash
            ),
            "verification_hash": (
                None if self.verification is None else self.verification.content_hash
            ),
            "artifact_hash": (
                None if self.artifact is None else self.artifact.content_hash
            ),
        }
        value["content_hash"] = _content_hash(value)
        return value


ToolDecision = SynthesisDecision


@dataclass(frozen=True, slots=True)
class RollbackResult:
    name: str
    previous_hash: str
    active_hash: str | None
    reason: str

    @property
    def deactivated(self) -> bool:
        return self.active_hash is None


class ToolStore:
    """Content-addressed accepted tools, rejection audit, and active versions."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> None:
        if not isinstance(registry, PrimitiveRegistry):
            raise TypeError("registry must be a PrimitiveRegistry")
        self.registry = registry
        self.policy = policy or SafetyPolicy()
        self._artifacts: dict[str, ToolArtifact] = {}
        self._active: dict[str, str] = {}
        self._versions: dict[str, list[str]] = defaultdict(list)
        self._rejections: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._lock = threading.RLock()

    @property
    def semantic_hashes(self) -> frozenset[str]:
        with self._lock:
            return frozenset(
                artifact.semantic_hash for artifact in self._artifacts.values()
            )

    @property
    def rejections(self) -> tuple[Mapping[str, Any], ...]:
        with self._lock:
            return tuple(
                _freeze_json(value, label="rejection") for value in self._rejections
            )

    @property
    def events(self) -> tuple[Mapping[str, Any], ...]:
        with self._lock:
            return tuple(_freeze_json(value, label="event") for value in self._events)

    @property
    def active_names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._active))

    def _append_event(
        self,
        kind: str,
        name: str | None,
        *,
        artifact_hash: str | None = None,
        target_hash: str | None = None,
        reason: str = "",
    ) -> None:
        previous_hash = self._events[-1]["content_hash"] if self._events else "0" * 64
        event = {
            "sequence": len(self._events),
            "kind": kind,
            "name": name,
            "artifact_hash": artifact_hash,
            "target_hash": target_hash,
            "reason": reason,
            "previous_hash": previous_hash,
        }
        event["content_hash"] = _content_hash(event)
        self._events.append(event)

    def install(self, artifact: ToolArtifact) -> ToolArtifact:
        if not isinstance(artifact, ToolArtifact):
            raise TypeError("artifact must be a ToolArtifact")
        self.registry.verify_descriptors(artifact.primitive_descriptors)
        with self._lock:
            existing_hash = next(
                (
                    content_hash
                    for content_hash, existing in self._artifacts.items()
                    if existing.semantic_hash == artifact.semantic_hash
                ),
                None,
            )
            if existing_hash is not None and existing_hash != artifact.content_hash:
                raise StaticAnalysisError("an equivalent declarative tool already exists")
            if artifact.content_hash not in self._artifacts:
                analysis = StaticAnalyzer(self.registry, self.policy).analyze(artifact.program)
                analysis.raise_for_errors()
                self._artifacts[artifact.content_hash] = artifact
                self._versions[artifact.name].append(artifact.content_hash)
                self._append_event(
                    "accepted",
                    artifact.name,
                    artifact_hash=artifact.content_hash,
                    target_hash=artifact.content_hash,
                )
            self._active[artifact.name] = artifact.content_hash
        return artifact

    promote = install

    def record(self, decision: SynthesisDecision) -> SynthesisDecision:
        if not isinstance(decision, SynthesisDecision):
            raise TypeError("decision must be a SynthesisDecision")
        if decision.accepted:
            assert decision.artifact is not None
            self.install(decision.artifact)
        else:
            summary = decision.summary()
            with self._lock:
                self._rejections.append(summary)
                self._append_event(
                    "rejected",
                    None if decision.candidate is None else decision.candidate.name,
                    artifact_hash=summary["candidate_hash"],
                    reason=decision.reason or "rejected",
                )
        return decision

    def active(self, name: str) -> ToolArtifact | None:
        with self._lock:
            content_hash = self._active.get(name)
            return None if content_hash is None else self._artifacts[content_hash]

    get_active = active

    def get(self, content_hash: str) -> ToolArtifact:
        with self._lock:
            try:
                return self._artifacts[content_hash]
            except KeyError as error:
                raise KeyError(f"unknown tool artifact {content_hash!r}") from error

    def execute(
        self,
        name: str,
        inputs: Mapping[str, Any],
        *,
        facts: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        artifact = self.active(name)
        if artifact is None:
            raise KeyError(f"tool {name!r} has no active version")
        return artifact.execute(
            self.registry, inputs, facts=facts, policy=self.policy
        )

    def rollback(
        self,
        name: str,
        *,
        to_hash: str | None = None,
        reason: str = "operator rollback",
    ) -> RollbackResult:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("rollback reason must be non-empty")
        with self._lock:
            current_hash = self._active.get(name)
            if current_hash is None:
                raise KeyError(f"tool {name!r} has no active version")
            versions = self._versions[name]
            current_index = versions.index(current_hash)
            if to_hash is None:
                target_hash = versions[current_index - 1] if current_index > 0 else None
            else:
                if to_hash not in versions:
                    raise ValueError("rollback target is not a version of this tool")
                target_index = versions.index(to_hash)
                if target_index >= current_index:
                    raise ValueError("rollback target must precede the active version")
                target_hash = to_hash
            if target_hash is None:
                self._active.pop(name, None)
            else:
                self._active[name] = target_hash
            self._append_event(
                "rollback",
                name,
                artifact_hash=current_hash,
                target_hash=target_hash,
                reason=reason,
            )
            return RollbackResult(name, current_hash, target_hash, reason)

    def _payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "format_version": self.FORMAT_VERSION,
                "artifacts": [
                    self._artifacts[content_hash].to_dict()
                    for content_hash in sorted(self._artifacts)
                ],
                "active": dict(sorted(self._active.items())),
                "versions": {
                    name: list(versions)
                    for name, versions in sorted(self._versions.items())
                },
                "rejections": list(self._rejections),
                "events": list(self._events),
            }

    def to_dict(self) -> dict[str, Any]:
        value = self._payload()
        value["content_hash"] = _content_hash(value)
        return value

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), indent=indent, sort_keys=True, ensure_ascii=True, allow_nan=False
        )

    def save(self, path: str | Path) -> None:
        _atomic_write(path, self.to_json() + "\n")

    save_json = save

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
        *,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> "ToolStore":
        if value.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported tool store format")
        payload = {key: item for key, item in value.items() if key != "content_hash"}
        if value.get("content_hash") != _content_hash(payload):
            raise PersistenceIntegrityError("tool store content hash does not match")
        store = cls(registry, policy)
        for artifact_value in value.get("artifacts", ()):
            artifact = ToolArtifact.from_dict(
                artifact_value, registry=registry, policy=policy
            )
            if artifact.content_hash in store._artifacts:
                raise PersistenceIntegrityError("duplicate artifact in tool store")
            store._artifacts[artifact.content_hash] = artifact
        active = dict(value.get("active", {}))
        versions = {
            name: list(items) for name, items in value.get("versions", {}).items()
        }
        for name, items in versions.items():
            _name(name, label="persisted tool name")
            if not items or len(items) != len(set(items)):
                raise PersistenceIntegrityError("tool version history is invalid")
            for content_hash in items:
                artifact = store._artifacts.get(content_hash)
                if artifact is None or artifact.name != name:
                    raise PersistenceIntegrityError("tool version references invalid artifact")
        for name, content_hash in active.items():
            if content_hash not in versions.get(name, ()):
                raise PersistenceIntegrityError("active tool references invalid version")
        store._active = active
        store._versions = defaultdict(list, versions)
        store._rejections = [
            _thaw_json(_freeze_json(item, label="persisted rejection"))
            for item in value.get("rejections", ())
        ]
        for rejection in store._rejections:
            persisted_hash = rejection.get("content_hash")
            unhashed = {
                key: item for key, item in rejection.items() if key != "content_hash"
            }
            if persisted_hash != _content_hash(unhashed):
                raise PersistenceIntegrityError("persisted rejection hash is invalid")
        store._events = [
            _thaw_json(_freeze_json(item, label="persisted event"))
            for item in value.get("events", ())
        ]
        previous_hash = "0" * 64
        for sequence, event in enumerate(store._events):
            persisted_hash = event.get("content_hash")
            unhashed = {key: item for key, item in event.items() if key != "content_hash"}
            if (
                event.get("sequence") != sequence
                or event.get("previous_hash") != previous_hash
                or persisted_hash != _content_hash(unhashed)
            ):
                raise PersistenceIntegrityError("tool event hash chain is invalid")
            previous_hash = persisted_hash
        return store

    @classmethod
    def from_json(
        cls,
        value: str | bytes | bytearray,
        *,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> "ToolStore":
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError("invalid tool store JSON") from error
        if not isinstance(payload, Mapping):
            raise TypeError("tool store JSON root must be an object")
        return cls.from_dict(payload, registry=registry, policy=policy)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
    ) -> "ToolStore":
        return cls.from_json(
            Path(path).read_text(encoding="utf-8"),
            registry=registry,
            policy=policy,
        )

    load_json = load


ToolCatalog = ToolStore
ToolRepository = ToolStore


@dataclass(frozen=True, slots=True)
class SynthesisRequest:
    name: str
    input_types: Mapping[str, TypeLike]
    output_types: Mapping[str, TypeLike] | TypeLike
    suites: Mapping[SuiteKind | str, Sequence[ToolCase]] | Sequence[VerificationSuite]
    preconditions: tuple[str, ...] = ()
    constants: tuple[Any, ...] = ()
    min_nodes: int = 1
    max_nodes: int = 3
    max_candidates: int | None = None
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, label="tool name"))
        object.__setattr__(
            self,
            "input_types",
            _type_map(self.input_types, label="request inputs", allow_empty=True),
        )
        output_declaration = self.output_types
        if isinstance(output_declaration, Mapping):
            outputs = output_declaration
        else:
            outputs = {"result": output_declaration}
        object.__setattr__(
            self,
            "output_types",
            _type_map(outputs, label="request outputs", allow_empty=False),
        )
        object.__setattr__(self, "suites", _normalise_suites(self.suites))
        object.__setattr__(
            self,
            "preconditions",
            _facts(self.preconditions, label="request preconditions"),
        )
        object.__setattr__(
            self,
            "constants",
            tuple(
                _freeze_json(value, label=f"constant[{index}]")
                for index, value in enumerate(self.constants)
            ),
        )
        for field_name in ("min_nodes", "max_nodes"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.max_nodes < self.min_nodes:
            raise ValueError("max_nodes must be at least min_nodes")
        if self.max_candidates is not None and (
            isinstance(self.max_candidates, bool)
            or not isinstance(self.max_candidates, int)
            or self.max_candidates < 1
        ):
            raise ValueError("max_candidates must be a positive integer or None")
        if not isinstance(self.description, str):
            raise TypeError("description must be text")

    def suite(self, kind: SuiteKind | str) -> VerificationSuite:
        selected = SuiteKind(kind)
        return next(suite for suite in self.suites if suite.kind is selected)


ToolSynthesisRequest = SynthesisRequest


@dataclass(frozen=True, slots=True)
class _AvailableValue:
    reference: ValueRef
    type_spec: TypeSpec

    @property
    def key(self) -> str:
        return _canonical_json(self.reference.to_dict())


@dataclass(frozen=True, slots=True)
class _SearchState:
    nodes: tuple[ToolNode, ...]
    available: tuple[_AvailableValue, ...]
    facts: frozenset[str]
    cost: float
    risk: float


def _analysis_rejection_reasons(
    analysis: ProgramAnalysis,
) -> tuple[RejectionReason, ...]:
    codes = {issue.code for issue in analysis.issues}
    reasons: list[RejectionReason] = []
    if "not_novel" in codes:
        reasons.append(RejectionReason.NOT_NOVEL)
    unsafe_codes = {
        "forbidden_primitive",
        "sandbox_forbidden",
        "side_effect",
        "cost_budget",
        "risk_budget",
        "irreversible",
    }
    if codes.intersection(unsafe_codes):
        reasons.append(RejectionReason.UNSAFE)
    if codes - unsafe_codes - {"not_novel"}:
        reasons.append(RejectionReason.INVALID_PROGRAM)
    return tuple(reasons or (RejectionReason.INVALID_PROGRAM,))


class ToolSynthesizer:
    """Bounded enumerative synthesis over registry descriptors."""

    def __init__(
        self,
        registry: PrimitiveRegistry,
        policy: SafetyPolicy | None = None,
        *,
        store: ToolStore | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(registry, PrimitiveRegistry):
            raise TypeError("registry must be a PrimitiveRegistry")
        if store is not None and store.registry is not registry:
            raise ValueError("synthesizer and store must share one primitive registry")
        if store is not None and policy is not None and policy != store.policy:
            raise ValueError("synthesizer and store must share one safety policy")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.registry = registry
        self.policy = policy or (store.policy if store is not None else SafetyPolicy())
        self.store = store
        self.clock = clock
        self.verifier = ToolVerifier(registry, self.policy)

    @property
    def known_semantic_hashes(self) -> frozenset[str]:
        return frozenset() if self.store is None else self.store.semantic_hashes

    def _finish(self, decision: SynthesisDecision) -> SynthesisDecision:
        if self.store is not None:
            self.store.record(decision)
        return decision

    def _rejected(
        self,
        reasons: Iterable[RejectionReason],
        message: str,
        *,
        candidate: ToolProgram | None = None,
        analysis: ProgramAnalysis | None = None,
        verification: VerificationReport | None = None,
    ) -> SynthesisDecision:
        return self._finish(
            SynthesisDecision(
                DecisionStatus.REJECTED,
                tuple(dict.fromkeys(reasons)),
                message,
                candidate=candidate,
                analysis=analysis,
                verification=verification,
            )
        )

    def _accepted(
        self,
        program: ToolProgram,
        analysis: ProgramAnalysis,
        verification: VerificationReport,
    ) -> SynthesisDecision:
        artifact = ToolArtifact(
            program=program,
            analysis=analysis,
            verification=verification,
            primitive_descriptors=self.registry.descriptors(
                analysis.used_primitives
            ),
            created_at=self.clock(),
        )
        return self._finish(
            SynthesisDecision(
                DecisionStatus.ACCEPTED,
                message="candidate passed static analysis, train, holdout, and canary",
                candidate=program,
                analysis=analysis,
                verification=verification,
                artifact=artifact,
            )
        )

    def consider(
        self,
        program: ToolProgram,
        suites: Mapping[SuiteKind | str, Sequence[ToolCase]]
        | Sequence[VerificationSuite],
    ) -> SynthesisDecision:
        """Analyze and verify an externally proposed declarative candidate."""

        analysis = StaticAnalyzer(
            self.registry,
            self.policy,
            known_semantic_hashes=self.known_semantic_hashes,
        ).analyze(program)
        if not analysis.valid:
            return self._rejected(
                _analysis_rejection_reasons(analysis),
                "; ".join(issue.message for issue in analysis.issues),
                candidate=program,
                analysis=analysis,
            )
        try:
            normalised_suites = self.verifier.validate_suites(suites)
        except (TypeError, ValueError, VerificationConfigurationError) as error:
            return self._rejected(
                (RejectionReason.INVALID_REQUEST,),
                str(error),
                candidate=program,
                analysis=analysis,
            )
        verification = VerificationReport(
            tuple(
                self.verifier.verify_suite(program, suite)
                for suite in normalised_suites
            )
        )
        if verification.overfit:
            return self._rejected(
                (RejectionReason.OVERFIT,),
                "candidate fit training cases but failed holdout",
                candidate=program,
                analysis=analysis,
                verification=verification,
            )
        if verification.train.passed and verification.holdout.passed and not verification.canary.passed:
            return self._rejected(
                (RejectionReason.CANARY_FAILED,),
                "candidate regressed on canary cases",
                candidate=program,
                analysis=analysis,
                verification=verification,
            )
        if not verification.passed:
            reason = (
                RejectionReason.TRAIN_FAILED
                if not verification.train.passed
                else RejectionReason.VERIFICATION_FAILED
            )
            return self._rejected(
                (reason,),
                "candidate did not pass every verification case",
                candidate=program,
                analysis=analysis,
                verification=verification,
            )
        return self._accepted(program, analysis, verification)

    verify_candidate = consider

    def _argument_bindings(
        self,
        spec: PrimitiveSpec,
        available: Sequence[_AvailableValue],
    ) -> Iterable[dict[str, ValueRef]]:
        ports = tuple(spec.inputs)
        choices: list[tuple[_AvailableValue, ...]] = []
        for port in ports:
            expected = spec.inputs[port]
            matching = tuple(
                sorted(
                    (
                        value
                        for value in available
                        if expected.accepts_type(value.type_spec)
                    ),
                    key=lambda value: value.key,
                )
            )
            if not matching:
                return ()
            choices.append(matching)
        products: Iterable[tuple[_AvailableValue, ...]]
        products = itertools.product(*choices) if ports else ((),)
        return (
            {port: value.reference for port, value in zip(ports, values)}
            for values in itertools.islice(
                products, self.policy.max_bindings_per_primitive
            )
        )

    @staticmethod
    def _state_key(state: _SearchState) -> str:
        return _content_hash(
            {
                "nodes": [node.to_dict() for node in state.nodes],
                "facts": sorted(state.facts),
            }
        )

    def invent(
        self,
        request: SynthesisRequest | None = None,
        **kwargs: Any,
    ) -> SynthesisDecision:
        """Invent a missing typed tool, selecting only on the train split."""

        if request is None:
            try:
                request = SynthesisRequest(**kwargs)
            except (TypeError, ValueError, VerificationConfigurationError) as error:
                return self._rejected(
                    (RejectionReason.INVALID_REQUEST,), str(error)
                )
        elif kwargs:
            raise TypeError("pass either a SynthesisRequest or keyword fields, not both")
        if not isinstance(request, SynthesisRequest):
            raise TypeError("request must be a SynthesisRequest")
        if request.max_nodes > self.policy.max_nodes:
            return self._rejected(
                (RejectionReason.UNSAFE,),
                "request max_nodes exceeds the safety policy",
            )
        try:
            suites = self.verifier.validate_suites(request.suites)
        except (TypeError, ValueError, VerificationConfigurationError) as error:
            return self._rejected(
                (RejectionReason.INVALID_REQUEST,), str(error)
            )
        train_suite = next(suite for suite in suites if suite.kind is SuiteKind.TRAIN)
        candidate_limit = min(
            request.max_candidates or self.policy.max_candidates,
            self.policy.max_candidates,
        )

        initial_available = [
            _AvailableValue(InputRef(name), type_spec)
            for name, type_spec in sorted(request.input_types.items())
        ]
        initial_available.extend(
            _AvailableValue(
                Literal(_thaw_json(value)), TypeSpec.of_value(_thaw_json(value))
            )
            for value in request.constants
        )
        frontier = [
            _SearchState(
                nodes=(),
                available=tuple(initial_available),
                facts=frozenset(request.preconditions),
                cost=0.0,
                risk=0.0,
            )
        ]
        generated = 0
        train_fits: list[tuple[ToolProgram, ProgramAnalysis]] = []
        saw_not_novel = False
        saw_policy_rejection = False

        for depth in range(1, request.max_nodes + 1):
            next_frontier: list[_SearchState] = []
            seen_states: set[str] = set()
            stop = False
            for state in frontier:
                for spec in self.registry.primitives:
                    if spec.name in self.policy.forbidden_primitives:
                        saw_policy_rejection = True
                        continue
                    if spec.mode is ExecutionMode.SANDBOX and not self.policy.allow_sandbox:
                        saw_policy_rejection = True
                        continue
                    if set(spec.side_effects) - set(self.policy.allowed_side_effects):
                        saw_policy_rejection = True
                        continue
                    if self.policy.require_reversible and not spec.reversible:
                        saw_policy_rejection = True
                        continue
                    projected_cost = state.cost + spec.cost
                    projected_risk = min(1.0, state.risk + spec.risk)
                    if (
                        projected_cost > self.policy.max_cost
                        or projected_risk > self.policy.max_risk
                    ):
                        saw_policy_rejection = True
                        continue
                    if not set(spec.preconditions).issubset(state.facts):
                        continue
                    for arguments in self._argument_bindings(spec, state.available):
                        if state.nodes and spec.inputs and not any(
                            isinstance(reference, NodeRef)
                            for reference in arguments.values()
                        ):
                            continue
                        node_id = f"n{len(state.nodes)}"
                        node = ToolNode(
                            node_id,
                            spec.name,
                            arguments,
                            after=(() if not state.nodes else (state.nodes[-1].node_id,)),
                        )
                        nodes = state.nodes + (node,)
                        available = state.available + tuple(
                            _AvailableValue(NodeRef(node_id, name), output_type)
                            for name, output_type in spec.outputs.items()
                        )
                        facts = set(state.facts)
                        facts.difference_update(spec.removes)
                        facts.update(spec.effects)
                        next_state = _SearchState(
                            nodes,
                            available,
                            frozenset(facts),
                            projected_cost,
                            projected_risk,
                        )
                        state_key = self._state_key(next_state)
                        if state_key not in seen_states:
                            seen_states.add(state_key)
                            if len(next_frontier) < self.policy.max_candidates:
                                next_frontier.append(next_state)

                        if depth < request.min_nodes:
                            continue
                        output_choices: list[tuple[_AvailableValue, ...]] = []
                        possible = True
                        for expected_type in request.output_types.values():
                            matching = tuple(
                                value
                                for value in available
                                if expected_type.accepts_type(value.type_spec)
                            )
                            if not matching:
                                possible = False
                                break
                            output_choices.append(matching)
                        if not possible:
                            continue
                        for selected in itertools.product(*output_choices):
                            if not any(
                                isinstance(value.reference, NodeRef)
                                and value.reference.node_id == node_id
                                for value in selected
                            ):
                                continue
                            program = ToolProgram(
                                request.name,
                                request.input_types,
                                nodes,
                                {
                                    name: value.reference
                                    for name, value in zip(
                                        request.output_types, selected
                                    )
                                },
                                preconditions=request.preconditions,
                                description=request.description,
                            )
                            generated += 1
                            analysis = StaticAnalyzer(
                                self.registry,
                                self.policy,
                                known_semantic_hashes=self.known_semantic_hashes,
                            ).analyze(program)
                            if not analysis.valid:
                                if any(
                                    issue.code == "not_novel"
                                    for issue in analysis.issues
                                ):
                                    saw_not_novel = True
                                if _analysis_rejection_reasons(analysis) == (
                                    RejectionReason.UNSAFE,
                                ):
                                    saw_policy_rejection = True
                                if generated >= candidate_limit:
                                    stop = True
                                    break
                                continue
                            train_result = self.verifier.verify_suite(
                                program, train_suite
                            )
                            if train_result.passed:
                                train_fits.append((program, analysis))
                            if generated >= candidate_limit:
                                stop = True
                                break
                        if stop:
                            break
                    if stop:
                        break
                if stop:
                    break
            if train_fits or stop:
                break
            frontier = next_frontier
            if not frontier:
                break

        if not train_fits:
            reasons: list[RejectionReason] = []
            if saw_not_novel:
                reasons.append(RejectionReason.NOT_NOVEL)
            if saw_policy_rejection:
                reasons.append(RejectionReason.UNSAFE)
            reasons.append(RejectionReason.NO_CANDIDATE)
            return self._rejected(
                reasons,
                f"no candidate fit the training suite within {generated} evaluated programs",
            )

        program, analysis = min(
            train_fits,
            key=lambda item: (
                len(item[0].nodes),
                item[1].total_cost,
                item[1].total_risk,
                item[0].semantic_hash,
            ),
        )
        verification = VerificationReport(
            tuple(self.verifier.verify_suite(program, suite) for suite in suites)
        )
        if verification.overfit:
            return self._rejected(
                (RejectionReason.OVERFIT,),
                "training-selected candidate failed holdout; holdout was not used to retry search",
                candidate=program,
                analysis=analysis,
                verification=verification,
            )
        if verification.train.passed and verification.holdout.passed and not verification.canary.passed:
            return self._rejected(
                (RejectionReason.CANARY_FAILED,),
                "training-selected candidate failed canary",
                candidate=program,
                analysis=analysis,
                verification=verification,
            )
        if not verification.passed:
            return self._rejected(
                (RejectionReason.VERIFICATION_FAILED,),
                "training-selected candidate did not pass all verification suites",
                candidate=program,
                analysis=analysis,
                verification=verification,
            )
        return self._accepted(program, analysis, verification)

    synthesize = invent


ToolSynthesisEngine = ToolSynthesizer


def invent_tool(
    registry: PrimitiveRegistry,
    request: SynthesisRequest,
    *,
    policy: SafetyPolicy | None = None,
    store: ToolStore | None = None,
) -> SynthesisDecision:
    return ToolSynthesizer(registry, policy, store=store).invent(request)


__all__ = [
    "AnalysisIssue",
    "CandidateVerifier",
    "CaseVerification",
    "DataflowNode",
    "DataflowProgram",
    "DecisionStatus",
    "DeclarativeTool",
    "EvaluationCase",
    "ExecutionMode",
    "InputRef",
    "InventedTool",
    "Literal",
    "LiteralValue",
    "NodeOutputRef",
    "NodeRef",
    "PersistenceIntegrityError",
    "PrimitiveDefinition",
    "PrimitiveRegistry",
    "PrimitiveSpec",
    "ProgramAnalysis",
    "ProgramExecutor",
    "RegistrationError",
    "RejectionReason",
    "RollbackResult",
    "SafetyPolicy",
    "SandboxAdapter",
    "StaticAnalysisError",
    "StaticAnalyzer",
    "SuiteKind",
    "SuiteVerification",
    "SynthesisDecision",
    "SynthesisRequest",
    "ToolAnalyzer",
    "ToolArtifact",
    "ToolCase",
    "ToolCatalog",
    "ToolDecision",
    "ToolExecutor",
    "ToolNode",
    "ToolProgram",
    "ToolRepository",
    "ToolStore",
    "ToolSuite",
    "ToolSynthesisEngine",
    "ToolSynthesisError",
    "ToolSynthesisRequest",
    "ToolSynthesizer",
    "ToolVerifier",
    "TypeSpec",
    "TypedPrimitive",
    "UnknownPrimitiveError",
    "UnsafeExecutionError",
    "VerificationConfigurationError",
    "VerificationReport",
    "VerificationSuite",
    "invent_tool",
]
