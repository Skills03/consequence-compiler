"""Event-driven execution for sparse deterministic mechanism graphs.

The runtime deliberately measures compute in declared operation units rather than
wall-clock time.  Mechanism callbacks are expected to be deterministic and to
read only the dependencies they declare.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from heapq import heappop, heappush
from threading import Lock, RLock
from types import MappingProxyType
from typing import Any, Final


GLOBAL_ENTITY: Final[str] = "__global__"


class SparseRuntimeError(ValueError):
    """Raised when a mechanism graph or evaluation result is invalid."""


class DependencyCycleError(SparseRuntimeError):
    """Raised when mechanism outputs create a dependency cycle."""


class _DeleteValue:
    def __repr__(self) -> str:
        return "DELETE"


DELETE: Final = _DeleteValue()
_MISSING: Final = object()


def _check_hashable(value: Any, label: str) -> None:
    if value is None:
        raise ValueError(f"{label} cannot be None")
    try:
        hash(value)
    except TypeError as error:
        raise TypeError(f"{label} must be hashable") from error


@dataclass(frozen=True)
class StateKey:
    """An exact entity/variable address in runtime state."""

    entity: Hashable
    variable: Hashable

    def __post_init__(self) -> None:
        _check_hashable(self.entity, "entity")
        _check_hashable(self.variable, "variable")


StateRef = StateKey
VariableKey = StateKey


@dataclass(frozen=True)
class Dependency:
    """A dependency selector; ``None`` is a wildcard for that dimension."""

    entity: Hashable | None = None
    variable: Hashable | None = None

    def __post_init__(self) -> None:
        if self.entity is not None:
            _check_hashable(self.entity, "dependency entity")
        if self.variable is not None:
            _check_hashable(self.variable, "dependency variable")

    @property
    def is_exact(self) -> bool:
        return self.entity is not None and self.variable is not None

    @property
    def key(self) -> StateKey:
        if not self.is_exact:
            raise ValueError("a wildcard dependency has no exact state key")
        return StateKey(self.entity, self.variable)

    def matches(self, key: StateKey) -> bool:
        return (
            (self.entity is None or self.entity == key.entity)
            and (self.variable is None or self.variable == key.variable)
        )

    @classmethod
    def for_entity(cls, entity: Hashable) -> Dependency:
        return cls(entity=entity)

    @classmethod
    def for_variable(cls, variable: Hashable) -> Dependency:
        return cls(variable=variable)


DependencySelector = Dependency


def state_key(entity: Any, variable: Any = _MISSING) -> StateKey:
    """Normalize a state address.

    A bare variable name addresses the global entity.  Entity-specific keys can
    be supplied as ``StateKey`` values or ``(entity, variable)`` pairs.
    """

    if variable is not _MISSING:
        return StateKey(entity, variable)
    if isinstance(entity, StateKey):
        return entity
    if isinstance(entity, tuple) and len(entity) == 2:
        return StateKey(entity[0], entity[1])
    return StateKey(GLOBAL_ENTITY, entity)


key = state_key


def _dependency(value: Any) -> Dependency:
    if isinstance(value, Dependency):
        return value
    if isinstance(value, tuple) and len(value) == 2:
        if value[0] is None or value[1] is None:
            return Dependency(value[0], value[1])
    exact = state_key(value)
    return Dependency(exact.entity, exact.variable)


@dataclass(frozen=True)
class StateDelta:
    """One set or delete event for an entity variable."""

    entity: Hashable
    variable: Hashable
    value: Any = None
    delete: bool = False

    def __post_init__(self) -> None:
        _check_hashable(self.entity, "delta entity")
        _check_hashable(self.variable, "delta variable")
        if not isinstance(self.delete, bool):
            raise TypeError("delete must be a bool")

    @property
    def key(self) -> StateKey:
        return StateKey(self.entity, self.variable)

    @classmethod
    def set(cls, entity: Hashable, variable: Hashable, value: Any) -> StateDelta:
        return cls(entity, variable, value)

    @classmethod
    def remove(cls, entity: Hashable, variable: Hashable) -> StateDelta:
        return cls(entity, variable, delete=True)


@dataclass(frozen=True)
class MechanismResult:
    """Callback output with an optional dynamic operation count."""

    updates: Any
    operation_count: int | None = None

    def __post_init__(self) -> None:
        if self.operation_count is not None:
            _validate_operation_count(self.operation_count)


MechanismEvaluation = MechanismResult


def _validate_operation_count(value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("operation_count must be a non-negative integer")


@dataclass(frozen=True)
class Mechanism:
    """A pure program with declared state dependencies and outputs."""

    name: str
    dependencies: tuple[Any, ...]
    outputs: tuple[Any, ...]
    evaluator: Callable[[StateView], Any]
    operation_count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("mechanism name must be a non-empty string")
        if not callable(self.evaluator):
            raise TypeError("mechanism evaluator must be callable")
        _validate_operation_count(self.operation_count)

        dependencies = tuple(dict.fromkeys(_dependency(item) for item in self.dependencies))
        outputs = tuple(dict.fromkeys(state_key(item) for item in self.outputs))
        if not outputs:
            raise ValueError(f"mechanism {self.name!r} must declare at least one output")
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(self, "outputs", outputs)

    @property
    def mechanism_id(self) -> str:
        return self.name

    @property
    def reads(self) -> tuple[Dependency, ...]:
        return self.dependencies

    @property
    def writes(self) -> tuple[StateKey, ...]:
        return self.outputs

    @property
    def operation_cost(self) -> int:
        return self.operation_count


MechanismProgram = Mechanism
SparseMechanism = Mechanism


@dataclass(frozen=True)
class ComputeMetrics:
    """Latency-independent, exact counters for one or more evaluations."""

    scheduled_mechanisms: int = 0
    mechanism_evaluations: int = 0
    operation_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    dependency_reads: int = 0
    state_writes: int = 0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @property
    def operations(self) -> int:
        return self.operation_count

    @property
    def evaluations(self) -> int:
        return self.mechanism_evaluations

    def __add__(self, other: ComputeMetrics) -> ComputeMetrics:
        if not isinstance(other, ComputeMetrics):
            return NotImplemented
        return ComputeMetrics(
            scheduled_mechanisms=self.scheduled_mechanisms + other.scheduled_mechanisms,
            mechanism_evaluations=self.mechanism_evaluations + other.mechanism_evaluations,
            operation_count=self.operation_count + other.operation_count,
            cache_hits=self.cache_hits + other.cache_hits,
            cache_misses=self.cache_misses + other.cache_misses,
            dependency_reads=self.dependency_reads + other.dependency_reads,
            state_writes=self.state_writes + other.state_writes,
        )


class _MetricCounter:
    def __init__(self) -> None:
        self.scheduled_mechanisms = 0
        self.mechanism_evaluations = 0
        self.operation_count = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.dependency_reads = 0
        self.state_writes = 0

    def freeze(self) -> ComputeMetrics:
        return ComputeMetrics(
            scheduled_mechanisms=self.scheduled_mechanisms,
            mechanism_evaluations=self.mechanism_evaluations,
            operation_count=self.operation_count,
            cache_hits=self.cache_hits,
            cache_misses=self.cache_misses,
            dependency_reads=self.dependency_reads,
            state_writes=self.state_writes,
        )


class StateView(Mapping[StateKey, Any]):
    """Read-only flattened state presented to mechanism callbacks."""

    def __init__(self, values: Mapping[StateKey, Any]) -> None:
        self._values = values

    def __getitem__(self, item: Any) -> Any:
        return self._values[state_key(item)]

    def __iter__(self) -> Iterator[StateKey]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def value(
        self,
        entity: Any,
        variable: Any = _MISSING,
        default: Any = _MISSING,
    ) -> Any:
        address = state_key(entity, variable)
        if default is _MISSING:
            return self._values[address]
        return self._values.get(address, default)

    get_value = value

    def select(
        self,
        *,
        entity: Hashable | None = None,
        variable: Hashable | None = None,
    ) -> Mapping[StateKey, Any]:
        selected = {
            address: value
            for address, value in self._values.items()
            if (entity is None or address.entity == entity)
            and (variable is None or address.variable == variable)
        }
        return MappingProxyType(selected)

    def to_nested(self) -> dict[Hashable, dict[Hashable, Any]]:
        nested: dict[Hashable, dict[Hashable, Any]] = {}
        for address, value in self._values.items():
            nested.setdefault(address.entity, {})[address.variable] = value
        return nested


class StateSnapshot(StateView):
    """An immutable point-in-time state and version snapshot."""

    def __init__(
        self,
        values: Mapping[StateKey, Any],
        versions: Mapping[StateKey, int] | None = None,
    ) -> None:
        owned_values = dict(values)
        owned_versions = dict(versions or {})
        self._owned_values = owned_values
        self._versions = MappingProxyType(owned_versions)
        super().__init__(MappingProxyType(owned_values))

    def version(self, entity: Any, variable: Any = _MISSING) -> int:
        return self._versions.get(state_key(entity, variable), 0)

    @property
    def versions(self) -> Mapping[StateKey, int]:
        return self._versions

    def to_flat(self, *, tuple_keys: bool = False) -> dict[Any, Any]:
        if tuple_keys:
            return {
                (address.entity, address.variable): value
                for address, value in self._values.items()
            }
        return dict(self._values)

    def __repr__(self) -> str:
        return f"StateSnapshot({dict(self._values)!r})"


def _values_equal(left: Any, right: Any) -> bool:
    if left is right:
        return True
    try:
        result = left == right
        return bool(result)
    except (TypeError, ValueError):
        return False


class _VersionedState:
    def __init__(self) -> None:
        self.values: dict[StateKey, Any] = {}
        self.key_versions: dict[StateKey, int] = {}
        self.entity_versions: dict[Hashable, int] = {}
        self.variable_versions: dict[Hashable, int] = {}
        self.global_version = 0

    @classmethod
    def from_value(cls, initial_state: Any) -> _VersionedState:
        state = cls()
        for delta in _normalize_deltas(initial_state):
            state.write(delta)
        return state

    def clone(self) -> _VersionedState:
        clone = _VersionedState()
        clone.values = dict(self.values)
        clone.key_versions = dict(self.key_versions)
        clone.entity_versions = dict(self.entity_versions)
        clone.variable_versions = dict(self.variable_versions)
        clone.global_version = self.global_version
        return clone

    def write(self, delta: StateDelta) -> bool:
        address = delta.key
        if delta.delete:
            if address not in self.values:
                return False
            del self.values[address]
        else:
            if address in self.values and _values_equal(self.values[address], delta.value):
                return False
            self.values[address] = delta.value

        self.key_versions[address] = self.key_versions.get(address, 0) + 1
        self.entity_versions[address.entity] = self.entity_versions.get(address.entity, 0) + 1
        self.variable_versions[address.variable] = (
            self.variable_versions.get(address.variable, 0) + 1
        )
        self.global_version += 1
        return True

    def signature(self, dependency: Dependency) -> int:
        if dependency.is_exact:
            return self.key_versions.get(dependency.key, 0)
        if dependency.entity is not None:
            return self.entity_versions.get(dependency.entity, 0)
        if dependency.variable is not None:
            return self.variable_versions.get(dependency.variable, 0)
        return self.global_version

    def matching_value_count(self, dependency: Dependency) -> int:
        if dependency.is_exact:
            return 1
        return sum(1 for address in self.values if dependency.matches(address))

    def snapshot(self) -> StateSnapshot:
        return StateSnapshot(self.values, self.key_versions)


class DependencyIndex:
    """Immutable exact, entity, and variable indexes for mechanism dependencies."""

    def __init__(self, mechanisms: Sequence[Mechanism]) -> None:
        exact: dict[StateKey, list[str]] = {}
        entities: dict[Hashable, list[str]] = {}
        variables: dict[Hashable, list[str]] = {}
        all_state: list[str] = []
        self._order = {mechanism.name: index for index, mechanism in enumerate(mechanisms)}

        for mechanism in mechanisms:
            for dependency in mechanism.dependencies:
                if dependency.is_exact:
                    exact.setdefault(dependency.key, []).append(mechanism.name)
                elif dependency.entity is not None:
                    entities.setdefault(dependency.entity, []).append(mechanism.name)
                elif dependency.variable is not None:
                    variables.setdefault(dependency.variable, []).append(mechanism.name)
                else:
                    all_state.append(mechanism.name)

        self.by_key = MappingProxyType(
            {address: tuple(names) for address, names in exact.items()}
        )
        self.by_entity = MappingProxyType(
            {entity: tuple(names) for entity, names in entities.items()}
        )
        self.by_variable = MappingProxyType(
            {variable: tuple(names) for variable, names in variables.items()}
        )
        self.all_state = tuple(all_state)

    @property
    def exact(self) -> Mapping[StateKey, tuple[str, ...]]:
        return self.by_key

    @property
    def entities(self) -> Mapping[Hashable, tuple[str, ...]]:
        return self.by_entity

    @property
    def variables(self) -> Mapping[Hashable, tuple[str, ...]]:
        return self.by_variable

    def affected(self, entity: Any, variable: Any = _MISSING) -> tuple[str, ...]:
        address = state_key(entity, variable)
        names = set(self.by_key.get(address, ()))
        names.update(self.by_entity.get(address.entity, ()))
        names.update(self.by_variable.get(address.variable, ()))
        names.update(self.all_state)
        return tuple(sorted(names, key=self._order.__getitem__))


@dataclass(frozen=True)
class RuntimeResult:
    state: StateSnapshot
    changed: tuple[StateDelta, ...]
    applied_deltas: tuple[StateDelta, ...]
    metrics: ComputeMetrics
    scheduled_programs: tuple[str, ...]
    evaluated_programs: tuple[str, ...]
    cache_hit_programs: tuple[str, ...]

    @property
    def operation_count(self) -> int:
        return self.metrics.operation_count

    @property
    def operations(self) -> int:
        return self.metrics.operation_count


@dataclass(frozen=True)
class ReversibleBranch:
    branch_id: str
    deltas: Any

    def __post_init__(self) -> None:
        if not isinstance(self.branch_id, str) or not self.branch_id:
            raise ValueError("branch_id must be a non-empty string")


Branch = ReversibleBranch


@dataclass(frozen=True)
class BranchResult:
    branch_id: str
    state: StateSnapshot
    changed: tuple[StateDelta, ...]
    applied_deltas: tuple[StateDelta, ...]
    metrics: ComputeMetrics
    scheduled_programs: tuple[str, ...]
    evaluated_programs: tuple[str, ...]
    cache_hit_programs: tuple[str, ...]

    @property
    def operation_count(self) -> int:
        return self.metrics.operation_count


@dataclass(frozen=True)
class BranchBatchMetrics:
    branch_count: int = 0
    worker_limit: int = 0
    peak_parallelism: int = 0
    compute: ComputeMetrics = ComputeMetrics()

    @property
    def operation_count(self) -> int:
        return self.compute.operation_count


@dataclass(frozen=True)
class CacheInfo:
    entries: int
    hits: int
    misses: int


@dataclass(frozen=True)
class _CacheEntry:
    signature: tuple[int, ...]
    updates: tuple[StateDelta, ...]


class _RunTrace:
    def __init__(self) -> None:
        self.scheduled: list[str] = []
        self.evaluated: list[str] = []
        self.cache_hits: list[str] = []


def _mapping_deltas(values: Mapping[Any, Any]) -> tuple[StateDelta, ...]:
    deltas: list[StateDelta] = []
    for raw_address, raw_value in values.items():
        if isinstance(raw_address, (StateKey, tuple)):
            address = state_key(raw_address)
            deltas.append(
                StateDelta(
                    address.entity,
                    address.variable,
                    None if raw_value is DELETE else raw_value,
                    raw_value is DELETE,
                )
            )
        elif isinstance(raw_value, Mapping):
            for variable, value in raw_value.items():
                address = StateKey(raw_address, variable)
                deltas.append(
                    StateDelta(
                        address.entity,
                        address.variable,
                        None if value is DELETE else value,
                        value is DELETE,
                    )
                )
        else:
            address = state_key(raw_address)
            deltas.append(
                StateDelta(
                    address.entity,
                    address.variable,
                    None if raw_value is DELETE else raw_value,
                    raw_value is DELETE,
                )
            )
    return tuple(deltas)


def _normalize_delta_item(item: Any) -> StateDelta:
    if isinstance(item, StateDelta):
        return item
    if isinstance(item, tuple):
        if len(item) == 3:
            value = item[2]
            return StateDelta(item[0], item[1], None if value is DELETE else value, value is DELETE)
        if len(item) == 2:
            address = state_key(item[0])
            value = item[1]
            return StateDelta(
                address.entity,
                address.variable,
                None if value is DELETE else value,
                value is DELETE,
            )
    raise TypeError("deltas must contain StateDelta values or 2/3-item tuples")


def _normalize_deltas(deltas: Any) -> tuple[StateDelta, ...]:
    if deltas is None:
        return ()
    if isinstance(deltas, StateDelta):
        return (deltas,)
    if isinstance(deltas, StateSnapshot):
        return _mapping_deltas(deltas)
    if isinstance(deltas, Mapping):
        return _mapping_deltas(deltas)
    is_delta_sequence = isinstance(deltas, tuple) and bool(deltas) and all(
        isinstance(item, StateDelta)
        or (isinstance(item, tuple) and len(item) in (2, 3))
        for item in deltas
    )
    if (
        isinstance(deltas, tuple)
        and len(deltas) in (2, 3)
        and not is_delta_sequence
    ):
        try:
            return (_normalize_delta_item(deltas),)
        except (TypeError, ValueError):
            pass
    if isinstance(deltas, (str, bytes)):
        raise TypeError("deltas cannot be text")
    try:
        return tuple(_normalize_delta_item(item) for item in deltas)
    except TypeError as error:
        raise TypeError("deltas must be a mapping or iterable of delta values") from error


def _normalize_mechanism_updates(
    mechanism: Mechanism,
    raw_result: Any,
) -> tuple[tuple[StateDelta, ...], int]:
    operation_count = mechanism.operation_count
    raw_updates = raw_result
    if isinstance(raw_result, MechanismResult):
        raw_updates = raw_result.updates
        if raw_result.operation_count is not None:
            operation_count = raw_result.operation_count

    if isinstance(raw_updates, StateDelta):
        updates = (raw_updates,)
    elif isinstance(raw_updates, Mapping):
        updates = _mapping_deltas(raw_updates)
    elif len(mechanism.outputs) == 1:
        output = mechanism.outputs[0]
        updates = (
            StateDelta(
                output.entity,
                output.variable,
                None if raw_updates is DELETE else raw_updates,
                raw_updates is DELETE,
            ),
        )
    elif isinstance(raw_updates, Sequence) and not isinstance(raw_updates, (str, bytes)):
        if len(raw_updates) != len(mechanism.outputs):
            raise SparseRuntimeError(
                f"mechanism {mechanism.name!r} returned {len(raw_updates)} values "
                f"for {len(mechanism.outputs)} outputs"
            )
        updates = tuple(
            StateDelta(
                output.entity,
                output.variable,
                None if value is DELETE else value,
                value is DELETE,
            )
            for output, value in zip(mechanism.outputs, raw_updates)
        )
    else:
        raise SparseRuntimeError(
            f"mechanism {mechanism.name!r} must return a mapping or one value per output"
        )

    declared = set(mechanism.outputs)
    seen: set[StateKey] = set()
    for update in updates:
        if update.key not in declared:
            raise SparseRuntimeError(
                f"mechanism {mechanism.name!r} wrote undeclared output {update.key!r}"
            )
        if update.key in seen:
            raise SparseRuntimeError(
                f"mechanism {mechanism.name!r} wrote output {update.key!r} twice"
            )
        seen.add(update.key)
    return updates, operation_count


def _state_diff(
    before: Mapping[StateKey, Any],
    after: Mapping[StateKey, Any],
) -> tuple[StateDelta, ...]:
    ordered_keys = list(before)
    ordered_keys.extend(address for address in after if address not in before)
    changes: list[StateDelta] = []
    for address in ordered_keys:
        if address not in after:
            changes.append(StateDelta.remove(address.entity, address.variable))
        elif address not in before or not _values_equal(before[address], after[address]):
            changes.append(StateDelta.set(address.entity, address.variable, after[address]))
    return tuple(changes)


class SparseRuntime:
    """Versioned, event-driven runtime for an acyclic mechanism graph."""

    def __init__(
        self,
        mechanisms: Iterable[Mechanism],
        initial_state: Any = None,
        *,
        max_workers: int = 4,
        initialize: bool = True,
    ) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if isinstance(mechanisms, Mapping):
            mechanism_values = tuple(mechanisms.values())
        else:
            mechanism_values = tuple(mechanisms)
        if any(not isinstance(item, Mechanism) for item in mechanism_values):
            raise TypeError("mechanisms must contain Mechanism values")

        names = [mechanism.name for mechanism in mechanism_values]
        if len(set(names)) != len(names):
            raise SparseRuntimeError("mechanism names must be unique")

        self._mechanisms = mechanism_values
        self._mechanism_map = {mechanism.name: mechanism for mechanism in mechanism_values}
        self._registration_order = {
            mechanism.name: index for index, mechanism in enumerate(mechanism_values)
        }
        self.dependency_index = DependencyIndex(mechanism_values)
        self._producer_by_key = self._build_producer_index()
        self._topological_names = self._build_topological_order()
        self._topological_index = {
            name: index for index, name in enumerate(self._topological_names)
        }
        self._state = _VersionedState.from_value(initial_state)
        self._cache: dict[str, _CacheEntry] = {}
        self._max_workers = max_workers
        self._lock = RLock()
        self._cumulative_metrics = ComputeMetrics()
        self._last_metrics = ComputeMetrics()
        self._last_branch_metrics = BranchBatchMetrics()

        before = dict(self._state.values)
        counter = _MetricCounter()
        trace = _RunTrace()
        if initialize:
            self._run_all(self._state, self._cache, counter, trace, use_cache=True)
        metrics = counter.freeze()
        self._initialization_result = self._make_runtime_result(
            self._state,
            before,
            (),
            metrics,
            trace,
        )
        self._last_metrics = metrics
        self._cumulative_metrics = metrics

    def _build_producer_index(self) -> dict[StateKey, str]:
        producers: dict[StateKey, str] = {}
        for mechanism in self._mechanisms:
            for output in mechanism.outputs:
                previous = producers.get(output)
                if previous is not None:
                    raise SparseRuntimeError(
                        f"output {output!r} is written by both {previous!r} and "
                        f"{mechanism.name!r}"
                    )
                producers[output] = mechanism.name
        return producers

    def _build_topological_order(self) -> tuple[str, ...]:
        outgoing: dict[str, set[str]] = {
            mechanism.name: set() for mechanism in self._mechanisms
        }
        indegree = {mechanism.name: 0 for mechanism in self._mechanisms}
        for output, producer in self._producer_by_key.items():
            for consumer in self.dependency_index.affected(output):
                if consumer not in outgoing[producer]:
                    outgoing[producer].add(consumer)
                    indegree[consumer] += 1

        ready: list[int] = []
        for name, degree in indegree.items():
            if degree == 0:
                heappush(ready, self._registration_order[name])

        ordered: list[str] = []
        while ready:
            index = heappop(ready)
            name = self._mechanisms[index].name
            ordered.append(name)
            for dependent in sorted(
                outgoing[name], key=self._registration_order.__getitem__
            ):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    heappush(ready, self._registration_order[dependent])

        if len(ordered) != len(self._mechanisms):
            cyclic = tuple(
                name
                for name in self._registration_order
                if indegree[name] > 0
            )
            raise DependencyCycleError(
                "mechanism dependency cycle includes " + ", ".join(cyclic)
            )
        return tuple(ordered)

    @property
    def mechanisms(self) -> tuple[Mechanism, ...]:
        return self._mechanisms

    @property
    def mechanism_map(self) -> Mapping[str, Mechanism]:
        return MappingProxyType(self._mechanism_map)

    @property
    def topological_order(self) -> tuple[str, ...]:
        return self._topological_names

    @property
    def state(self) -> StateSnapshot:
        return self.snapshot()

    @property
    def initialization_result(self) -> RuntimeResult:
        return self._initialization_result

    @property
    def last_metrics(self) -> ComputeMetrics:
        return self._last_metrics

    @property
    def metrics(self) -> ComputeMetrics:
        return self._cumulative_metrics

    @property
    def cumulative_metrics(self) -> ComputeMetrics:
        return self._cumulative_metrics

    @property
    def last_branch_metrics(self) -> BranchBatchMetrics:
        return self._last_branch_metrics

    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return self._state.snapshot()

    def version(self, entity: Any, variable: Any = _MISSING) -> int:
        with self._lock:
            return self._state.key_versions.get(state_key(entity, variable), 0)

    def dependencies_for(self, entity: Any, variable: Any = _MISSING) -> tuple[str, ...]:
        return self.dependency_index.affected(entity, variable)

    def cache_info(self) -> CacheInfo:
        with self._lock:
            return CacheInfo(
                entries=len(self._cache),
                hits=self._cumulative_metrics.cache_hits,
                misses=self._cumulative_metrics.cache_misses,
            )

    def invalidate_cache(self, mechanism: str | None = None) -> int:
        """Invalidate one cached program or the entire mechanism cache."""

        with self._lock:
            if mechanism is None:
                count = len(self._cache)
                self._cache.clear()
                return count
            if mechanism not in self._mechanism_map:
                raise KeyError(mechanism)
            return int(self._cache.pop(mechanism, None) is not None)

    clear_cache = invalidate_cache

    def _cache_signature(
        self, state: _VersionedState, mechanism: Mechanism
    ) -> tuple[int, ...]:
        return tuple(state.signature(dependency) for dependency in mechanism.dependencies)

    def _evaluate_one(
        self,
        mechanism: Mechanism,
        state: _VersionedState,
        cache: dict[str, _CacheEntry],
        counter: _MetricCounter,
        trace: _RunTrace,
        *,
        use_cache: bool,
    ) -> tuple[StateKey, ...]:
        counter.scheduled_mechanisms += 1
        trace.scheduled.append(mechanism.name)
        signature = self._cache_signature(state, mechanism)
        entry = cache.get(mechanism.name) if use_cache else None
        if entry is not None and entry.signature == signature:
            counter.cache_hits += 1
            trace.cache_hits.append(mechanism.name)
            updates = entry.updates
        else:
            if use_cache:
                counter.cache_misses += 1
            raw_result = mechanism.evaluator(StateView(MappingProxyType(state.values)))
            updates, operation_count = _normalize_mechanism_updates(
                mechanism, raw_result
            )
            counter.mechanism_evaluations += 1
            counter.operation_count += operation_count
            counter.dependency_reads += sum(
                state.matching_value_count(dependency)
                for dependency in mechanism.dependencies
            )
            trace.evaluated.append(mechanism.name)
            if use_cache:
                cache[mechanism.name] = _CacheEntry(signature, updates)

        changed: list[StateKey] = []
        for update in updates:
            if state.write(update):
                changed.append(update.key)
                counter.state_writes += 1
        return tuple(changed)

    def _run_all(
        self,
        state: _VersionedState,
        cache: dict[str, _CacheEntry],
        counter: _MetricCounter,
        trace: _RunTrace,
        *,
        use_cache: bool,
    ) -> None:
        for name in self._topological_names:
            self._evaluate_one(
                self._mechanism_map[name],
                state,
                cache,
                counter,
                trace,
                use_cache=use_cache,
            )

    def _run_sparse(
        self,
        state: _VersionedState,
        cache: dict[str, _CacheEntry],
        changed_inputs: Iterable[StateKey],
        counter: _MetricCounter,
        trace: _RunTrace,
        *,
        forced: Iterable[str] = (),
    ) -> None:
        dirty = set(forced)
        for address in changed_inputs:
            dirty.update(self.dependency_index.affected(address))
            producer = self._producer_by_key.get(address)
            if producer is not None:
                dirty.add(producer)

        for name in self._topological_names:
            if name not in dirty:
                continue
            changed_outputs = self._evaluate_one(
                self._mechanism_map[name],
                state,
                cache,
                counter,
                trace,
                use_cache=True,
            )
            current_index = self._topological_index[name]
            for address in changed_outputs:
                for dependent in self.dependency_index.affected(address):
                    if self._topological_index[dependent] > current_index:
                        dirty.add(dependent)

    @staticmethod
    def _apply_input_deltas(
        state: _VersionedState,
        deltas: tuple[StateDelta, ...],
        counter: _MetricCounter,
    ) -> tuple[tuple[StateDelta, ...], tuple[StateKey, ...]]:
        applied: list[StateDelta] = []
        changed: list[StateKey] = []
        for delta in deltas:
            if state.write(delta):
                applied.append(delta)
                changed.append(delta.key)
                counter.state_writes += 1
        return tuple(applied), tuple(changed)

    @staticmethod
    def _make_runtime_result(
        state: _VersionedState,
        before: Mapping[StateKey, Any],
        applied: tuple[StateDelta, ...],
        metrics: ComputeMetrics,
        trace: _RunTrace,
    ) -> RuntimeResult:
        return RuntimeResult(
            state=state.snapshot(),
            changed=_state_diff(before, state.values),
            applied_deltas=applied,
            metrics=metrics,
            scheduled_programs=tuple(trace.scheduled),
            evaluated_programs=tuple(trace.evaluated),
            cache_hit_programs=tuple(trace.cache_hits),
        )

    def apply_deltas(self, deltas: Any) -> RuntimeResult:
        """Apply state events and commit only their affected transitive programs."""

        normalized = _normalize_deltas(deltas)
        with self._lock:
            state = self._state.clone()
            cache = dict(self._cache)
            before = dict(state.values)
            counter = _MetricCounter()
            trace = _RunTrace()
            applied, changed = self._apply_input_deltas(state, normalized, counter)
            self._run_sparse(state, cache, changed, counter, trace)
            metrics = counter.freeze()
            result = self._make_runtime_result(
                state, before, applied, metrics, trace
            )
            self._state = state
            self._cache = cache
            self._last_metrics = metrics
            self._cumulative_metrics = self._cumulative_metrics + metrics
            return result

    apply = apply_deltas
    update = apply_deltas

    def apply_delta(
        self,
        entity: Hashable,
        variable: Hashable,
        value: Any = DELETE,
    ) -> RuntimeResult:
        delta = StateDelta(
            entity,
            variable,
            None if value is DELETE else value,
            value is DELETE,
        )
        return self.apply_deltas(delta)

    def evaluate_programs(self, names: Iterable[str]) -> RuntimeResult:
        """Force programs through the versioned cache and propagate output changes."""

        requested = tuple(names)
        unknown = tuple(name for name in requested if name not in self._mechanism_map)
        if unknown:
            raise KeyError(unknown[0])
        with self._lock:
            state = self._state.clone()
            cache = dict(self._cache)
            before = dict(state.values)
            counter = _MetricCounter()
            trace = _RunTrace()
            self._run_sparse(state, cache, (), counter, trace, forced=requested)
            metrics = counter.freeze()
            result = self._make_runtime_result(
                state, before, (), metrics, trace
            )
            self._state = state
            self._cache = cache
            self._last_metrics = metrics
            self._cumulative_metrics = self._cumulative_metrics + metrics
            return result

    def evaluate_dense(self, deltas: Any = None) -> RuntimeResult:
        """Evaluate every program on a private state clone for equivalence checks."""

        normalized = _normalize_deltas(deltas)
        with self._lock:
            state = self._state.clone()
            before = dict(state.values)
        counter = _MetricCounter()
        trace = _RunTrace()
        applied, _ = self._apply_input_deltas(state, normalized, counter)
        self._run_all(state, {}, counter, trace, use_cache=False)
        return self._make_runtime_result(
            state, before, applied, counter.freeze(), trace
        )

    dense_evaluate = evaluate_dense
    dense_reference = evaluate_dense

    @staticmethod
    def _normalize_branches(branches: Any) -> tuple[ReversibleBranch, ...]:
        if isinstance(branches, Mapping):
            normalized = tuple(
                ReversibleBranch(str(branch_id), deltas)
                for branch_id, deltas in branches.items()
            )
        else:
            values = tuple(branches)
            normalized_values: list[ReversibleBranch] = []
            for value in values:
                if isinstance(value, ReversibleBranch):
                    normalized_values.append(value)
                elif isinstance(value, tuple) and len(value) == 2:
                    normalized_values.append(ReversibleBranch(str(value[0]), value[1]))
                else:
                    raise TypeError(
                        "branches must contain ReversibleBranch values or id/delta pairs"
                    )
            normalized = tuple(normalized_values)
        ids = [branch.branch_id for branch in normalized]
        if len(set(ids)) != len(ids):
            raise SparseRuntimeError("branch ids must be unique")
        return normalized

    def evaluate_branches(
        self,
        branches: Any,
        *,
        max_workers: int | None = None,
    ) -> tuple[BranchResult, ...]:
        """Evaluate snapshot-isolated branches with bounded stdlib concurrency."""

        normalized = self._normalize_branches(branches)
        requested_workers = self._max_workers if max_workers is None else max_workers
        if (
            isinstance(requested_workers, bool)
            or not isinstance(requested_workers, int)
            or requested_workers < 1
        ):
            raise ValueError("max_workers must be a positive integer")
        if not normalized:
            batch = BranchBatchMetrics()
            with self._lock:
                self._last_branch_metrics = batch
                self._last_metrics = batch.compute
            return ()

        prepared = tuple(
            (branch.branch_id, _normalize_deltas(branch.deltas))
            for branch in normalized
        )
        with self._lock:
            base_state = self._state.clone()
            base_cache = dict(self._cache)

        worker_limit = min(requested_workers, len(prepared))
        tracker_lock = Lock()
        active = 0
        peak = 0

        def evaluate_branch(
            branch_id: str,
            deltas: tuple[StateDelta, ...],
        ) -> BranchResult:
            nonlocal active, peak
            with tracker_lock:
                active += 1
                peak = max(peak, active)
            try:
                state = base_state.clone()
                cache = dict(base_cache)
                before = dict(state.values)
                counter = _MetricCounter()
                trace = _RunTrace()
                applied, changed = self._apply_input_deltas(state, deltas, counter)
                self._run_sparse(state, cache, changed, counter, trace)
                metrics = counter.freeze()
                return BranchResult(
                    branch_id=branch_id,
                    state=state.snapshot(),
                    changed=_state_diff(before, state.values),
                    applied_deltas=applied,
                    metrics=metrics,
                    scheduled_programs=tuple(trace.scheduled),
                    evaluated_programs=tuple(trace.evaluated),
                    cache_hit_programs=tuple(trace.cache_hits),
                )
            finally:
                with tracker_lock:
                    active -= 1

        with ThreadPoolExecutor(
            max_workers=worker_limit,
            thread_name_prefix="sparse-branch",
        ) as executor:
            futures = [
                executor.submit(evaluate_branch, branch_id, deltas)
                for branch_id, deltas in prepared
            ]
            results = tuple(future.result() for future in futures)

        aggregate = ComputeMetrics()
        for result in results:
            aggregate = aggregate + result.metrics
        batch = BranchBatchMetrics(
            branch_count=len(results),
            worker_limit=worker_limit,
            peak_parallelism=peak,
            compute=aggregate,
        )
        with self._lock:
            self._last_branch_metrics = batch
            self._last_metrics = aggregate
            self._cumulative_metrics = self._cumulative_metrics + aggregate
        return results

    evaluate_reversible_branches = evaluate_branches


EventDrivenSparseRuntime = SparseRuntime
SparseMechanismRuntime = SparseRuntime


__all__ = [
    "Branch",
    "BranchBatchMetrics",
    "BranchResult",
    "CacheInfo",
    "ComputeMetrics",
    "DELETE",
    "Dependency",
    "DependencyCycleError",
    "DependencyIndex",
    "DependencySelector",
    "EventDrivenSparseRuntime",
    "GLOBAL_ENTITY",
    "Mechanism",
    "MechanismEvaluation",
    "MechanismProgram",
    "MechanismResult",
    "ReversibleBranch",
    "RuntimeResult",
    "SparseMechanism",
    "SparseMechanismRuntime",
    "SparseRuntime",
    "SparseRuntimeError",
    "StateDelta",
    "StateKey",
    "StateRef",
    "StateSnapshot",
    "StateView",
    "VariableKey",
    "key",
    "state_key",
]
