"""Finite-sample causal identification for small discrete systems.

The module deliberately separates association, graph scoring, and
identification.  A well-scoring observational DAG is not, by itself, evidence
that an arrow has the direction drawn.  Causal effects require either samples
from the requested perfect intervention or explicit assumptions that justify
an observational adjustment.  Counterfactuals require still stronger,
structural assumptions.

Only the Python standard library is used.  Exhaustive DAG enumeration is
intended for at most five observed variables.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations, product
from types import MappingProxyType
from typing import Any, Hashable, Iterable, Mapping, Sequence


_EPSILON = 1e-12


def _validate_variable(value: str, label: str = "variable") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty, trimmed string")
    return value


def _validate_discrete_value(value: Hashable, label: str) -> Hashable:
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be hashable") from exc
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _freeze_assignment(
    assignment: Mapping[str, Hashable], label: str
) -> Mapping[str, Hashable]:
    if not isinstance(assignment, Mapping):
        raise TypeError(f"{label} must be a mapping")
    frozen: dict[str, Hashable] = {}
    for variable, value in assignment.items():
        variable = _validate_variable(variable, f"{label} key")
        frozen[variable] = _validate_discrete_value(value, f"{label}[{variable!r}]")
    return MappingProxyType(frozen)


def _value_sort_key(value: Hashable) -> tuple[str, str]:
    return type(value).__name__, repr(value)


def _assignment_label(assignment: Mapping[str, Hashable]) -> str:
    entries = ", ".join(
        f"{name}={assignment[name]!r}" for name in sorted(assignment)
    )
    return f"do({entries})"


@dataclass(frozen=True, slots=True)
class CausalSample:
    """One finite discrete observation, optionally under a perfect intervention.

    ``intervention`` records variables whose incoming causal arrows were cut.
    Its assigned values must also appear in ``values``.  ``environment`` may be
    used for observational domains, sites, time periods, or experimental
    regimes.  If omitted, intervention assignments receive distinct labels.
    """

    values: Mapping[str, Hashable]
    intervention: Mapping[str, Hashable] = field(default_factory=dict)
    environment: str | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        values = _freeze_assignment(self.values, "values")
        intervention = _freeze_assignment(self.intervention, "intervention")
        for variable, assigned in intervention.items():
            if variable not in values:
                raise ValueError(
                    f"intervened variable {variable!r} is missing from values"
                )
            if values[variable] != assigned:
                raise ValueError(
                    f"values[{variable!r}] must equal its intervention assignment"
                )
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise TypeError("weight must be a real number")
        weight = float(self.weight)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("weight must be finite and positive")
        environment = self.environment
        if environment is None:
            environment = (
                _assignment_label(intervention) if intervention else "observational"
            )
        if not isinstance(environment, str):
            raise TypeError("environment must be a string")
        if not environment or environment != environment.strip():
            raise ValueError("environment must be a non-empty, trimmed string")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "intervention", intervention)
        object.__setattr__(self, "environment", environment)
        object.__setattr__(self, "weight", weight)

    @property
    def is_observational(self) -> bool:
        return not self.intervention

    @property
    def is_interventional(self) -> bool:
        return bool(self.intervention)

    @property
    def interventions(self) -> Mapping[str, Hashable]:
        """Plural alias for callers that model simultaneous interventions."""

        return self.intervention

    @classmethod
    def observed(
        cls,
        values: Mapping[str, Hashable],
        *,
        environment: str = "observational",
        weight: float = 1.0,
    ) -> "CausalSample":
        return cls(values, environment=environment, weight=weight)

    @classmethod
    def under_intervention(
        cls,
        values: Mapping[str, Hashable],
        intervention: Mapping[str, Hashable],
        *,
        environment: str | None = None,
        weight: float = 1.0,
    ) -> "CausalSample":
        return cls(values, intervention, environment, weight)


def observational_sample(
    values: Mapping[str, Hashable],
    *,
    environment: str = "observational",
    weight: float = 1.0,
) -> CausalSample:
    return CausalSample.observed(values, environment=environment, weight=weight)


def interventional_sample(
    values: Mapping[str, Hashable],
    intervention: Mapping[str, Hashable],
    *,
    environment: str | None = None,
    weight: float = 1.0,
) -> CausalSample:
    return CausalSample.under_intervention(
        values, intervention, environment=environment, weight=weight
    )


@dataclass(frozen=True, slots=True)
class CausalDataset:
    """Validated samples and their observed finite variable domains."""

    samples: tuple[CausalSample, ...]
    variables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        samples = tuple(
            item if isinstance(item, CausalSample) else CausalSample(item)
            for item in self.samples
        )
        if not samples:
            raise ValueError("at least one causal sample is required")
        if self.variables:
            variables = tuple(
                _validate_variable(item, "dataset variable") for item in self.variables
            )
            if len(set(variables)) != len(variables):
                raise ValueError("dataset variables must be unique")
        else:
            variables = tuple(
                sorted({name for sample in samples for name in sample.values})
            )
        if not variables:
            raise ValueError("at least one observed variable is required")
        variable_set = set(variables)
        for sample in samples:
            unknown = set(sample.values) - variable_set
            if unknown:
                raise ValueError(
                    f"sample contains variables outside the dataset: {sorted(unknown)!r}"
                )
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "variables", variables)

    @classmethod
    def from_samples(
        cls,
        samples: Iterable[CausalSample | Mapping[str, Hashable]],
        variables: Sequence[str] | None = None,
    ) -> "CausalDataset":
        return cls(tuple(samples), tuple(variables or ()))

    @property
    def observational(self) -> tuple[CausalSample, ...]:
        return tuple(sample for sample in self.samples if sample.is_observational)

    @property
    def interventional(self) -> tuple[CausalSample, ...]:
        return tuple(sample for sample in self.samples if sample.is_interventional)

    @property
    def environments(self) -> tuple[str, ...]:
        return tuple(sorted({sample.environment for sample in self.samples}))

    def domain(self, variable: str) -> tuple[Hashable, ...]:
        variable = _validate_variable(variable)
        if variable not in self.variables:
            raise KeyError(variable)
        values = {sample.values[variable] for sample in self.samples if variable in sample.values}
        if not values:
            raise ValueError(f"variable {variable!r} has no observed values")
        return tuple(sorted(values, key=_value_sort_key))


def _coerce_dataset(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    variables: Sequence[str] | None = None,
) -> CausalDataset:
    if isinstance(samples, CausalDataset):
        if variables is not None and tuple(variables) != samples.variables:
            raise ValueError("variables disagree with the supplied dataset")
        return samples
    return CausalDataset.from_samples(samples, variables)


@dataclass(frozen=True, slots=True)
class DAG:
    """A small immutable directed acyclic graph."""

    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        nodes = tuple(_validate_variable(node, "DAG node") for node in self.nodes)
        if not nodes:
            raise ValueError("a DAG requires at least one node")
        if len(set(nodes)) != len(nodes):
            raise ValueError("DAG nodes must be unique")
        node_set = set(nodes)
        canonical_edges: set[tuple[str, str]] = set()
        for edge in self.edges:
            if not isinstance(edge, (tuple, list)) or len(edge) != 2:
                raise TypeError("each DAG edge must be a (source, target) pair")
            source = _validate_variable(edge[0], "edge source")
            target = _validate_variable(edge[1], "edge target")
            if source not in node_set or target not in node_set:
                raise ValueError(f"edge {(source, target)!r} refers to an unknown node")
            if source == target:
                raise ValueError("self edges are not allowed")
            canonical_edges.add((source, target))
        order = {node: index for index, node in enumerate(nodes)}
        edges = tuple(
            sorted(canonical_edges, key=lambda edge: (order[edge[0]], order[edge[1]]))
        )
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", edges)
        self.topological_order()

    def parents(self, node: str) -> tuple[str, ...]:
        self._require_node(node)
        order = {item: index for index, item in enumerate(self.nodes)}
        return tuple(
            sorted(
                (source for source, target in self.edges if target == node),
                key=order.__getitem__,
            )
        )

    def children(self, node: str) -> tuple[str, ...]:
        self._require_node(node)
        order = {item: index for index, item in enumerate(self.nodes)}
        return tuple(
            sorted(
                (target for source, target in self.edges if source == node),
                key=order.__getitem__,
            )
        )

    def ancestors(self, node: str) -> frozenset[str]:
        self._require_node(node)
        result: set[str] = set()
        frontier = list(self.parents(node))
        while frontier:
            current = frontier.pop()
            if current in result:
                continue
            result.add(current)
            frontier.extend(self.parents(current))
        return frozenset(result)

    def descendants(self, node: str) -> frozenset[str]:
        self._require_node(node)
        result: set[str] = set()
        frontier = list(self.children(node))
        while frontier:
            current = frontier.pop()
            if current in result:
                continue
            result.add(current)
            frontier.extend(self.children(current))
        return frozenset(result)

    def has_edge(self, source: str, target: str) -> bool:
        self._require_node(source)
        self._require_node(target)
        return (source, target) in self.edges

    def topological_order(self) -> tuple[str, ...]:
        indegree = {node: 0 for node in self.nodes}
        children: dict[str, list[str]] = {node: [] for node in self.nodes}
        for source, target in self.edges:
            indegree[target] += 1
            children[source].append(target)
        queue = deque(node for node in self.nodes if indegree[node] == 0)
        result: list[str] = []
        while queue:
            node = queue.popleft()
            result.append(node)
            for child in children[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(result) != len(self.nodes):
            raise ValueError("edges contain a directed cycle")
        return tuple(result)

    def intervene(self, targets: Iterable[str]) -> "DAG":
        target_set = set(targets)
        for target in target_set:
            self._require_node(target)
        return DAG(
            self.nodes,
            tuple(edge for edge in self.edges if edge[1] not in target_set),
        )

    def d_separated(
        self, left: str, right: str, conditioned: Iterable[str] = ()
    ) -> bool:
        """Return d-separation using the ancestral moral graph criterion."""

        self._require_node(left)
        self._require_node(right)
        conditioned_set = set(conditioned)
        for node in conditioned_set:
            self._require_node(node)
        if left in conditioned_set or right in conditioned_set:
            raise ValueError("conditioned variables cannot include either endpoint")
        ancestral = {left, right, *conditioned_set}
        frontier = list(ancestral)
        while frontier:
            node = frontier.pop()
            for parent in self.parents(node):
                if parent not in ancestral:
                    ancestral.add(parent)
                    frontier.append(parent)
        undirected: dict[str, set[str]] = {node: set() for node in ancestral}
        for source, target in self.edges:
            if source in ancestral and target in ancestral:
                undirected[source].add(target)
                undirected[target].add(source)
        for child in ancestral:
            parents = [parent for parent in self.parents(child) if parent in ancestral]
            for first, second in combinations(parents, 2):
                undirected[first].add(second)
                undirected[second].add(first)
        allowed = ancestral - conditioned_set
        seen = {left}
        queue = deque([left])
        while queue:
            node = queue.popleft()
            if node == right:
                return False
            for neighbor in undirected[node] & allowed:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
        return True

    def _require_node(self, node: str) -> None:
        if node not in self.nodes:
            raise KeyError(node)


def enumerate_dags(
    variables: Sequence[str],
    *,
    required_edges: Iterable[tuple[str, str]] = (),
    forbidden_edges: Iterable[tuple[str, str]] = (),
    max_parents: int | None = None,
    max_edges: int | None = None,
) -> tuple[DAG, ...]:
    """Enumerate every compatible DAG over up to five variables."""

    nodes = tuple(_validate_variable(item) for item in variables)
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("variables must be a non-empty sequence of unique names")
    if len(nodes) > 5:
        raise ValueError("exhaustive DAG enumeration is limited to five variables")
    if max_parents is not None and max_parents < 0:
        raise ValueError("max_parents cannot be negative")
    if max_edges is not None and max_edges < 0:
        raise ValueError("max_edges cannot be negative")
    required = set(required_edges)
    forbidden = set(forbidden_edges)
    possible = {(left, right) for left in nodes for right in nodes if left != right}
    if not required <= possible or not forbidden <= possible:
        raise ValueError("edge constraints refer to unknown variables or self edges")
    if required & forbidden:
        raise ValueError("an edge cannot be both required and forbidden")
    pairs = tuple(combinations(nodes, 2))
    result: list[DAG] = []
    for orientations in product((0, 1, 2), repeat=len(pairs)):
        edges: list[tuple[str, str]] = []
        for (left, right), orientation in zip(pairs, orientations):
            if orientation == 1:
                edges.append((left, right))
            elif orientation == 2:
                edges.append((right, left))
        edge_set = set(edges)
        if not required <= edge_set or edge_set & forbidden:
            continue
        if max_edges is not None and len(edges) > max_edges:
            continue
        if max_parents is not None:
            parent_counts = Counter(target for _, target in edges)
            if any(count > max_parents for count in parent_counts.values()):
                continue
        try:
            result.append(DAG(nodes, tuple(edges)))
        except ValueError:
            continue
    if not result:
        raise ValueError("edge constraints admit no DAG")
    return tuple(result)


def _eligible_samples(
    dataset: CausalDataset,
    variables: Sequence[str],
    *,
    observational_only: bool,
) -> tuple[CausalSample, ...]:
    return tuple(
        sample
        for sample in dataset.samples
        if (not observational_only or sample.is_observational)
        and all(variable in sample.values for variable in variables)
    )


def conditional_mutual_information(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    left: str,
    right: str,
    given: Sequence[str] = (),
    *,
    observational_only: bool = True,
) -> float:
    """Return empirical ``I(left; right | given)`` in bits."""

    dataset = _coerce_dataset(samples)
    left = _validate_variable(left, "left variable")
    right = _validate_variable(right, "right variable")
    conditioned = tuple(_validate_variable(item, "conditioned variable") for item in given)
    if left == right or left in conditioned or right in conditioned:
        raise ValueError("left, right, and conditioned variables must be distinct")
    if len(set(conditioned)) != len(conditioned):
        raise ValueError("conditioned variables must be unique")
    rows = _eligible_samples(
        dataset, (left, right, *conditioned), observational_only=observational_only
    )
    total = sum(sample.weight for sample in rows)
    if total <= 0.0:
        raise ValueError("no eligible samples contain the requested variables")
    xyz: Counter[tuple[Hashable, Hashable, tuple[Hashable, ...]]] = Counter()
    xz: Counter[tuple[Hashable, tuple[Hashable, ...]]] = Counter()
    yz: Counter[tuple[Hashable, tuple[Hashable, ...]]] = Counter()
    zc: Counter[tuple[Hashable, ...]] = Counter()
    for sample in rows:
        context = tuple(sample.values[item] for item in conditioned)
        x_value = sample.values[left]
        y_value = sample.values[right]
        xyz[(x_value, y_value, context)] += sample.weight
        xz[(x_value, context)] += sample.weight
        yz[(y_value, context)] += sample.weight
        zc[context] += sample.weight
    information = 0.0
    for (x_value, y_value, context), count in xyz.items():
        ratio = count * zc[context] / (xz[(x_value, context)] * yz[(y_value, context)])
        information += (count / total) * math.log2(ratio)
    return max(0.0, information)


def _conditional_entropy(
    rows: Sequence[CausalSample], variable: str, conditioned: Sequence[str]
) -> float:
    counts: Counter[tuple[Hashable, tuple[Hashable, ...]]] = Counter()
    contexts: Counter[tuple[Hashable, ...]] = Counter()
    total = sum(sample.weight for sample in rows)
    for sample in rows:
        context = tuple(sample.values[item] for item in conditioned)
        counts[(sample.values[variable], context)] += sample.weight
        contexts[context] += sample.weight
    entropy = 0.0
    for (_, context), count in counts.items():
        entropy -= (count / total) * math.log2(count / contexts[context])
    return max(0.0, entropy)


def conditional_independence_score(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    left: str,
    right: str,
    given: Sequence[str] = (),
    *,
    observational_only: bool = True,
) -> float:
    """Return a normalized empirical independence score in ``[0, 1]``.

    One means no conditional mutual information was observed; zero means the
    mutual information reaches the smaller conditional entropy.  This is a
    descriptive score, not a causal-direction test or a calibrated p-value.
    """

    dataset = _coerce_dataset(samples)
    rows = _eligible_samples(
        dataset,
        (left, right, *given),
        observational_only=observational_only,
    )
    if not rows:
        raise ValueError("no eligible samples contain the requested variables")
    information = conditional_mutual_information(
        dataset,
        left,
        right,
        given,
        observational_only=observational_only,
    )
    scale = min(
        _conditional_entropy(rows, left, given),
        _conditional_entropy(rows, right, given),
    )
    if scale <= _EPSILON:
        return 1.0 if information <= _EPSILON else 0.0
    return max(0.0, min(1.0, 1.0 - information / scale))


@dataclass(frozen=True, slots=True)
class EnvironmentInvariance:
    """Evidence that a conditional mechanism is stable across environments."""

    target: str
    parents: tuple[str, ...]
    score: float
    comparisons: int
    effective_sample_size: float
    environments: tuple[str, ...]

    @property
    def tested(self) -> bool:
        return self.comparisons > 0


def environment_invariance(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    target: str,
    parents: Sequence[str] = (),
    *,
    smoothing: float = 0.0,
) -> EnvironmentInvariance:
    """Compare ``P(target | parents)`` across environments by total variation.

    Samples that directly intervene on ``target`` are excluded because they do
    not come from its natural mechanism.  A score of one means every comparable
    conditional distribution agrees.  A score of ``0.5`` with zero comparisons
    is deliberately neutral: invariance was not tested.
    """

    dataset = _coerce_dataset(samples)
    target = _validate_variable(target, "target")
    parent_tuple = tuple(_validate_variable(item, "parent") for item in parents)
    if target in parent_tuple or len(set(parent_tuple)) != len(parent_tuple):
        raise ValueError("target and parents must be distinct and parents unique")
    if smoothing < 0.0 or not math.isfinite(smoothing):
        raise ValueError("smoothing must be finite and non-negative")
    rows = tuple(
        sample
        for sample in dataset.samples
        if target not in sample.intervention
        and all(item in sample.values for item in (target, *parent_tuple))
    )
    environments = tuple(sorted({sample.environment for sample in rows}))
    outcome_domain = dataset.domain(target)
    grouped: dict[
        tuple[Hashable, ...], dict[str, Counter[Hashable]]
    ] = defaultdict(lambda: defaultdict(Counter))
    totals: dict[tuple[Hashable, ...], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for sample in rows:
        context = tuple(sample.values[parent] for parent in parent_tuple)
        grouped[context][sample.environment][sample.values[target]] += sample.weight
        totals[context][sample.environment] += sample.weight
    weighted_distance = 0.0
    comparison_weight = 0.0
    comparisons_count = 0
    for context, by_environment in grouped.items():
        present = tuple(sorted(by_environment))
        for left_env, right_env in combinations(present, 2):
            left_total = totals[context][left_env]
            right_total = totals[context][right_env]
            denominator_left = left_total + smoothing * len(outcome_domain)
            denominator_right = right_total + smoothing * len(outcome_domain)
            distance = 0.5 * sum(
                abs(
                    (by_environment[left_env][value] + smoothing) / denominator_left
                    - (by_environment[right_env][value] + smoothing)
                    / denominator_right
                )
                for value in outcome_domain
            )
            weight = min(left_total, right_total)
            weighted_distance += weight * distance
            comparison_weight += weight
            comparisons_count += 1
    score = (
        1.0 - weighted_distance / comparison_weight
        if comparison_weight > 0.0
        else 0.5
    )
    return EnvironmentInvariance(
        target=target,
        parents=parent_tuple,
        score=max(0.0, min(1.0, score)),
        comparisons=comparisons_count,
        effective_sample_size=comparison_weight,
        environments=environments,
    )


def environment_invariance_score(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    target: str,
    parents: Sequence[str] = (),
    *,
    smoothing: float = 0.0,
) -> float:
    return environment_invariance(
        samples, target, parents, smoothing=smoothing
    ).score


class IdentificationStatus(str, Enum):
    IDENTIFIABLE = "identifiable"
    NOT_IDENTIFIABLE = "not_identifiable"


@dataclass(frozen=True, slots=True)
class IdentifiabilityReport:
    """Auditable decision about whether a causal query may be answered."""

    query: str
    identifiable: bool
    reasons: tuple[str, ...]
    method: str | None = None
    assumptions: tuple[str, ...] = ()
    adjustment_set: tuple[str, ...] = ()
    effective_sample_size: float = 0.0

    def __post_init__(self) -> None:
        if not self.query:
            raise ValueError("report query cannot be empty")
        if not self.reasons:
            raise ValueError("an identifiability report requires at least one reason")
        if self.identifiable and not self.method:
            raise ValueError("an identifiable report requires an identification method")
        if not self.identifiable and self.method is not None:
            raise ValueError("a refused report cannot name an identification method")
        if self.effective_sample_size < 0.0:
            raise ValueError("effective_sample_size cannot be negative")

    @property
    def status(self) -> IdentificationStatus:
        return (
            IdentificationStatus.IDENTIFIABLE
            if self.identifiable
            else IdentificationStatus.NOT_IDENTIFIABLE
        )

    @property
    def refused(self) -> bool:
        return not self.identifiable

    def require_identifiable(self) -> None:
        if not self.identifiable:
            raise NotIdentifiableError(self)


class NotIdentifiableError(RuntimeError):
    """Raised instead of returning a correlation as a causal answer."""

    def __init__(self, report: IdentifiabilityReport):
        self.report = report
        super().__init__(f"{report.query} is not identifiable: {'; '.join(report.reasons)}")


@dataclass(frozen=True, slots=True)
class IdentificationAssumptions:
    """Assumptions that cannot be established by finite frequencies alone."""

    causal_sufficiency: bool = False
    graph_is_correct: bool = False
    stable_mechanisms: bool = True
    consistency: bool = True
    positivity: bool = True
    no_interference: bool = True
    deterministic_mechanisms: bool = False

    def labels(self) -> tuple[str, ...]:
        names = (
            "causal_sufficiency",
            "graph_is_correct",
            "stable_mechanisms",
            "consistency",
            "positivity",
            "no_interference",
            "deterministic_mechanisms",
        )
        return tuple(name for name in names if getattr(self, name))


@dataclass(frozen=True, slots=True)
class InvariantMechanism:
    """A pooled finite conditional table whose invariance was tested."""

    target: str
    parents: tuple[str, ...]
    table: Mapping[tuple[Hashable, ...], Mapping[Hashable, float]]
    invariance: EnvironmentInvariance
    report: IdentifiabilityReport

    def distribution(
        self, parent_values: Mapping[str, Hashable] | Sequence[Hashable]
    ) -> Mapping[Hashable, float]:
        if isinstance(parent_values, Mapping):
            missing = [parent for parent in self.parents if parent not in parent_values]
            if missing:
                raise KeyError(f"missing parent values: {missing!r}")
            context = tuple(parent_values[parent] for parent in self.parents)
        else:
            context = tuple(parent_values)
            if len(context) != len(self.parents):
                raise ValueError("parent value count does not match mechanism parents")
        try:
            return self.table[context]
        except KeyError as exc:
            raise KeyError(f"unobserved parent context {context!r}") from exc

    predict = distribution


def _freeze_distribution(
    distribution: Mapping[Hashable, float]
) -> Mapping[Hashable, float]:
    return MappingProxyType(dict(distribution))


def learn_invariant_mechanism(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    target: str,
    parents: Sequence[str] = (),
    *,
    minimum_invariance: float = 0.8,
    smoothing: float = 0.0,
) -> InvariantMechanism:
    """Pool a conditional table only after cross-environment stability is seen."""

    if not 0.0 <= minimum_invariance <= 1.0:
        raise ValueError("minimum_invariance must be between zero and one")
    dataset = _coerce_dataset(samples)
    evidence = environment_invariance(
        dataset, target, parents, smoothing=smoothing
    )
    query = f"invariant P({target} | {', '.join(parents) or 'nothing'})"
    reasons: list[str] = []
    if not evidence.tested:
        reasons.append("Only one comparable environment was observed; invariance was not tested.")
    if evidence.score < minimum_invariance:
        reasons.append(
            f"Environment-invariance score {evidence.score:.3f} is below "
            f"the required {minimum_invariance:.3f}."
        )
    if reasons:
        report = IdentifiabilityReport(query, False, tuple(reasons))
        raise NotIdentifiableError(report)
    parent_tuple = tuple(parents)
    counts: dict[tuple[Hashable, ...], Counter[Hashable]] = defaultdict(Counter)
    totals: Counter[tuple[Hashable, ...]] = Counter()
    for sample in dataset.samples:
        if target in sample.intervention:
            continue
        if not all(item in sample.values for item in (target, *parent_tuple)):
            continue
        context = tuple(sample.values[parent] for parent in parent_tuple)
        counts[context][sample.values[target]] += sample.weight
        totals[context] += sample.weight
    domain = dataset.domain(target)
    table: dict[tuple[Hashable, ...], Mapping[Hashable, float]] = {}
    for context, outcomes in counts.items():
        denominator = totals[context] + smoothing * len(domain)
        table[context] = _freeze_distribution(
            {
                value: (outcomes[value] + smoothing) / denominator
                for value in domain
            }
        )
    report = IdentifiabilityReport(
        query=query,
        identifiable=True,
        reasons=(
            f"Conditional distributions were compared in {evidence.comparisons} "
            f"matched environment-context pairs (score={evidence.score:.3f}).",
        ),
        method="environment_invariance",
        assumptions=("stable_mechanisms",),
        effective_sample_size=evidence.effective_sample_size,
    )
    return InvariantMechanism(
        target,
        parent_tuple,
        MappingProxyType(table),
        evidence,
        report,
    )


def dag_conditional_independence_score(
    dag: DAG,
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
) -> float:
    """Score the DAG's observable local-Markov independence claims."""

    dataset = _coerce_dataset(samples, dag.nodes)
    scores: list[float] = []
    for node in dag.nodes:
        parents = dag.parents(node)
        excluded = {node, *parents, *dag.descendants(node)}
        for other in dag.nodes:
            if other in excluded:
                continue
            try:
                scores.append(
                    conditional_independence_score(dataset, node, other, parents)
                )
            except ValueError:
                continue
    return sum(scores) / len(scores) if scores else 1.0


@dataclass(frozen=True, slots=True)
class DAGScore:
    """Decomposed score for one candidate causal DAG."""

    dag: DAG
    score: float
    log_likelihood: float
    observational_log_likelihood: float
    interventional_log_likelihood: float
    complexity_penalty: float
    conditional_independence_score: float
    invariance_score: float
    posterior_probability: float = 0.0


def score_dag(
    dag: DAG,
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    *,
    complexity_weight: float = 1.0,
    independence_weight: float = 1.0,
    invariance_weight: float = 1.0,
) -> DAGScore:
    """Score a DAG with intervention-aware BIC and stability diagnostics.

    A directly intervened node contributes no local-mechanism likelihood for
    that sample.  All remaining regimes share one conditional table, so a
    wrong orientation is penalized when an intervention changes what it treats
    as an invariant root or conditional mechanism.
    """

    for value, label in (
        (complexity_weight, "complexity_weight"),
        (independence_weight, "independence_weight"),
        (invariance_weight, "invariance_weight"),
    ):
        if value < 0.0 or not math.isfinite(value):
            raise ValueError(f"{label} must be finite and non-negative")
    dataset = _coerce_dataset(samples, dag.nodes)
    pooled: dict[tuple[str, tuple[Hashable, ...]], Counter[Hashable]] = defaultdict(
        Counter
    )
    observational: dict[
        tuple[str, tuple[Hashable, ...]], Counter[Hashable]
    ] = defaultdict(Counter)
    interventional: dict[
        tuple[str, tuple[Hashable, ...]], Counter[Hashable]
    ] = defaultdict(Counter)
    effective_size = 0.0
    for sample in dataset.samples:
        for node in dag.nodes:
            parents = dag.parents(node)
            if node in sample.intervention or not all(
                item in sample.values for item in (node, *parents)
            ):
                continue
            context = tuple(sample.values[parent] for parent in parents)
            key = (node, context)
            value = sample.values[node]
            pooled[key][value] += sample.weight
            destination = observational if sample.is_observational else interventional
            destination[key][value] += sample.weight
            effective_size += sample.weight

    def contribution(
        groups: Mapping[tuple[str, tuple[Hashable, ...]], Counter[Hashable]]
    ) -> float:
        result = 0.0
        for key, outcomes in groups.items():
            pooled_total = sum(pooled[key].values())
            for value, count in outcomes.items():
                probability = pooled[key][value] / pooled_total
                result += count * math.log(probability)
        return result

    observational_ll = contribution(observational)
    interventional_ll = contribution(interventional)
    log_likelihood = observational_ll + interventional_ll
    parameter_count = 0
    for node in dag.nodes:
        outcome_count = len(dataset.domain(node))
        parent_configurations = math.prod(
            len(dataset.domain(parent)) for parent in dag.parents(node)
        )
        parameter_count += parent_configurations * max(0, outcome_count - 1)
    complexity_penalty = (
        complexity_weight
        * 0.5
        * parameter_count
        * math.log(max(2.0, effective_size))
    )
    independence = dag_conditional_independence_score(dag, dataset)
    observational_size = sum(sample.weight for sample in dataset.observational)
    independence_penalty = (
        independence_weight
        * math.sqrt(max(1.0, observational_size))
        * math.log(max(0.01, independence))
    )
    invariance_items = [
        environment_invariance(dataset, node, dag.parents(node)) for node in dag.nodes
    ]
    tested_invariance = [item for item in invariance_items if item.tested]
    if tested_invariance:
        total_support = sum(item.effective_sample_size for item in tested_invariance)
        invariance_score_value = (
            sum(item.score * item.effective_sample_size for item in tested_invariance)
            / total_support
            if total_support > 0.0
            else sum(item.score for item in tested_invariance) / len(tested_invariance)
        )
        invariance_penalty = invariance_weight * sum(
            math.sqrt(max(1.0, item.effective_sample_size))
            * math.log(max(0.01, item.score))
            for item in tested_invariance
        )
    else:
        invariance_score_value = 0.5
        invariance_penalty = 0.0
    total_score = (
        log_likelihood
        - complexity_penalty
        + independence_penalty
        + invariance_penalty
    )
    return DAGScore(
        dag=dag,
        score=total_score,
        log_likelihood=log_likelihood,
        observational_log_likelihood=observational_ll,
        interventional_log_likelihood=interventional_ll,
        complexity_penalty=complexity_penalty,
        conditional_independence_score=independence,
        invariance_score=invariance_score_value,
    )


@dataclass(frozen=True, slots=True)
class DAGVersionSpace:
    """Ranked candidate DAGs with a conservative plausible-score window."""

    scores: tuple[DAGScore, ...]
    score_tolerance: float = 3.0

    def __post_init__(self) -> None:
        if not self.scores:
            raise ValueError("a version space requires at least one DAG score")
        if self.score_tolerance < 0.0 or not math.isfinite(self.score_tolerance):
            raise ValueError("score_tolerance must be finite and non-negative")
        ordered = tuple(
            sorted(
                self.scores,
                key=lambda item: (-item.score, item.dag.edges),
            )
        )
        object.__setattr__(self, "scores", ordered)

    @property
    def best(self) -> DAGScore:
        return self.scores[0]

    @property
    def plausible_scores(self) -> tuple[DAGScore, ...]:
        threshold = self.best.score - self.score_tolerance
        return tuple(item for item in self.scores if item.score >= threshold)

    @property
    def plausible_dags(self) -> tuple[DAG, ...]:
        return tuple(item.dag for item in self.plausible_scores)

    @property
    def candidate_dags(self) -> tuple[DAG, ...]:
        return tuple(item.dag for item in self.scores)

    def edge_probability(self, source: str, target: str) -> float:
        return sum(
            item.posterior_probability
            for item in self.scores
            if item.dag.has_edge(source, target)
        )

    def identifies_edge(self, source: str, target: str) -> bool:
        return all(dag.has_edge(source, target) for dag in self.plausible_dags)

    def ancestry_status(self, cause: str, effect: str) -> bool | None:
        statuses = [effect in dag.descendants(cause) for dag in self.plausible_dags]
        if all(statuses):
            return True
        if not any(statuses):
            return False
        return None

    def identifies_ancestry(self, cause: str, effect: str) -> bool:
        return self.ancestry_status(cause, effect) is True

    @property
    def consensus_graph(self) -> DAG | None:
        first = self.plausible_dags[0]
        if all(dag.edges == first.edges for dag in self.plausible_dags[1:]):
            return first
        return None


def fit_version_space(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    *,
    variables: Sequence[str] | None = None,
    candidates: Iterable[DAG] | None = None,
    max_parents: int | None = None,
    score_tolerance: float = 3.0,
    complexity_weight: float = 1.0,
    independence_weight: float = 1.0,
    invariance_weight: float = 1.0,
) -> DAGVersionSpace:
    dataset = _coerce_dataset(samples, variables)
    candidate_tuple = (
        tuple(candidates)
        if candidates is not None
        else enumerate_dags(dataset.variables, max_parents=max_parents)
    )
    if not candidate_tuple:
        raise ValueError("at least one candidate DAG is required")
    if any(dag.nodes != dataset.variables for dag in candidate_tuple):
        raise ValueError("candidate DAG nodes must match dataset variables in order")
    raw_scores = tuple(
        score_dag(
            dag,
            dataset,
            complexity_weight=complexity_weight,
            independence_weight=independence_weight,
            invariance_weight=invariance_weight,
        )
        for dag in candidate_tuple
    )
    maximum = max(item.score for item in raw_scores)
    relative = [math.exp(max(-745.0, item.score - maximum)) for item in raw_scores]
    total = sum(relative)
    normalized = tuple(
        replace(item, posterior_probability=weight / total)
        for item, weight in zip(raw_scores, relative)
    )
    return DAGVersionSpace(normalized, score_tolerance)


score_candidate_dags = fit_version_space


def _empirical_conditional_shift(
    samples: Sequence[CausalSample], cause: str, effect: str
) -> float | None:
    grouped: dict[Hashable, Counter[Hashable]] = defaultdict(Counter)
    totals: Counter[Hashable] = Counter()
    outcomes: set[Hashable] = set()
    for sample in samples:
        if cause not in sample.values or effect not in sample.values:
            continue
        cause_value = sample.values[cause]
        effect_value = sample.values[effect]
        grouped[cause_value][effect_value] += sample.weight
        totals[cause_value] += sample.weight
        outcomes.add(effect_value)
    if len(grouped) < 2:
        return None
    maximum = 0.0
    for left, right in combinations(grouped, 2):
        distance = 0.5 * sum(
            abs(grouped[left][value] / totals[left] - grouped[right][value] / totals[right])
            for value in outcomes
        )
        maximum = max(maximum, distance)
    return maximum


@dataclass(frozen=True, slots=True)
class ConfoundingSuspicion:
    """A warning signal, never a claim that a hidden common cause was proved."""

    variables: tuple[str, str]
    suspected: bool
    score: float
    observational_association: float
    interventional_effect: float | None
    reasons: tuple[str, ...]


def hidden_confounder_suspicion(
    samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
    left: str,
    right: str,
    *,
    version_space: DAGVersionSpace | None = None,
    threshold: float = 0.5,
) -> ConfoundingSuspicion:
    """Flag association/direction patterns compatible with hidden confounding."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between zero and one")
    dataset = _coerce_dataset(samples)
    observational_strength = _empirical_conditional_shift(
        dataset.observational, left, right
    )
    observational_strength = observational_strength or 0.0
    direct_samples = tuple(
        sample
        for sample in dataset.interventional
        if left in sample.intervention
        and right not in sample.intervention
        and len(sample.intervention) == 1
    )
    intervention_strength = _empirical_conditional_shift(direct_samples, left, right)
    ambiguous = False
    if version_space is not None:
        ambiguous = version_space.ancestry_status(left, right) is None
    reasons: list[str] = []
    if observational_strength >= 0.2:
        reasons.append(
            f"Observational distributions differ strongly across {left} "
            f"(total variation={observational_strength:.3f})."
        )
    if intervention_strength is not None and observational_strength > intervention_strength + 0.2:
        reasons.append(
            f"The observational association exceeds the change under do({left}) "
            f"({intervention_strength:.3f}); a common cause is one explanation."
        )
    if ambiguous and observational_strength >= 0.2:
        reasons.append(
            "Plausible observed-variable DAGs disagree on direction; the same "
            "association is also compatible with an unobserved common cause."
        )
    if intervention_strength is None:
        score = 0.5 * observational_strength + (0.25 if ambiguous else 0.0)
    else:
        score = max(0.0, observational_strength - intervention_strength)
        if intervention_strength <= 0.1:
            score = max(score, 0.8 * observational_strength)
    score = max(0.0, min(1.0, score))
    if not reasons:
        reasons.append("No strong hidden-confounder warning was found in the available regimes.")
    return ConfoundingSuspicion(
        variables=(left, right),
        suspected=score >= threshold,
        score=score,
        observational_association=observational_strength,
        interventional_effect=intervention_strength,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class EffectEstimate:
    """A finite-sample estimate of an identified interventional distribution."""

    treatment: str
    outcome: str
    treatment_value: Hashable
    distribution: Mapping[Hashable, float]
    report: IdentifiabilityReport
    outcome_value: Hashable | None = None
    reference_value: Hashable | None = None
    reference_distribution: Mapping[Hashable, float] | None = None
    contrast: float | None = None

    def probability_of(self, value: Hashable) -> float:
        return float(self.distribution.get(value, 0.0))

    @property
    def probability(self) -> float | None:
        if self.outcome_value is None:
            return None
        return self.probability_of(self.outcome_value)


@dataclass(frozen=True, slots=True)
class CounterfactualEstimate:
    query: str
    outcome: str
    value: Hashable
    factual: Mapping[str, Hashable]
    intervention: Mapping[str, Hashable]
    counterfactual_world: Mapping[str, Hashable]
    report: IdentifiabilityReport


class _PositivityError(ValueError):
    pass


class CausalIdentifier:
    """Fit and query a conservative version space of finite discrete DAGs."""

    def __init__(
        self,
        samples: CausalDataset | Iterable[CausalSample | Mapping[str, Hashable]],
        *,
        variables: Sequence[str] | None = None,
        candidates: Iterable[DAG] | None = None,
        assumptions: IdentificationAssumptions | None = None,
        max_parents: int | None = None,
        score_tolerance: float = 3.0,
        complexity_weight: float = 1.0,
        independence_weight: float = 1.0,
        invariance_weight: float = 1.0,
    ) -> None:
        self.dataset = _coerce_dataset(samples, variables)
        self.assumptions = assumptions or IdentificationAssumptions()
        self.version_space = fit_version_space(
            self.dataset,
            candidates=candidates,
            max_parents=max_parents,
            score_tolerance=score_tolerance,
            complexity_weight=complexity_weight,
            independence_weight=independence_weight,
            invariance_weight=invariance_weight,
        )

    @property
    def ranked_dags(self) -> tuple[DAGScore, ...]:
        return self.version_space.scores

    def conditional_independence_score(
        self, left: str, right: str, given: Sequence[str] = ()
    ) -> float:
        return conditional_independence_score(self.dataset, left, right, given)

    def environment_invariance_score(
        self, target: str, parents: Sequence[str] = ()
    ) -> float:
        return environment_invariance_score(self.dataset, target, parents)

    def hidden_confounder_suspicion(
        self, left: str, right: str, *, threshold: float = 0.5
    ) -> ConfoundingSuspicion:
        return hidden_confounder_suspicion(
            self.dataset,
            left,
            right,
            version_space=self.version_space,
            threshold=threshold,
        )

    def _direct_rows(
        self, treatment: str, outcome: str, value: Hashable
    ) -> tuple[CausalSample, ...]:
        return tuple(
            sample
            for sample in self.dataset.interventional
            if sample.intervention.get(treatment, object()) == value
            and outcome not in sample.intervention
            and len(sample.intervention) == 1
            and outcome in sample.values
        )

    def _adjustment_set(self, treatment: str, outcome: str) -> tuple[str, ...] | None:
        plausible = self.version_space.plausible_dags
        ancestry = [outcome in dag.descendants(treatment) for dag in plausible]
        if any(item != ancestry[0] for item in ancestry[1:]):
            return None
        parent_sets = [dag.parents(treatment) for dag in plausible]
        if any(item != parent_sets[0] for item in parent_sets[1:]):
            return None
        return parent_sets[0]

    def _adjusted_distribution(
        self,
        treatment: str,
        outcome: str,
        treatment_value: Hashable,
        adjustment_set: Sequence[str],
    ) -> tuple[Mapping[Hashable, float], float]:
        rows = tuple(
            sample
            for sample in self.dataset.observational
            if all(
                item in sample.values
                for item in (treatment, outcome, *adjustment_set)
            )
        )
        if not rows:
            raise _PositivityError("No complete observational rows support adjustment.")
        context_mass: Counter[tuple[Hashable, ...]] = Counter()
        conditional: dict[tuple[Hashable, ...], Counter[Hashable]] = defaultdict(
            Counter
        )
        conditional_totals: Counter[tuple[Hashable, ...]] = Counter()
        total = sum(sample.weight for sample in rows)
        for sample in rows:
            context = tuple(sample.values[item] for item in adjustment_set)
            context_mass[context] += sample.weight
            if sample.values[treatment] == treatment_value:
                conditional[context][sample.values[outcome]] += sample.weight
                conditional_totals[context] += sample.weight
        missing = [
            context for context in context_mass if conditional_totals[context] <= 0.0
        ]
        if missing:
            raise _PositivityError(
                f"Positivity fails for {len(missing)} observed adjustment stratum/strata."
            )
        outcome_domain = self.dataset.domain(outcome)
        result = {value: 0.0 for value in outcome_domain}
        support = 0.0
        for context, mass in context_mass.items():
            context_probability = mass / total
            context_support = conditional_totals[context]
            support += context_support
            for value in outcome_domain:
                result[value] += context_probability * (
                    conditional[context][value] / context_support
                )
        return _freeze_distribution(result), support

    def identifiability_report(
        self,
        treatment: str,
        outcome: str,
        treatment_value: Hashable,
        *,
        reference_value: Hashable | None = None,
        minimum_effective_sample_size: float = 1.0,
    ) -> IdentifiabilityReport:
        treatment = _validate_variable(treatment, "treatment")
        outcome = _validate_variable(outcome, "outcome")
        if treatment == outcome:
            raise ValueError("treatment and outcome must differ")
        if treatment not in self.dataset.variables or outcome not in self.dataset.variables:
            raise KeyError("treatment and outcome must be observed dataset variables")
        _validate_discrete_value(treatment_value, "treatment_value")
        if reference_value is not None:
            _validate_discrete_value(reference_value, "reference_value")
        if minimum_effective_sample_size <= 0.0:
            raise ValueError("minimum_effective_sample_size must be positive")
        query = f"P({outcome} | do({treatment}={treatment_value!r}))"
        if reference_value is not None:
            query += f" - P({outcome} | do({treatment}={reference_value!r}))"
        direct = self._direct_rows(treatment, outcome, treatment_value)
        direct_size = sum(sample.weight for sample in direct)
        reference = (
            self._direct_rows(treatment, outcome, reference_value)
            if reference_value is not None
            else ()
        )
        reference_size = sum(sample.weight for sample in reference)
        direct_supported = direct_size >= minimum_effective_sample_size and (
            reference_value is None or reference_size >= minimum_effective_sample_size
        )
        if (
            direct_supported
            and self.assumptions.consistency
            and self.assumptions.no_interference
        ):
            reasons = [
                f"Recorded perfect interventions set {treatment} to the requested "
                f"value while leaving {outcome}'s mechanism active."
            ]
            if reference_value is not None:
                reasons.append("Both intervention arms have observed outcome support.")
            return IdentifiabilityReport(
                query=query,
                identifiable=True,
                reasons=tuple(reasons),
                method="direct_intervention",
                assumptions=("consistency", "no_interference"),
                effective_sample_size=direct_size + reference_size,
            )

        reasons: list[str] = []
        if direct_size < minimum_effective_sample_size:
            reasons.append(
                f"No adequately supported perfect-intervention arm sets {treatment} "
                f"to {treatment_value!r}."
            )
        if reference_value is not None and reference_size < minimum_effective_sample_size:
            reasons.append(
                f"No adequately supported reference intervention sets {treatment} "
                f"to {reference_value!r}."
            )
        if not self.dataset.interventional:
            reasons.append(
                f"Only observational association is available; P({outcome} | {treatment}) "
                f"is not P({outcome} | do({treatment}))."
            )
        adjustment_set = self._adjustment_set(treatment, outcome)
        if adjustment_set is None:
            reasons.append(
                "Plausible candidate DAGs disagree on causal ancestry or on the "
                "back-door adjustment set."
            )
        if not self.assumptions.causal_sufficiency:
            reasons.append(
                "Causal sufficiency was not assumed, so an unobserved common cause "
                "may explain the association."
            )
        if not self.assumptions.graph_is_correct:
            reasons.append(
                "The candidate graph was not asserted to be the correct causal graph."
            )
        if not self.assumptions.stable_mechanisms:
            reasons.append("Stable mechanisms were not assumed across regimes.")
        if not self.assumptions.consistency:
            reasons.append(
                "Consistency was not assumed, so recorded treatment labels cannot be "
                "linked to the requested potential outcome."
            )
        if not self.assumptions.positivity:
            reasons.append("Positivity was not assumed for observational adjustment.")
        if not self.assumptions.no_interference:
            reasons.append(
                "No-interference was not assumed, so other units may change the outcome."
            )
        structural_requirements = (
            adjustment_set is not None
            and self.assumptions.causal_sufficiency
            and self.assumptions.graph_is_correct
            and self.assumptions.stable_mechanisms
            and self.assumptions.consistency
            and self.assumptions.positivity
            and self.assumptions.no_interference
        )
        if structural_requirements:
            try:
                _, support = self._adjusted_distribution(
                    treatment, outcome, treatment_value, adjustment_set
                )
                if reference_value is not None:
                    _, reference_support = self._adjusted_distribution(
                        treatment, outcome, reference_value, adjustment_set
                    )
                    support += reference_support
            except _PositivityError as exc:
                reasons.append(str(exc))
            else:
                return IdentifiabilityReport(
                    query=query,
                    identifiable=True,
                    reasons=(
                        "All plausible graphs agree on the back-door estimand and "
                        "the asserted assumptions rule out hidden common causes.",
                        "Every observed adjustment stratum has treatment support.",
                    ),
                    method="backdoor_adjustment",
                    assumptions=self.assumptions.labels(),
                    adjustment_set=tuple(adjustment_set),
                    effective_sample_size=support,
                )
        return IdentifiabilityReport(query, False, tuple(dict.fromkeys(reasons)))

    identify_effect = identifiability_report

    def _direct_distribution(
        self, rows: Sequence[CausalSample], outcome: str
    ) -> Mapping[Hashable, float]:
        counts: Counter[Hashable] = Counter()
        total = 0.0
        for sample in rows:
            counts[sample.values[outcome]] += sample.weight
            total += sample.weight
        return _freeze_distribution(
            {value: counts[value] / total for value in self.dataset.domain(outcome)}
        )

    def estimate_do_effect(
        self,
        treatment: str,
        outcome: str,
        treatment_value: Hashable,
        *,
        outcome_value: Hashable | None = None,
        reference_value: Hashable | None = None,
        minimum_effective_sample_size: float = 1.0,
    ) -> EffectEstimate:
        report = self.identifiability_report(
            treatment,
            outcome,
            treatment_value,
            reference_value=reference_value,
            minimum_effective_sample_size=minimum_effective_sample_size,
        )
        report.require_identifiable()
        if report.method == "direct_intervention":
            distribution = self._direct_distribution(
                self._direct_rows(treatment, outcome, treatment_value), outcome
            )
            reference_distribution = (
                self._direct_distribution(
                    self._direct_rows(treatment, outcome, reference_value), outcome
                )
                if reference_value is not None
                else None
            )
        else:
            distribution, _ = self._adjusted_distribution(
                treatment,
                outcome,
                treatment_value,
                report.adjustment_set,
            )
            reference_distribution = (
                self._adjusted_distribution(
                    treatment,
                    outcome,
                    reference_value,
                    report.adjustment_set,
                )[0]
                if reference_value is not None
                else None
            )
        contrast = None
        if outcome_value is not None and reference_distribution is not None:
            contrast = distribution.get(outcome_value, 0.0) - reference_distribution.get(
                outcome_value, 0.0
            )
        return EffectEstimate(
            treatment=treatment,
            outcome=outcome,
            treatment_value=treatment_value,
            distribution=distribution,
            report=report,
            outcome_value=outcome_value,
            reference_value=reference_value,
            reference_distribution=reference_distribution,
            contrast=contrast,
        )

    estimate_do = estimate_do_effect
    estimate_effect = estimate_do_effect

    def _counterfactual_evaluation(
        self,
        factual: Mapping[str, Hashable],
        intervention: Mapping[str, Hashable],
        outcome: str,
        assumptions: IdentificationAssumptions,
    ) -> tuple[IdentifiabilityReport, Mapping[str, Hashable] | None]:
        factual_values = _freeze_assignment(factual, "factual")
        intervention_values = _freeze_assignment(intervention, "intervention")
        outcome = _validate_variable(outcome, "outcome")
        query = f"{outcome}_{{{_assignment_label(intervention_values)}}}"
        missing = [item for item in self.dataset.variables if item not in factual_values]
        reasons: list[str] = []
        if missing:
            reasons.append(f"The factual world is missing observed variables {missing!r}.")
        unknown = set(factual_values) - set(self.dataset.variables)
        unknown.update(set(intervention_values) - set(self.dataset.variables))
        if unknown:
            reasons.append(f"The query contains unknown variables {sorted(unknown)!r}.")
        if not intervention_values:
            reasons.append("A counterfactual query requires a non-empty intervention.")
        if outcome not in self.dataset.variables:
            reasons.append(f"Outcome {outcome!r} is not an observed variable.")
        graph = self.version_space.consensus_graph
        if graph is None:
            reasons.append(
                "Plausible DAGs do not agree on one structural graph for abduction."
            )
        required_assumptions = (
            (assumptions.causal_sufficiency, "causal sufficiency"),
            (assumptions.graph_is_correct, "a correct structural graph"),
            (assumptions.stable_mechanisms, "stable modular mechanisms"),
            (assumptions.consistency, "consistency"),
            (assumptions.no_interference, "no interference"),
            (assumptions.deterministic_mechanisms, "deterministic mechanisms"),
        )
        missing_assumptions = [label for enabled, label in required_assumptions if not enabled]
        if missing_assumptions:
            reasons.append(
                "Counterfactuals require " + ", ".join(missing_assumptions) + "."
            )
        if reasons or graph is None:
            return IdentifiabilityReport(query, False, tuple(reasons)), None

        world = dict(factual_values)
        affected = set(intervention_values)
        for target in intervention_values:
            affected.update(graph.descendants(target))
        mechanisms: dict[
            str, dict[tuple[Hashable, ...], Hashable]
        ] = defaultdict(dict)
        for node in affected - set(intervention_values):
            parents = graph.parents(node)
            for sample in self.dataset.samples:
                if node in sample.intervention or not all(
                    item in sample.values for item in (node, *parents)
                ):
                    continue
                context = tuple(sample.values[parent] for parent in parents)
                observed = sample.values[node]
                previous = mechanisms[node].get(context, observed)
                if previous != observed:
                    return (
                        IdentifiabilityReport(
                            query,
                            False,
                            (
                                f"The observed mechanism for {node} is not deterministic "
                                f"given parents {parents!r}.",
                            ),
                        ),
                        None,
                    )
                mechanisms[node][context] = observed
        world.update(intervention_values)
        for node in graph.topological_order():
            if node not in affected or node in intervention_values:
                continue
            parents = graph.parents(node)
            context = tuple(world[parent] for parent in parents)
            if context not in mechanisms[node]:
                return (
                    IdentifiabilityReport(
                        query,
                        False,
                        (
                            f"The intervention creates an unsupported parent context "
                            f"{context!r} for {node}; positivity fails.",
                        ),
                    ),
                    None,
                )
            world[node] = mechanisms[node][context]
        report = IdentifiabilityReport(
            query=query,
            identifiable=True,
            reasons=(
                "One plausible structural graph and deterministic supported mechanisms "
                "uniquely determine the intervened world.",
            ),
            method="deterministic_structural_counterfactual",
            assumptions=assumptions.labels(),
            effective_sample_size=sum(sample.weight for sample in self.dataset.samples),
        )
        return report, MappingProxyType(world)

    def counterfactual_report(
        self,
        factual: Mapping[str, Hashable],
        intervention: Mapping[str, Hashable],
        outcome: str,
        *,
        assumptions: IdentificationAssumptions | None = None,
    ) -> IdentifiabilityReport:
        report, _ = self._counterfactual_evaluation(
            factual,
            intervention,
            outcome,
            assumptions or self.assumptions,
        )
        return report

    def counterfactual(
        self,
        factual: Mapping[str, Hashable],
        intervention: Mapping[str, Hashable],
        outcome: str,
        *,
        assumptions: IdentificationAssumptions | None = None,
    ) -> CounterfactualEstimate:
        report, world = self._counterfactual_evaluation(
            factual,
            intervention,
            outcome,
            assumptions or self.assumptions,
        )
        report.require_identifiable()
        assert world is not None
        return CounterfactualEstimate(
            query=report.query,
            outcome=outcome,
            value=world[outcome],
            factual=_freeze_assignment(factual, "factual"),
            intervention=_freeze_assignment(intervention, "intervention"),
            counterfactual_world=world,
            report=report,
        )

    query_counterfactual = counterfactual


# Readable aliases for callers that prefer more domain-specific sample names.
DiscreteSample = CausalSample
ObservationalSample = CausalSample
InterventionalSample = CausalSample
CandidateDAG = DAG


__all__ = [
    "CandidateDAG",
    "CausalDataset",
    "CausalIdentifier",
    "CausalSample",
    "ConfoundingSuspicion",
    "CounterfactualEstimate",
    "DAG",
    "DAGScore",
    "DAGVersionSpace",
    "DiscreteSample",
    "EffectEstimate",
    "EnvironmentInvariance",
    "IdentifiabilityReport",
    "IdentificationAssumptions",
    "IdentificationStatus",
    "InterventionalSample",
    "InvariantMechanism",
    "NotIdentifiableError",
    "ObservationalSample",
    "conditional_independence_score",
    "conditional_mutual_information",
    "dag_conditional_independence_score",
    "enumerate_dags",
    "environment_invariance",
    "environment_invariance_score",
    "fit_version_space",
    "hidden_confounder_suspicion",
    "interventional_sample",
    "learn_invariant_mechanism",
    "observational_sample",
    "score_candidate_dags",
    "score_dag",
]
