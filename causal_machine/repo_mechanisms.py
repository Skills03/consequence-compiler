"""Name-independent repository mechanisms for :mod:`software_world`.

The module deliberately separates structural roles from concrete bindings.
Role graphs contain only observable topology and dependency contracts; paths,
symbol names, and test names live in a binding table that is excluded from
structural serialization and fingerprints.  Transfer maps an observed effect
to target roles.  It never stores, synthesizes, or applies patch text.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Any, Literal

from .software_world import (
    BranchComparison,
    CandidatePatch,
    CommandOutcome,
    FileDelta,
    PatchOutcome,
    PythonImport,
    RepositoryObservation,
)


__all__ = [
    "AmbiguousTransferError",
    "ApplicabilityMapping",
    "DependencyMismatch",
    "DependencyMismatchError",
    "DependencyRequirement",
    "FailureTransition",
    "GoldPatchRejectedError",
    "InapplicableTransferError",
    "MappedMechanismEffect",
    "MechanismEffect",
    "MechanismTransfer",
    "MechanismTransferError",
    "RepositoryMechanism",
    "RepositoryMechanismMatcher",
    "RepositoryMechanismOntology",
    "RepositoryRoleGraph",
    "RoleBinding",
    "RoleEdge",
    "RoleGraph",
    "RoleMapping",
    "RoleNode",
    "SoftwareRepositoryOntology",
    "StructuralMechanism",
    "TransferConfig",
    "TransferPlan",
    "build_role_graph",
    "induce_mechanism",
    "match_mechanism",
    "match_role_graphs",
    "match_structures",
    "normalize_repository",
    "transfer_mechanism",
]


NodeKind = Literal[
    "file",
    "symbol",
    "import",
    "dependency",
    "test",
    "failure",
    "effect",
]
EffectStatus = Literal["added", "deleted", "modified", "rejected", "no_change"]

_WL_ROUNDS = 16
_EXCEPTION_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure))\b"
)
_BUILTIN_ERROR_CATEGORIES = {
    "AssertionError": "assertion",
    "AttributeError": "attribute",
    "FileNotFoundError": "missing_file",
    "ImportError": "import",
    "IndexError": "index",
    "KeyError": "key",
    "ModuleNotFoundError": "import",
    "NameError": "name",
    "NotImplementedError": "not_implemented",
    "OSError": "operating_system",
    "PermissionError": "permission",
    "RuntimeError": "runtime",
    "StopIteration": "iteration",
    "SyntaxError": "syntax",
    "TimeoutError": "timeout",
    "TypeError": "type",
    "UnicodeError": "unicode",
    "ValueError": "value",
    "ZeroDivisionError": "division",
}


def _probability(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return number


def _hash_payload(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _attributes(**values: object) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, str(value)) for key, value in values.items()))


def _attribute_dict(values: Sequence[tuple[str, str]]) -> dict[str, str]:
    return dict(values)


class MechanismTransferError(RuntimeError):
    """Base class for a refused structural transfer."""


class GoldPatchRejectedError(TypeError):
    """Raised when raw patch content is offered as mechanism evidence."""


class InapplicableTransferError(MechanismTransferError):
    """Raised when required structural roles cannot be mapped confidently."""

    def __init__(self, mapping: ApplicabilityMapping) -> None:
        self.mapping = mapping
        reason = "; ".join(mapping.reasons) or "mechanism is not applicable"
        super().__init__(reason)


class DependencyMismatchError(InapplicableTransferError):
    """Raised before transfer when dependency contracts differ."""


class AmbiguousTransferError(InapplicableTransferError):
    """Raised when an effect-bearing role has no unique target."""


@dataclass(frozen=True, order=True)
class DependencyRequirement:
    """One externally supplied import endpoint required by a repository."""

    module: str
    member: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.module, str) or not self.module.strip():
            raise ValueError("dependency module cannot be empty")
        if self.member is not None:
            if not isinstance(self.member, str) or not self.member.strip():
                raise ValueError("dependency member must be non-empty or None")

    @property
    def identity(self) -> str:
        if self.member is None:
            return self.module
        return f"{self.module}:{self.member}"

    def to_dict(self) -> dict[str, str | None]:
        return {"module": self.module, "member": self.member}


@dataclass(frozen=True, order=True)
class RoleNode:
    """A canonical structural role with no concrete repository identifier."""

    role_id: str
    kind: NodeKind
    structural_role: str
    attributes: tuple[tuple[str, str], ...]

    @property
    def attribute_map(self) -> dict[str, str]:
        return _attribute_dict(self.attributes)


@dataclass(frozen=True, order=True)
class RoleEdge:
    source: str
    relation: str
    target: str


@dataclass(frozen=True, order=True)
class RoleBinding:
    """Concrete evidence kept outside the canonical structural graph."""

    role_id: str
    reference: str
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def metadata_map(self) -> dict[str, str]:
        return _attribute_dict(self.metadata)


@dataclass(frozen=True)
class RoleGraph:
    """Canonical repository role graph and its separately held bindings."""

    nodes: tuple[RoleNode, ...]
    edges: tuple[RoleEdge, ...]
    dependencies: tuple[DependencyRequirement, ...]
    fingerprint: str
    bindings: tuple[RoleBinding, ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        role_ids = [node.role_id for node in self.nodes]
        if len(role_ids) != len(set(role_ids)):
            raise ValueError("role graph node identifiers must be unique")
        known = set(role_ids)
        if any(edge.source not in known or edge.target not in known for edge in self.edges):
            raise ValueError("role graph edges must reference known nodes")
        if any(binding.role_id not in known for binding in self.bindings):
            raise ValueError("role bindings must reference known nodes")

    @property
    def structural_fingerprint(self) -> str:
        return self.fingerprint

    @property
    def node_map(self) -> dict[str, RoleNode]:
        return {node.role_id: node for node in self.nodes}

    @property
    def node_kinds(self) -> frozenset[str]:
        return frozenset(node.kind for node in self.nodes)

    def nodes_of_kind(self, kind: str) -> tuple[RoleNode, ...]:
        return tuple(node for node in self.nodes if node.kind == kind)

    def bindings_for(self, role_id: str) -> tuple[RoleBinding, ...]:
        return tuple(binding for binding in self.bindings if binding.role_id == role_id)

    def references_for(self, role_id: str) -> tuple[str, ...]:
        return tuple(binding.reference for binding in self.bindings_for(role_id))

    def roles_for_reference(
        self,
        reference: str,
        *,
        kind: str | None = None,
    ) -> tuple[str, ...]:
        node_map = self.node_map
        return tuple(
            binding.role_id
            for binding in self.bindings
            if binding.reference == reference
            and (kind is None or node_map[binding.role_id].kind == kind)
        )

    def structural_dict(self) -> dict[str, object]:
        """Serialize structural content without paths or repository-local names."""

        return {
            "schema_version": 1,
            "nodes": [
                {
                    "role_id": node.role_id,
                    "kind": node.kind,
                    "structural_role": node.structural_role,
                    "attributes": dict(node.attributes),
                }
                for node in self.nodes
            ],
            "edges": [
                {
                    "source": edge.source,
                    "relation": edge.relation,
                    "target": edge.target,
                }
                for edge in self.edges
            ],
            "dependencies": [item.to_dict() for item in self.dependencies],
            "fingerprint": self.fingerprint,
        }

    def to_dict(self, *, include_bindings: bool = False) -> dict[str, object]:
        value = self.structural_dict()
        if include_bindings:
            value["bindings"] = [
                {
                    "role_id": binding.role_id,
                    "reference": binding.reference,
                    "metadata": dict(binding.metadata),
                }
                for binding in self.bindings
            ]
        return value


@dataclass(frozen=True)
class TransferConfig:
    """Conservative thresholds for role applicability and transfer."""

    minimum_node_confidence: float = 0.62
    minimum_confidence: float = 0.75
    ambiguity_margin: float = 0.03
    require_exact_dependencies: bool = True
    reject_effect_ambiguity: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "minimum_node_confidence",
            _probability("minimum_node_confidence", self.minimum_node_confidence),
        )
        object.__setattr__(
            self,
            "minimum_confidence",
            _probability("minimum_confidence", self.minimum_confidence),
        )
        object.__setattr__(
            self,
            "ambiguity_margin",
            _probability("ambiguity_margin", self.ambiguity_margin),
        )


@dataclass(frozen=True, order=True)
class RoleMapping:
    source_role: str
    target_role: str
    kind: str
    confidence: float
    ambiguous: bool
    candidate_target_roles: tuple[str, ...]
    source_references: tuple[str, ...] = field(default=(), compare=False)
    target_references: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class DependencyMismatch:
    missing: tuple[DependencyRequirement, ...] = ()
    unexpected: tuple[DependencyRequirement, ...] = ()

    @property
    def compatible(self) -> bool:
        return not self.missing and not self.unexpected

    @property
    def identities(self) -> tuple[str, ...]:
        return tuple(
            [f"missing:{item.identity}" for item in self.missing]
            + [f"unexpected:{item.identity}" for item in self.unexpected]
        )


@dataclass(frozen=True)
class ApplicabilityMapping:
    source_fingerprint: str
    target_fingerprint: str
    mappings: tuple[RoleMapping, ...]
    unmapped_source_roles: tuple[str, ...]
    dependency_mismatch: DependencyMismatch
    confidence: float
    applicable: bool
    reasons: tuple[str, ...] = ()

    @property
    def ambiguities(self) -> tuple[RoleMapping, ...]:
        return tuple(mapping for mapping in self.mappings if mapping.ambiguous)

    @property
    def dependency_mismatches(self) -> tuple[str, ...]:
        return self.dependency_mismatch.identities

    def mapping_for(self, source_role: str) -> RoleMapping | None:
        return next(
            (mapping for mapping in self.mappings if mapping.source_role == source_role),
            None,
        )

    def target_for(self, source_role: str) -> str | None:
        mapping = self.mapping_for(source_role)
        return mapping.target_role if mapping is not None else None

    def require_applicable(self) -> ApplicabilityMapping:
        if self.dependency_mismatch.identities:
            raise DependencyMismatchError(self)
        if not self.applicable:
            raise InapplicableTransferError(self)
        return self

    def to_dict(self, *, include_bindings: bool = False) -> dict[str, object]:
        mappings: list[dict[str, object]] = []
        for item in self.mappings:
            value: dict[str, object] = {
                "source_role": item.source_role,
                "target_role": item.target_role,
                "kind": item.kind,
                "confidence": item.confidence,
                "ambiguous": item.ambiguous,
                "candidate_target_roles": list(item.candidate_target_roles),
            }
            if include_bindings:
                value["source_references"] = list(item.source_references)
                value["target_references"] = list(item.target_references)
            mappings.append(value)
        return {
            "source_fingerprint": self.source_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "mappings": mappings,
            "unmapped_source_roles": list(self.unmapped_source_roles),
            "dependency_mismatch": {
                "missing": [item.to_dict() for item in self.dependency_mismatch.missing],
                "unexpected": [
                    item.to_dict() for item in self.dependency_mismatch.unexpected
                ],
            },
            "confidence": self.confidence,
            "applicable": self.applicable,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, order=True)
class MechanismEffect:
    """Observed structural change, without implementation or patch content."""

    status: Literal["added", "deleted", "modified"]
    structural_role: str
    source_role: str | None
    attributes: tuple[tuple[str, str], ...]


@dataclass(frozen=True, order=True)
class FailureTransition:
    runner: str
    classification: Literal["resolved", "persisted", "regressed"]
    failure_categories: tuple[str, ...]


@dataclass(frozen=True)
class StructuralMechanism:
    """A mechanism induced only from pre/post observations and outcomes."""

    source_graph: RoleGraph = field(repr=False, compare=False)
    required_roles: tuple[str, ...]
    effects: tuple[MechanismEffect, ...]
    failure_transitions: tuple[FailureTransition, ...]
    dependencies: tuple[DependencyRequirement, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        known = set(self.source_graph.node_map)
        if any(role not in known for role in self.required_roles):
            raise ValueError("mechanism required roles must belong to its source graph")
        if any(
            effect.source_role is not None and effect.source_role not in known
            for effect in self.effects
        ):
            raise ValueError("mechanism effects must reference source graph roles")
        payload = {
            "source_graph": self.source_graph.fingerprint,
            "required_role_signatures": sorted(
                self.source_graph.node_map[role].structural_role
                for role in self.required_roles
            ),
            "effects": [
                {
                    "status": effect.status,
                    "structural_role": effect.structural_role,
                    "attributes": list(effect.attributes),
                }
                for effect in self.effects
            ],
            "failure_transitions": [
                {
                    "runner": item.runner,
                    "classification": item.classification,
                    "failure_categories": list(item.failure_categories),
                }
                for item in self.failure_transitions
            ],
            "dependencies": [item.to_dict() for item in self.dependencies],
        }
        object.__setattr__(self, "fingerprint", _hash_payload(payload))

    @property
    def contains_gold_patch(self) -> bool:
        return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "source_graph": self.source_graph.structural_dict(),
            "required_roles": list(self.required_roles),
            "effects": [
                {
                    "status": effect.status,
                    "structural_role": effect.structural_role,
                    "source_role": effect.source_role,
                    "attributes": dict(effect.attributes),
                }
                for effect in self.effects
            ],
            "failure_transitions": [
                {
                    "runner": item.runner,
                    "classification": item.classification,
                    "failure_categories": list(item.failure_categories),
                }
                for item in self.failure_transitions
            ],
            "dependencies": [item.to_dict() for item in self.dependencies],
            "fingerprint": self.fingerprint,
            "contains_gold_patch": False,
        }


@dataclass(frozen=True, order=True)
class MappedMechanismEffect:
    status: Literal["added", "deleted", "modified"]
    source_role: str | None
    target_role: str | None
    structural_role: str
    confidence: float
    ambiguous: bool
    target_references: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class MechanismTransfer:
    """Applicability result and mapped effects; never an executable patch."""

    mechanism_fingerprint: str
    target_fingerprint: str
    applicability: ApplicabilityMapping
    effects: tuple[MappedMechanismEffect, ...]

    @property
    def contains_gold_patch(self) -> bool:
        return False

    def to_dict(self, *, include_bindings: bool = False) -> dict[str, object]:
        effects: list[dict[str, object]] = []
        for effect in self.effects:
            value: dict[str, object] = {
                "status": effect.status,
                "source_role": effect.source_role,
                "target_role": effect.target_role,
                "structural_role": effect.structural_role,
                "confidence": effect.confidence,
                "ambiguous": effect.ambiguous,
            }
            if include_bindings:
                value["target_references"] = list(effect.target_references)
            effects.append(value)
        return {
            "mechanism_fingerprint": self.mechanism_fingerprint,
            "target_fingerprint": self.target_fingerprint,
            "applicability": self.applicability.to_dict(
                include_bindings=include_bindings
            ),
            "effects": effects,
            "contains_gold_patch": False,
        }


@dataclass(frozen=True)
class _RawNode:
    key: str
    kind: NodeKind
    attributes: tuple[tuple[str, str], ...]
    reference: str
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, order=True)
class _RawEdge:
    source: str
    relation: str
    target: str


@dataclass(frozen=True, order=True)
class _EffectEvidence:
    path: str | None
    status: EffectStatus
    origin: str


def _module_name(path: str) -> str | None:
    normalized = path.replace("\\", "/")
    if not normalized.endswith(".py"):
        return None
    parts = normalized[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else None


def _internal_module_map(observation: RepositoryObservation) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in observation.files:
        module = _module_name(item.path)
        if module:
            result[module] = item.path
    return result


def _resolve_internal_import(
    item: PythonImport,
    *,
    module_map: Mapping[str, str],
) -> tuple[str | None, str | None]:
    importer_module = _module_name(item.path) or ""
    importer_parts = importer_module.split(".") if importer_module else []
    if item.path.replace("\\", "/").endswith("/__init__.py"):
        package_parts = importer_parts
    else:
        package_parts = importer_parts[:-1]

    if item.level:
        keep = max(0, len(package_parts) - (item.level - 1))
        module_parts = package_parts[:keep]
        if item.module:
            module_parts.extend(item.module.split("."))
        module = ".".join(module_parts)
    else:
        module = item.module

    if module in module_map:
        return module_map[module], item.name
    if item.name:
        submodule = f"{module}.{item.name}" if module else item.name
        if submodule in module_map:
            return module_map[submodule], None
    return None, None


def _dependency_for_import(item: PythonImport) -> DependencyRequirement:
    module = item.module or item.name or "<unknown>"
    member = item.name if item.module else None
    return DependencyRequirement(module=module, member=member)


def _command_role(outcome: CommandOutcome) -> str:
    tokens = [PurePosixPath(token.replace("\\", "/")).name.casefold() for token in outcome.command]
    for runner in ("pytest", "py.test", "unittest", "tox", "nox"):
        if runner in tokens:
            return "pytest" if runner == "py.test" else runner
    if any(token in {"python", "python3", "py", "python.exe"} for token in tokens):
        return "python"
    if not tokens:
        return "unknown"
    executable = tokens[0]
    if executable.endswith(".exe"):
        executable = executable[:-4]
    return executable if re.fullmatch(r"[a-z0-9_.-]+", executable) else "command"


def _failure_categories(outcome: CommandOutcome) -> tuple[str, ...]:
    if outcome.timed_out:
        return ("timeout",)
    found: set[str] = set()
    for match in _EXCEPTION_RE.finditer(outcome.combined_output):
        name = match.group(1).rsplit(".", 1)[-1]
        found.add(_BUILTIN_ERROR_CATEGORIES.get(name, "custom_error"))
    if not found:
        runner = _command_role(outcome)
        if runner in {"pytest", "unittest", "tox", "nox"}:
            found.add("test_failure")
        else:
            found.add("command_failure")
    return tuple(sorted(found))


def _parse_failure_category(message: str) -> str:
    folded = message.casefold()
    if "syntax" in folded or "invalid syntax" in folded:
        return "syntax"
    if "unicode" in folded or "encoding" in folded:
        return "unicode"
    return "parse"


def _snapshot_deltas(
    before: RepositoryObservation,
    after: RepositoryObservation,
) -> tuple[FileDelta, ...]:
    before_files = before.file_map()
    after_files = after.file_map()
    deltas: list[FileDelta] = []
    for path in sorted(before_files.keys() | after_files.keys()):
        prior = before_files.get(path)
        current = after_files.get(path)
        if prior is None and current is not None:
            deltas.append(FileDelta(path, "added", None, current.sha256))
        elif prior is not None and current is None:
            deltas.append(FileDelta(path, "deleted", prior.sha256, None))
        elif prior is not None and current is not None and prior.sha256 != current.sha256:
            deltas.append(FileDelta(path, "modified", prior.sha256, current.sha256))
    return tuple(deltas)


def _patch_items(value: Iterable[object] | object) -> tuple[object, ...]:
    if isinstance(value, (FileDelta, PatchOutcome, BranchComparison, CandidatePatch)):
        return (value,)
    if value is None:
        return ()
    try:
        return tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError("patch effects must be observable outcomes or file deltas") from exc


def _effect_evidence(
    patch_effects: Iterable[object] | object,
    *,
    previous: RepositoryObservation | None = None,
    current: RepositoryObservation | None = None,
) -> tuple[_EffectEvidence, ...]:
    effects: list[_EffectEvidence] = []
    if previous is not None and current is not None:
        effects.extend(
            _EffectEvidence(item.path, item.status, "snapshot")
            for item in _snapshot_deltas(previous, current)
        )
    for item in _patch_items(patch_effects):
        if isinstance(item, CandidatePatch):
            raise GoldPatchRejectedError(
                "raw CandidatePatch content is not mechanism evidence; use observed effects"
            )
        if isinstance(item, FileDelta):
            effects.append(_EffectEvidence(item.path, item.status, "patch"))
        elif isinstance(item, PatchOutcome):
            effects.extend(
                _EffectEvidence(delta.path, delta.status, "patch")
                for delta in item.changed_files
            )
            if not item.changed_files:
                status: EffectStatus = "no_change" if item.applied else "rejected"
                effects.append(_EffectEvidence(None, status, "patch"))
        elif isinstance(item, BranchComparison):
            effects.extend(
                _EffectEvidence(delta.path, delta.status, "comparison")
                for delta in item.file_deltas
            )
        else:
            raise TypeError(
                "patch effects must contain FileDelta, PatchOutcome, or BranchComparison"
            )
    return tuple(sorted(set(effects)))


class _RoleGraphBuilder:
    def __init__(
        self,
        observation: RepositoryObservation,
        effects: Sequence[_EffectEvidence],
    ) -> None:
        self.observation = observation
        self.effects = tuple(effects)
        self.nodes: dict[str, _RawNode] = {}
        self.edges: set[_RawEdge] = set()
        self.dependencies: set[DependencyRequirement] = set()
        self.file_keys: dict[str, str] = {}
        self.symbol_keys: dict[tuple[str, str], str] = {}
        self.test_keys: dict[tuple[str, str], str] = {}

    def _add_node(
        self,
        key: str,
        kind: NodeKind,
        attributes: tuple[tuple[str, str], ...],
        reference: str,
        metadata: tuple[tuple[str, str], ...] = (),
    ) -> str:
        if key in self.nodes:
            raise ValueError(f"duplicate raw role key: {key}")
        self.nodes[key] = _RawNode(key, kind, attributes, reference, metadata)
        return key

    def _add_edge(self, source: str, relation: str, target: str) -> None:
        if source in self.nodes and target in self.nodes:
            self.edges.add(_RawEdge(source, relation, target))

    def _add_files(self) -> None:
        test_paths = {item.path for item in self.observation.tests}
        parse_paths = {item.path for item in self.observation.parse_issues}
        for index, item in enumerate(self.observation.files):
            path = item.path.replace("\\", "/")
            suffix = PurePosixPath(path).suffix.casefold() or "<none>"
            if path.endswith("/__init__.py") or path == "__init__.py":
                purpose = "package_marker"
            elif path in test_paths:
                purpose = "test_source"
            elif suffix == ".py":
                purpose = "python_source"
            else:
                purpose = "resource"
            key = f"file:{index}"
            self.file_keys[item.path] = key
            self._add_node(
                key,
                "file",
                _attributes(
                    entry_kind=item.kind,
                    extension=suffix,
                    parse_state="invalid" if item.path in parse_paths else "valid",
                    purpose=purpose,
                ),
                item.path,
                _attributes(path=item.path),
            )

    def _add_symbols(self) -> None:
        symbols_by_path: dict[str, list[tuple[object, str]]] = defaultdict(list)
        tests = {(item.path, item.qualified_name) for item in self.observation.tests}
        for index, item in enumerate(self.observation.python_symbols):
            key = f"symbol:{index}"
            self.symbol_keys[(item.path, item.qualified_name)] = key
            self._add_node(
                key,
                "symbol",
                _attributes(
                    implementation="test" if (item.path, item.qualified_name) in tests else "code",
                    kind=item.kind,
                ),
                f"{item.path}::{item.qualified_name}",
                _attributes(
                    path=item.path,
                    qualified_name=item.qualified_name,
                    line=item.line,
                ),
            )
            file_key = self.file_keys.get(item.path)
            if file_key:
                self._add_edge(file_key, "defines", key)
            symbols_by_path[item.path].append((item, key))

        for entries in symbols_by_path.values():
            for child, child_key in entries:
                parents = [
                    (parent, parent_key)
                    for parent, parent_key in entries
                    if parent_key != child_key
                    and parent.line <= child.line
                    and parent.end_line >= child.end_line
                    and (parent.line < child.line or parent.end_line > child.end_line)
                ]
                if parents:
                    parent, parent_key = min(
                        parents,
                        key=lambda pair: (
                            pair[0].end_line - pair[0].line,
                            -pair[0].line,
                        ),
                    )
                    del parent
                    self._add_edge(parent_key, "contains", child_key)

    def _add_tests(self) -> None:
        for index, item in enumerate(self.observation.tests):
            key = f"test:{index}"
            self.test_keys[(item.path, item.qualified_name)] = key
            self._add_node(
                key,
                "test",
                _attributes(framework=item.framework),
                f"{item.path}::{item.qualified_name}",
                _attributes(
                    path=item.path,
                    qualified_name=item.qualified_name,
                    line=item.line,
                ),
            )
            file_key = self.file_keys.get(item.path)
            if file_key:
                self._add_edge(file_key, "declares_test", key)
            symbol_key = self.symbol_keys.get((item.path, item.qualified_name))
            if symbol_key:
                self._add_edge(key, "implemented_by", symbol_key)

    def _add_imports(self) -> None:
        module_map = _internal_module_map(self.observation)
        internal_roots = {module.split(".", 1)[0] for module in module_map}
        tests_by_path: dict[str, list[str]] = defaultdict(list)
        for (path, _), key in self.test_keys.items():
            tests_by_path[path].append(key)

        for index, item in enumerate(self.observation.python_imports):
            target_path, selected_name = _resolve_internal_import(
                item,
                module_map=module_map,
            )
            style = "member" if item.name is not None else "module"
            unresolved_internal = bool(
                item.level
                or (item.module and item.module.split(".", 1)[0] in internal_roots)
            )
            if target_path is not None:
                scope = "internal"
            elif unresolved_internal:
                scope = "internal_unresolved"
            else:
                scope = "external"

            key = f"import:{index}"
            attrs: dict[str, object] = {
                "relative": bool(item.level),
                "scope": scope,
                "style": style,
            }
            dependency: DependencyRequirement | None = None
            if scope == "external":
                dependency = _dependency_for_import(item)
                attrs["requirement"] = dependency.identity
            self._add_node(
                key,
                "import",
                _attributes(**attrs),
                f"{item.path}:import:{item.line}:{index}",
                _attributes(path=item.path, line=item.line),
            )
            importer = self.file_keys.get(item.path)
            if importer:
                self._add_edge(importer, "declares_import", key)

            target_key = self.file_keys.get(target_path or "")
            selected_key: str | None = None
            if target_path is not None and item.name is not None:
                selected_key = self.symbol_keys.get((target_path, item.name))
                if selected_key is None:
                    selected_key = next(
                        (
                            symbol_key
                            for (path, qualified_name), symbol_key in self.symbol_keys.items()
                            if path == target_path
                            and qualified_name.rsplit(".", 1)[-1] == item.name
                        ),
                        None,
                    )
            if target_key:
                self._add_edge(key, "imports_file", target_key)
            if selected_key and selected_name is not None:
                self._add_edge(key, "imports_symbol", selected_key)

            exercise_target = selected_key or target_key
            if exercise_target:
                for test_key in tests_by_path.get(item.path, ()):
                    self._add_edge(test_key, "exercises", exercise_target)

            if dependency is not None:
                self.dependencies.add(dependency)
                dependency_key = f"dependency:{_hash_payload(dependency.identity)[:20]}"
                if dependency_key not in self.nodes:
                    self._add_node(
                        dependency_key,
                        "dependency",
                        _attributes(requirement=dependency.identity),
                        dependency.identity,
                    )
                self._add_edge(key, "requires", dependency_key)

    def _matching_tests(self, outcome: CommandOutcome) -> tuple[str, ...]:
        output = outcome.combined_output.replace("\\", "/")
        matches: list[str] = []
        for item in self.observation.tests:
            test_name = item.qualified_name.rsplit(".", 1)[-1]
            if (
                item.path.replace("\\", "/") in output
                or item.qualified_name in output
                or test_name in output
            ):
                key = self.test_keys.get((item.path, item.qualified_name))
                if key:
                    matches.append(key)
        if not matches and len(self.test_keys) == 1:
            matches.extend(self.test_keys.values())
        return tuple(sorted(set(matches)))

    def _add_failures(self) -> dict[int, str]:
        command_failures: dict[int, str] = {}
        for index, issue in enumerate(self.observation.parse_issues):
            key = f"failure:parse:{index}"
            self._add_node(
                key,
                "failure",
                _attributes(
                    category=_parse_failure_category(issue.message),
                    source="parse",
                ),
                f"{issue.path}:parse:{index}",
                _attributes(path=issue.path),
            )
            file_key = self.file_keys.get(issue.path)
            if file_key:
                self._add_edge(file_key, "has_failure", key)

        for index, outcome in enumerate(self.observation.command_outcomes):
            if outcome.passed:
                continue
            key = f"failure:command:{index}"
            command_failures[index] = key
            self._add_node(
                key,
                "failure",
                _attributes(
                    categories="|".join(_failure_categories(outcome)),
                    runner=_command_role(outcome),
                    source="command",
                    status="timeout" if outcome.timed_out else "nonzero",
                ),
                f"command_failure:{index}",
                _attributes(branch=outcome.branch),
            )
            for test_key in self._matching_tests(outcome):
                self._add_edge(key, "fails_test", test_key)
        return command_failures

    def _add_effect_node(
        self,
        evidence: _EffectEvidence,
        index: int,
        *,
        producer: str | None = None,
    ) -> None:
        key = f"effect:{index}"
        self._add_node(
            key,
            "effect",
            _attributes(origin=evidence.origin, status=evidence.status),
            (
                f"{evidence.path}:effect:{evidence.status}"
                if evidence.path is not None
                else f"effect:{evidence.status}:{index}"
            ),
            _attributes(path=evidence.path or ""),
        )
        file_key = self.file_keys.get(evidence.path or "")
        if file_key:
            self._add_edge(key, "changes", file_key)
        if producer:
            self._add_edge(producer, "produces", key)

    def _add_effects(self, command_failures: Mapping[int, str]) -> None:
        all_effects = list(self.effects)
        producers: list[str | None] = [None] * len(all_effects)
        for index, outcome in enumerate(self.observation.command_outcomes):
            for delta in outcome.changed_files:
                all_effects.append(_EffectEvidence(delta.path, delta.status, "command"))
                producers.append(command_failures.get(index))
        for index, (effect, producer) in enumerate(zip(all_effects, producers)):
            self._add_effect_node(effect, index, producer=producer)

    def build(self) -> RoleGraph:
        self._add_files()
        self._add_symbols()
        self._add_tests()
        self._add_imports()
        command_failures = self._add_failures()
        self._add_effects(command_failures)
        return _canonicalize_graph(
            self.nodes,
            self.edges,
            tuple(sorted(self.dependencies)),
        )


def _canonicalize_graph(
    raw_nodes: Mapping[str, _RawNode],
    raw_edges: Iterable[_RawEdge],
    dependencies: tuple[DependencyRequirement, ...],
) -> RoleGraph:
    edges = tuple(sorted(set(raw_edges)))
    incoming: dict[str, list[_RawEdge]] = defaultdict(list)
    outgoing: dict[str, list[_RawEdge]] = defaultdict(list)
    for edge in edges:
        incoming[edge.target].append(edge)
        outgoing[edge.source].append(edge)

    base = {
        key: _hash_payload({"kind": node.kind, "attributes": node.attributes})
        for key, node in raw_nodes.items()
    }
    colors = dict(base)
    for _ in range(_WL_ROUNDS):
        colors = {
            key: _hash_payload(
                {
                    "base": base[key],
                    "incoming": sorted(
                        (edge.relation, colors[edge.source])
                        for edge in incoming.get(key, ())
                    ),
                    "outgoing": sorted(
                        (edge.relation, colors[edge.target])
                        for edge in outgoing.get(key, ())
                    ),
                }
            )
            for key in sorted(raw_nodes)
        }

    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, node in raw_nodes.items():
        grouped[(node.kind, colors[key])].append(key)
    raw_to_role: dict[str, str] = {}
    for (kind, color), keys in sorted(grouped.items()):
        for ordinal, key in enumerate(sorted(keys)):
            raw_to_role[key] = f"{kind}:{color[:16]}:{ordinal:04d}"

    nodes = tuple(
        sorted(
            (
                RoleNode(
                    role_id=raw_to_role[key],
                    kind=node.kind,
                    structural_role=colors[key],
                    attributes=node.attributes,
                )
                for key, node in raw_nodes.items()
            ),
            key=lambda item: item.role_id,
        )
    )
    role_edges = tuple(
        sorted(
            RoleEdge(raw_to_role[edge.source], edge.relation, raw_to_role[edge.target])
            for edge in edges
        )
    )
    bindings = tuple(
        sorted(
            RoleBinding(
                role_id=raw_to_role[key],
                reference=node.reference,
                metadata=node.metadata,
            )
            for key, node in raw_nodes.items()
        )
    )
    role_lookup = {node.role_id: node for node in nodes}
    node_counts = Counter(
        (node.kind, node.structural_role, node.attributes) for node in nodes
    )
    edge_counts = Counter(
        (
            role_lookup[edge.source].structural_role,
            edge.relation,
            role_lookup[edge.target].structural_role,
        )
        for edge in role_edges
    )
    fingerprint = _hash_payload(
        {
            "nodes": [
                [kind, role, list(attributes), count]
                for (kind, role, attributes), count in sorted(node_counts.items())
            ],
            "edges": [
                [source, relation, target, count]
                for (source, relation, target), count in sorted(edge_counts.items())
            ],
            "dependencies": [item.to_dict() for item in dependencies],
        }
    )
    return RoleGraph(nodes, role_edges, dependencies, fingerprint, bindings)


def normalize_repository(
    observation: RepositoryObservation,
    *,
    previous: RepositoryObservation | None = None,
    patch_effects: Iterable[object] | object = (),
) -> RoleGraph:
    """Normalize one observation into a canonical structural role graph.

    ``previous`` and ``patch_effects`` add observable effect nodes.  Patch
    outcomes contribute only status and changed-file roles; labels, hashes,
    diff text, and diagnostics are intentionally discarded.
    """

    if not isinstance(observation, RepositoryObservation):
        raise TypeError("observation must be RepositoryObservation")
    if previous is not None and not isinstance(previous, RepositoryObservation):
        raise TypeError("previous must be RepositoryObservation or None")
    effects = _effect_evidence(
        patch_effects,
        previous=previous,
        current=observation,
    )
    return _RoleGraphBuilder(observation, effects).build()


build_role_graph = normalize_repository


def _counter_similarity(left: Counter[object], right: Counter[object]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 1.0
    intersection = sum(min(left[key], right[key]) for key in keys)
    union = sum(max(left[key], right[key]) for key in keys)
    return intersection / union if union else 1.0


def _node_profiles(graph: RoleGraph) -> dict[str, Counter[object]]:
    nodes = graph.node_map
    profiles: dict[str, Counter[object]] = {
        role_id: Counter() for role_id in nodes
    }
    for edge in graph.edges:
        source_neighbor = nodes[edge.target]
        target_neighbor = nodes[edge.source]
        profiles[edge.source][
            ("out", edge.relation, source_neighbor.kind, source_neighbor.attributes)
        ] += 1
        profiles[edge.target][
            ("in", edge.relation, target_neighbor.kind, target_neighbor.attributes)
        ] += 1
    return profiles


def _attribute_similarity(left: RoleNode, right: RoleNode) -> float:
    if left.kind != right.kind:
        return 0.0
    left_values = left.attribute_map
    right_values = right.attribute_map
    keys = set(left_values) | set(right_values)
    if not keys:
        return 1.0
    return sum(left_values.get(key) == right_values.get(key) for key in keys) / len(keys)


def _node_similarity(
    source: RoleNode,
    target: RoleNode,
    source_profile: Counter[object],
    target_profile: Counter[object],
) -> float:
    if source.kind != target.kind:
        return 0.0
    if source.kind == "dependency" and source.attributes != target.attributes:
        return 0.0
    attributes = _attribute_similarity(source, target)
    neighborhood = _counter_similarity(source_profile, target_profile)
    exact_role = float(source.structural_role == target.structural_role)
    return 0.50 * attributes + 0.35 * neighborhood + 0.15 * exact_role


def match_role_graphs(
    source: RoleGraph,
    target: RoleGraph,
    *,
    required_roles: Iterable[str] | None = None,
    config: TransferConfig | None = None,
) -> ApplicabilityMapping:
    """Find a conservative one-to-one structural applicability mapping."""

    if not isinstance(source, RoleGraph) or not isinstance(target, RoleGraph):
        raise TypeError("source and target must be RoleGraph instances")
    settings = config or TransferConfig()
    source_nodes = source.node_map
    target_nodes = target.node_map
    required = tuple(
        sorted(
            set(required_roles)
            if required_roles is not None
            else {
                node.role_id
                for node in source.nodes
                if node.kind != "effect"
            }
        )
    )
    unknown = set(required) - set(source_nodes)
    if unknown:
        raise ValueError(f"unknown required source roles: {sorted(unknown)!r}")

    source_profiles = _node_profiles(source)
    target_profiles = _node_profiles(target)
    scored: dict[str, list[tuple[float, str]]] = {}
    for source_role in required:
        source_node = source_nodes[source_role]
        candidates = [
            (
                _node_similarity(
                    source_node,
                    target_node,
                    source_profiles[source_role],
                    target_profiles[target_node.role_id],
                ),
                target_node.role_id,
            )
            for target_node in target.nodes
            if target_node.kind == source_node.kind
        ]
        scored[source_role] = sorted(
            (
                (score, target_role)
                for score, target_role in candidates
                if score >= settings.minimum_node_confidence
            ),
            key=lambda pair: (-pair[0], pair[1]),
        )

    assignment_order = sorted(
        required,
        key=lambda role: (
            len(scored[role]) or 10**9,
            -(scored[role][0][0] if scored[role] else 0.0),
            role,
        ),
    )
    used_targets: set[str] = set()
    mappings: list[RoleMapping] = []
    unmapped: list[str] = []
    for source_role in assignment_order:
        available = [
            pair for pair in scored[source_role] if pair[1] not in used_targets
        ]
        if not available:
            unmapped.append(source_role)
            continue
        score, target_role = available[0]
        top_score = scored[source_role][0][0]
        plausible = tuple(
            target
            for candidate_score, target in scored[source_role]
            if top_score - candidate_score <= settings.ambiguity_margin
        )
        ambiguous = len(plausible) > 1
        ambiguity_penalty = min(0.20, 0.05 * max(0, len(plausible) - 1))
        confidence = max(0.0, score * (1.0 - ambiguity_penalty))
        source_node = source_nodes[source_role]
        mappings.append(
            RoleMapping(
                source_role=source_role,
                target_role=target_role,
                kind=source_node.kind,
                confidence=confidence,
                ambiguous=ambiguous,
                candidate_target_roles=plausible or (target_role,),
                source_references=source.references_for(source_role),
                target_references=target.references_for(target_role),
            )
        )
        used_targets.add(target_role)

    source_dependencies = set(source.dependencies)
    target_dependencies = set(target.dependencies)
    missing = tuple(sorted(source_dependencies - target_dependencies))
    unexpected = (
        tuple(sorted(target_dependencies - source_dependencies))
        if settings.require_exact_dependencies
        else ()
    )
    dependency_mismatch = DependencyMismatch(missing, unexpected)
    coverage = len(mappings) / len(required) if required else 1.0
    average = (
        sum(mapping.confidence for mapping in mappings) / len(mappings)
        if mappings
        else float(not required)
    )
    confidence = max(0.0, min(1.0, average * coverage))
    reasons: list[str] = []
    if not dependency_mismatch.compatible:
        reasons.append(
            "dependency contract mismatch ("
            + ", ".join(dependency_mismatch.identities)
            + ")"
        )
    if unmapped:
        reasons.append(f"{len(unmapped)} required structural role(s) are unmapped")
    if confidence < settings.minimum_confidence:
        reasons.append(
            f"mapping confidence {confidence:.3f} is below "
            f"{settings.minimum_confidence:.3f}"
        )
    applicable = (
        dependency_mismatch.compatible
        and not unmapped
        and confidence >= settings.minimum_confidence
    )
    return ApplicabilityMapping(
        source_fingerprint=source.fingerprint,
        target_fingerprint=target.fingerprint,
        mappings=tuple(sorted(mappings, key=lambda item: item.source_role)),
        unmapped_source_roles=tuple(sorted(unmapped)),
        dependency_mismatch=dependency_mismatch,
        confidence=confidence,
        applicable=applicable,
        reasons=tuple(reasons),
    )


def match_structures(
    source: RepositoryObservation | RoleGraph,
    target: RepositoryObservation | RoleGraph,
    *,
    config: TransferConfig | None = None,
) -> ApplicabilityMapping:
    source_graph = (
        source if isinstance(source, RoleGraph) else normalize_repository(source)
    )
    target_graph = (
        target if isinstance(target, RoleGraph) else normalize_repository(target)
    )
    return match_role_graphs(source_graph, target_graph, config=config)


def _command_failure_summary(
    observation: RepositoryObservation,
) -> dict[str, list[tuple[bool, tuple[str, ...]]]]:
    result: dict[str, list[tuple[bool, tuple[str, ...]]]] = defaultdict(list)
    for outcome in observation.command_outcomes:
        result[_command_role(outcome)].append(
            (outcome.passed, () if outcome.passed else _failure_categories(outcome))
        )
    return result


def _failure_transitions(
    before: RepositoryObservation,
    after: RepositoryObservation,
) -> tuple[FailureTransition, ...]:
    prior = _command_failure_summary(before)
    current = _command_failure_summary(after)
    transitions: list[FailureTransition] = []
    for runner in sorted(set(prior) | set(current)):
        before_failures = [categories for passed, categories in prior[runner] if not passed]
        after_failures = [categories for passed, categories in current[runner] if not passed]
        categories = tuple(sorted({item for group in before_failures for item in group}))
        if before_failures and len(after_failures) < len(before_failures):
            classification: Literal["resolved", "persisted", "regressed"] = "resolved"
        elif not before_failures and after_failures:
            classification = "regressed"
            categories = tuple(
                sorted({item for group in after_failures for item in group})
            )
        elif before_failures and after_failures:
            classification = "persisted"
        else:
            continue
        transitions.append(FailureTransition(runner, classification, categories))
    return tuple(transitions)


def induce_mechanism(
    before: RepositoryObservation,
    after: RepositoryObservation,
    *,
    patch_effects: Iterable[object] | object = (),
) -> StructuralMechanism:
    """Induce a mechanism from observable state and test transitions.

    File hashes are used only to detect change.  They and any ``PatchOutcome``
    identity are omitted from the resulting mechanism.
    """

    if not isinstance(before, RepositoryObservation) or not isinstance(
        after, RepositoryObservation
    ):
        raise TypeError("before and after must be RepositoryObservation instances")
    evidence = list(
        _effect_evidence(
            patch_effects,
            previous=before,
            current=after,
        )
    )
    file_effects = {
        (item.path, item.status)
        for item in evidence
        if item.path is not None and item.status in {"added", "deleted", "modified"}
    }
    source_graph = normalize_repository(before)
    after_graph = normalize_repository(after)
    effects: list[MechanismEffect] = []
    for path, status in sorted(file_effects):
        graph = after_graph if status == "added" else source_graph
        roles = graph.roles_for_reference(path, kind="file")
        if not roles:
            continue
        role = roles[0]
        node = graph.node_map[role]
        effects.append(
            MechanismEffect(
                status=status,  # type: ignore[arg-type]
                structural_role=node.structural_role,
                source_role=None if status == "added" else role,
                attributes=node.attributes,
            )
        )
    transitions = _failure_transitions(before, after)
    if not effects and not transitions:
        raise ValueError("observations contain no file or failure transition")
    required_roles = tuple(
        node.role_id for node in source_graph.nodes if node.kind != "effect"
    )
    return StructuralMechanism(
        source_graph=source_graph,
        required_roles=required_roles,
        effects=tuple(effects),
        failure_transitions=transitions,
        dependencies=source_graph.dependencies,
    )


def match_mechanism(
    mechanism: StructuralMechanism,
    target: RepositoryObservation | RoleGraph,
    *,
    config: TransferConfig | None = None,
) -> ApplicabilityMapping:
    if not isinstance(mechanism, StructuralMechanism):
        raise TypeError("mechanism must be StructuralMechanism")
    settings = config or TransferConfig()
    target_graph = (
        target if isinstance(target, RoleGraph) else normalize_repository(target)
    )
    mapping = match_role_graphs(
        mechanism.source_graph,
        target_graph,
        required_roles=mechanism.required_roles,
        config=settings,
    )
    ambiguous_effects = [
        role_mapping
        for effect in mechanism.effects
        if effect.source_role is not None
        for role_mapping in [mapping.mapping_for(effect.source_role)]
        if role_mapping is not None and role_mapping.ambiguous
    ]
    if ambiguous_effects and settings.reject_effect_ambiguity:
        reasons = (
            *mapping.reasons,
            f"{len(ambiguous_effects)} effect-bearing role(s) are ambiguous",
        )
        mapping = replace(mapping, applicable=False, reasons=reasons)
    return mapping


def transfer_mechanism(
    mechanism: StructuralMechanism,
    target: RepositoryObservation | RoleGraph,
    *,
    config: TransferConfig | None = None,
) -> MechanismTransfer:
    """Map mechanism effects to target roles or refuse the transfer.

    The returned value is descriptive evidence, not source code and not an
    operation that can mutate a repository.
    """

    settings = config or TransferConfig()
    target_graph = (
        target if isinstance(target, RoleGraph) else normalize_repository(target)
    )
    applicability = match_mechanism(mechanism, target_graph, config=settings)
    if applicability.dependency_mismatch.identities:
        raise DependencyMismatchError(applicability)
    ambiguous_effect = any(
        mapping.ambiguous
        for effect in mechanism.effects
        if effect.source_role is not None
        for mapping in [applicability.mapping_for(effect.source_role)]
        if mapping is not None
    )
    if ambiguous_effect and settings.reject_effect_ambiguity:
        raise AmbiguousTransferError(applicability)
    applicability.require_applicable()

    mapped_effects: list[MappedMechanismEffect] = []
    for effect in mechanism.effects:
        role_mapping = (
            applicability.mapping_for(effect.source_role)
            if effect.source_role is not None
            else None
        )
        mapped_effects.append(
            MappedMechanismEffect(
                status=effect.status,
                source_role=effect.source_role,
                target_role=(role_mapping.target_role if role_mapping else None),
                structural_role=effect.structural_role,
                confidence=(
                    role_mapping.confidence
                    if role_mapping is not None
                    else applicability.confidence
                ),
                ambiguous=bool(role_mapping and role_mapping.ambiguous),
                target_references=(
                    role_mapping.target_references if role_mapping is not None else ()
                ),
            )
        )
    return MechanismTransfer(
        mechanism_fingerprint=mechanism.fingerprint,
        target_fingerprint=target_graph.fingerprint,
        applicability=applicability,
        effects=tuple(mapped_effects),
    )


class SoftwareRepositoryOntology:
    """Stateful facade using one transfer policy across repositories."""

    def __init__(self, config: TransferConfig | None = None) -> None:
        self.config = config or TransferConfig()

    def normalize(
        self,
        observation: RepositoryObservation,
        *,
        previous: RepositoryObservation | None = None,
        patch_effects: Iterable[object] | object = (),
    ) -> RoleGraph:
        return normalize_repository(
            observation,
            previous=previous,
            patch_effects=patch_effects,
        )

    def induce(
        self,
        before: RepositoryObservation,
        after: RepositoryObservation,
        *,
        patch_effects: Iterable[object] | object = (),
    ) -> StructuralMechanism:
        return induce_mechanism(before, after, patch_effects=patch_effects)

    def match(
        self,
        source: StructuralMechanism | RepositoryObservation | RoleGraph,
        target: RepositoryObservation | RoleGraph,
    ) -> ApplicabilityMapping:
        if isinstance(source, StructuralMechanism):
            return match_mechanism(source, target, config=self.config)
        return match_structures(source, target, config=self.config)

    def transfer(
        self,
        mechanism: StructuralMechanism,
        target: RepositoryObservation | RoleGraph,
    ) -> MechanismTransfer:
        return transfer_mechanism(mechanism, target, config=self.config)


class RepositoryMechanismMatcher(SoftwareRepositoryOntology):
    """Compatibility name emphasizing matching and guarded transfer."""


RepositoryRoleGraph = RoleGraph
RepositoryMechanism = StructuralMechanism
RepositoryMechanismOntology = SoftwareRepositoryOntology
TransferPlan = MechanismTransfer
