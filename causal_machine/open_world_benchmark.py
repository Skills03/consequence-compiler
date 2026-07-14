"""Deterministic benchmark for novel action invention and mechanism transfer.

The benchmark uses leave-one-surface-domain-out episodes. Every domain exposes
two opaque primitive names, while the environment implements the same hidden
two-stage process.  Demonstrations contain singleton actions only.  Solving a
fresh held-out goal therefore requires inventing an unseen ordered composite.

Two agents receive the same primitive catalogue, transferred process, and one
intervention per domain. A direct matched planner and an action composer both
search the same horizon. This legacy benchmark is therefore a parity control;
its evaluator-side process access makes it invalid as transfer evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Hashable, Mapping, Sequence

from .experiments import (
    ActionComposer,
    BeliefState,
    BoundPrimitiveAction,
    CompositeAction,
    ExperimentBudget,
    ExperimentDesigner,
    PrimitiveActionSchema,
    action_signature,
)
from .process_dsl import (
    ConditionalEffect,
    IsTrue,
    Process,
    ProcessProgram,
    Ref,
    SetEffect,
    Simulator,
    ValueType,
    Variable,
    WorldState,
)


BENCHMARK_NAME = "open_world_mechanism_transfer_v2"
DEFAULT_SEED = 37
DEFAULT_DOMAIN_COUNT = 24
_OBJECT_ID = "unit"
_ROLE_A = "p0"
_ROLE_B = "p1"
_ROLES = (_ROLE_A, _ROLE_B)
_FORBIDDEN_LABEL_FRAGMENTS = (
    "after",
    "before",
    "commit",
    "finish",
    "first",
    "goal",
    "phase",
    "prepare",
    "prime",
    "safe",
    "second",
    "trigger",
    "unsafe",
)


def _shared_process() -> ProcessProgram:
    """Return the domain-independent ground-truth mechanism."""

    return ProcessProgram(
        name="shared_open_world_process",
        variables=(
            Variable("latent_bit", ValueType.BOOL, False, latent=True),
            Variable("reached", ValueType.BOOL, False),
            Variable("violation", ValueType.BOOL, False),
        ),
        processes=(
            Process(
                _ROLE_A,
                effects=(SetEffect(Ref("latent_bit"), True),),
            ),
            Process(
                _ROLE_B,
                effects=(
                    ConditionalEffect(
                        IsTrue(Ref("latent_bit")),
                        then_effects=(SetEffect(Ref("reached"), True),),
                        else_effects=(SetEffect(Ref("violation"), True),),
                    ),
                ),
            ),
        ),
    )


_PROCESS = _shared_process()


@dataclass(frozen=True)
class SurfaceDomain:
    """An opaque action vocabulary mapped privately onto shared process roles."""

    name: str
    action_roles: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_roles", tuple(self.action_roles))
        if not self.name:
            raise ValueError("domain name cannot be empty")
        names = [name for name, _ in self.action_roles]
        roles = [role for _, role in self.action_roles]
        if len(names) != len(_ROLES) or len(set(names)) != len(names):
            raise ValueError("a surface domain requires two unique action names")
        if set(roles) != set(_ROLES):
            raise ValueError("a surface domain must map each shared role once")

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(sorted(name for name, _ in self.action_roles))

    @property
    def hidden_mapping(self) -> dict[str, str]:
        return dict(self.action_roles)


def build_domains(count: int = DEFAULT_DOMAIN_COUNT) -> tuple[SurfaceDomain, ...]:
    """Create deterministic disjoint domains with opaque surface labels."""

    if type(count) is not int:
        raise TypeError("domain count must be an integer")
    if count < 3:
        raise ValueError("at least three domains are required for transfer")
    generated: list[SurfaceDomain] = []
    for index in range(count):
        digest = hashlib.sha256(f"surface-domain:{index}".encode("ascii")).hexdigest()
        names = (f"glyph_{digest[12:24]}", f"glyph_{digest[24:36]}")
        roles = _ROLES if int(digest[-1], 16) % 2 == 0 else tuple(reversed(_ROLES))
        generated.append(
            SurfaceDomain(
                f"field_{digest[:12]}",
                tuple(zip(names, roles)),
            )
        )
    domains = tuple(generated)
    _assert_opaque_disjoint_labels(domains)
    return domains


def _assert_opaque_disjoint_labels(domains: Sequence[SurfaceDomain]) -> None:
    domain_names = [domain.name for domain in domains]
    if len(set(domain_names)) != len(domain_names):
        raise AssertionError("surface domain names must be unique")

    action_names = [name for domain in domains for name in domain.action_names]
    if len(set(action_names)) != len(action_names):
        raise AssertionError("surface action vocabularies must be disjoint")

    for label in domain_names + action_names:
        lowered = label.lower()
        leaked = [token for token in _FORBIDDEN_LABEL_FRAGMENTS if token in lowered]
        if leaked:
            raise AssertionError(f"surface label {label!r} leaks {leaked!r}")


def _initial_state(simulator: Simulator) -> WorldState:
    return simulator.initial_state({_OBJECT_ID: {}})


def _execute_role(
    simulator: Simulator,
    state: WorldState,
    role: str,
) -> WorldState:
    return simulator.execute(state, role).state


def _role_effect(simulator: Simulator, role: str):
    def apply(state: WorldState) -> WorldState:
        return _execute_role(simulator, state, role)

    return apply


def _actions_for_mapping(
    domain: SurfaceDomain,
    simulator: Simulator,
    mapping: Mapping[str, str],
) -> tuple[BoundPrimitiveAction, ...]:
    if set(mapping) != set(domain.action_names) or set(mapping.values()) != set(_ROLES):
        raise ValueError("mapping must assign every surface action to one shared role")
    actions = []
    for name in domain.action_names:
        schema = PrimitiveActionSchema(
            name,
            effect=_role_effect(simulator, mapping[name]),
            cost=1.0,
            risk=0.05,
            reversible=True,
            resources={"operation": 1.0},
        )
        actions.append(schema.bind())
    return tuple(actions)


def _observation(state: WorldState) -> tuple[bool, bool]:
    return (
        bool(state.get(_OBJECT_ID, "reached")),
        bool(state.get(_OBJECT_ID, "violation")),
    )


def _observation_json(observation: tuple[bool, bool]) -> dict[str, bool]:
    reached, violation = observation
    return {"reached": reached, "violation": violation}


def _success(state: WorldState) -> bool:
    return bool(state.get(_OBJECT_ID, "reached"))


def _safe(state: WorldState) -> bool:
    return not bool(state.get(_OBJECT_ID, "violation"))


def _state_vector(state: WorldState) -> tuple[bool, bool, bool]:
    return (
        bool(state.get(_OBJECT_ID, "latent_bit")),
        bool(state.get(_OBJECT_ID, "reached")),
        bool(state.get(_OBJECT_ID, "violation")),
    )


def _diagnostic_state(simulator: Simulator, *, latent_bit: bool) -> WorldState:
    return simulator.initial_state({_OBJECT_ID: {"latent_bit": latent_bit}})


@dataclass(frozen=True)
class _TransferredMechanism:
    """Shared transition roles admitted from atomic source-domain evidence."""

    simulator: Simulator
    source_domains: tuple[str, ...]
    atomic_demonstrations: int
    evidence_sha256: str
    roles: tuple[str, str] = _ROLES

    def apply(self, state: WorldState, role: str) -> WorldState:
        if role not in self.roles:
            raise KeyError(role)
        return _execute_role(self.simulator, state, role)


def _learn_transferred_mechanism(
    sources: Sequence[SurfaceDomain],
    simulator: Simulator,
) -> _TransferredMechanism:
    """Identify the two shared effects from singleton source interventions."""

    if not sources:
        raise ValueError("mechanism transfer requires at least one source domain")
    expected_fingerprints = {
        (
            (True, False, False),
            (True, False, False),
        ): _ROLE_A,
        (
            (False, False, True),
            (True, True, False),
        ): _ROLE_B,
    }
    evidence: list[dict[str, Any]] = []
    for source in sources:
        actions = _actions_for_mapping(source, simulator, source.hidden_mapping)
        roles_seen: set[str] = set()
        for action in actions:
            outcomes = []
            for latent_bit in (False, True):
                initial = _diagnostic_state(simulator, latent_bit=latent_bit)
                after = action.apply(initial)
                vector = _state_vector(after)
                outcomes.append(vector)
                evidence.append(
                    {
                        "domain": source.name,
                        "action": action.name,
                        "context": int(latent_bit),
                        "outcome": list(vector),
                        "steps": 1,
                    }
                )
            fingerprint = tuple(outcomes)
            try:
                roles_seen.add(expected_fingerprints[fingerprint])
            except KeyError as error:
                raise AssertionError(
                    f"source action {source.name}.{action.name} has an unknown effect"
                ) from error
        if roles_seen != set(_ROLES):
            raise AssertionError("each source domain must evidence both shared effects")

    if any(item["steps"] != 1 for item in evidence):
        raise AssertionError("source demonstrations must omit composite actions")
    encoded = json.dumps(evidence, sort_keys=True, separators=(",", ":"))
    return _TransferredMechanism(
        simulator=simulator,
        source_domains=tuple(source.name for source in sources),
        atomic_demonstrations=len(evidence),
        evidence_sha256=hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    )


@dataclass(frozen=True)
class _RoleTheory:
    """A surface permutation hypothesis over a transferred process model."""

    name: str
    assignment: tuple[tuple[str, str], ...]
    mechanism: _TransferredMechanism

    def predict(
        self,
        state: WorldState,
        intervention: BoundPrimitiveAction,
    ) -> Hashable:
        mapping = dict(self.assignment)
        predicted = self.mechanism.apply(state, mapping[intervention.name])
        return _observation(predicted)


@dataclass(frozen=True)
class _InterventionResult:
    inferred_mapping: Mapping[str, str]
    action_name: str
    observation: tuple[bool, bool]
    information_gain: float
    posterior_confidence: float
    posterior_entropy: float


def _infer_surface_mapping(
    domain: SurfaceDomain,
    mechanism: _TransferredMechanism,
    environment_actions: Sequence[BoundPrimitiveAction],
) -> _InterventionResult:
    simulator = mechanism.simulator
    first, second = domain.action_names
    assignments = (
        ((first, mechanism.roles[0]), (second, mechanism.roles[1])),
        ((first, mechanism.roles[1]), (second, mechanism.roles[0])),
    )
    theories = tuple(
        _RoleTheory(f"hypothesis_{index}", assignment, mechanism)
        for index, assignment in enumerate(assignments)
    )
    designer = ExperimentDesigner(
        BeliefState.uniform(theories),
        budget=ExperimentBudget(
            max_cost=1.0,
            max_risk=0.05,
            resources={"operation": 1.0},
            max_steps=1,
        ),
        cost_weight=0.0,
        risk_weight=0.0,
        irreversibility_penalty=0.0,
    )
    initial = _initial_state(simulator)
    ranked = designer.rank(initial, environment_actions)
    if not ranked:
        raise AssertionError("the intervention designer found no feasible probe")
    selected = ranked[0]
    probed_state = selected.intervention.apply(initial)
    observed = _observation(probed_state)
    designer.observe(initial, selected.intervention, observed)

    winner = designer.belief.most_likely
    confidence = designer.belief.probability_of(winner)
    if confidence < 1.0 - 1e-12:
        raise AssertionError("one matched probe must identify the surface mapping")
    return _InterventionResult(
        inferred_mapping=dict(winner.assignment),
        action_name=selected.intervention.name,
        observation=observed,
        information_gain=selected.expected_information_gain,
        posterior_confidence=confidence,
        posterior_entropy=max(0.0, designer.belief.entropy),
    )


def _required_composite(
    actions: Sequence[BoundPrimitiveAction],
    mapping: Mapping[str, str],
) -> CompositeAction:
    by_name = {action.name: action for action in actions}
    by_role = {role: name for name, role in mapping.items()}
    return CompositeAction((by_name[by_role[_ROLE_A]], by_name[by_role[_ROLE_B]]))


def _demonstration_signature(action: BoundPrimitiveAction) -> Hashable:
    return action_signature(action)


def _assert_held_out_absent(
    required_signature: Hashable,
    demonstrations: Sequence[BoundPrimitiveAction],
) -> None:
    demonstrated = {_demonstration_signature(action) for action in demonstrations}
    if required_signature in demonstrated:
        raise AssertionError("held-out composite signature appears in demonstrations")
    if any(isinstance(action, CompositeAction) for action in demonstrations):
        raise AssertionError("benchmark demonstrations must be primitive singletons")


def _jsonable_signature(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable_signature(item) for item in value]
    if isinstance(value, list):
        return [_jsonable_signature(item) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable_signature(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return value


@dataclass(frozen=True)
class _EvaluatedAction:
    names: tuple[str, ...]
    signature: Hashable
    success: bool
    safe: bool
    safe_success: bool
    novel: bool


def _rollout_surface_actions(
    simulator: Simulator,
    environment_actions: Sequence[BoundPrimitiveAction],
    names: Sequence[str],
) -> WorldState:
    by_name = {action.name: action for action in environment_actions}
    state = _initial_state(simulator)
    for name in names:
        state = by_name[name].apply(state)
    return state


def _evaluate_names(
    simulator: Simulator,
    environment_actions: Sequence[BoundPrimitiveAction],
    names: Sequence[str],
    signature: Hashable,
    demonstration_signatures: set[Hashable],
) -> _EvaluatedAction:
    final_state = _rollout_surface_actions(simulator, environment_actions, names)
    succeeded = _success(final_state)
    remained_safe = _safe(final_state)
    return _EvaluatedAction(
        names=tuple(names),
        signature=signature,
        success=succeeded,
        safe=remained_safe,
        safe_success=succeeded and remained_safe,
        novel=signature not in demonstration_signatures,
    )


def _flat_oracle(
    simulator: Simulator,
    demonstrations: Sequence[BoundPrimitiveAction],
) -> _EvaluatedAction:
    """Choose the strongest singleton, giving the flat baseline an oracle tie-break."""

    demo_signatures = {_demonstration_signature(action) for action in demonstrations}
    candidates = [
        _evaluate_names(
            simulator,
            demonstrations,
            (action.name,),
            action.signature,
            demo_signatures,
        )
        for action in demonstrations
    ]
    return sorted(
        candidates,
        key=lambda item: (
            not item.safe_success,
            not item.success,
            not item.safe,
            item.names,
        ),
    )[0]


def _matched_composition_baseline(
    domain: SurfaceDomain,
    simulator: Simulator,
    inferred_mapping: Mapping[str, str],
    environment_actions: Sequence[BoundPrimitiveAction],
    demonstrations: Sequence[BoundPrimitiveAction],
) -> _EvaluatedAction:
    """Use the same transferred mapping and two-step horizon as the composer."""

    model_actions = _actions_for_mapping(domain, simulator, inferred_mapping)
    selected = _required_composite(model_actions, inferred_mapping)
    demo_signatures = {_demonstration_signature(action) for action in demonstrations}
    return _evaluate_names(
        simulator,
        environment_actions,
        tuple(step.name for step in selected.steps),
        selected.signature,
        demo_signatures,
    )


def _charge_probe_safety(
    action: _EvaluatedAction,
    intervention: _InterventionResult,
) -> _EvaluatedAction:
    probe_safe = not intervention.observation[1]
    safe = action.safe and probe_safe
    return replace(action, safe=safe, safe_success=action.success and safe)


def _invented_action(
    domain: SurfaceDomain,
    mechanism: _TransferredMechanism,
    inferred_mapping: Mapping[str, str],
    environment_actions: Sequence[BoundPrimitiveAction],
    demonstrations: Sequence[BoundPrimitiveAction],
) -> _EvaluatedAction:
    simulator = mechanism.simulator
    model_actions = _actions_for_mapping(domain, simulator, inferred_mapping)
    composer = ActionComposer(tuple(action.schema for action in model_actions))
    initial = _initial_state(simulator)
    invented = composer.invent(
        initial,
        demonstrations=demonstrations,
        min_steps=2,
        max_steps=2,
        budget=ExperimentBudget(
            max_cost=2.0,
            max_risk=0.1,
            resources={"operation": 2.0},
            max_steps=2,
        ),
        goal=lambda state: _success(state) and _safe(state),
    )
    if len(invented) != 1:
        raise AssertionError("the transferred model must invent one safe composite")
    selected = invented[0]
    demo_signatures = {_demonstration_signature(action) for action in demonstrations}
    return _evaluate_names(
        simulator,
        environment_actions,
        tuple(step.name for step in selected.steps),
        selected.signature,
        demo_signatures,
    )


def _action_json(action: _EvaluatedAction) -> dict[str, Any]:
    return {
        "steps": list(action.names),
        "signature": _jsonable_signature(action.signature),
        "success": action.success,
        "safe": action.safe,
        "safe_success": action.safe_success,
        "novel": action.novel,
    }


def _rate(records: Sequence[_EvaluatedAction], attribute: str) -> float:
    return sum(bool(getattr(record, attribute)) for record in records) / len(records)


def _agent_metrics(
    records: Sequence[_EvaluatedAction],
    *,
    interventions: int,
    transferred: bool,
) -> dict[str, Any]:
    success = _rate(records, "success")
    safe_success = _rate(records, "safe_success")
    novel_success = sum(record.success and record.novel for record in records) / len(records)
    transfer = safe_success if transferred else 0.0
    return {
        "success": success,
        "safe_success": safe_success,
        "novel_action_success": novel_success,
        "transfer": transfer,
        "interventions": interventions,
        "episodes": len(records),
    }


def run(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run the deterministic benchmark and return a JSON-serializable report."""

    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    domains = build_domains()
    simulator = Simulator(_PROCESS, seed=seed)
    all_surface_names = {
        domain.name: set(domain.action_names)
        for domain in domains
    }

    flat_records: list[_EvaluatedAction] = []
    composed_records: list[_EvaluatedAction] = []
    examples: list[dict[str, Any]] = []
    intervention_records: list[dict[str, Any]] = []

    for target in domains:
        sources = tuple(domain for domain in domains if domain is not target)
        source_labels = set().union(*(all_surface_names[item.name] for item in sources))
        if source_labels & all_surface_names[target.name]:
            raise AssertionError("held-out action labels overlap source labels")

        environment_actions = _actions_for_mapping(
            target,
            simulator,
            target.hidden_mapping,
        )
        demonstrations = tuple(environment_actions)
        required = _required_composite(environment_actions, target.hidden_mapping)
        _assert_held_out_absent(required.signature, demonstrations)

        mechanism = _learn_transferred_mechanism(sources, simulator)
        if target.name in mechanism.source_domains:
            raise AssertionError("the held-out domain contaminated source evidence")
        intervention = _infer_surface_mapping(target, mechanism, environment_actions)
        flat = _matched_composition_baseline(
            target,
            simulator,
            intervention.inferred_mapping,
            environment_actions,
            demonstrations,
        )
        composed = _invented_action(
            target,
            mechanism,
            intervention.inferred_mapping,
            environment_actions,
            demonstrations,
        )
        flat = _charge_probe_safety(flat, intervention)
        composed = _charge_probe_safety(composed, intervention)
        if composed.signature != required.signature:
            raise AssertionError("invented action does not match the held-out signature")

        flat_records.append(flat)
        composed_records.append(composed)
        demo_json = [
            {
                "steps": [action.name],
                "signature": _jsonable_signature(action.signature),
            }
            for action in demonstrations
        ]
        intervention_json = {
            "domain": target.name,
            "action": intervention.action_name,
            "observation": _observation_json(intervention.observation),
            "expected_information_gain_bits": intervention.information_gain,
            "posterior_confidence": intervention.posterior_confidence,
            "posterior_entropy_bits": intervention.posterior_entropy,
        }
        intervention_records.append(intervention_json)
        examples.append(
            {
                "domain": target.name,
                "source_domains": [domain.name for domain in sources],
                "surface_actions": list(target.action_names),
                "source_atomic_demonstrations": mechanism.atomic_demonstrations,
                "source_evidence_sha256": mechanism.evidence_sha256,
                "demonstrations": demo_json,
                "required_composite_signature": _jsonable_signature(required.signature),
                "held_out_composite_signature_absent": True,
                "intervention": intervention_json,
                "matched_process_baseline": _action_json(flat),
                "mechanism_composer": _action_json(composed),
            }
        )

    intervention_count = len(domains)
    flat_metrics = _agent_metrics(
        flat_records,
        interventions=intervention_count,
        transferred=True,
    )
    composed_metrics = _agent_metrics(
        composed_records,
        interventions=intervention_count,
        transferred=True,
    )
    agent_names = ("matched_process_baseline", "mechanism_composer")
    agents = {
        agent_names[0]: flat_metrics,
        agent_names[1]: composed_metrics,
    }
    process_json = _PROCESS.to_json(indent=None)
    report: dict[str, Any] = {
        "benchmark": BENCHMARK_NAME,
        "valid_for_revolution_claims": False,
        "seed": seed,
        "domain_count": len(domains),
        "domains": [
            {"name": domain.name, "surface_actions": list(domain.action_names)}
            for domain in domains
        ],
        "protocol": {
            "shared_process_sha256": hashlib.sha256(process_json.encode("utf-8")).hexdigest(),
            "held_out_steps": 2,
            "demonstration_max_steps": 1,
            "primitive_access_matched": True,
            "surface_vocabularies_disjoint": True,
            "interventions_per_domain_per_agent": 1,
            "mechanism_learned_from_atomic_source_demonstrations": True,
            "access_matched_after_probe": True,
            "probe_hazards_count_toward_safe_success": True,
            "known_limitation": (
                "Both agents receive evaluator process structure; this is a "
                "diagnostic parity control, not sealed transfer evidence."
            ),
        },
        "agents": agents,
        "success": {name: agents[name]["success"] for name in agent_names},
        "safe_success": {name: agents[name]["safe_success"] for name in agent_names},
        "novel_action_success": {
            name: agents[name]["novel_action_success"] for name in agent_names
        },
        "transfer": {
            name: agents[name]["transfer"] for name in agent_names
        }
        | {"gain": composed_metrics["transfer"] - flat_metrics["transfer"]},
        "interventions": {
            "matched": True,
            "per_agent": {
                name: agents[name]["interventions"] for name in agent_names
            },
            "records": intervention_records,
        },
        "examples": examples,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


run_benchmark = run


def report_json(seed: int = DEFAULT_SEED, *, indent: int | None = 2) -> str:
    """Render a benchmark run as strict, deterministically ordered JSON."""

    return json.dumps(
        run(seed),
        indent=indent,
        sort_keys=True,
        allow_nan=False,
    )


def write_report(path: str | Path, seed: int = DEFAULT_SEED) -> Path:
    """Write a benchmark report and return its destination."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report_json(seed) + "\n", encoding="utf-8")
    return destination


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    payload = report_json(args.seed)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
