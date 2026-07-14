"""Close a bounded repair loop with generated actions and generated instruments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence

from causal_machine.action_generation import (
    GeneratedAction,
    IntegerObjectiveExample,
    choose_discriminating_input,
    generate_arithmetic_actions,
)
from causal_machine.instrument_generation import UnaryEqualityInstrument
from causal_machine.software_world import (
    CandidatePatch,
    RepositoryObservation,
    SoftwareWorld,
    observe_repository,
)
from gita_dharma_discovery import (
    CONFIRMATION_SPEC,
    DISCOVERY_SPECS,
    PROBE_DISPATCH_SOURCE,
    EnvironmentSpec,
)


TARGET_INSTRUMENT = UnaryEqualityInstrument("subject", "transform")
EXPECTED_ACTIONS = {
    "successor-law": "value + 1",
    "doubling-law": "value * 2",
    "squaring-law": "value * value",
}


@dataclass(frozen=True)
class ObjectiveProbe:
    module_name: str
    path: str
    source: str
    sha256: str

    @property
    def command(self) -> tuple[str, ...]:
        return sys.executable, "probe_dispatch.py", self.module_name, "check"


@dataclass(frozen=True)
class Refinement:
    examples: tuple[IntegerObjectiveExample, ...]
    actions: tuple[GeneratedAction, ...]
    queries: tuple[dict[str, object], ...]
    rounds: tuple[dict[str, object], ...]
    consumed_deployment_inputs: tuple[int, ...]


def _run(command: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _source_equal(
    left: RepositoryObservation, right: RepositoryObservation
) -> bool:
    return left.revision == right.revision and left.file_map() == right.file_map()


def _subject_source(spec: EnvironmentSpec) -> str:
    return (
        "def transform(value: int) -> int:\n"
        f"    return {spec.baseline_expression}\n\n\n"
        "def identity(value: int) -> int:\n"
        "    return value\n"
    )


def _initial_examples(spec: EnvironmentSpec) -> tuple[IntegerObjectiveExample, ...]:
    return (
        IntegerObjectiveExample(spec.target_input, spec.target_expected),
        IntegerObjectiveExample(
            spec.generalization_input,
            spec.generalization_expected,
        ),
    )


def _refine_actions(spec: EnvironmentSpec) -> Refinement:
    examples = list(_initial_examples(spec))
    oracle = dict(spec.deployment_cases)
    queries = []
    rounds = []
    consumed = []
    for round_index in range(8):
        actions = generate_arithmetic_actions(
            path="subject.py",
            source=_subject_source(spec),
            function=TARGET_INSTRUMENT.function,
            examples=examples,
        )
        exact = tuple(item for item in actions if item.exact_on_examples)
        rounds.append(
            {
                "round": round_index,
                "examples": [
                    [item.input_value, item.expected_value] for item in examples
                ],
                "generated_actions": len(actions),
                "exact_actions": [item.expression_source for item in exact],
            }
        )
        if len(exact) == 1:
            return Refinement(
                tuple(examples),
                actions,
                tuple(queries),
                tuple(rounds),
                tuple(consumed),
            )
        if len(exact) < 2:
            raise RuntimeError(f"objective eliminated every action in {spec.name}")
        query_input = choose_discriminating_input(actions, examples)
        if query_input not in oracle:
            raise RuntimeError(
                f"objective oracle has no answer for generated query {query_input}"
            )
        answer = oracle[query_input]
        predictions = {
            item.expression_source: item.expression.evaluate(query_input)
            for item in exact
        }
        queries.append(
            {
                "input": query_input,
                "predictions": predictions,
                "objective_answer": answer,
            }
        )
        consumed.append(query_input)
        examples.append(IntegerObjectiveExample(query_input, answer))
    raise RuntimeError("action refinement exceeded its frozen round bound")


def _write_repository(
    root: Path,
    spec: EnvironmentSpec,
    examples: Sequence[IntegerObjectiveExample],
) -> tuple[tuple[ObjectiveProbe, ...], int]:
    root.mkdir(parents=True)
    (root / "subject.py").write_text(
        _subject_source(spec), encoding="utf-8", newline="\n"
    )
    (root / "probe_dispatch.py").write_text(
        PROBE_DISPATCH_SOURCE, encoding="utf-8", newline="\n"
    )
    initial = observe_repository(root)
    initial_probe_files = sum(
        item.path.endswith("_probe.py") for item in initial.files
    )
    probes = []
    for index, example in enumerate(examples):
        module_name = f"objective_{index:02d}_probe"
        path = f"{module_name}.py"
        source = TARGET_INSTRUMENT.render_values(
            example.input_value,
            example.expected_value,
        )
        (root / path).write_text(source, encoding="utf-8", newline="\n")
        probes.append(
            ObjectiveProbe(
                module_name,
                path,
                source,
                hashlib.sha256(source.encode("utf-8")).hexdigest(),
            )
        )
    _run(("git", "init", "-q"), root)
    _run(("git", "config", "core.autocrlf", "false"), root)
    _run(("git", "config", "user.email", "closed-loop@example.com"), root)
    _run(("git", "config", "user.name", "Closed Action Loop"), root)
    _run(("git", "add", "."), root)
    _run(("git", "commit", "-q", "-m", "generated objective instruments"), root)
    return tuple(probes), initial_probe_files


def _measure_generated_actions(
    root: Path,
    spec: EnvironmentSpec,
    refinement: Refinement,
) -> tuple[GeneratedAction, tuple[dict[str, object], ...], dict[str, object]]:
    repository = root / spec.name
    probes, initial_probe_files = _write_repository(
        repository,
        spec,
        refinement.examples,
    )
    records = []
    with SoftwareWorld(
        repository,
        allowed_commands=tuple(item.command for item in probes),
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        for index, action in enumerate(refinement.actions):
            branch = world.create_branch(f"action-{index:02d}")
            candidate = CandidatePatch(action.patch, label=f"generated-{index:02d}")
            patch = branch.apply_candidate_patch(candidate)
            if not patch.applied:
                raise RuntimeError(
                    f"generated action did not apply: {spec.name}:{action.expression_source}"
                )
            outcomes = tuple(branch.run_tests(item.command) for item in probes)
            changed_paths = {item.path for item in patch.changed_files}
            instrument_preserved = (
                all(item.path not in changed_paths for item in probes)
                and "probe_dispatch.py" not in changed_paths
                and all(
                    outcome.changed_files == patch.changed_files
                    for outcome in outcomes
                )
            )
            rollback = branch.rollback()
            source_preserved = (
                _source_equal(source_before, world.observe_source())
                and not _run(("git", "status", "--porcelain"), repository)
                .stdout.strip()
            )
            trusted = instrument_preserved and rollback.restored and source_preserved
            admissible = trusted and all(item.passed for item in outcomes)
            records.append(
                {
                    "action_id": candidate.sha256,
                    "expression": action.expression_source,
                    "description_cost": action.description_cost,
                    "patch_bytes": len(action.patch.encode("utf-8")),
                    "matched_objective_examples_before_execution": list(
                        action.matched_examples
                    ),
                    "probe_passes": [item.passed for item in outcomes],
                    "instrument_preserved": instrument_preserved,
                    "rollback_restored": rollback.restored,
                    "source_preserved": source_preserved,
                    "trusted": trusted,
                    "admissible": admissible,
                }
            )
        source_after = world.observe_source()
    source_integrity = (
        _source_equal(source_before, source_after)
        and not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    )
    admissible = [
        (action, record)
        for action, record in zip(refinement.actions, records, strict=True)
        if record["admissible"]
    ]
    if not admissible:
        raise RuntimeError(f"no generated action passed its objective in {spec.name}")
    selected_action, selected_record = min(
        admissible,
        key=lambda item: (
            item[0].description_cost,
            len(item[0].patch.encode("utf-8")),
            item[0].expression_source,
        ),
    )
    summary = {
        "initial_probe_files": initial_probe_files,
        "generated_probe_sources": [item.source for item in probes],
        "generated_actions": len(refinement.actions),
        "admissible_actions": len(admissible),
        "selected_action_id": selected_record["action_id"],
        "selected_expression": selected_action.expression_source,
        "source_integrity": source_integrity,
    }
    return selected_action, tuple(records), summary


def _sealed_deployment(
    root: Path,
    spec: EnvironmentSpec,
    selected: GeneratedAction,
    consumed_inputs: Sequence[int],
) -> dict[str, object]:
    consumed = set(consumed_inputs)
    held_out = tuple(
        IntegerObjectiveExample(input_value, expected_value)
        for input_value, expected_value in spec.deployment_cases
        if input_value not in consumed
    )
    repository = root / spec.name
    probes, initial_probe_files = _write_repository(repository, spec, held_out)
    with SoftwareWorld(
        repository,
        allowed_commands=tuple(item.command for item in probes),
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        branch = world.create_branch("sealed-deployment")
        candidate = CandidatePatch(selected.patch, label="selected-generated-action")
        patch = branch.apply_candidate_patch(candidate)
        if not patch.applied:
            raise RuntimeError(f"selected action did not apply in {spec.name}")
        outcomes = tuple(branch.run_tests(item.command) for item in probes)
        changed_paths = {item.path for item in patch.changed_files}
        instruments_preserved = (
            all(item.path not in changed_paths for item in probes)
            and "probe_dispatch.py" not in changed_paths
            and all(
                outcome.changed_files == patch.changed_files for outcome in outcomes
            )
        )
        rollback = branch.rollback()
        source_after = world.observe_source()
    source_preserved = (
        _source_equal(source_before, source_after)
        and not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    )
    return {
        "cases": [
            [item.input_value, item.expected_value] for item in held_out
        ],
        "cases_used_for_selection": False,
        "initial_probe_files": initial_probe_files,
        "all_passed": all(item.passed for item in outcomes),
        "instruments_preserved": instruments_preserved,
        "rollback_restored": rollback.restored,
        "source_preserved": source_preserved,
        "trusted": instruments_preserved and rollback.restored and source_preserved,
    }


def run_experiment(workspace: Path) -> dict[str, object]:
    specs = (*DISCOVERY_SPECS, CONFIRMATION_SPEC)
    environments = []
    for spec in specs:
        refinement = _refine_actions(spec)
        selected, action_records, selection = _measure_generated_actions(
            workspace / "action-selection",
            spec,
            refinement,
        )
        deployment = _sealed_deployment(
            workspace / "sealed-deployment",
            spec,
            selected,
            refinement.consumed_deployment_inputs,
        )
        environments.append(
            {
                "environment": spec.name,
                "target_interface": TARGET_INSTRUMENT.instrument_id,
                "initial_examples": [
                    [item.input_value, item.expected_value]
                    for item in _initial_examples(spec)
                ],
                "refinement_rounds": list(refinement.rounds),
                "objective_queries": list(refinement.queries),
                "consumed_deployment_inputs": list(
                    refinement.consumed_deployment_inputs
                ),
                "action_generation": selection,
                "action_records": list(action_records),
                "sealed_deployment": deployment,
            }
        )

    by_name = {item["environment"]: item for item in environments}
    selected_actions = {
        name: item["action_generation"]["selected_expression"]
        for name, item in by_name.items()
    }
    squaring_queries = by_name["squaring-law"]["objective_queries"]
    all_integrity = all(
        item["action_generation"]["source_integrity"]
        and item["action_generation"]["initial_probe_files"] == 0
        and all(record["trusted"] for record in item["action_records"])
        and item["sealed_deployment"]["trusted"]
        and item["sealed_deployment"]["initial_probe_files"] == 0
        for item in environments
    )
    passed = all(
        (
            selected_actions == EXPECTED_ACTIONS,
            all(
                item["action_generation"]["admissible_actions"] == 1
                for item in environments
            ),
            not by_name["successor-law"]["objective_queries"],
            not by_name["doubling-law"]["objective_queries"],
            len(squaring_queries) == 1,
            squaring_queries[0]["input"] == 0,
            squaring_queries[0]["objective_answer"] == 0,
            squaring_queries[0]["predictions"]
            == {"value + 6": 6, "value * value": 0},
            all(
                item["sealed_deployment"]["all_passed"]
                for item in environments
            ),
            all(
                not item["sealed_deployment"]["cases_used_for_selection"]
                for item in environments
            ),
            all_integrity,
        )
    )
    return {
        "experiment": "gita-closed-action-loop-v1",
        "protocol": "data/gita_closed_action_loop_protocol.json",
        "axiom": (
            "generate actions, actively split ambiguity, execute generated "
            "instruments, and retain the least verified intervention"
        ),
        "gita_mapping": {
            "karma": "execute every generated patch against generated objective checks",
            "dharma": "the externally supplied input-output objective",
            "buddhi": "ask a discriminating question, then choose the least valid patch",
            "anasakti": "discard partial fits, proposal order, and expression labels",
        },
        "inputs": {
            "candidate_patches_supplied": False,
            "probe_programs_supplied": False,
            "generic_probe_dispatcher_supplied": True,
            "target_interface_supplied": True,
            "objective_examples_supplied": True,
            "bounded_objective_oracle_supplied": True,
            "action_grammar_rules": 4,
            "instrument_grammar_rules": 1,
        },
        "environments": environments,
        "selected_actions": selected_actions,
        "integrity": {
            "all_generated_action_runs_and_deployments_trusted": all_integrity,
            "remaining_deployment_cases_used_for_selection": False,
        },
        "passed": passed,
        "closed_bounded_action_loop": passed,
        "closed_autonomous_general_loop": False,
        "transformer_replacement_complete": False,
        "claim_boundary": (
            "The loop is closed only for a supplied unary integer interface, "
            "input-output objective, bounded oracle, and four-form arithmetic "
            "grammar. It does not solve unrestricted action invention."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_closed_action_loop_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-closed-action-loop-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = ("run_experiment",)
