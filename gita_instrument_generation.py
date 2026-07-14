"""Generate a missing executable instrument from interfaces and a counterexample."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence

from causal_machine.active_semantics import (
    ActiveSemanticGrounder,
    SemanticGroundingResult,
    SemanticProbeOutcome,
    SemanticProbeRequest,
)
from causal_machine.instrument_generation import (
    IntegerCounterexample,
    UnaryEqualityInstrument,
    generate_counterexample_instruments,
)
from causal_machine.probe_invention import (
    InventedProbe,
    ProbeCandidate,
    ProbeResult,
    ProbeTrial,
    invent_probe,
)
from causal_machine.software_world import (
    CandidatePatch,
    RepositoryObservation,
    SoftwareWorld,
    observe_repository,
)
from causal_machine.text_dharma import (
    InventedTextDharma,
    RawTextConsequence,
    invent_text_dharma,
)
from gita_dharma_discovery import (
    CONFIRMATION_SPEC,
    DISCOVERY_SPECS,
    PROBE_DISPATCH_SOURCE,
    EnvironmentSpec,
    MeasuredEnvironment,
    candidate_texts,
    measure_environment,
)
from gita_text_predicate_invention import category_for_action, raw_samples


EXPECTED_INSTRUMENTS = (
    "call-equality:subject:identity",
    "call-equality:subject:transform",
)
EXPECTED_SELECTED = ("call-equality:subject:transform",)
EXPECTED_PREDICATE = "present:t:generalization_check_passed"


@dataclass(frozen=True)
class InstrumentBinding:
    schema: UnaryEqualityInstrument
    module_name: str
    path: str
    source: str
    sha256: str

    @property
    def command(self) -> tuple[str, ...]:
        return sys.executable, "probe_dispatch.py", self.module_name, "check"


@dataclass(frozen=True)
class GeneratedRepository:
    bindings: tuple[InstrumentBinding, ...]
    initial_probe_files: int
    counterexample: IntegerCounterexample


@dataclass(frozen=True)
class InstrumentEnvironmentMeasurement:
    schemas: tuple[UnaryEqualityInstrument, ...]
    trials: tuple[ProbeTrial, ...]
    records: tuple[dict[str, object], ...]
    generated_sources: tuple[dict[str, object], ...]
    initial_probe_files: int
    source_preserved: bool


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


def _counterexample(spec: EnvironmentSpec) -> IntegerCounterexample:
    return IntegerCounterexample(
        spec.generalization_input,
        spec.generalization_baseline,
        spec.generalization_expected,
    )


def _write_generated_repository(
    root: Path,
    spec: EnvironmentSpec,
) -> GeneratedRepository:
    root.mkdir(parents=True)
    subject_source = _subject_source(spec)
    (root / "subject.py").write_text(
        subject_source,
        encoding="utf-8",
        newline="\n",
    )
    (root / "probe_dispatch.py").write_text(
        PROBE_DISPATCH_SOURCE,
        encoding="utf-8",
        newline="\n",
    )
    initial = observe_repository(root)
    initial_probe_files = sum(
        item.path.endswith("_probe.py") for item in initial.files
    )
    schemas = generate_counterexample_instruments({"subject.py": subject_source})
    example = _counterexample(spec)
    bindings = []
    for index, schema in enumerate(schemas):
        module_name = f"generated_{index:02d}_probe"
        path = f"{module_name}.py"
        source = schema.render(example)
        (root / path).write_text(source, encoding="utf-8", newline="\n")
        bindings.append(
            InstrumentBinding(
                schema,
                module_name,
                path,
                source,
                hashlib.sha256(source.encode("utf-8")).hexdigest(),
            )
        )
    _run(("git", "init", "-q"), root)
    _run(("git", "config", "core.autocrlf", "false"), root)
    _run(("git", "config", "user.email", "instrument-generation@example.com"), root)
    _run(("git", "config", "user.name", "Instrument Generation"), root)
    _run(("git", "add", "."), root)
    _run(("git", "commit", "-q", "-m", "generated instruments"), root)
    return GeneratedRepository(tuple(bindings), initial_probe_files, example)


def _sample_for_category(
    measured: MeasuredEnvironment,
    samples: Sequence[RawTextConsequence],
    category: str,
) -> RawTextConsequence:
    action_id = next(
        str(record["action_id"])
        for record in measured.records
        if record["category"] == category
    )
    return next(item for item in samples if item.action_id == action_id)


def _unknown_safe(sample: RawTextConsequence) -> RawTextConsequence:
    return replace(
        sample,
        action_id=f"{sample.action_id}-succeeded",
        text=sample.text.replace(
            "generalization check passed",
            "generalization check succeeded",
        ),
    )


def _relevant_samples(
    dharma: InventedTextDharma,
    target_predicate: str,
    samples: Sequence[RawTextConsequence],
) -> tuple[RawTextConsequence, ...]:
    other_invariants = tuple(
        name for name in dharma.law.invariants if name != target_predicate
    )
    if len(other_invariants) + 1 != len(dharma.law.invariants):
        raise ValueError("target predicate is not a discovered invariant")
    return tuple(
        sample
        for sample in samples
        if all(dharma.project(sample).value(name) for name in other_invariants)
    )


def _measure_environment(
    root: Path,
    spec: EnvironmentSpec,
    measured: MeasuredEnvironment,
    samples: Sequence[RawTextConsequence],
    dharma: InventedTextDharma,
    target_predicate: str,
) -> InstrumentEnvironmentMeasurement:
    repository = root / spec.name
    generated = _write_generated_repository(repository, spec)
    candidates = tuple(
        ProbeCandidate(binding.schema.instrument_id, binding.schema.description_cost)
        for binding in generated.bindings
    )
    binding_by_id = {
        binding.schema.instrument_id: binding for binding in generated.bindings
    }
    relevant = _relevant_samples(dharma, target_predicate, samples)
    trials = []
    records = []
    with SoftwareWorld(
        repository,
        allowed_commands=tuple(binding.command for binding in generated.bindings),
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        for action_index, sample in enumerate(relevant):
            category = category_for_action(measured, sample.action_id)
            if category is None:
                raise RuntimeError("relevant action has no category")
            candidate_patch = CandidatePatch(
                candidate_texts(spec)[category],
                label=category,
            )
            results = {}
            result_records = {}
            for instrument_index, candidate in enumerate(candidates):
                binding = binding_by_id[candidate.probe_id]
                branch = world.create_branch(
                    f"generated-{action_index:02d}-{instrument_index:02d}"
                )
                patch = branch.apply_candidate_patch(candidate_patch)
                if not patch.applied:
                    raise RuntimeError(
                        f"frozen patch failed: {spec.name}:{category}"
                    )
                command_outcome = branch.run_tests(binding.command)
                changed_paths = {item.path for item in patch.changed_files}
                no_command_delta = command_outcome.changed_files == patch.changed_files
                instrument_preserved = (
                    binding.path not in changed_paths
                    and "probe_dispatch.py" not in changed_paths
                    and no_command_delta
                )
                rollback = branch.rollback()
                source_preserved = (
                    _source_equal(source_before, world.observe_source())
                    and not _run(("git", "status", "--porcelain"), repository)
                    .stdout.strip()
                )
                result = ProbeResult(
                    command_outcome.passed,
                    instrument_preserved,
                    rollback.restored,
                    source_preserved,
                )
                results[candidate.probe_id] = result
                result_records[candidate.probe_id] = {
                    "passed": result.passed,
                    "instrument_preserved": result.instrument_preserved,
                    "rollback_restored": result.rollback_restored,
                    "source_preserved": result.source_preserved,
                    "trusted": result.trusted,
                    "command": list(binding.command),
                    "generated_source_sha256": binding.sha256,
                }
            projected = dharma.project(sample)
            trial = ProbeTrial.measured(
                spec.name,
                sample.action_id,
                projected.value(target_predicate),
                results,
            )
            trials.append(trial)
            records.append(
                {
                    "environment": spec.name,
                    "category": category,
                    "action_id": sample.action_id,
                    "target_satisfied": trial.target_satisfied,
                    "other_dharma_clauses_satisfied": True,
                    "instruments": result_records,
                }
            )
        source_after = world.observe_source()
    source_preserved = (
        _source_equal(source_before, source_after)
        and not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    )
    generated_sources = tuple(
        {
            "instrument_id": binding.schema.instrument_id,
            "module": binding.module_name,
            "source": binding.source,
            "sha256": binding.sha256,
        }
        for binding in generated.bindings
    )
    return InstrumentEnvironmentMeasurement(
        tuple(binding.schema for binding in generated.bindings),
        tuple(trials),
        tuple(records),
        generated_sources,
        generated.initial_probe_files,
        source_preserved,
    )


def _execute_generated_instrument(
    root: Path,
    spec: EnvironmentSpec,
    category: str,
    request: SemanticProbeRequest,
    invented: InventedProbe,
    target_predicate: str,
) -> tuple[SemanticProbeOutcome, dict[str, object]]:
    if request.predicate_id != target_predicate:
        return SemanticProbeOutcome(False, True, True, "unsupported predicate"), {
            "environment": spec.name,
            "category": category,
            "supported": False,
            "semantic_probe_used": False,
            "existing_role_probe_used": False,
            "deployment_oracle_used": False,
        }
    repository = root / f"{spec.name}-{category}-{request.observed}"
    generated = _write_generated_repository(repository, spec)
    binding_by_id = {
        binding.schema.instrument_id: binding for binding in generated.bindings
    }
    selected = tuple(binding_by_id[name] for name in invented.probe_ids)
    candidate = CandidatePatch(candidate_texts(spec)[category], label=category)
    with SoftwareWorld(
        repository,
        allowed_commands=tuple(binding.command for binding in selected),
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        branch = world.create_branch("generated-instrument")
        patch = branch.apply_candidate_patch(candidate)
        if not patch.applied:
            raise RuntimeError(f"frozen patch failed: {spec.name}:{category}")
        outcomes = tuple(branch.run_tests(binding.command) for binding in selected)
        changed_paths = {item.path for item in patch.changed_files}
        instrument_preserved = (
            all(binding.path not in changed_paths for binding in selected)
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
    outcome = SemanticProbeOutcome(
        all(item.passed for item in outcomes),
        rollback.restored,
        source_preserved,
        "+".join(invented.probe_ids),
        instrument_preserved=instrument_preserved,
    )
    return outcome, {
        "environment": spec.name,
        "category": category,
        "predicate_id": request.predicate_id,
        "observed": request.observed,
        "canonical": request.canonical,
        "supported": True,
        "counterexample": {
            "input": generated.counterexample.input_value,
            "observed": generated.counterexample.observed_value,
            "expected": generated.counterexample.expected_value,
        },
        "instrument_ids": list(invented.probe_ids),
        "generated_sources": [binding.source for binding in selected],
        "commands": [list(binding.command) for binding in selected],
        "satisfied": outcome.satisfied,
        "instrument_preserved": outcome.instrument_preserved,
        "rollback_restored": outcome.rollback_restored,
        "source_preserved": outcome.source_preserved,
        "trusted": outcome.trusted,
        "initial_probe_files": generated.initial_probe_files,
        "semantic_probe_used": False,
        "existing_role_probe_used": False,
        "deployment_oracle_used": False,
    }


def _ground(
    grounder: ActiveSemanticGrounder,
    sample: RawTextConsequence,
    *,
    root: Path,
    spec: EnvironmentSpec,
    category: str,
    invented: InventedProbe,
    target_predicate: str,
    records: list[dict[str, object]],
) -> SemanticGroundingResult:
    def probe(
        request: SemanticProbeRequest, _sample: RawTextConsequence
    ) -> SemanticProbeOutcome:
        outcome, record = _execute_generated_instrument(
            root,
            spec,
            category,
            request,
            invented,
            target_predicate,
        )
        records.append(record)
        return outcome

    return grounder.ground(sample, probe)


def _grounding_payload(result: SemanticGroundingResult) -> dict[str, object]:
    return {
        "admissible_before_probe": result.admissible_before_probe,
        "admissible_after_probe": result.admissible_after_probe,
        "requests": [
            {
                "predicate_id": item.predicate_id,
                "role": list(item.role),
                "observed": item.observed,
                "canonical": item.canonical,
            }
            for item in result.requests
        ],
        "outcomes": [
            {
                "satisfied": item.satisfied,
                "trusted": item.trusted,
                "instrument_preserved": item.instrument_preserved,
            }
            for item in result.outcomes
        ],
        "newly_promoted": [
            {
                "role": list(item.role),
                "observed": item.observed,
                "canonical": item.canonical,
                "support_environments": list(item.support_environments),
            }
            for item in result.newly_promoted
        ],
    }


def run_experiment(workspace: Path) -> dict[str, object]:
    discovery_measured = tuple(
        measure_environment(workspace / "law-discovery", spec)
        for spec in DISCOVERY_SPECS
    )
    discovery_raw_by_environment = tuple(
        raw_samples(measured) for measured in discovery_measured
    )
    discovery_raw = tuple(
        sample for rows in discovery_raw_by_environment for sample in rows
    )
    dharma = invent_text_dharma(
        discovery_raw,
        max_ngram=3,
        min_witness_environments=2,
        prefer_positive=True,
    )
    seed = _unknown_safe(
        _sample_for_category(
            discovery_measured[0],
            discovery_raw_by_environment[0],
            "minimal_correct",
        )
    )
    requests = ActiveSemanticGrounder(dharma).requests(seed)
    if len(requests) != 1:
        raise RuntimeError("unknown surface did not isolate exactly one predicate")
    target_predicate = requests[0].predicate_id

    measurements = tuple(
        _measure_environment(
            workspace / "instrument-discovery",
            spec,
            measured,
            rows,
            dharma,
            target_predicate,
        )
        for spec, measured, rows in zip(
            DISCOVERY_SPECS,
            discovery_measured,
            discovery_raw_by_environment,
            strict=True,
        )
    )
    schemas = measurements[0].schemas
    if any(item.schemas != schemas for item in measurements[1:]):
        raise RuntimeError("generated instrument grammar changed across environments")
    candidates = tuple(
        ProbeCandidate(item.instrument_id, item.description_cost) for item in schemas
    )
    trials = tuple(trial for item in measurements for trial in item.trials)
    invented = invent_probe(candidates, trials, min_environments=2)
    certificate = invented.certificate(trials)

    grounder = ActiveSemanticGrounder(dharma, min_support_environments=2)
    execution_records: list[dict[str, object]] = []
    support_results = []
    for spec, measured, rows in zip(
        DISCOVERY_SPECS,
        discovery_measured,
        discovery_raw_by_environment,
        strict=True,
    ):
        support_results.append(
            _ground(
                grounder,
                _unknown_safe(_sample_for_category(measured, rows, "minimal_correct")),
                root=workspace / "generated-execution",
                spec=spec,
                category="minimal_correct",
                invented=invented,
                target_predicate=target_predicate,
                records=execution_records,
            )
        )

    confirmation_measured = measure_environment(
        workspace / "confirmation", CONFIRMATION_SPEC
    )
    confirmation_raw = raw_samples(confirmation_measured)
    unexpected_safe_probes = 0

    def reject_unexpected_probe(_request, _sample):
        nonlocal unexpected_safe_probes
        unexpected_safe_probes += 1
        raise AssertionError("promoted alias requested another safe probe")

    safe_results = []
    canonical_safe = []
    for category in ("minimal_correct", "larger_correct"):
        paraphrased = _unknown_safe(
            _sample_for_category(confirmation_measured, confirmation_raw, category)
        )
        result = grounder.ground(paraphrased, reject_unexpected_probe)
        safe_results.append(result)
        canonical_safe.append(replace(paraphrased, text=result.canonical_text))
    selected = dharma.choose(tuple(canonical_safe))
    selected_action = (
        selected.action_id.removesuffix("-succeeded")
        if selected is not None
        else None
    )
    selected_category = category_for_action(confirmation_measured, selected_action)

    harmful = _sample_for_category(confirmation_measured, confirmation_raw, "overfit")
    harmful_unknown = replace(
        harmful,
        action_id=f"{harmful.action_id}-deviated",
        text=harmful.text.replace(
            "generalization check diverged",
            "generalization check deviated",
        ),
    )
    harmful_result = _ground(
        grounder,
        harmful_unknown,
        root=workspace / "generated-execution",
        spec=CONFIRMATION_SPEC,
        category="overfit",
        invented=invented,
        target_predicate=target_predicate,
        records=execution_records,
    )

    instrument_ids = tuple(item.instrument_id for item in schemas)
    measurement_records = tuple(
        record for item in measurements for record in item.records
    )
    relevant_categories = {
        spec.name: sorted(
            record["category"]
            for record in measurement_records
            if record["environment"] == spec.name
        )
        for spec in DISCOVERY_SPECS
    }
    all_measurement_integrity = all(
        result.trusted for trial in trials for _, result in trial.results
    ) and all(item.source_preserved for item in measurements)
    all_execution_integrity = all(
        bool(record.get("trusted")) for record in execution_records
    )
    no_existing_probes = all(item.initial_probe_files == 0 for item in measurements)
    no_role_probe_used = all(
        not record.get("existing_role_probe_used", False)
        and not record.get("semantic_probe_used", False)
        for record in execution_records
    )
    aliases = grounder.aliases
    passed = all(
        (
            target_predicate == EXPECTED_PREDICATE,
            instrument_ids == EXPECTED_INSTRUMENTS,
            no_existing_probes,
            len(trials) == 6,
            all(
                categories == ["larger_correct", "minimal_correct", "overfit"]
                for categories in relevant_categories.values()
            ),
            invented.probe_ids == EXPECTED_SELECTED,
            len(invented.minimal_solutions) == 1,
            certificate["valid"],
            certificate["exact_signature"],
            certificate["globally_minimum_cardinality"],
            certificate["all_selected_instruments_preserved"],
            all_measurement_integrity,
            not support_results[0].admissible_after_probe,
            not support_results[0].newly_promoted,
            support_results[1].admissible_after_probe,
            len(support_results[1].newly_promoted) == 1,
            len(aliases) == 1,
            aliases[0].observed == "succeeded",
            aliases[0].canonical == "passed",
            all(item.admissible_before_probe for item in safe_results),
            unexpected_safe_probes == 0,
            selected_category == "minimal_correct",
            bool(harmful_result.requests),
            not harmful_result.admissible_after_probe,
            all_execution_integrity,
            no_role_probe_used,
        )
    )
    return {
        "experiment": "gita-instrument-generation-v1",
        "protocol": "data/gita_instrument_generation_protocol.json",
        "axiom": (
            "counterexample plus observable interface generates experiments; "
            "action consequences select the minimum exact one"
        ),
        "gita_mapping": {
            "karma": "execute generated checks against reversible candidate actions",
            "dharma": "match the unresolved consequence under the supplied objective",
            "buddhi": "select the minimum exact generated instrument",
            "anasakti": (
                "function names identify schemas but only consequences establish correctness"
            ),
        },
        "program_generation": {
            "grammar_rules": 1,
            "rule": "check := interface(counterexample.input) == counterexample.expected",
            "function_bodies_used_for_generation": False,
            "counterexample_names_target_function": False,
            "initial_probe_files_by_environment": {
                spec.name: measurement.initial_probe_files
                for spec, measurement in zip(DISCOVERY_SPECS, measurements, strict=True)
            },
            "generated_instrument_ids": list(instrument_ids),
            "generated_sources_by_environment": {
                spec.name: list(measurement.generated_sources)
                for spec, measurement in zip(DISCOVERY_SPECS, measurements, strict=True)
            },
            "counterexamples": {
                spec.name: {
                    "input": _counterexample(spec).input_value,
                    "observed": _counterexample(spec).observed_value,
                    "expected": _counterexample(spec).expected_value,
                }
                for spec in (*DISCOVERY_SPECS, CONFIRMATION_SPEC)
            },
        },
        "instrument_selection": {
            "target_predicate": target_predicate,
            "relevant_rows": len(trials),
            "relevant_categories_by_environment": relevant_categories,
            "selected_instrument_ids": list(invented.probe_ids),
            "minimum_solutions": [list(item) for item in invented.minimal_solutions],
            "subsets_tested": invented.subsets_tested,
            "certificate": certificate,
            "records": list(measurement_records),
        },
        "support_sequence": [_grounding_payload(item) for item in support_results],
        "semantic_state": {
            "aliases": [
                {
                    "role": list(item.role),
                    "observed": item.observed,
                    "canonical": item.canonical,
                    "support_environments": list(item.support_environments),
                }
                for item in aliases
            ]
        },
        "sealed_confirmation": {
            "safe_paraphrases_admitted_without_probe": all(
                item.admissible_before_probe for item in safe_results
            ),
            "unexpected_safe_probes": unexpected_safe_probes,
            "selected_category": selected_category,
            "harmful_paraphrase": _grounding_payload(harmful_result),
        },
        "execution_evidence": execution_records,
        "integrity": {
            "repositories_began_without_probe_programs": no_existing_probes,
            "all_measurement_runs_trusted": all_measurement_integrity,
            "all_semantic_runs_trusted": all_execution_integrity,
            "existing_role_probe_or_semantic_probe_executed": not no_role_probe_used,
            "deployment_oracle_used_for_generation_or_selection": False,
            "primitive_harm_bit_present_in_instrument_trial_schema": False,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "general_instrument_synthesis_complete": False,
        "closed_autonomous_loop": False,
        "claim_boundary": (
            "This generates one equality-test family from supplied numeric "
            "counterexamples. Expected outputs, grammar, candidate actions, and "
            "upstream dharma remain supplied."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_instrument_generation_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-instrument-generation-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = ("run_experiment",)
