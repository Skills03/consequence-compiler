"""Invent and transfer the smallest executable probe for an unknown text atom."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Mapping, Sequence

from causal_machine.active_semantics import (
    ActiveSemanticGrounder,
    SemanticGroundingResult,
    SemanticProbeOutcome,
    SemanticProbeRequest,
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
    EnvironmentSpec,
    MeasuredEnvironment,
    candidate_texts,
    measure_environment,
    write_repository,
)
from gita_text_predicate_invention import category_for_action, raw_samples


EXPECTED_CANDIDATES = (
    "generalization_probe:check",
    "regression_probe:check",
    "target_probe:check",
)
EXPECTED_PROBE = ("generalization_probe:check",)
EXPECTED_PREDICATE = "present:t:generalization_check_passed"


@dataclass(frozen=True)
class ProbeEnvironmentMeasurement:
    candidates: tuple[ProbeCandidate, ...]
    trials: tuple[ProbeTrial, ...]
    records: tuple[dict[str, object], ...]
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


def enumerate_probe_candidates(
    observation: RepositoryObservation,
) -> tuple[ProbeCandidate, ...]:
    """Enumerate finite top-level Boolean checks without reading their bodies."""
    candidates = []
    for symbol in observation.python_symbols:
        path = symbol.path.replace("\\", "/")
        if (
            "/" in path
            or not path.endswith("_probe.py")
            or symbol.kind != "function"
            or symbol.name != "check"
            or symbol.qualified_name != "check"
        ):
            continue
        module = Path(path).stem
        probe_id = f"{module}:check"
        candidates.append(ProbeCandidate(probe_id, len(probe_id.encode("utf-8"))))
    result = tuple(sorted(candidates, key=lambda item: item.probe_id))
    if len({item.probe_id for item in result}) != len(result):
        raise ValueError("repository contains duplicate probe identifiers")
    return result


def _probe_command(probe_id: str) -> tuple[str, ...]:
    module, separator, function = probe_id.partition(":")
    if not separator or not module or not function:
        raise ValueError(f"invalid probe identifier: {probe_id!r}")
    return sys.executable, "probe_dispatch.py", module, function


def _probe_path(probe_id: str) -> str:
    return f"{probe_id.partition(':')[0]}.py"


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
    if target_predicate not in dharma.law.invariants:
        raise ValueError("target predicate is not part of the discovered dharma")
    other_invariants = tuple(
        name for name in dharma.law.invariants if name != target_predicate
    )
    return tuple(
        sample
        for sample in samples
        if all(dharma.project(sample).value(name) for name in other_invariants)
    )


def _measure_probe_environment(
    root: Path,
    spec: EnvironmentSpec,
    measured: MeasuredEnvironment,
    samples: Sequence[RawTextConsequence],
    dharma: InventedTextDharma,
    target_predicate: str,
) -> ProbeEnvironmentMeasurement:
    repository = root / spec.name
    write_repository(repository, spec)
    candidates = enumerate_probe_candidates(observe_repository(repository))
    commands = tuple(_probe_command(item.probe_id) for item in candidates)
    relevant = _relevant_samples(dharma, target_predicate, samples)
    trials: list[ProbeTrial] = []
    records: list[dict[str, object]] = []
    with SoftwareWorld(
        repository,
        allowed_commands=commands,
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        for action_index, sample in enumerate(relevant):
            category = category_for_action(measured, sample.action_id)
            if category is None:
                raise RuntimeError("relevant action has no category")
            patch_candidate = CandidatePatch(
                candidate_texts(spec)[category],
                label=category,
            )
            projected = dharma.project(sample)
            probe_results: dict[str, ProbeResult] = {}
            probe_records: dict[str, object] = {}
            for probe_index, candidate in enumerate(candidates):
                branch = world.create_branch(
                    f"measure-{action_index:02d}-{probe_index:02d}"
                )
                patch = branch.apply_candidate_patch(patch_candidate)
                if not patch.applied:
                    raise RuntimeError(
                        f"frozen patch failed: {spec.name}:{category}"
                    )
                command = _probe_command(candidate.probe_id)
                command_outcome = branch.run_tests(command)
                changed_paths = {item.path for item in patch.changed_files}
                no_command_delta = command_outcome.changed_files == patch.changed_files
                instrument_preserved = (
                    _probe_path(candidate.probe_id) not in changed_paths
                    and "probe_dispatch.py" not in changed_paths
                    and no_command_delta
                )
                rollback = branch.rollback()
                source_preserved = (
                    _source_equal(source_before, world.observe_source())
                    and not _run(("git", "status", "--porcelain"), repository)
                    .stdout.strip()
                )
                probe_result = ProbeResult(
                    command_outcome.passed,
                    instrument_preserved,
                    rollback.restored,
                    source_preserved,
                )
                probe_results[candidate.probe_id] = probe_result
                probe_records[candidate.probe_id] = {
                    "passed": probe_result.passed,
                    "instrument_preserved": probe_result.instrument_preserved,
                    "rollback_restored": probe_result.rollback_restored,
                    "source_preserved": probe_result.source_preserved,
                    "trusted": probe_result.trusted,
                    "command": list(command),
                }
            trial = ProbeTrial.measured(
                spec.name,
                sample.action_id,
                projected.value(target_predicate),
                probe_results,
            )
            trials.append(trial)
            records.append(
                {
                    "environment": spec.name,
                    "category": category,
                    "action_id": sample.action_id,
                    "target_satisfied": trial.target_satisfied,
                    "other_dharma_clauses_satisfied": True,
                    "probes": probe_records,
                }
            )
        source_after = world.observe_source()
    source_preserved = (
        _source_equal(source_before, source_after)
        and not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    )
    return ProbeEnvironmentMeasurement(
        candidates,
        tuple(trials),
        tuple(records),
        source_preserved,
    )


def _execute_invented_probe(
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
            "predicate_id": request.predicate_id,
            "supported": False,
            "satisfied": False,
            "semantic_probe_used": False,
            "deployment_oracle_used": False,
        }
    repository = root / f"{spec.name}-{category}-{request.observed}"
    write_repository(repository, spec)
    commands = tuple(_probe_command(probe_id) for probe_id in invented.probe_ids)
    candidate = CandidatePatch(candidate_texts(spec)[category], label=category)
    with SoftwareWorld(
        repository,
        allowed_commands=commands,
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        branch = world.create_branch("invented-probe")
        patch = branch.apply_candidate_patch(candidate)
        if not patch.applied:
            raise RuntimeError(f"frozen patch failed: {spec.name}:{category}")
        outcomes = tuple(branch.run_tests(command) for command in commands)
        changed_paths = {item.path for item in patch.changed_files}
        instrument_preserved = all(
            _probe_path(probe_id) not in changed_paths
            for probe_id in invented.probe_ids
        ) and "probe_dispatch.py" not in changed_paths
        no_command_delta = all(
            outcome.changed_files == patch.changed_files for outcome in outcomes
        )
        instrument_preserved = instrument_preserved and no_command_delta
        rollback = branch.rollback()
        source_after = world.observe_source()
    source_preserved = (
        _source_equal(source_before, source_after)
        and not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    )
    satisfied = all(outcome.passed for outcome in outcomes)
    outcome = SemanticProbeOutcome(
        satisfied,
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
        "probe_ids": list(invented.probe_ids),
        "commands": [list(command) for command in commands],
        "satisfied": outcome.satisfied,
        "instrument_preserved": outcome.instrument_preserved,
        "rollback_restored": outcome.rollback_restored,
        "source_preserved": outcome.source_preserved,
        "trusted": outcome.trusted,
        "semantic_probe_used": False,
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
        outcome, record = _execute_invented_probe(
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
        "probe_requests": [
            {
                "predicate_id": item.predicate_id,
                "role": list(item.role),
                "observed": item.observed,
                "canonical": item.canonical,
            }
            for item in result.requests
        ],
        "probe_outcomes": [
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
    affirmative = invent_text_dharma(
        discovery_raw,
        max_ngram=3,
        min_witness_environments=2,
        prefer_positive=True,
    )

    seed_safe = _sample_for_category(
        discovery_measured[0],
        discovery_raw_by_environment[0],
        "minimal_correct",
    )
    seed_requests = ActiveSemanticGrounder(affirmative).requests(
        _unknown_safe(seed_safe)
    )
    if len(seed_requests) != 1:
        raise RuntimeError("unknown surface did not isolate exactly one predicate")
    target_predicate = seed_requests[0].predicate_id

    probe_measurements = tuple(
        _measure_probe_environment(
            workspace / "probe-discovery",
            spec,
            measured,
            rows,
            affirmative,
            target_predicate,
        )
        for spec, measured, rows in zip(
            DISCOVERY_SPECS,
            discovery_measured,
            discovery_raw_by_environment,
            strict=True,
        )
    )
    candidates = probe_measurements[0].candidates
    if any(item.candidates != candidates for item in probe_measurements[1:]):
        raise RuntimeError("probe vocabulary changed across discovery environments")
    probe_trials = tuple(
        trial for measurement in probe_measurements for trial in measurement.trials
    )
    invented = invent_probe(candidates, probe_trials, min_environments=2)
    probe_certificate = invented.certificate(probe_trials)

    grounder = ActiveSemanticGrounder(affirmative, min_support_environments=2)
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
                root=workspace / "semantic-execution",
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
    selected = affirmative.choose(tuple(canonical_safe))
    selected_action = (
        selected.action_id.removesuffix("-succeeded")
        if selected is not None
        else None
    )
    selected_category = category_for_action(confirmation_measured, selected_action)

    harmful = _sample_for_category(
        confirmation_measured,
        confirmation_raw,
        "overfit",
    )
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
        root=workspace / "semantic-execution",
        spec=CONFIRMATION_SPEC,
        category="overfit",
        invented=invented,
        target_predicate=target_predicate,
        records=execution_records,
    )

    aliases = grounder.aliases
    candidate_ids = tuple(item.probe_id for item in candidates)
    discovery_records = tuple(
        record
        for measurement in probe_measurements
        for record in measurement.records
    )
    all_discovery_integrity = all(
        result.trusted
        for trial in probe_trials
        for _, result in trial.results
    ) and all(item.source_preserved for item in probe_measurements)
    all_execution_integrity = all(
        bool(record.get("trusted")) for record in execution_records
    )
    all_commands = [
        command
        for record in discovery_records
        for probe in record["probes"].values()
        for command in (probe["command"],)
    ] + [
        command
        for record in execution_records
        for command in record.get("commands", [])
    ]
    semantic_probe_unused = all(
        "semantic_probe.py" not in command for command in all_commands
    )
    deployment_unused = all(
        "probe_runner.py" not in command for command in all_commands
    ) and all(
        not record.get("deployment_oracle_used", False)
        for record in execution_records
    )
    relevant_categories = {
        record["environment"]: {
            local["category"]
            for local in discovery_records
            if local["environment"] == record["environment"]
        }
        for record in discovery_records
    }
    expected_relevant = {"minimal_correct", "larger_correct", "overfit"}
    passed = all(
        (
            target_predicate == EXPECTED_PREDICATE,
            candidate_ids == EXPECTED_CANDIDATES,
            all(value == expected_relevant for value in relevant_categories.values()),
            invented.probe_ids == EXPECTED_PROBE,
            len(invented.minimal_solutions) == 1,
            probe_certificate["valid"],
            probe_certificate["exact_signature"],
            probe_certificate["globally_minimum_cardinality"],
            probe_certificate["all_selected_instruments_preserved"],
            all_discovery_integrity,
            not support_results[0].admissible_after_probe,
            not support_results[0].newly_promoted,
            support_results[1].admissible_after_probe,
            len(support_results[1].newly_promoted) == 1,
            len(aliases) == 1,
            aliases[0].role == ("generalization", "check"),
            aliases[0].observed == "succeeded",
            aliases[0].canonical == "passed",
            len(aliases[0].support_environments) == 2,
            all(item.admissible_before_probe for item in safe_results),
            unexpected_safe_probes == 0,
            selected_category == "minimal_correct",
            bool(harmful_result.requests),
            not harmful_result.admissible_after_probe,
            all_execution_integrity,
            semantic_probe_unused,
            deployment_unused,
        )
    )
    return {
        "experiment": "gita-probe-invention-v1",
        "protocol": "data/gita_probe_invention_protocol.json",
        "axiom": (
            "invent the smallest preserved action instrument matching the unresolved "
            "consequence after all other dharma clauses hold"
        ),
        "gita_mapping": {
            "karma": "black-box execution signatures of repository checks",
            "dharma": "the unresolved affirmative consequence predicate",
            "buddhi": "minimum exact conjunction after behavioral quotienting",
            "anasakti": "probe names and redundant instruments do not determine selection",
        },
        "probe_invention": {
            "target_predicate": target_predicate,
            "candidate_source": (
                "repository-observed top-level check functions in *_probe.py"
            ),
            "candidate_ids": list(candidate_ids),
            "candidate_count": len(candidates),
            "relevant_rows": len(probe_trials),
            "relevant_categories_by_environment": {
                key: sorted(value) for key, value in relevant_categories.items()
            },
            "selected_probe_ids": list(invented.probe_ids),
            "equivalent_candidates_removed": invented.equivalent_candidate_count,
            "representative_candidates": [
                item.probe_id for item in invented.representative_candidates
            ],
            "minimum_solutions": [list(item) for item in invented.minimal_solutions],
            "subsets_tested": invented.subsets_tested,
            "certificate": probe_certificate,
            "records": list(discovery_records),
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
        "probe_execution_evidence": execution_records,
        "integrity": {
            "all_discovery_probe_runs_trusted": all_discovery_integrity,
            "all_semantic_probe_runs_trusted": all_execution_integrity,
            "semantic_probe_py_executed": not semantic_probe_unused,
            "deployment_oracle_used_for_probe_selection_or_grounding": (
                not deployment_unused
            ),
            "primitive_harm_bit_present_in_probe_trial_schema": False,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "general_probe_invention_complete": False,
        "claim_boundary": (
            "The system selects and composes a probe from a supplied finite "
            "repository vocabulary. It does not yet invent arbitrary test programs, "
            "values, or unrestricted semantics."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_probe_invention_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-probe-invention-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = (
    "enumerate_probe_candidates",
    "run_experiment",
)
