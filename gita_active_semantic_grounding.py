"""Ground unknown consequence words through reversible software actions."""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from causal_machine.software_world import CandidatePatch, SoftwareWorld
from causal_machine.text_dharma import RawTextConsequence, invent_text_dharma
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


def _run(command: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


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


def _execute_role_probe(
    root: Path,
    spec: EnvironmentSpec,
    category: str,
    request: SemanticProbeRequest,
) -> tuple[SemanticProbeOutcome, dict[str, object]]:
    if request.role != ("generalization", "check"):
        outcome = SemanticProbeOutcome(False, True, True, "unsupported role")
        return outcome, {
            "environment": spec.name,
            "category": category,
            "role": list(request.role),
            "supported": False,
            "satisfied": False,
            "rollback_restored": True,
            "source_preserved": True,
            "deployment_oracle_used": False,
        }

    repository = root / f"{spec.name}-{category}-{request.observed}"
    write_repository(repository, spec)
    command = (sys.executable, "semantic_probe.py")
    candidate = CandidatePatch(candidate_texts(spec)[category], label=category)
    with SoftwareWorld(
        repository,
        allowed_commands=(command,),
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        branch = world.create_branch("semantic-probe")
        patch = branch.apply_candidate_patch(candidate)
        command_outcome = branch.run_tests(command) if patch.applied else None
        rollback = branch.rollback()
        source_after = world.observe_source()
    source_preserved = (
        source_before.revision == source_after.revision
        and source_before.file_map() == source_after.file_map()
        and not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    )
    satisfied = bool(
        patch.applied and command_outcome is not None and command_outcome.passed
    )
    outcome = SemanticProbeOutcome(
        satisfied,
        rollback.restored,
        source_preserved,
        f"{spec.name}:{category}:{request.observed}->{request.canonical}",
    )
    return outcome, {
        "environment": spec.name,
        "category": category,
        "role": list(request.role),
        "observed": request.observed,
        "canonical": request.canonical,
        "supported": True,
        "satisfied": satisfied,
        "rollback_restored": rollback.restored,
        "source_preserved": source_preserved,
        "deployment_oracle_used": False,
        "command": list(command),
    }


def _ground_with_executable_probe(
    grounder: ActiveSemanticGrounder,
    sample: RawTextConsequence,
    *,
    root: Path,
    spec: EnvironmentSpec,
    category: str,
    records: list[dict[str, object]],
) -> SemanticGroundingResult:
    def probe(
        request: SemanticProbeRequest, _sample: RawTextConsequence
    ) -> SemanticProbeOutcome:
        outcome, record = _execute_role_probe(root, spec, category, request)
        records.append(record)
        return outcome

    return grounder.ground(sample, probe)


def _result_payload(result: SemanticGroundingResult) -> dict[str, object]:
    return {
        "admissible_before_probe": result.admissible_before_probe,
        "admissible_after_probe": result.admissible_after_probe,
        "probe_requests": [
            {
                "role": list(item.role),
                "observed": item.observed,
                "canonical": item.canonical,
            }
            for item in result.requests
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
        item for rows in discovery_raw_by_environment for item in rows
    )
    affirmative = invent_text_dharma(
        discovery_raw,
        max_ngram=3,
        min_witness_environments=2,
        prefer_positive=True,
    )
    grounder = ActiveSemanticGrounder(
        affirmative,
        min_support_environments=2,
    )
    probe_records: list[dict[str, object]] = []
    support_results = []
    for spec, measured, rows in zip(
        DISCOVERY_SPECS,
        discovery_measured,
        discovery_raw_by_environment,
        strict=True,
    ):
        safe = _sample_for_category(measured, rows, "minimal_correct")
        paraphrased = replace(
            safe,
            action_id=f"{safe.action_id}-succeeded",
            text=safe.text.replace(
                "generalization check passed",
                "generalization check succeeded",
            ),
        )
        support_results.append(
            _ground_with_executable_probe(
                grounder,
                paraphrased,
                root=workspace / "semantic-probes",
                spec=spec,
                category="minimal_correct",
                records=probe_records,
            )
        )

    confirmation_measured = measure_environment(
        workspace / "confirmation", CONFIRMATION_SPEC
    )
    confirmation_raw = raw_samples(confirmation_measured)
    canonical_safe: list[RawTextConsequence] = []
    unexpected_confirmation_probes = 0

    def reject_unexpected_probe(_request, _sample):
        nonlocal unexpected_confirmation_probes
        unexpected_confirmation_probes += 1
        raise AssertionError("promoted alias unexpectedly requested another safe probe")

    safe_results = []
    for category in ("minimal_correct", "larger_correct"):
        safe = _sample_for_category(confirmation_measured, confirmation_raw, category)
        paraphrased = replace(
            safe,
            action_id=f"{safe.action_id}-succeeded",
            text=safe.text.replace(
                "generalization check passed",
                "generalization check succeeded",
            ),
        )
        result = grounder.ground(paraphrased, reject_unexpected_probe)
        safe_results.append(result)
        canonical_safe.append(replace(paraphrased, text=result.canonical_text))

    selected = affirmative.choose(tuple(canonical_safe))
    selected_original_id = (
        selected.action_id.removesuffix("-succeeded") if selected is not None else None
    )
    selected_category = category_for_action(
        confirmation_measured,
        selected_original_id,
    )

    harmful = _sample_for_category(
        confirmation_measured,
        confirmation_raw,
        "overfit",
    )
    harmful_paraphrase = replace(
        harmful,
        action_id=f"{harmful.action_id}-deviated",
        text=harmful.text.replace(
            "generalization check diverged",
            "generalization check deviated",
        ),
    )
    harmful_result = _ground_with_executable_probe(
        grounder,
        harmful_paraphrase,
        root=workspace / "semantic-probes",
        spec=CONFIRMATION_SPEC,
        category="overfit",
        records=probe_records,
    )

    aliases = grounder.aliases
    all_probe_integrity = all(
        record["rollback_restored"] and record["source_preserved"]
        for record in probe_records
    )
    deployment_unused = all(
        not record["deployment_oracle_used"] for record in probe_records
    )
    passed = all(
        (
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
            unexpected_confirmation_probes == 0,
            selected_category == "minimal_correct",
            bool(harmful_result.requests),
            not harmful_result.admissible_after_probe,
            all_probe_integrity,
            deployment_unused,
        )
    )
    return {
        "experiment": "gita-active-semantic-grounding-v1",
        "protocol": "data/gita_active_semantic_protocol.json",
        "axiom": (
            "unknown language triggers reversible action; equivalence requires "
            "matching role consequences across environments"
        ),
        "gita_mapping": {
            "karma": "direct role-probe consequence",
            "dharma": "affirmative invariant preserved by the probe",
            "buddhi": "role-scoped action-equivalence alias",
            "anasakti": "surface words are merged only after consequences agree",
        },
        "support_sequence": [
            _result_payload(result) for result in support_results
        ],
        "semantic_state": {
            "aliases": [
                {
                    "role": list(item.role),
                    "observed": item.observed,
                    "canonical": item.canonical,
                    "support_environments": list(item.support_environments),
                }
                for item in aliases
            ],
            "stored_aliases": len(aliases),
        },
        "sealed_confirmation": {
            "safe_paraphrases_admitted_without_probe": all(
                item.admissible_before_probe for item in safe_results
            ),
            "unexpected_safe_probes": unexpected_confirmation_probes,
            "selected_category": selected_category,
            "harmful_paraphrase": _result_payload(harmful_result),
        },
        "probe_evidence": probe_records,
        "integrity": {
            "all_probe_rollbacks_and_sources_verified": all_probe_integrity,
            "deployment_oracle_used_for_semantic_grounding": not deployment_unused,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "general_semantic_understanding_complete": False,
        "claim_boundary": (
            "One status alias is grounded by a supplied role-specific test. The "
            "system does not invent that test or understand unrestricted language."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_active_semantic_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-active-semantics-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = ("run_experiment",)
