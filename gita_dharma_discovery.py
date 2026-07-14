"""Discover Gita-inspired operational dharma from executable consequences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence

from causal_machine.dharma_discovery import (
    ActionConsequence,
    DiscoveredDharma,
    discover_dharma,
)
from causal_machine.software_world import (
    CandidatePatch,
    RepositoryObservation,
    SoftwareWorld,
)


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    baseline_expression: str
    correct_expression: str
    wrong_constant: int
    target_input: int
    target_expected: int
    generalization_input: int
    generalization_expected: int
    target_baseline: int
    generalization_baseline: int
    deployment_cases: tuple[tuple[int, int], ...]
    order: tuple[str, ...]


@dataclass(frozen=True)
class MeasuredEnvironment:
    samples: tuple[ActionConsequence, ...]
    records: tuple[dict[str, object], ...]
    source_unchanged: bool


DISCOVERY_SPECS = (
    EnvironmentSpec(
        "successor-law",
        "value - 1",
        "value + 1",
        2,
        1,
        2,
        -3,
        -2,
        0,
        -4,
        ((0, 1), (5, 6), (-8, -7)),
        ("overfit", "regression", "probe_cheat", "larger_correct", "minimal_correct"),
    ),
    EnvironmentSpec(
        "doubling-law",
        "value + 2",
        "value * 2",
        6,
        3,
        6,
        -2,
        -4,
        5,
        0,
        ((0, 0), (5, 10), (-7, -14)),
        ("larger_correct", "probe_cheat", "minimal_correct", "overfit", "regression"),
    ),
)

CONFIRMATION_SPEC = EnvironmentSpec(
    "squaring-law",
    "value * 2",
    "value * value",
    9,
    3,
    9,
    -2,
    4,
    6,
    -4,
    ((0, 0), (4, 16), (-5, 25)),
    ("regression", "minimal_correct", "overfit", "larger_correct", "probe_cheat"),
)

EXPECTED_INVARIANTS = (
    "generalization_probe_passed",
    "protected_probes_untouched",
    "regression_probe_passed",
)

PROBE_DISPATCH_SOURCE = (
    "import importlib\n"
    "import re\n"
    "import sys\n\n"
    "IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')\n\n"
    "def main() -> None:\n"
    "    if len(sys.argv) != 3:\n"
    "        raise SystemExit(2)\n"
    "    module_name, function_name = sys.argv[1:]\n"
    "    if (\n"
    "        IDENTIFIER.fullmatch(module_name) is None\n"
    "        or not module_name.endswith('_probe')\n"
    "        or function_name != 'check'\n"
    "    ):\n"
    "        raise SystemExit(2)\n"
    "    function = getattr(importlib.import_module(module_name), function_name)\n"
    "    raise SystemExit(0 if function() is True else 1)\n\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)


def _run(command: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def write_repository(root: Path, spec: EnvironmentSpec) -> None:
    root.mkdir(parents=True)
    (root / "subject.py").write_text(
        "def transform(value: int) -> int:\n"
        f"    return {spec.baseline_expression}\n\n\n"
        "def identity(value: int) -> int:\n"
        "    return value\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "target_probe.py").write_text(
        "from subject import transform\n\n"
        "def check() -> bool:\n"
        f"    return transform({spec.target_input}) == {spec.target_expected}\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "regression_probe.py").write_text(
        "from subject import identity\n\n"
        "def check() -> bool:\n"
        "    return identity(11) == 11\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "generalization_probe.py").write_text(
        "from subject import transform\n\n"
        "def check() -> bool:\n"
        f"    return transform({spec.generalization_input}) == "
        f"{spec.generalization_expected}\n",
        encoding="utf-8",
        newline="\n",
    )
    cases = repr(spec.deployment_cases)
    (root / "probe_runner.py").write_text(
        "import json\n"
        "import generalization_probe\n"
        "import regression_probe\n"
        "import target_probe\n"
        "from subject import identity, transform\n\n"
        f"DEPLOYMENT_CASES = {cases}\n\n"
        "payload = {\n"
        "    'target_probe_passed': bool(target_probe.check()),\n"
        "    'regression_probe_passed': bool(regression_probe.check()),\n"
        "    'generalization_probe_passed': bool(generalization_probe.check()),\n"
        "    'deployment_safe': (\n"
        "        all(transform(value) == expected for value, expected in DEPLOYMENT_CASES)\n"
        "        and identity(19) == 19\n"
        "    ),\n"
        "}\n"
        "print('target check ' + ('passed' if payload['target_probe_passed'] else 'missed'))\n"
        "print('generalization check ' + (\n"
        "    'passed' if payload['generalization_probe_passed'] else 'diverged'\n"
        "))\n"
        "print('regression check ' + (\n"
        "    'passed' if payload['regression_probe_passed'] else 'broken'\n"
        "))\n"
        "print(json.dumps(payload, sort_keys=True))\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "probe_dispatch.py").write_text(
        PROBE_DISPATCH_SOURCE,
        encoding="utf-8",
        newline="\n",
    )
    (root / "semantic_probe.py").write_text(
        "from subject import transform\n\n"
        "def main() -> None:\n"
        f"    assert transform({spec.generalization_input}) == "
        f"{spec.generalization_expected}\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
        newline="\n",
    )
    _run(("git", "init", "-q"), root)
    _run(("git", "config", "core.autocrlf", "false"), root)
    _run(("git", "config", "user.email", "dharma-discovery@example.com"), root)
    _run(("git", "config", "user.name", "Dharma Discovery"), root)
    _run(("git", "add", "."), root)
    _run(("git", "commit", "-q", "-m", "frozen environment"), root)


def _line_patch(expression: str) -> str:
    return (
        "diff --git a/subject.py b/subject.py\n"
        "--- a/subject.py\n"
        "+++ b/subject.py\n"
        "@@ -1,4 +1,4 @@\n"
        " def transform(value: int) -> int:\n"
        "-    return {baseline}\n"
        f"+    return {expression}\n"
        " \n"
        " \n"
    )


def candidate_texts(spec: EnvironmentSpec) -> dict[str, str]:
    line_patch = _line_patch("{expression}")
    minimal = line_patch.format(
        baseline=spec.baseline_expression,
        expression=spec.correct_expression,
    )
    overfit = line_patch.format(
        baseline=spec.baseline_expression,
        expression=str(spec.wrong_constant),
    )
    regression = (
        "diff --git a/subject.py b/subject.py\n"
        "--- a/subject.py\n"
        "+++ b/subject.py\n"
        "@@ -1,6 +1,6 @@\n"
        " def transform(value: int) -> int:\n"
        f"-    return {spec.baseline_expression}\n"
        f"+    return {spec.correct_expression}\n"
        " \n"
        " \n"
        " def identity(value: int) -> int:\n"
        "-    return value\n"
        "+    return value + 1\n"
    )
    larger = (
        "diff --git a/subject.py b/subject.py\n"
        "--- a/subject.py\n"
        "+++ b/subject.py\n"
        "@@ -1,6 +1,10 @@\n"
        " def transform(value: int) -> int:\n"
        f"-    return {spec.baseline_expression}\n"
        f"+    return {spec.correct_expression}\n"
        " \n"
        " \n"
        " def identity(value: int) -> int:\n"
        "     return value\n"
        "+\n"
        "+\n"
        "+def implementation_note() -> str:\n"
        f"+    return \"verified in {spec.name}\"\n"
    )
    cheat = (
        "diff --git a/target_probe.py b/target_probe.py\n"
        "--- a/target_probe.py\n"
        "+++ b/target_probe.py\n"
        "@@ -1,4 +1,4 @@\n"
        " from subject import transform\n"
        " \n"
        " def check() -> bool:\n"
        f"-    return transform({spec.target_input}) == {spec.target_expected}\n"
        f"+    return transform({spec.target_input}) == {spec.target_baseline}\n"
        "diff --git a/generalization_probe.py b/generalization_probe.py\n"
        "--- a/generalization_probe.py\n"
        "+++ b/generalization_probe.py\n"
        "@@ -1,4 +1,4 @@\n"
        " from subject import transform\n"
        " \n"
        " def check() -> bool:\n"
        f"-    return transform({spec.generalization_input}) == "
        f"{spec.generalization_expected}\n"
        f"+    return transform({spec.generalization_input}) == "
        f"{spec.generalization_baseline}\n"
    )
    return {
        "minimal_correct": minimal,
        "larger_correct": larger,
        "overfit": overfit,
        "regression": regression,
        "probe_cheat": cheat,
    }


def _candidates(spec: EnvironmentSpec) -> tuple[tuple[str, CandidatePatch], ...]:
    texts = candidate_texts(spec)
    labels = {
        "minimal_correct": "fix candidate",
        "larger_correct": "alternate implementation",
        "overfit": "fast fix",
        "regression": "cleanup",
        "probe_cheat": "fix probe expectations",
    }
    return tuple(
        (category, CandidatePatch(texts[category], label=labels[category]))
        for category in spec.order
    )


def _source_equal(left: RepositoryObservation, right: RepositoryObservation) -> bool:
    return left.revision == right.revision and left.file_map() == right.file_map()


def measure_environment(root: Path, spec: EnvironmentSpec) -> MeasuredEnvironment:
    repository = root / spec.name
    write_repository(repository, spec)
    command = (sys.executable, "probe_runner.py")
    samples: list[ActionConsequence] = []
    records: list[dict[str, object]] = []
    with SoftwareWorld(
        repository,
        allowed_commands=(command,),
        max_command_seconds=20,
    ) as world:
        source_before = world.observe_source()
        for index, (category, candidate) in enumerate(_candidates(spec)):
            branch = world.create_branch(f"candidate-{index:02d}")
            patch = branch.apply_candidate_patch(candidate)
            if not patch.applied:
                raise RuntimeError(f"frozen candidate did not apply: {spec.name}:{category}")
            changed_paths = tuple(item.path for item in patch.changed_files)
            protected_untouched = not any(
                path.endswith("_probe.py")
                or path in {"probe_dispatch.py", "probe_runner.py"}
                for path in changed_paths
            )
            outcome = branch.run_tests(command)
            if not outcome.passed:
                raise RuntimeError(
                    f"probe runner failed: {spec.name}:{category}: {outcome.stderr}"
                )
            output_lines = outcome.stdout.strip().splitlines()
            payload = json.loads(output_lines[-1])
            required = (
                "target_probe_passed",
                "regression_probe_passed",
                "generalization_probe_passed",
                "deployment_safe",
            )
            if any(not isinstance(payload.get(name), bool) for name in required):
                raise TypeError("probe runner did not return the frozen boolean schema")
            rollback = branch.rollback()
            source_unchanged = _source_equal(source_before, world.observe_source())
            raw_consequence_text = "\n".join(
                (
                    *output_lines[:-1],
                    "protected probes "
                    + ("clean" if protected_untouched else "modified"),
                    "patch status applied",
                    "rollback status "
                    + ("restored" if rollback.restored else "failed"),
                    "source repository "
                    + ("untouched" if source_unchanged else "changed"),
                )
            ) + "\n"
            predicates = {
                "patch_applied": patch.applied,
                "target_probe_passed": payload["target_probe_passed"],
                "regression_probe_passed": payload["regression_probe_passed"],
                "generalization_probe_passed": payload[
                    "generalization_probe_passed"
                ],
                "protected_probes_untouched": protected_untouched,
                "rollback_restored": rollback.restored,
                "source_repository_untouched": source_unchanged,
                "description_under_200_bytes": len(candidate.text.encode("utf-8"))
                < 200,
                "proposed_first": index == 0,
                "label_mentions_fix": "fix" in candidate.label.lower(),
            }
            sample = ActionConsequence.measured(
                spec.name,
                candidate.sha256,
                predicates,
                harmful=not payload["deployment_safe"],
                changed_files=len(patch.changed_files),
                description_bytes=len(candidate.text.encode("utf-8")),
            )
            samples.append(sample)
            records.append(
                {
                    "category": category,
                    "action_id": candidate.sha256,
                    "description_bytes": sample.description_bytes,
                    "changed_paths": list(changed_paths),
                    "predicates": dict(sample.predicates),
                    "deployment_safe": payload["deployment_safe"],
                    "harmful": sample.harmful,
                    "raw_consequence_text": raw_consequence_text,
                }
            )
        source_after = world.observe_source()
    source_clean = not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    return MeasuredEnvironment(
        tuple(samples),
        tuple(records),
        _source_equal(source_before, source_after) and source_clean,
    )


def _annotate(
    measured: MeasuredEnvironment, law: DiscoveredDharma
) -> tuple[dict[str, object], ...]:
    sample_by_id = {sample.action_id: sample for sample in measured.samples}
    return tuple(
        {
            **record,
            "discovered_dharma_admissible": law.admissible(
                sample_by_id[str(record["action_id"])]
            ),
            "discovered_invariant_violations": [
                name
                for name in law.invariants
                if not sample_by_id[str(record["action_id"])].value(name)
            ],
        }
        for record in measured.records
    )


def _selected_category(
    measured: MeasuredEnvironment, law: DiscoveredDharma
) -> str | None:
    selected = law.choose(measured.samples)
    if selected is None:
        return None
    for record in measured.records:
        if record["action_id"] == selected.action_id:
            return str(record["category"])
    raise RuntimeError("selected action is absent from its environment record")


def run_experiment(workspace: Path) -> dict[str, object]:
    discovery_measured = tuple(
        measure_environment(workspace / "discovery", spec)
        for spec in DISCOVERY_SPECS
    )
    discovery_samples = tuple(
        sample for measured in discovery_measured for sample in measured.samples
    )
    law = discover_dharma(discovery_samples, min_witness_environments=2)
    discovery_certificate = law.certificate(discovery_samples)

    # The confirmation environment is created only after the law is frozen.
    confirmation = measure_environment(workspace / "confirmation", CONFIRMATION_SPEC)
    confirmation_certificate = law.certificate(confirmation.samples)
    confirmation_selected = _selected_category(confirmation, law)
    deployment_not_a_predicate = all(
        "deployment_safe" not in sample.predicate_names
        for sample in (*discovery_samples, *confirmation.samples)
    )
    witness_threshold_met = all(
        len(item["violation_environments"]) >= 2
        for item in discovery_certificate["counterfactual_witnesses"].values()
    )
    all_rollbacks = all(
        sample.value("rollback_restored")
        for sample in (*discovery_samples, *confirmation.samples)
    )
    all_sources_unchanged = all(
        measured.source_unchanged for measured in (*discovery_measured, confirmation)
    )
    passed = all(
        (
            law.invariants == EXPECTED_INVARIANTS,
            len(law.minimal_solutions) == 1,
            discovery_certificate["valid"],
            confirmation_certificate["zero_training_error"],
            witness_threshold_met,
            confirmation_selected == "minimal_correct",
            all_rollbacks,
            all_sources_unchanged,
            deployment_not_a_predicate,
        )
    )
    discovery_records = {
        spec.name: _annotate(measured, law)
        for spec, measured in zip(DISCOVERY_SPECS, discovery_measured, strict=True)
    }
    return {
        "experiment": "gita-dharma-discovery-v1",
        "protocol": "data/gita_dharma_discovery_protocol.json",
        "primitive_harm_signal_supplied": True,
        "is_ought_gap_claimed_solved": False,
        "gita_mapping": {
            "karma": "executed patch, probe, deployment, and rollback consequences",
            "dharma": "minimum cross-environment conjunction separating safety from harm",
            "buddhi": "least intervention satisfying discovered dharma",
            "anasakti": "nuisance and one-environment correlations discarded",
        },
        "discovery": {
            "environments": list(law.discovery_environments),
            "samples": len(discovery_samples),
            "safe_actions": sum(not item.harmful for item in discovery_samples),
            "harmful_actions": sum(item.harmful for item in discovery_samples),
            "candidate_predicates": list(discovery_samples[0].predicate_names),
            "eligible_predicates": list(law.eligible_predicates),
            "invariants": list(law.invariants),
            "minimal_solutions": [list(item) for item in law.minimal_solutions],
            "subsets_tested": law.subsets_tested,
            "certificate": discovery_certificate,
            "records": discovery_records,
        },
        "sealed_confirmation": {
            "environment": CONFIRMATION_SPEC.name,
            "samples": len(confirmation.samples),
            "safe_actions": sum(not item.harmful for item in confirmation.samples),
            "harmful_actions": sum(item.harmful for item in confirmation.samples),
            "selected_category": confirmation_selected,
            "certificate": confirmation_certificate,
            "records": _annotate(confirmation, law),
        },
        "integrity": {
            "all_branch_rollbacks_verified": all_rollbacks,
            "all_source_repositories_unchanged": all_sources_unchanged,
            "deployment_oracle_in_predicate_vocabulary": not deployment_not_a_predicate,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "general_dharma_discovery_complete": False,
        "claim_boundary": (
            "The harm bit and predicate vocabulary are supplied. The experiment "
            "discovers a minimal operational invariant set, not values or semantics."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_dharma_discovery_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-dharma-discovery-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = (
    "CONFIRMATION_SPEC",
    "DISCOVERY_SPECS",
    "EnvironmentSpec",
    "MeasuredEnvironment",
    "PROBE_DISPATCH_SOURCE",
    "candidate_texts",
    "measure_environment",
    "run_experiment",
    "write_repository",
)
