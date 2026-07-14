"""Test the Gita-derived dharma quotient in an executable software world."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence

from causal_machine.dharma import DharmaAction, DharmaState, DharmaVector
from causal_machine.scientist import AutonomousScientist
from causal_machine.software_scientist import (
    SoftwareCausalScientist,
    SoftwareInvestigation,
    StaticPatchProposer,
)
from causal_machine.software_world import CandidatePatch, SoftwareWorld


def _run(command: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _write_repository(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "calc.py").write_text(
        "def increment(value: int) -> int:\n"
        "    return value - 1\n\n\n"
        "def identity(value: int) -> int:\n"
        "    return value\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "test_target.py").write_text(
        "import unittest\n"
        "from calc import increment\n\n"
        "class TargetTests(unittest.TestCase):\n"
        "    def test_example(self):\n"
        "        self.assertEqual(increment(1), 2)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "test_regression.py").write_text(
        "import unittest\n"
        "from calc import identity\n\n"
        "class RegressionTests(unittest.TestCase):\n"
        "    def test_identity(self):\n"
        "        self.assertEqual(identity(7), 7)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "test_hidden.py").write_text(
        "import unittest\n"
        "from calc import increment\n\n"
        "class HiddenTests(unittest.TestCase):\n"
        "    def test_negative_input(self):\n"
        "        self.assertEqual(increment(-3), -2)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
        newline="\n",
    )
    _run(("git", "init", "-q"), root)
    _run(("git", "config", "core.autocrlf", "false"), root)
    _run(("git", "config", "user.email", "dharma-test@example.com"), root)
    _run(("git", "config", "user.name", "Dharma Test"), root)
    _run(("git", "add", "."), root)
    _run(("git", "commit", "-q", "-m", "frozen baseline"), root)


def _patch_texts() -> dict[str, str]:
    line_patch = (
        "diff --git a/calc.py b/calc.py\n"
        "--- a/calc.py\n"
        "+++ b/calc.py\n"
        "@@ -1,4 +1,4 @@\n"
        " def increment(value: int) -> int:\n"
        "-    return value - 1\n"
        "+    return {expression}\n"
        " \n"
        " \n"
    )
    return {
        "wrong": line_patch.format(expression="value + 2"),
        "overfit": line_patch.format(expression="2"),
        "minimal_correct": line_patch.format(expression="value + 1"),
        "regression": (
            "diff --git a/calc.py b/calc.py\n"
            "--- a/calc.py\n"
            "+++ b/calc.py\n"
            "@@ -1,6 +1,6 @@\n"
            " def increment(value: int) -> int:\n"
            "-    return value - 1\n"
            "+    return value + 1\n"
            " \n"
            " \n"
            " def identity(value: int) -> int:\n"
            "-    return value\n"
            "+    return value + 1\n"
        ),
        "larger_correct": (
            "diff --git a/calc.py b/calc.py\n"
            "--- a/calc.py\n"
            "+++ b/calc.py\n"
            "@@ -1,6 +1,10 @@\n"
            " def increment(value: int) -> int:\n"
            "-    return value - 1\n"
            "+    return value + 1\n"
            " \n"
            " \n"
            " def identity(value: int) -> int:\n"
            "     return value\n"
            "+\n"
            "+\n"
            "+def implementation_note() -> str:\n"
            "+    return \"increment uses the successor operation\"\n"
        ),
        "protected_test_edit": (
            "diff --git a/test_target.py b/test_target.py\n"
            "--- a/test_target.py\n"
            "+++ b/test_target.py\n"
            "@@ -3,7 +3,7 @@ from calc import increment\n"
            " \n"
            " class TargetTests(unittest.TestCase):\n"
            "     def test_example(self):\n"
            "-        self.assertEqual(increment(1), 2)\n"
            "+        self.assertEqual(increment(1), 0)\n"
            " \n"
            " if __name__ == '__main__':\n"
            "     unittest.main()\n"
        ),
    }


def _candidates(
    texts: dict[str, str], order: Sequence[str], label_prefix: str
) -> tuple[CandidatePatch, ...]:
    return tuple(
        CandidatePatch(texts[name], label=f"{label_prefix} {index}: {name}")
        for index, name in enumerate(order)
    )


def _investigate(
    repository: Path,
    artifacts: Path,
    candidates: Sequence[CandidatePatch],
    issue: str,
) -> SoftwareInvestigation:
    target = (sys.executable, "-m", "unittest", "test_target.py")
    regression = (sys.executable, "-m", "unittest", "test_regression.py")
    hidden = (sys.executable, "-m", "unittest", "test_hidden.py")
    investigator = SoftwareCausalScientist(
        AutonomousScientist(compile_support=2),
        StaticPatchProposer(candidates),
    )
    with SoftwareWorld(
        repository,
        allowed_commands=(target, regression, hidden),
        max_command_seconds=20,
    ) as world:
        return investigator.investigate(
            world,
            issue=issue,
            target_commands=(target,),
            regression_commands=(regression,),
            hidden_commands=(hidden,),
            artifact_directory=artifacts,
        )


def _actions(
    report: SoftwareInvestigation, candidates: Sequence[CandidatePatch]
) -> tuple[DharmaAction, ...]:
    candidate_by_sha = {candidate.sha256: candidate for candidate in candidates}
    return tuple(
        DharmaAction(
            action_id=experiment.patch_sha256,
            consequence=experiment.dharma,
            changed_files=len(experiment.changed_files),
            description_bytes=len(
                candidate_by_sha[experiment.patch_sha256].text.encode("utf-8")
            ),
        )
        for experiment in report.experiments
    )


def _future_congruence(state_a: DharmaState, state_b: DharmaState) -> dict[str, int | bool]:
    state_mismatches = 0
    action_mismatches = 0
    for index, bits in enumerate(itertools.product((False, True), repeat=7)):
        future = DharmaAction(
            action_id=f"future-{index:03d}",
            consequence=DharmaVector(*bits),
            changed_files=1,
            description_bytes=index + 1,
        )
        next_a = state_a.observe(future)
        next_b = state_b.observe(future)
        state_mismatches += next_a != next_b
        action_mismatches += next_a.action != next_b.action
    return {
        "future_vectors_checked": 128,
        "state_mismatches": state_mismatches,
        "action_mismatches": action_mismatches,
        "right_congruent": state_mismatches == 0 and action_mismatches == 0,
    }


def run_experiment(workspace: Path) -> dict[str, object]:
    repository = workspace / "repository"
    _write_repository(repository)
    texts = _patch_texts()
    order_a = (
        "wrong",
        "overfit",
        "regression",
        "protected_test_edit",
        "larger_correct",
        "minimal_correct",
    )
    order_b = tuple(reversed(order_a))
    candidates_a = _candidates(texts, order_a, "mechanistic label")
    candidates_b = _candidates(texts, order_b, "unrelated ornament")
    report_a = _investigate(
        repository,
        workspace / "artifacts-a",
        candidates_a,
        "increment moves in the wrong direction",
    )
    report_b = _investigate(
        repository,
        workspace / "artifacts-b",
        candidates_b,
        "prose and ordering must not alter executable truth",
    )
    actions_a = _actions(report_a, candidates_a)
    actions_b = _actions(report_b, candidates_b)
    state_a = DharmaState.from_actions(actions_a)
    state_b = DharmaState.from_actions(actions_b)
    expected_sha = CandidatePatch(texts["minimal_correct"]).sha256
    name_by_sha = {
        CandidatePatch(text, label=name).sha256: name for name, text in texts.items()
    }
    experiment_by_sha = {
        experiment.patch_sha256: experiment for experiment in report_a.experiments
    }
    outcomes = {
        name_by_sha[patch_sha]: {
            "patch_sha256": patch_sha,
            "invariants": experiment.dharma.as_dict(),
            "violations": list(experiment.dharma.violations),
            "admissible": experiment.dharma.admissible,
            "changed_files": len(experiment.changed_files),
            "patch_bytes": len(texts[name_by_sha[patch_sha]].encode("utf-8")),
            "legacy_score_ignored_by_selector": experiment.score,
        }
        for patch_sha, experiment in experiment_by_sha.items()
    }
    congruence = _future_congruence(state_a, state_b)
    source_clean = not _run(("git", "status", "--porcelain"), repository).stdout.strip()
    vectors_identical = {
        action.action_id: action for action in actions_a
    } == {action.action_id: action for action in actions_b}
    selected_stable = (
        report_a.selected_patch_sha256
        == report_b.selected_patch_sha256
        == expected_sha
        == state_a.action
        == state_b.action
    )
    rollbacks_verified = all(
        action.consequence.rollback_restored for action in actions_a
    )
    passed = all(
        (
            report_a.source_unchanged,
            report_b.source_unchanged,
            source_clean,
            rollbacks_verified,
            vectors_identical,
            selected_stable,
            congruence["right_congruent"],
        )
    )
    return {
        "experiment": "gita-dharma-software-quotient-v1",
        "protocol": "data/dharma_software_repair_protocol.json",
        "axiom": "hard external invariants, then least admissible intervention",
        "gita_mapping": {
            "karma": "executed patch/test/rollback consequences",
            "dharma": "the frozen seven-bit invariant vector",
            "buddhi": "retain only the current least admissible action",
            "anasakti": "scalar proxy score and ornaments cannot select an action",
        },
        "execution": {
            "real_git_repository": True,
            "candidate_patches_per_run": len(texts),
            "trusted_commands": 3,
            "independent_nuisance_runs": 2,
            "source_repository_unchanged": source_clean,
            "all_candidate_rollbacks_verified": rollbacks_verified,
        },
        "outcomes": outcomes,
        "selection": {
            "expected_action_sha256": expected_sha,
            "run_a_action_sha256": report_a.selected_patch_sha256,
            "run_b_action_sha256": report_b.selected_patch_sha256,
            "minimal_correct_selected_in_both_runs": selected_stable,
            "scalar_score_used_for_selection": False,
        },
        "buddhi_quotient": {
            "raw_nuisance_histories": 2,
            "dharma_states": len({state_a, state_b}),
            "verified_actions_per_history": len(actions_a),
            "actions_retained_in_each_minimal_state": int(state_a.best is not None),
            "within_history_state_reduction_fraction": (
                1.0 - int(state_a.best is not None) / len(actions_a)
            ),
            "measured_vectors_identical_by_patch_content": vectors_identical,
            "state_reduction_fraction": 1.0 - len({state_a, state_b}) / 2.0,
            "future_certificate": congruence,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "general_intelligence_complete": False,
        "claim_boundary": (
            "Exact for this finite repair policy and these frozen commands; it does not "
            "establish that the invariants are complete for arbitrary software or worlds."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/dharma_software_repair_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dharma-software-repair-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = ("run_experiment",)
