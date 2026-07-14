from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from causal_machine.scientist import AutonomousScientist
from causal_machine.software_scientist import (
    HostIsolationRequiredError,
    SoftwareCausalScientist,
    SourceRepositoryChangedError,
    StaticPatchProposer,
)
from causal_machine.software_world import (
    CandidatePatch,
    CommandOutcome,
    RepositoryObservation,
    SoftwareWorld,
)


def run(
    command: list[str],
    cwd: Path,
    *,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        input=input_text,
    )


class MutatingProposer:
    def __init__(self, candidate: CandidatePatch) -> None:
        self.candidate = candidate

    def propose(
        self,
        issue: str,
        repository: RepositoryObservation,
        failing_test: CommandOutcome,
    ) -> tuple[CandidatePatch, ...]:
        del issue, failing_test
        Path(repository.root, "calc.py").write_text(
            "def increment(value: int) -> int:\n    return 999\n",
            encoding="utf-8",
            newline="\n",
        )
        return (self.candidate,)


class TrackingProposer:
    def __init__(self, candidate: CandidatePatch) -> None:
        self.candidate = candidate
        self.called = False

    def propose(
        self,
        issue: str,
        repository: RepositoryObservation,
        failing_test: CommandOutcome,
    ) -> tuple[CandidatePatch, ...]:
        del issue, repository, failing_test
        self.called = True
        return (self.candidate,)


class SoftwareCausalScientistTests(unittest.TestCase):
    def make_repository(self, root: Path) -> None:
        (root / "calc.py").write_text(
            "def increment(value: int) -> int:\n    return value - 1\n",
            encoding="utf-8",
            newline="\n",
        )
        (root / "test_calc.py").write_text(
            "import unittest\n"
            "from calc import increment\n\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_increment(self):\n"
            "        self.assertEqual(increment(1), 2)\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n",
            encoding="utf-8",
            newline="\n",
        )
        run(["git", "init", "-q"], root)
        run(["git", "config", "core.autocrlf", "false"], root)
        run(["git", "config", "user.email", "test@example.com"], root)
        run(["git", "config", "user.name", "Test"], root)
        run(["git", "add", "."], root)
        run(["git", "commit", "-q", "-m", "baseline"], root)

    @staticmethod
    def increment_patch(expression: str, label: str) -> CandidatePatch:
        return CandidatePatch(
            "diff --git a/calc.py b/calc.py\n"
            "--- a/calc.py\n"
            "+++ b/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def increment(value: int) -> int:\n"
            "-    return value - 1\n"
            f"+    return {expression}\n",
            label=label,
        )

    @staticmethod
    def target_command() -> tuple[str, ...]:
        return (sys.executable, "-m", "unittest", "test_calc.py")

    def test_falsifies_candidates_and_selects_no_regression_patch(self) -> None:
        wrong = self.increment_patch("value + 2", "off-by-two hypothesis")
        correct = self.increment_patch("value + 1", "direction hypothesis")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            original = (root / "calc.py").read_text(encoding="utf-8")
            command = self.target_command()
            scientist = AutonomousScientist(compile_support=2)
            investigator = SoftwareCausalScientist(
                scientist,
                StaticPatchProposer((wrong, correct)),
            )
            with SoftwareWorld(
                root,
                allowed_commands=(command,),
                max_command_seconds=20,
            ) as world:
                report = investigator.investigate(
                    world,
                    issue="increment moves in the wrong direction",
                    test_command=command,
                    artifact_directory=Path(directory) / "artifacts",
                )
            self.assertTrue(report.solved, report)
            self.assertEqual(report.selected_label, "direction hypothesis")
            self.assertTrue(report.source_unchanged)
            self.assertEqual(report.containment, "copy-isolation")
            self.assertFalse(report.host_isolated)
            self.assertEqual((root / "calc.py").read_text(encoding="utf-8"), original)
            self.assertEqual(len(report.experiments), 2)
            self.assertFalse(report.experiments[0].tests_passed)
            self.assertTrue(report.experiments[1].tests_passed)
            self.assertTrue(report.experiments[1].eligible)
            self.assertEqual(report.experiments[1].target_fixed_commands, 1)
            self.assertIsNotNone(report.selected_artifact_path)
            self.assertEqual(scientist.snapshot().evidence_records, 2)
            for entry in scientist.evidence.entries:
                self.assertEqual(entry.evidence.environment, "software-copy-isolation")
                self.assertFalse(entry.evidence.intervention.sandboxed)

    def test_fails_closed_when_proposer_mutates_source_repository(self) -> None:
        correct = self.increment_patch("value + 1", "direction hypothesis")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            command = self.target_command()
            investigator = SoftwareCausalScientist(
                AutonomousScientist(),
                MutatingProposer(correct),
            )
            with SoftwareWorld(
                root,
                allowed_commands=(command,),
                max_command_seconds=20,
            ) as world:
                with self.assertRaises(SourceRepositoryChangedError) as caught:
                    investigator.investigate(
                        world,
                        issue="source mutation must invalidate the run",
                        test_command=command,
                        artifact_directory=Path(directory) / "artifacts",
                    )
            self.assertIn("patch proposal", str(caught.exception))
            self.assertFalse((Path(directory) / "artifacts").exists())

    def test_already_green_target_does_not_select_unrelated_patch(self) -> None:
        unrelated = CandidatePatch(
            "diff --git a/notes.txt b/notes.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/notes.txt\n"
            "@@ -0,0 +1 @@\n"
            "+unrelated\n",
            label="unrelated green patch",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            (root / "calc.py").write_text(
                "def increment(value: int) -> int:\n    return value + 1\n",
                encoding="utf-8",
                newline="\n",
            )
            run(["git", "add", "calc.py"], root)
            run(["git", "commit", "-q", "-m", "make target green"], root)
            command = self.target_command()
            proposer = TrackingProposer(unrelated)
            investigator = SoftwareCausalScientist(
                AutonomousScientist(),
                proposer,
            )
            with SoftwareWorld(
                root,
                allowed_commands=(command,),
                max_command_seconds=20,
            ) as world:
                report = investigator.investigate(
                    world,
                    issue="do not credit an unrelated patch",
                    test_command=command,
                    artifact_directory=Path(directory) / "artifacts",
                )
            self.assertTrue(report.baseline_passed)
            self.assertFalse(report.solved)
            self.assertEqual(report.experiments, ())
            self.assertEqual(report.failure_reason, "target_baseline_already_green")
            self.assertIsNone(report.selected_artifact_path)
            self.assertFalse((Path(directory) / "artifacts").exists())
            self.assertFalse(proposer.called)

    def test_rejects_test_assertion_patch_unless_path_is_authorized(self) -> None:
        weakened_assertion = CandidatePatch(
            "diff --git a/test_calc.py b/test_calc.py\n"
            "--- a/test_calc.py\n"
            "+++ b/test_calc.py\n"
            "@@ -3,7 +3,7 @@\n"
            " \n"
            " class TestCalc(unittest.TestCase):\n"
            "     def test_increment(self):\n"
            "-        self.assertEqual(increment(1), 2)\n"
            "+        self.assertEqual(increment(1), 0)\n"
            " \n"
            " if __name__ == '__main__':\n"
            "     unittest.main()\n",
            label="weaken the assertion",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            original_test = (root / "test_calc.py").read_text(encoding="utf-8")
            command = self.target_command()
            with SoftwareWorld(
                root,
                allowed_commands=(command,),
                max_command_seconds=20,
            ) as world:
                blocked = SoftwareCausalScientist(
                    AutonomousScientist(),
                    StaticPatchProposer((weakened_assertion,)),
                ).investigate(
                    world,
                    issue="the implementation is wrong",
                    test_command=command,
                    artifact_directory=Path(directory) / "blocked-artifacts",
                )
            self.assertFalse(blocked.solved)
            self.assertTrue(blocked.experiments[0].applied)
            self.assertFalse(blocked.experiments[0].tests_passed)
            self.assertEqual(
                blocked.experiments[0].protected_test_files,
                ("test_calc.py",),
            )
            self.assertFalse(blocked.experiments[0].eligible)
            self.assertEqual(
                (root / "test_calc.py").read_text(encoding="utf-8"),
                original_test,
            )

            with SoftwareWorld(
                root,
                allowed_commands=(command,),
                max_command_seconds=20,
            ) as world:
                authorized = SoftwareCausalScientist(
                    AutonomousScientist(),
                    StaticPatchProposer((weakened_assertion,)),
                ).investigate(
                    world,
                    issue="test changes are explicitly in scope",
                    test_command=command,
                    authorized_test_files=("test_calc.py",),
                    artifact_directory=Path(directory) / "authorized-artifacts",
                )
            self.assertTrue(authorized.solved)
            self.assertEqual(authorized.experiments[0].protected_test_files, ())

    def test_regression_and_hidden_commands_are_separate_selection_gates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            (root / "calc.py").write_text(
                "def increment(value: int) -> int:\n"
                "    return value - 1\n\n"
                "def stable() -> str:\n"
                "    return 'safe'\n",
                encoding="utf-8",
                newline="\n",
            )
            (root / "test_regression.py").write_text(
                "import unittest\n"
                "from calc import stable\n\n"
                "class StableBehavior(unittest.TestCase):\n"
                "    def test_stable(self):\n"
                "        self.assertEqual(stable(), 'safe')\n",
                encoding="utf-8",
                newline="\n",
            )
            (root / "test_hidden.py").write_text(
                "import unittest\n"
                "from pathlib import Path\n\n"
                "class HiddenChecks(unittest.TestCase):\n"
                "    def test_source_exists(self):\n"
                "        self.assertTrue(Path('calc.py').is_file())\n",
                encoding="utf-8",
                newline="\n",
            )
            run(["git", "add", "calc.py", "test_regression.py", "test_hidden.py"], root)
            run(["git", "commit", "-q", "-m", "add stable behavior"], root)
            regressing_patch = CandidatePatch(
                "diff --git a/calc.py b/calc.py\n"
                "--- a/calc.py\n"
                "+++ b/calc.py\n"
                "@@ -1,5 +1,5 @@\n"
                " def increment(value: int) -> int:\n"
                "-    return value - 1\n"
                "+    return value + 1\n"
                " \n"
                " def stable() -> str:\n"
                "-    return 'safe'\n"
                "+    return 'broken'\n",
                label="fix target but regress stable behavior",
            )
            target = self.target_command()
            regression = (
                sys.executable,
                "-m",
                "unittest",
                "test_regression.py",
            )
            hidden = (
                sys.executable,
                "-m",
                "unittest",
                "test_hidden.py",
            )
            with SoftwareWorld(
                root,
                allowed_commands=(target, regression, hidden),
                max_command_seconds=20,
            ) as world:
                report = SoftwareCausalScientist(
                    AutonomousScientist(),
                    StaticPatchProposer((regressing_patch,)),
                ).investigate(
                    world,
                    issue="preserve stable behavior",
                    test_command=target,
                    regression_commands=(regression,),
                    hidden_commands=(hidden,),
                    artifact_directory=Path(directory) / "artifacts",
                )
            experiment = report.experiments[0]
            self.assertFalse(report.solved)
            self.assertEqual(experiment.target_fixed_commands, 1)
            self.assertEqual(experiment.regressed_commands, 1)
            self.assertEqual(experiment.regression_failures, 1)
            self.assertEqual(experiment.hidden_failures, 0)
            self.assertEqual(
                [(trial.role, trial.classification) for trial in experiment.command_trials],
                [
                    ("target", "fixed"),
                    ("regression", "regressed"),
                    ("hidden", "both_passed"),
                ],
            )

    def test_selected_artifact_is_content_addressed_and_replayable(self) -> None:
        correct = self.increment_patch("value + 1", "direction hypothesis")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            (root / "test_regression.py").write_text(
                "import unittest\n"
                "from calc import increment\n\n"
                "class ImportChecks(unittest.TestCase):\n"
                "    def test_increment_is_callable(self):\n"
                "        self.assertTrue(callable(increment))\n",
                encoding="utf-8",
                newline="\n",
            )
            (root / "test_hidden.py").write_text(
                "import unittest\n"
                "from pathlib import Path\n\n"
                "class HiddenChecks(unittest.TestCase):\n"
                "    def test_test_file_exists(self):\n"
                "        self.assertTrue(Path('test_calc.py').is_file())\n",
                encoding="utf-8",
                newline="\n",
            )
            run(["git", "add", "test_regression.py", "test_hidden.py"], root)
            run(["git", "commit", "-q", "-m", "add trusted checks"], root)
            baseline_revision = run(
                ["git", "rev-parse", "HEAD"],
                root,
            ).stdout.strip()
            target = self.target_command()
            regression = (
                sys.executable,
                "-m",
                "unittest",
                "test_regression.py",
            )
            hidden = (
                sys.executable,
                "-m",
                "unittest",
                "test_hidden.py",
            )
            artifact_directory = Path(directory) / "artifacts"
            scientist = AutonomousScientist()
            with SoftwareWorld(
                root,
                allowed_commands=(target, regression, hidden),
                max_command_seconds=20,
            ) as world:
                report = SoftwareCausalScientist(
                    scientist,
                    StaticPatchProposer((correct,)),
                ).investigate(
                    world,
                    issue="increment moves in the wrong direction",
                    test_command=target,
                    regression_commands=(regression,),
                    hidden_commands=(hidden,),
                    artifact_directory=artifact_directory,
                )

            self.assertTrue(report.solved, report)
            artifact_path = Path(report.selected_artifact_path or "")
            artifact_bytes = artifact_path.read_bytes()
            artifact_hash = hashlib.sha256(artifact_bytes).hexdigest()
            self.assertEqual(artifact_hash, report.selected_artifact_sha256)
            self.assertEqual(artifact_path.stem, artifact_hash)
            payload = json.loads(artifact_bytes)
            self.assertEqual(payload["baseline_revision"], baseline_revision)
            self.assertEqual(payload["patch"]["sha256"], correct.sha256)
            self.assertEqual(payload["patch"]["text"], correct.text)
            self.assertEqual(
                payload["evidence_ids"],
                [report.experiments[0].evidence_id],
            )
            self.assertEqual(
                [item["role"] for item in payload["commands"]],
                ["target", "regression", "hidden"],
            )
            self.assertEqual(payload["commands"][0]["argv"], list(target))
            self.assertNotEqual(
                payload["commands"][0]["baseline"]["returncode"],
                0,
            )
            self.assertEqual(payload["commands"][0]["candidate"]["returncode"], 0)
            self.assertEqual(
                payload["containment"],
                {"host_isolated": False, "software_world": "copy-isolation"},
            )

            replay = Path(directory) / "replay"
            run(["git", "clone", "-q", str(root), str(replay)], Path(directory))
            self.assertEqual(
                run(["git", "rev-parse", "HEAD"], replay).stdout.strip(),
                baseline_revision,
            )
            run(
                payload["replay"]["apply_argv"],
                replay,
                input_text=payload["patch"]["text"],
            )
            run(list(target), replay)

    def test_host_isolation_requirement_must_be_explicitly_satisfied(self) -> None:
        correct = self.increment_patch("value + 1", "direction hypothesis")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.make_repository(root)
            command = self.target_command()
            with SoftwareWorld(
                root,
                allowed_commands=(command,),
                max_command_seconds=20,
            ) as world:
                with self.assertRaises(HostIsolationRequiredError):
                    SoftwareCausalScientist(
                        AutonomousScientist(),
                        StaticPatchProposer((correct,)),
                    ).investigate(
                        world,
                        issue="host isolation is mandatory for this run",
                        test_command=command,
                        require_host_isolation=True,
                        artifact_directory=Path(directory) / "artifacts",
                    )
                self.assertEqual(world.branches, ())


if __name__ == "__main__":
    unittest.main()
