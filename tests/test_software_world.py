from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from causal_machine.software_world import (
    CandidatePatch,
    CommandNotAllowedError,
    PathContainmentError,
    SoftwareWorld,
    UnsafePatchError,
)


BROKEN_SOURCE = """\
def add(left: int, right: int) -> int:
    return left - right
"""

FIX_PATCH = """\
diff --git a/calc.py b/calc.py
--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def add(left: int, right: int) -> int:
-    return left - right
+    return left + right
"""

TEST_SOURCE = """\
import unittest

from calc import add


class CalculationTests(unittest.TestCase):
    def test_addition(self) -> None:
        self.assertEqual(add(2, 3), 5)


if __name__ == "__main__":
    unittest.main()
"""


class SoftwareWorldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.repository = Path(self.temporary.name) / "source"
        (self.repository / "tests").mkdir(parents=True)
        (self.repository / "calc.py").write_text(BROKEN_SOURCE, encoding="utf-8", newline="\n")
        (self.repository / "tests" / "test_calc.py").write_text(
            TEST_SOURCE,
            encoding="utf-8",
            newline="\n",
        )
        self._git("init", "--quiet")
        self._git("config", "core.autocrlf", "false")
        self._git("add", "--all")
        self._git(
            "-c",
            "user.name=Software World Tests",
            "-c",
            "user.email=software-world-tests.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture baseline",
        )
        self.test_command = (
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _git(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.repository), *arguments],
            check=True,
            shell=False,
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def _source_snapshot(self) -> dict[str, str]:
        snapshot: dict[str, str] = {}
        for path in sorted(self.repository.rglob("*")):
            if not path.is_file() or ".git" in path.parts:
                continue
            relative = path.relative_to(self.repository).as_posix()
            snapshot[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return snapshot

    def _world(self) -> SoftwareWorld:
        return SoftwareWorld(
            self.repository,
            allowed_commands=(self.test_command,),
            max_command_seconds=20,
        )

    def test_observation_represents_files_symbols_imports_tests_and_search(self) -> None:
        with self._world() as world:
            observation = world.source_observation
            self.assertEqual(
                {item.path for item in observation.files},
                {"calc.py", "tests/test_calc.py"},
            )
            self.assertIn("add", {item.qualified_name for item in observation.python_symbols})
            self.assertIn(
                "CalculationTests.test_addition",
                {item.qualified_name for item in observation.python_symbols},
            )
            self.assertIn("unittest", {item.module for item in observation.python_imports})
            self.assertEqual(
                {item.qualified_name for item in observation.tests},
                {"CalculationTests.test_addition"},
            )

            branch = world.create_branch("inspection")
            read = branch.read_file("calc.py")
            search = branch.search("return left", suffixes=(".py",))
            self.assertEqual(read.sha256, observation.file_map()["calc.py"].sha256)
            self.assertEqual([(item.path, item.line) for item in search.matches], [("calc.py", 2)])
            self.assertEqual([item.intervention for item in branch.evidence], ["read", "search"])

    def test_candidate_branch_is_isolated_from_sibling_and_source(self) -> None:
        source_before = self._source_snapshot()
        with self._world() as world:
            candidate = world.create_branch("candidate")
            control = world.create_branch("control")
            candidate_root = candidate.root
            control_root = control.root

            applied = candidate.apply_candidate_patch(CandidatePatch(FIX_PATCH, "addition-fix"))
            self.assertTrue(applied.applied, applied.stderr)
            self.assertIn("return left + right", candidate.read_file("calc.py").content)
            self.assertIn("return left - right", control.read_file("calc.py").content)
            self.assertEqual(self._source_snapshot(), source_before)

        self.assertFalse(candidate_root.exists())
        self.assertFalse(control_root.exists())
        self.assertEqual(self._source_snapshot(), source_before)

    def test_failure_pass_evidence_and_branch_comparison(self) -> None:
        with self._world() as world:
            baseline = world.create_branch("baseline")
            candidate = world.create_branch("candidate")

            failing = baseline.run_tests()
            patch = candidate.apply_candidate_patch(FIX_PATCH)
            passing = candidate.run_tests()
            comparison = world.compare_branches(baseline, candidate)

            self.assertFalse(failing.passed)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn("FAILED", failing.combined_output)
            self.assertTrue(patch.applied, patch.stderr)
            self.assertTrue(passing.passed, passing.combined_output)
            self.assertIn("OK", passing.combined_output)
            self.assertEqual([item.classification for item in comparison.command_deltas], ["fixed"])
            self.assertTrue(comparison.candidate_improved)
            self.assertEqual([item.path for item in comparison.file_deltas], ["calc.py"])
            self.assertFalse(
                next(item for item in baseline.evidence if item.intervention == "test").success
            )
            self.assertTrue(
                next(item for item in candidate.evidence if item.intervention == "test").success
            )

    def test_path_traversal_unsafe_patch_and_unlisted_command_are_rejected(self) -> None:
        outside = Path(self.temporary.name) / "outside.py"
        with self._world() as world:
            branch = world.create_branch("security")
            with self.assertRaises(PathContainmentError):
                branch.read_file("../outside.py")
            with self.assertRaises(PathContainmentError):
                branch.search("secret", path="tests/../../")
            with self.assertRaises(CommandNotAllowedError):
                branch.run_tests((*self.test_command, "unexpected"))
            with self.assertRaises((UnsafePatchError, PathContainmentError)):
                branch.apply_candidate_patch(
                    """\
diff --git a/placeholder.py b/../outside.py
--- /dev/null
+++ b/../outside.py
@@ -0,0 +1 @@
+escaped = True
"""
                )
            self.assertFalse(outside.exists())
            self.assertEqual(branch.read_file("calc.py").content, BROKEN_SOURCE)

    def test_rollback_restores_exact_branch_baseline(self) -> None:
        with self._world() as world:
            branch = world.create_branch("rollback")
            baseline_hash = branch.read_file("calc.py").sha256
            applied = branch.apply_candidate_patch(FIX_PATCH)
            patched_hash = branch.read_file("calc.py").sha256
            rollback = branch.rollback()

            self.assertTrue(applied.applied, applied.stderr)
            self.assertNotEqual(patched_hash, baseline_hash)
            self.assertTrue(rollback.restored)
            self.assertEqual([item.path for item in rollback.changed_before], ["calc.py"])
            self.assertEqual(rollback.changed_after, ())
            self.assertEqual(branch.read_file("calc.py").sha256, baseline_hash)
            self.assertEqual(branch.observe().files, branch._baseline_observation.files)

    def test_experiments_do_not_mutate_source_repository(self) -> None:
        files_before = self._source_snapshot()
        head_before = self._git("rev-parse", "HEAD").stdout.strip()
        status_before = self._git("status", "--porcelain=v1").stdout

        with self._world() as world:
            branch = world.create_branch("mutating-experiment")
            branch.apply_candidate_patch(FIX_PATCH)
            branch.run_tests()
            branch.rollback()

        self.assertEqual(self._source_snapshot(), files_before)
        self.assertEqual(self._git("rev-parse", "HEAD").stdout.strip(), head_before)
        self.assertEqual(self._git("status", "--porcelain=v1").stdout, status_before)
        self.assertEqual((self.repository / "calc.py").read_text(encoding="utf-8"), BROKEN_SOURCE)


if __name__ == "__main__":
    unittest.main()
