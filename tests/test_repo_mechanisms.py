from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine.repo_mechanisms import (
    DependencyMismatchError,
    GoldPatchRejectedError,
    SoftwareRepositoryOntology,
    induce_mechanism,
    match_mechanism,
    normalize_repository,
    transfer_mechanism,
)
from causal_machine.software_world import (
    CandidatePatch,
    CommandOutcome,
    FileDelta,
    PatchOutcome,
    observe_repository,
)


SOURCE_MODULE_BROKEN = """\
import json


class FalconCodec:
    def render(self, payload):
        return json.dumps(payload, sort_keys=True)


def repair_payload(value):
    return value + 1


def spare_left(value):
    return value


def spare_right(value):
    return value
"""

SOURCE_MODULE_FIXED = SOURCE_MODULE_BROKEN.replace("return value + 1", "return value - 1")

SOURCE_TEST = """\
import unittest

from falcon_codec import repair_payload


class FalconBehavior(unittest.TestCase):
    def test_repair_payload(self):
        self.assertEqual(repair_payload(3), 2)
"""

TARGET_MODULE = """\
import json


class HarborEngine:
    def serialize(self, record):
        return json.dumps(record, sort_keys=True)


def reconcile_record(number):
    return number + 1


def idle_alpha(number):
    return number


def idle_beta(number):
    return number
"""

TARGET_TEST = """\
import unittest

from harbor_engine import reconcile_record


class HarborContract(unittest.TestCase):
    def test_reconcile_record(self):
        self.assertEqual(reconcile_record(3), 2)
"""

INCOMPATIBLE_MODULE = TARGET_MODULE.replace("import json", "import sqlite3").replace(
    "json.dumps(record, sort_keys=True)", "sqlite3.connect(str(record))"
)


def _outcome(
    *,
    branch: str,
    test_name: str,
    test_path: str,
    passed: bool,
) -> CommandOutcome:
    return CommandOutcome(
        branch=branch,
        command=("python", "-m", "unittest", test_name),
        returncode=0 if passed else 1,
        stdout=("OK\n" if passed else f"FAIL: {test_name}\n"),
        stderr=("" if passed else f"{test_path}: AssertionError: 4 != 2\n"),
        duration_seconds=0.01,
        timed_out=False,
        changed_files=(),
    )


class RepositoryMechanismTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.source = root / "source_product"
        self.target = root / "renamed_product"
        self.incompatible = root / "dependency_variant"
        for repository in (self.source, self.target, self.incompatible):
            (repository / "tests").mkdir(parents=True)

        (self.source / "falcon_codec.py").write_text(
            SOURCE_MODULE_BROKEN,
            encoding="utf-8",
        )
        (self.source / "tests" / "test_falcon_behavior.py").write_text(
            SOURCE_TEST,
            encoding="utf-8",
        )
        (self.target / "harbor_engine.py").write_text(TARGET_MODULE, encoding="utf-8")
        (self.target / "tests" / "test_harbor_contract.py").write_text(
            TARGET_TEST,
            encoding="utf-8",
        )
        (self.incompatible / "harbor_engine.py").write_text(
            INCOMPATIBLE_MODULE,
            encoding="utf-8",
        )
        (self.incompatible / "tests" / "test_harbor_contract.py").write_text(
            TARGET_TEST,
            encoding="utf-8",
        )

        self.source_before = observe_repository(
            self.source,
            command_outcomes=(
                _outcome(
                    branch="falcon-baseline",
                    test_name=(
                        "tests.test_falcon_behavior.FalconBehavior."
                        "test_repair_payload"
                    ),
                    test_path="tests/test_falcon_behavior.py",
                    passed=False,
                ),
            ),
        )
        self.target_before = observe_repository(
            self.target,
            command_outcomes=(
                _outcome(
                    branch="harbor-baseline",
                    test_name=(
                        "tests.test_harbor_contract.HarborContract."
                        "test_reconcile_record"
                    ),
                    test_path="tests/test_harbor_contract.py",
                    passed=False,
                ),
            ),
        )
        self.incompatible_before = observe_repository(
            self.incompatible,
            command_outcomes=(
                _outcome(
                    branch="dependency-baseline",
                    test_name=(
                        "tests.test_harbor_contract.HarborContract."
                        "test_reconcile_record"
                    ),
                    test_path="tests/test_harbor_contract.py",
                    passed=False,
                ),
            ),
        )

        (self.source / "falcon_codec.py").write_text(
            SOURCE_MODULE_FIXED,
            encoding="utf-8",
        )
        self.source_after = observe_repository(
            self.source,
            command_outcomes=(
                _outcome(
                    branch="falcon-candidate",
                    test_name=(
                        "tests.test_falcon_behavior.FalconBehavior."
                        "test_repair_payload"
                    ),
                    test_path="tests/test_falcon_behavior.py",
                    passed=True,
                ),
            ),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_normalization_covers_repository_roles_without_name_leakage(self) -> None:
        effect = FileDelta(
            path="falcon_codec.py",
            status="modified",
            before_sha256="before",
            after_sha256="after",
        )
        graph = normalize_repository(self.source_before, patch_effects=(effect,))

        self.assertTrue(
            {
                "file",
                "symbol",
                "import",
                "dependency",
                "test",
                "failure",
                "effect",
            }.issubset(graph.node_kinds)
        )
        failure = graph.nodes_of_kind("failure")[0]
        self.assertEqual(failure.attribute_map["categories"], "assertion")
        structural_json = json.dumps(graph.to_dict(), sort_keys=True)
        self.assertNotIn("falcon", structural_json.casefold())
        self.assertNotIn(str(self.source), structural_json)

    def test_renamed_repositories_share_roles_and_transfer_effects(self) -> None:
        source_graph = normalize_repository(self.source_before)
        target_graph = normalize_repository(self.target_before)
        self.assertEqual(source_graph.fingerprint, target_graph.fingerprint)

        mechanism = induce_mechanism(self.source_before, self.source_after)
        mapping = match_mechanism(mechanism, self.target_before)
        self.assertTrue(mapping.applicable, mapping.reasons)
        self.assertGreater(mapping.confidence, 0.90)
        self.assertTrue(mapping.ambiguities, "symmetric spare functions should be explicit")

        transfer = transfer_mechanism(mechanism, self.target_before)
        self.assertFalse(transfer.contains_gold_patch)
        self.assertEqual(len(transfer.effects), 1)
        self.assertEqual(transfer.effects[0].status, "modified")
        self.assertEqual(transfer.effects[0].target_references, ("harbor_engine.py",))

    def test_dependency_mismatch_is_reported_and_refused(self) -> None:
        mechanism = induce_mechanism(self.source_before, self.source_after)
        mapping = match_mechanism(mechanism, self.incompatible_before)

        self.assertFalse(mapping.applicable)
        self.assertIn("missing:json", mapping.dependency_mismatches)
        self.assertIn("unexpected:sqlite3", mapping.dependency_mismatches)
        with self.assertRaises(DependencyMismatchError):
            transfer_mechanism(mechanism, self.incompatible_before)

    def test_only_observed_patch_effects_are_accepted(self) -> None:
        with self.assertRaises(GoldPatchRejectedError):
            normalize_repository(
                self.source_before,
                patch_effects=CandidatePatch("gold implementation text"),
            )

        outcome = PatchOutcome(
            branch="candidate",
            label="must-not-leak",
            patch_sha256="secret-patch-identity",
            paths=("falcon_codec.py",),
            applied=True,
            stdout="implementation diagnostic must not leak",
            stderr="",
            duration_seconds=0.01,
            changed_files=(
                FileDelta(
                    path="falcon_codec.py",
                    status="modified",
                    before_sha256="old-content-identity",
                    after_sha256="new-content-identity",
                ),
            ),
        )
        graph = normalize_repository(self.source_before, patch_effects=outcome)
        serialized = json.dumps(graph.to_dict(), sort_keys=True)
        self.assertNotIn("secret-patch-identity", serialized)
        self.assertNotIn("implementation diagnostic", serialized)

        ontology = SoftwareRepositoryOntology()
        mechanism = ontology.induce(self.source_before, self.source_after)
        mechanism_json = json.dumps(mechanism.to_dict(), sort_keys=True)
        self.assertFalse(mechanism.contains_gold_patch)
        self.assertNotIn("return value - 1", mechanism_json)
        self.assertNotIn("patch_sha256", mechanism_json)


if __name__ == "__main__":
    unittest.main()
