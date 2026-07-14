from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from causal_machine.mechanism_library import (
    SCHEMA_VERSION,
    ApplicabilityCondition,
    DependencyError,
    EvidenceReference,
    IntegrityError,
    MechanismLibrary,
    MergeConflictError,
    ProvenanceReference,
    SchemaVersionError,
)


class MechanismLibraryTests(unittest.TestCase):
    def test_deduplicates_canonical_content_and_repeated_evidence(self) -> None:
        library = MechanismLibrary()
        evidence = EvidenceReference(
            "experiment/run-17", source="lab", metadata={"sample_count": 24}
        )
        provenance = ProvenanceReference(
            "fault-injection-suite", "campaign/2026-07", method="controlled trial"
        )
        first = library.add_mechanism(
            "power",
            "reset_relay",
            {"service": "healthy", "relay": "closed"},
            conditions={"service": "failed", "relay": "open"},
            confidence=0.7,
            evidence=(evidence,),
            provenance=(provenance,),
        )
        duplicate = library.add_mechanism(
            "power",
            "reset_relay",
            {"relay": "closed", "service": "healthy"},
            conditions={"relay": "open", "service": "failed"},
            evidence=(evidence,),
            provenance=(provenance,),
            mechanism_id="legacy-relay-theory",
        )

        self.assertIs(duplicate, first)
        self.assertEqual(len(library), 1)
        self.assertEqual(library.revision_count, 1)
        self.assertIs(library.get("legacy-relay-theory"), first)
        self.assertEqual(len(first.content_hash), 64)
        self.assertTrue(first.revision_id.startswith("r-"))

        repeated = library.record_support(first.id, evidence)
        self.assertIs(repeated, first)
        self.assertEqual(library.revision_count, 1)
        with self.assertRaises(FrozenInstanceError):
            first.version = 99  # type: ignore[misc]

    def test_contradiction_appends_history_and_downgrades_confidence(self) -> None:
        library = MechanismLibrary()
        original = library.add_mechanism(
            "storage",
            "flush_cache",
            "latency_recovers",
            conditions={"cache_state": "stale"},
            confidence=0.8,
        )
        contradicted = library.record_contradiction(
            original,
            "incident/4821",
            source="production",
            reliability=0.9,
            reason="flush completed but latency remained high",
        )

        self.assertEqual(contradicted.version, 2)
        self.assertEqual(contradicted.content_hash, original.content_hash)
        self.assertNotEqual(contradicted.revision_id, original.revision_id)
        self.assertLess(contradicted.confidence, original.confidence)
        self.assertEqual(contradicted.supersedes, original.revision_id)
        self.assertEqual(len(library.contradiction_history(original.id)), 1)
        self.assertEqual(
            contradicted.contradictions[0].evidence_id,
            contradicted.evidence[0].evidence_id,
        )

        repeated = library.record_contradiction(
            original.id,
            "incident/4821",
            source="production",
            reliability=0.9,
            reason="the wording does not affect evidence identity",
        )
        self.assertIs(repeated, contradicted)
        self.assertEqual(library.revision_count, 2)

    def test_supersession_and_rollback_append_versions_without_rewriting(self) -> None:
        library = MechanismLibrary()
        original = library.add_mechanism(
            "network",
            "restart_gateway",
            {"connectivity": "restored"},
            conditions={"gateway": "unreachable"},
            confidence=0.75,
            mechanism_id="gateway-recovery",
        )
        contradicted = library.record_contradiction(
            original.id, "incident/9", reason="restart did not restore routes"
        )
        revised = library.supersede(
            original.id,
            effect={"connectivity": "restored", "routes": "reloaded"},
            reason="route reload is part of the mechanism",
        )
        rolled_back = library.rollback(original.id, to_version=1)

        self.assertEqual([item.version for item in library.history(original.id)], [1, 2, 3, 4])
        self.assertNotEqual(revised.content_hash, original.content_hash)
        self.assertEqual(revised.supersedes, contradicted.revision_id)
        self.assertEqual(rolled_back.content_hash, original.content_hash)
        self.assertEqual(rolled_back.confidence, original.confidence)
        self.assertEqual(rolled_back.rollback_of, original.revision_id)
        self.assertEqual(rolled_back.supersedes, revised.revision_id)
        self.assertEqual(len(library.contradiction_history(original.id)), 1)

    def test_composition_builds_validated_dependency_graph(self) -> None:
        library = MechanismLibrary()
        isolate = library.add_mechanism(
            "thermal-control",
            "isolate_power",
            {"power": "isolated"},
            conditions={"controller": "faulted"},
            confidence=0.9,
            mechanism_id="isolate-power",
        )
        cool = library.add_mechanism(
            "thermal-control",
            "start_backup_cooling",
            {"temperature": "falling"},
            conditions=(
                ApplicabilityCondition("controller", "eq", "faulted"),
                ApplicabilityCondition("temperature", "gte", 80),
            ),
            confidence=0.8,
            dependencies=(isolate,),
            mechanism_id="backup-cooling",
        )
        recovery = library.compose(
            (isolate, cool),
            action="recover_controller",
            effect={"controller": "safe"},
            mechanism_id="controller-recovery",
        )

        self.assertEqual(recovery.components, (isolate.id, cool.id))
        self.assertAlmostEqual(recovery.confidence, isolate.confidence * cool.confidence)
        self.assertEqual(
            library.composition_graph()[recovery.id], (isolate.id, cool.id)
        )
        self.assertEqual(
            library.dependency_order(recovery.id),
            (isolate.id, cool.id, recovery.id),
        )
        self.assertTrue(
            recovery.is_applicable({"controller": "faulted", "temperature": 90})
        )

        revision_count = library.revision_count
        with self.assertRaises(DependencyError):
            library.supersede(isolate.id, dependencies=(recovery,))
        self.assertEqual(library.revision_count, revision_count)

    def test_retrieves_by_state_action_domain_and_confidence(self) -> None:
        library = MechanismLibrary()
        hot = library.add_mechanism(
            "climate",
            "set_mode",
            "cooling",
            conditions={"occupied": True, "temperature": "hot"},
            confidence=0.9,
            mechanism_id="hot-mode",
        )
        cold = library.add_mechanism(
            "climate",
            "set_mode",
            "heating",
            conditions={"occupied": True, "temperature": "cold"},
            confidence=0.8,
            mechanism_id="cold-mode",
        )
        inspect = library.add_mechanism(
            "climate",
            "inspect_sensor",
            "diagnostic_reading",
            conditions=(ApplicabilityCondition("sensor.level", "gte", 7),),
            confidence=0.95,
            mechanism_id="inspect-sensor",
        )
        library.add_mechanism(
            "lighting",
            "set_mode",
            "dimmed",
            conditions={"occupied": True},
            confidence=0.99,
        )

        selected = library.retrieve(
            state={"occupied": True, "temperature": "hot"},
            action="set_mode",
            domain="climate",
        )
        self.assertEqual(selected, (hot,))
        self.assertEqual(library.by_action("set_mode", domain="climate"), (hot, cold))
        self.assertEqual(
            library.by_state({"sensor": {"level": 9}}, domain="climate"),
            (inspect,),
        )
        self.assertEqual(
            library.retrieve(domain="climate", min_confidence=0.85),
            (inspect, hot),
        )

    def test_merge_rejects_incompatible_theories_transactionally(self) -> None:
        local = MechanismLibrary()
        local.add_mechanism(
            "power",
            "toggle_breaker",
            "energized",
            conditions={"breaker": "open"},
            mechanism_id="breaker-theory-a",
        )
        incoming = MechanismLibrary()
        incoming.add_mechanism(
            "power",
            "toggle_breaker",
            "deenergized",
            conditions={"breaker": "open"},
            mechanism_id="breaker-theory-b",
        )
        before = local.to_json()

        with self.assertRaises(MergeConflictError) as raised:
            local.merge(incoming)
        self.assertEqual(raised.exception.conflicts[0].kind, "incompatible_theory")
        self.assertEqual(local.to_json(), before)

        compatible = MechanismLibrary()
        compatible.add_mechanism(
            "power",
            "inspect_breaker",
            "position_known",
            conditions={"panel": "accessible"},
            mechanism_id="breaker-inspection",
        )
        result = local.merge(compatible)
        self.assertEqual(result.added_mechanisms, 1)
        self.assertIn("breaker-inspection", local)

    def test_round_trip_preserves_history_graph_aliases_and_detects_tampering(self) -> None:
        library = MechanismLibrary()
        evidence = EvidenceReference(
            "trial/1", source="simulator", metadata={"seed": 42}
        )
        provenance = ProvenanceReference(
            "verification-pipeline", "build/77", method="replay"
        )
        first = library.add_mechanism(
            "deployment",
            "drain_traffic",
            {"traffic": "drained"},
            conditions={"deployment": "pending"},
            evidence=(evidence,),
            provenance=(provenance,),
        )
        library.add_mechanism(
            "deployment",
            "drain_traffic",
            {"traffic": "drained"},
            conditions={"deployment": "pending"},
            mechanism_id="old-drain-id",
        )
        second = library.add_mechanism(
            "deployment",
            "replace_instances",
            {"instances": "updated"},
            conditions={"traffic": "drained"},
            dependencies=(first,),
        )
        composed = library.compose(
            (first, second),
            action="safe_deploy",
            effect={"deployment": "complete"},
        )
        library.record_contradiction(
            composed, "replay/failed-3", reason="health check regressed"
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mechanisms.json"
            library.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            restored = MechanismLibrary.load(path)

        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertEqual(restored, library)
        self.assertEqual(restored.get("old-drain-id").id, first.id)
        self.assertEqual(
            restored.dependency_order(composed.id),
            library.dependency_order(composed.id),
        )
        self.assertEqual(
            restored.contradiction_history(composed.id),
            library.contradiction_history(composed.id),
        )

        payload["mechanisms"][0]["theory"]["effect"] = {"tampered": True}
        with self.assertRaises(IntegrityError):
            MechanismLibrary.from_dict(payload)
        payload["schema_version"] = SCHEMA_VERSION + 1
        with self.assertRaises(SchemaVersionError):
            MechanismLibrary.from_dict(payload)

    def test_retired_mechanism_is_not_retrieved_and_retirement_persists(self) -> None:
        library = MechanismLibrary()
        mechanism = library.add_mechanism(
            "relay",
            "reset",
            {"healthy": True},
            conditions={"fault": True},
        )
        library.retire(mechanism)
        self.assertEqual(library.active_mechanisms, ())
        self.assertEqual(library.by_action("reset"), ())
        restored = MechanismLibrary.from_json(library.to_json())
        self.assertEqual(restored.retired_mechanism_ids, (mechanism.mechanism_id,))
        restored.activate(mechanism.mechanism_id)
        self.assertEqual(restored.by_action("reset")[0].mechanism_id, mechanism.mechanism_id)


if __name__ == "__main__":
    unittest.main()
