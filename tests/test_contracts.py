from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from causal_machine.contracts import (
    Consequence,
    Evidence,
    EvidenceLedger,
    Intervention,
    Observation,
    StateChange,
    content_hash,
)


class ContractTests(unittest.TestCase):
    def make_evidence(
        self,
        value: int,
        *,
        confidence: float = 1.0,
        utility: float = 1.0,
    ) -> Evidence:
        observation = Observation.create(
            timestamp=float(value),
            source="test-runner",
            raw=f"counter is {value}",
            attributes={"counter": value},
            confidence=confidence,
        )
        intervention = Intervention.create(
            "increment",
            arguments={"amount": 1},
            cost=0.1,
            reversible=True,
            sandboxed=True,
        )
        consequence = Consequence(
            observations=(observation,),
            state_changes=(StateChange("counter", "value", value - 1, value),),
            utility=utility,
        )
        return Evidence.create(
            prior_state={"counter": value - 1},
            intervention=intervention,
            consequence=consequence,
            environment="unit-test",
        )

    def test_content_identity_is_deterministic(self) -> None:
        first = self.make_evidence(2)
        second = self.make_evidence(2)
        self.assertEqual(first.evidence_id, second.evidence_id)
        self.assertNotEqual(first.evidence_id, self.make_evidence(3).evidence_id)
        self.assertNotEqual(
            first.evidence_id,
            self.make_evidence(2, utility=0.5).evidence_id,
        )

    def test_observation_confidence_is_part_of_identity(self) -> None:
        low_confidence = Observation.create(
            timestamp=1.0,
            source="sensor",
            raw="detected",
            attributes={"active": True},
            confidence=0.25,
        )
        high_confidence = Observation.create(
            timestamp=1.0,
            source="sensor",
            raw="detected",
            attributes={"active": True},
            confidence=0.75,
        )
        self.assertNotEqual(
            low_confidence.observation_id,
            high_confidence.observation_id,
        )
        with self.assertRaisesRegex(ValueError, "observation_id"):
            Observation(
                observation_id=low_confidence.observation_id,
                timestamp=low_confidence.timestamp,
                source=low_confidence.source,
                raw=low_confidence.raw,
                attributes=low_confidence.attributes,
                confidence=high_confidence.confidence,
            )

    def test_id_bearing_constructors_reject_stale_nested_ids(self) -> None:
        evidence = self.make_evidence(2)
        changed_intervention = Intervention.create(
            "increment",
            arguments={"amount": 1},
            cost=0.2,
            reversible=True,
            sandboxed=True,
        )
        with self.assertRaisesRegex(ValueError, "evidence_id"):
            Evidence(
                evidence_id=evidence.evidence_id,
                prior_state_hash=evidence.prior_state_hash,
                intervention=changed_intervention,
                consequence=evidence.consequence,
                parent_evidence_ids=evidence.parent_evidence_ids,
                environment=evidence.environment,
            )

        intervention = evidence.intervention
        with self.assertRaisesRegex(ValueError, "intervention_id"):
            Intervention(
                intervention_id=intervention.intervention_id,
                operator=intervention.operator,
                arguments=intervention.arguments,
                cost=intervention.cost + 1.0,
                risk=intervention.risk,
                reversible=intervention.reversible,
                sandboxed=intervention.sandboxed,
            )

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            Observation.create(timestamp=float("nan"), source="x", raw="bad")
        with self.assertRaises(ValueError):
            Intervention.create("unsafe", risk=1.1)

    def test_ledger_round_trip(self) -> None:
        ledger = EvidenceLedger()
        ledger.append(self.make_evidence(1))
        ledger.append(self.make_evidence(2))
        self.assertTrue(ledger.verify())
        manifest = ledger.manifest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            ledger.save(path)
            restored = EvidenceLedger.load(path, expected_manifest=manifest)
        self.assertTrue(restored.verify())
        self.assertEqual(ledger.entries, restored.entries)
        self.assertEqual(manifest, restored.manifest())

    def test_entry_hash_binds_complete_evidence_content(self) -> None:
        evidence = self.make_evidence(1)
        ledger = EvidenceLedger()
        entry = ledger.append(evidence)
        expected = content_hash(
            {
                "sequence": 0,
                "previous_hash": "0" * 64,
                "evidence": evidence.to_dict(),
            }
        )
        id_only = content_hash(
            {
                "sequence": 0,
                "previous_hash": "0" * 64,
                "evidence_id": evidence.evidence_id,
            }
        )
        self.assertEqual(expected, entry.entry_hash)
        self.assertNotEqual(id_only, entry.entry_hash)

    def test_mutated_ledger_is_rejected(self) -> None:
        ledger = EvidenceLedger()
        ledger.append(self.make_evidence(1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            ledger.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["entries"][0]["entry_hash"] = "0" * 64
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                EvidenceLedger.load(path)

    def test_load_rejects_utility_and_nested_content_mutation(self) -> None:
        ledger = EvidenceLedger()
        ledger.append(self.make_evidence(1))
        mutations = (
            (
                "utility",
                lambda evidence: evidence["consequence"].__setitem__("utility", -5.0),
            ),
            (
                "observation content",
                lambda evidence: evidence["consequence"]["observations"][0].__setitem__(
                    "raw",
                    "forged observation",
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            for label, mutate in mutations:
                with self.subTest(label=label):
                    ledger.save(path)
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    mutate(payload["entries"][0]["evidence"])
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        EvidenceLedger.load(path)

    def test_truncation_requires_and_honors_external_anchor(self) -> None:
        ledger = EvidenceLedger()
        ledger.append(self.make_evidence(1))
        ledger.append(self.make_evidence(2))
        anchor = ledger.manifest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            ledger.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["entries"].pop()
            path.write_text(json.dumps(payload), encoding="utf-8")

            unanchored_prefix = EvidenceLedger.load(path)
            self.assertEqual(1, unanchored_prefix.entry_count)
            with self.assertRaises(ValueError):
                EvidenceLedger.load(
                    path,
                    expected_head=str(anchor["head_hash"]),
                )
            with self.assertRaises(ValueError):
                EvidenceLedger.load(
                    path,
                    expected_count=int(anchor["entry_count"]),
                )
            with self.assertRaises(ValueError):
                EvidenceLedger.load(path, expected_manifest=anchor)

    def test_save_replaces_atomically_and_preserves_previous_file_on_failure(self) -> None:
        ledger = EvidenceLedger()
        ledger.append(self.make_evidence(1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            ledger.save(path)
            persisted_entries = ledger.entries
            original_bytes = path.read_bytes()

            ledger.append(self.make_evidence(2))
            with mock.patch(
                "causal_machine.contracts.os.replace",
                side_effect=OSError("simulated replacement failure"),
            ):
                with self.assertRaises(OSError):
                    ledger.save(path)

            self.assertEqual(original_bytes, path.read_bytes())
            self.assertEqual([], list(path.parent.glob(f".{path.name}.*.tmp")))
            self.assertEqual(
                persisted_entries,
                EvidenceLedger.load(path).entries,
            )


if __name__ == "__main__":
    unittest.main()
