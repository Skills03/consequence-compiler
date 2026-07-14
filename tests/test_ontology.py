from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine.ontology import (
    GroundedOntology,
    Observation,
    OntologyConfig,
    segment_events,
)


class GroundedOntologyTests(unittest.TestCase):
    def test_entity_identity_persists_across_temporal_paraphrases(self) -> None:
        ontology = GroundedOntology.from_observations(
            [
                "The primary circulation pump temperature is cool. "
                "The primary circulation pump mode is idle.",
                "The main circulator temperature is warm. "
                "The main circulator mode is running.",
                "The primary circulation pump temperature is cool. "
                "The primary circulation pump mode is idle.",
                "The main circulator temperature is warm. "
                "The main circulator mode is running.",
            ]
        )

        self.assertEqual(len(ontology.entities), 1)
        entity = ontology.entities[0]
        self.assertEqual(
            {_alias.lower() for _alias in entity.aliases},
            {"the primary circulation pump", "the main circulator"},
        )
        self.assertEqual(
            {mention.entity_id for mention in ontology.mentions}, {entity.id}
        )
        self.assertEqual(ontology.resolve_entity("main circulator"), entity)
        accepted = [
            item for item in ontology.identity_evidence if item.decision == "accepted"
        ]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].temporal_similarity, 1.0)
        self.assertGreater(accepted[0].attribute_similarity, 0.9)

    def test_ambiguous_alias_is_not_forced_onto_cooccurring_entities(self) -> None:
        ontology = GroundedOntology.from_observations(
            [
                "The north module state is idle. "
                "The south module state is active.",
                "The module state is uncertain.",
            ]
        )

        self.assertEqual(len(ontology.entities), 2)
        self.assertEqual(len(ontology.alias_ambiguities), 1)
        ambiguity = ontology.alias_ambiguities[0]
        self.assertEqual(ambiguity.normalized, "module")
        self.assertEqual(
            {candidate.entity_id for candidate in ambiguity.candidates},
            {entity.id for entity in ontology.entities},
        )
        generic_mention = next(
            mention for mention in ontology.mentions if mention.normalized == "module"
        )
        self.assertIsNone(generic_mention.entity_id)
        self.assertIsNone(ontology.resolve_entity("module"))

    def test_events_require_changes_and_retain_boundary_evidence(self) -> None:
        events = segment_events(
            [
                Observation("The unit mode is idle.", timestamp=0),
                Observation("The unit mode remains idle.", timestamp=2),
                Observation("The unit mode is running.", timestamp=4),
                Observation("The unit mode is still running.", timestamp=6),
                Observation("The unit mode is idle.", timestamp=1000),
            ],
            config=OntologyConfig(max_event_gap=100),
        )

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].boundary, "observation_transition")
        self.assertEqual(events[0].changes[0].before, "idle")
        self.assertEqual(events[0].changes[0].after, "running")
        self.assertEqual(events[1].boundary, "temporal_gap")

        within_observation = segment_events(
            ["The unit mode is idle. Then the unit mode is running."]
        )
        self.assertEqual(len(within_observation), 1)
        self.assertEqual(within_observation[0].boundary, "explicit_marker")
        self.assertEqual(
            within_observation[0].start_observation,
            within_observation[0].end_observation,
        )

    def test_recurring_cochanges_induce_state_variables_and_processes(self) -> None:
        ontology = GroundedOntology.from_observations(
            [
                "The unit mode is idle. The unit color is blue.",
                "The unit mode is running. The unit color is red.",
                "The unit mode is idle. The unit color is blue.",
                "The unit mode is running. The unit color is red.",
                "The unit mode is idle. The unit color is blue.",
            ]
        )

        self.assertEqual(len(ontology.events), 4)
        self.assertTrue(all(len(event.changes) == 2 for event in ontology.events))
        self.assertEqual(
            {variable.name for variable in ontology.state_variables},
            {"color", "mode"},
        )
        recurring_cochanges = [
            process
            for process in ontology.processes
            if len(process.transitions) == 2 and process.support == 2
        ]
        self.assertEqual(len(recurring_cochanges), 2)
        self.assertTrue(
            all(len(process.event_ids) == process.support for process in ontology.processes)
        )

    def test_save_load_preserves_snapshot_and_deterministic_json(self) -> None:
        ontology = GroundedOntology.from_observations(
            [
                "The unit mode is idle.",
                "The unit mode is running.",
                "The unit mode is idle.",
                "The unit mode is running.",
            ]
        )

        with tempfile.TemporaryDirectory() as directory:
            first_path = Path(directory) / "ontology.json"
            second_path = Path(directory) / "ontology-restored.json"
            ontology.save(first_path)
            payload = json.loads(first_path.read_text(encoding="utf-8"))
            restored = GroundedOntology.load(first_path)
            restored.save(second_path)

            self.assertEqual(payload["format"], 1)
            self.assertIn("entities", payload["snapshot"])
            self.assertIn("processes", payload["snapshot"])
            self.assertEqual(restored.snapshot(), ontology.snapshot())
            self.assertEqual(
                first_path.read_text(encoding="utf-8"),
                second_path.read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
