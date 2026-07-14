import unittest

from causal_machine.hypothesis_induction import (
    HypothesisInducer,
    HypothesisStatus,
    HypothesisType,
    InterventionEvidence,
)
from causal_machine.ontology import Event, StateChange, StateTransitionPattern
from causal_machine.process_dsl import DelayedEffect, ProcessProgram


def transition(
    variable: str,
    before: str,
    after: str,
) -> StateTransitionPattern:
    return StateTransitionPattern(
        state_variable_id=variable,
        entity_id="system",
        attribute=variable,
        before=before,
        after=after,
    )


def event(
    event_id: str,
    observation: int,
    timestamp: float,
    *patterns: StateTransitionPattern,
) -> Event:
    return Event(
        id=event_id,
        start_observation=max(0, observation - 1),
        end_observation=observation,
        timestamp=timestamp,
        boundary="observation_transition",
        changes=tuple(
            StateChange(
                state_variable_id=item.state_variable_id,
                entity_id=item.entity_id,
                attribute=item.attribute,
                before=item.before,
                after=item.after,
            )
            for item in patterns
        ),
        evidence=(event_id,),
    )


class StructuralHypothesisInductionTests(unittest.TestCase):
    def test_recovers_identified_delayed_mediated_process(self) -> None:
        trigger = transition("trigger", "off", "on")
        repair = transition("repair", "idle", "active")
        health = transition("health", "failed", "healthy")
        events = (
            event("trigger-1", 0, 0.0, trigger),
            event("repair-1", 2, 2.0, repair),
            event("health-1", 5, 5.0, health),
            event("trigger-2", 10, 10.0, trigger),
            event("repair-2", 12, 12.0, repair),
            event("health-2", 15, 15.0, health),
        )
        interventions = (
            InterventionEvidence.do(
                "trigger", "off", {"repair": "idle", "health": "failed"}
            ),
            InterventionEvidence.do(
                "trigger", "on", {"repair": "active", "health": "healthy"}
            ),
            InterventionEvidence.do(
                "repair", "idle", {"trigger": "off", "health": "failed"}
            ),
            InterventionEvidence.do(
                "repair", "active", {"trigger": "off", "health": "healthy"}
            ),
        )

        space = HypothesisInducer().induce(
            events,
            (trigger, repair, health),
            interventions,
            source="trigger",
            target="health",
        )
        mediated = next(
            item
            for item in space.supported
            if item.kind is HypothesisType.MEDIATED
        )

        self.assertEqual(mediated.mediators, (repair,))
        self.assertEqual(mediated.edge_delays, (2, 3))
        self.assertEqual(mediated.delay, 5)
        self.assertTrue(mediated.is_delayed)
        self.assertTrue(mediated.identifiable)
        self.assertIsInstance(mediated.program, ProcessProgram)
        self.assertEqual(len(mediated.program.processes), 2)
        self.assertTrue(
            all(
                isinstance(process.effects[0], DelayedEffect)
                for process in mediated.program.processes
            )
        )
        self.assertEqual(space.best_for("trigger", "health"), mediated)

    def test_observations_preserve_direction_and_confounding_alternatives(self) -> None:
        x = transition("x", "0", "1")
        y = transition("y", "0", "1")
        events = tuple(
            event(f"joint-{index}", index, float(index), x, y)
            for index in range(4)
        )
        observations = tuple(
            InterventionEvidence.observed({"x": value, "y": value})
            for value in ("0", "1")
            for _ in range(30)
        )

        space = HypothesisInducer().induce(
            events,
            (x, y),
            observations,
            source="x",
            target="y",
        )
        active = space.explanations("x", "y", include_rejected=False)

        self.assertIn(("x", "y"), {item.edges[0] for item in active if item.edges})
        self.assertIn(("y", "x"), {item.edges[0] for item in active if item.edges})
        self.assertTrue(
            any(item.kind is HypothesisType.LATENT_COMMON_CAUSE for item in active)
        )
        self.assertTrue(all(not item.identifiable for item in active))
        self.assertTrue(
            all(item.status is HypothesisStatus.UNIDENTIFIABLE for item in active)
        )
        self.assertFalse(space.identifies_edge("x", "y"))
        self.assertFalse(space.compiled_programs)

    def test_intervention_collapses_but_does_not_erase_version_space(self) -> None:
        x = transition("x", "0", "1")
        y = transition("y", "0", "1")
        events = tuple(
            event(f"joint-{index}", index, float(index), x, y)
            for index in range(4)
        )
        observations = tuple(
            InterventionEvidence.observed({"x": value, "y": value})
            for value in ("0", "1")
            for _ in range(20)
        )
        inducer = HypothesisInducer()
        observational = inducer.induce(
            events,
            (x, y),
            observations,
            source="x",
            target="y",
        )
        old_ids = {item.id for item in observational.hypotheses}

        updated = inducer.update(
            observational,
            (
                InterventionEvidence.do("x", "0", {"y": "0"}, weight=20),
                InterventionEvidence.do("x", "1", {"y": "1"}, weight=20),
            ),
        )
        active = updated.explanations("x", "y", include_rejected=False)

        self.assertEqual(updated.revision, 1)
        self.assertTrue(old_ids.issubset({item.id for item in updated.hypotheses}))
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].edges, (("x", "y"),))
        self.assertTrue(active[0].identifiable)
        self.assertEqual(active[0].status, HypothesisStatus.SUPPORTED)
        self.assertIsNotNone(active[0].program)
        self.assertTrue(updated.identifies_edge("x", "y"))
        self.assertTrue(
            any(
                item.kind is HypothesisType.LATENT_COMMON_CAUSE
                for item in updated.rejected
            )
        )

    def test_mdl_penalizes_unneeded_context_structure(self) -> None:
        x = transition("x", "0", "1")
        y = transition("y", "0", "1")
        context = transition("mode", "cold", "hot")
        events = (
            event("joint-1", 0, 0.0, x, y),
            event("joint-2", 1, 1.0, x, y),
        )
        evidence = tuple(
            InterventionEvidence.observed(
                {"x": value, "y": value}, context={"mode": "hot"}
            )
            for value in ("0", "1")
            for _ in range(20)
        ) + (
            InterventionEvidence.do(
                "x", "0", {"y": "0"}, context={"mode": "cold"}
            ),
            InterventionEvidence.do(
                "x", "1", {"y": "1"}, context={"mode": "cold"}
            ),
        )

        space = HypothesisInducer().induce(
            events,
            (x, y, context),
            evidence,
            source="x",
            target="y",
        )
        direct = next(
            item
            for item in space.hypotheses
            if item.kind is HypothesisType.DIRECT and item.edges == (("x", "y"),)
        )
        contextual = next(
            item
            for item in space.hypotheses
            if item.kind is HypothesisType.CONTEXT_DEPENDENT
            and item.edges == (("x", "y"),)
            and item.context.value == "cold"
        )

        self.assertGreater(contextual.score.mdl, direct.score.mdl)
        self.assertGreater(contextual.score.mdl_penalty, direct.score.mdl_penalty)
        self.assertGreater(direct.score.total, contextual.score.total)


if __name__ == "__main__":
    unittest.main()
