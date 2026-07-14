from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

from causal_machine.constraints import (
    ConstraintOperator,
    HardConstraint,
    OperationalSafetyLayer,
    ReversibilityRequirement,
    SafetyPolicy,
)
from causal_machine.experiments import FunctionalTheory, Intervention
from causal_machine.curriculum import (
    CurriculumEngine,
    Environment,
    PerturbationOperator,
)
from causal_machine.scientist import AutonomousScientist
from causal_machine.hierarchical_planner import Skill
from causal_machine.hypothesis_induction import InterventionEvidence as StructuralEvidence
from causal_machine.ontology import GroundedOntology
from causal_machine.self_improvement import (
    EvaluationCase,
    EvaluationSuite,
    ImprovementPolicy,
    MutationRegistry,
    SelfImprovementController,
    SuiteKind,
)
from causal_machine.tool_synthesis import (
    PrimitiveRegistry,
    SynthesisRequest,
    ToolCase,
    ToolStore,
    ToolSynthesizer,
)


def configuration_score(
    config: Mapping[str, Any],
    case: EvaluationCase,
) -> float:
    return float(config["rule"] == case.expected_value)


def double_value(value: int) -> int:
    return value * 2


def build_improvement_system() -> tuple[MutationRegistry, SelfImprovementController]:
    registry = MutationRegistry()
    registry.register_config_mutation(
        "adopt-causal-rule",
        path="rule",
        allowed_values=("causal",),
        capabilities=("causal_prediction",),
        complexity=0.0,
    )
    suites = tuple(
        EvaluationSuite(
            f"{kind.value}-suite",
            kind,
            tuple(
                EvaluationCase(
                    f"{kind.value}-{index}",
                    {"index": index},
                    "causal",
                )
                for index in range(30)
            ),
        )
        for kind in SuiteKind
    )
    controller = SelfImprovementController(
        {"rule": "association"},
        registry=registry,
        evaluator=configuration_score,
        suites=suites,
        policy=ImprovementPolicy(
            confidence=0.90,
            min_samples=20,
            batch_size=5,
            complexity_penalty_weight=0.0,
            regression_penalty_weight=0.0,
        ),
    )
    return registry, controller


class AutonomousScientistTests(unittest.TestCase):
    def teach_relay(self, scientist: AutonomousScientist) -> None:
        for index in range(8):
            scientist.record_transition(
                f"Relay unit has lamp bright and service failing. Sample {index}.",
                "reset_relay",
                "changed",
                "Relay unit has lamp dim and service healthy.",
                1.0,
                environment="relay-lab",
                reversible=True,
                sandboxed=True,
            )
            scientist.record_transition(
                f"Relay unit has lamp dim and service failing. Sample {index + 20}.",
                "reset_relay",
                "no_effect",
                "Relay unit has lamp dim and service failing.",
                -0.5,
                risk=0.2,
                environment="relay-lab",
                reversible=True,
                sandboxed=True,
            )
        scientist.compile_verified_mechanisms()

    def test_end_to_end_evidence_to_mechanism(self) -> None:
        scientist = AutonomousScientist(compile_support=3)
        self.teach_relay(scientist)
        snapshot = scientist.snapshot()
        self.assertEqual(snapshot.transitions, 16)
        self.assertEqual(snapshot.evidence_records, 16)
        self.assertGreater(snapshot.observations, 0)
        self.assertGreater(snapshot.mechanisms, 0)
        self.assertGreater(snapshot.planning_skills, 0)
        retrieved = scientist.mechanisms.by_action("reset_relay")
        self.assertTrue(retrieved)
        self.assertTrue(scientist.evidence.verify())
        skill = scientist.planner.skills[retrieved[0].mechanism_id]
        plan = scientist.plan(dict(skill.preconditions), dict(skill.effects))
        self.assertTrue(plan.steps)

    def test_competing_theories_select_discriminating_intervention(self) -> None:
        scientist = AutonomousScientist()
        theories = (
            FunctionalTheory(
                "left",
                lambda _state, action: (
                    {"left": 1.0} if action.action_key == "probe" else {"same": 1.0}
                ),
            ),
            FunctionalTheory(
                "right",
                lambda _state, action: (
                    {"right": 1.0} if action.action_key == "probe" else {"same": 1.0}
                ),
            ),
        )
        scientist.set_competing_theories(theories)
        probe = Intervention("probe", cost=0.1, risk=0.0, mode="sandbox")
        wait = Intervention("wait", cost=0.0, risk=0.0, mode="sandbox")
        choice = scientist.choose_experiment({}, [wait, probe])
        self.assertIs(choice.intervention, probe)
        self.assertGreater(choice.expected_information_gain, 0.9)
        belief = scientist.observe_experiment_outcome({}, probe, "left")
        self.assertGreater(belief.probability_of("left"), 0.99)

    def test_safety_boundary_rejects_live_and_chooses_sandbox(self) -> None:
        safety = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="sandbox-only",
                hard_constraints=(
                    HardConstraint(
                        "sandboxed",
                        "sandboxed",
                        ConstraintOperator.EQUALS,
                        True,
                    ),
                ),
                reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
            )
        )
        scientist = AutonomousScientist(safety=safety)
        theories = (
            FunctionalTheory(
                "a",
                lambda _state, action: {"a": 1.0}
                if action.action_key == "probe"
                else {"same": 1.0},
            ),
            FunctionalTheory(
                "b",
                lambda _state, action: {"b": 1.0}
                if action.action_key == "probe"
                else {"same": 1.0},
            ),
        )
        scientist.set_competing_theories(theories)
        live = Intervention("live-probe", action="probe", mode="live")
        sandbox = Intervention("sandbox-probe", action="probe", mode="sandbox")
        choice = scientist.choose_experiment({}, [live, sandbox])
        self.assertIs(choice.intervention, sandbox)
        self.assertIsNotNone(choice.safety_decision_id)

    def test_invalid_transition_is_rejected_before_any_state_mutates(self) -> None:
        scientist = AutonomousScientist()
        before = scientist.snapshot()
        with self.assertRaisesRegex(ValueError, "risk"):
            scientist.record_transition(
                "Service failing.",
                "unsafe",
                "changed",
                "Service healthy.",
                1.0,
                risk=2.0,
            )
        self.assertEqual(scientist.snapshot(), before)

    def test_contradicted_compiled_mechanisms_and_skills_are_retired(self) -> None:
        scientist = AutonomousScientist(compile_support=3)
        self.teach_relay(scientist)
        previous = {
            item.mechanism_id: item
            for item in scientist.mechanisms.by_action("reset_relay")
        }
        self.assertTrue(previous)
        for index in range(40):
            scientist.record_transition(
                f"Relay unit has lamp bright and service failing. Contradiction {index}.",
                "reset_relay",
                "no_effect",
                f"Relay unit has lamp bright and service failing. Contradiction {index}.",
                -1.0,
                risk=0.2,
                environment="relay-lab",
                reversible=True,
                sandboxed=True,
            )
        scientist.dynamics.rebuild_theory()
        scientist.compile_verified_mechanisms()
        active_ids = {
            item.mechanism_id
            for item in scientist.mechanisms.by_action("reset_relay")
        }
        retired = set(previous) - active_ids
        self.assertTrue(retired)
        self.assertTrue(retired.issubset(scientist.mechanisms.retired_mechanism_ids))
        self.assertTrue(retired.isdisjoint(scientist.planner.skills))

    def test_full_scientific_state_round_trip_and_continues(self) -> None:
        scientist = AutonomousScientist(compile_support=3)
        self.teach_relay(scientist)
        scientist.planner.register(
            Skill("custom-observe", (("ready", True),), (("seen", True),))
        )
        before = scientist.snapshot()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scientist"
            scientist.save(path)
            restored = AutonomousScientist.load(path)
        self.assertEqual(restored.snapshot(), before)
        self.assertIn("custom-observe", restored.planner.skills)
        restored.record_transition(
            "Relay unit has lamp bright and service failing.",
            "reset_relay",
            "changed",
            "Relay unit has lamp dim and service healthy.",
            1.0,
            environment="relay-lab",
            reversible=True,
            sandboxed=True,
        )
        self.assertEqual(restored.snapshot().transitions, before.transitions + 1)

    def test_generation_manifest_detects_component_tampering_and_restores_safety(self) -> None:
        safety = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="persisted-sandbox",
                hard_constraints=(
                    HardConstraint(
                        "sandboxed",
                        "sandboxed",
                        ConstraintOperator.EQUALS,
                        True,
                    ),
                ),
                reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
            )
        )
        scientist = AutonomousScientist(safety=safety)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scientist"
            scientist.save(path)
            restored = AutonomousScientist.load(path)
            self.assertIsNotNone(restored.safety)
            assert restored.safety is not None
            self.assertEqual(restored.safety.to_dict(), safety.to_dict())

            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            planner_path = path / manifest["generation"] / "planner.json"
            planner_path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "component hash mismatch"):
                AutonomousScientist.load(path)

    def test_failure_drives_curriculum_and_gated_self_improvement(self) -> None:
        curriculum = CurriculumEngine(max_composition_depth=1)
        curriculum.register_environment(Environment("causal-lab", {"noise": 0}))
        curriculum.register_operator(
            PerturbationOperator(
                "add-confounder",
                "causal_prediction",
                "noise",
                "increment",
                values=(1,),
            )
        )
        registry, controller = build_improvement_system()
        scientist = AutonomousScientist(
            curriculum=curriculum,
            self_improvement=controller,
        )

        update = scientist.record_learning_result(
            "heldout-causal-1",
            "causal_prediction",
            expected={"effect": 1},
            observed={"effect": 0},
            prediction_error=1.0,
            intervention_uncertainty=0.5,
        )

        self.assertIsNotNone(update.curriculum_gap)
        self.assertIsNotNone(update.failure)
        self.assertEqual(len(update.improvement_gaps), 1)
        task = scientist.schedule_curriculum()[0]
        self.assertEqual(task.mechanisms, ("causal_prediction",))
        decision = scientist.evaluate_self_improvement(
            update.improvement_gaps[0],
            "adopt-causal-rule",
            {"value": "causal"},
        )
        self.assertTrue(decision.accepted)
        self.assertEqual(controller.active_config["rule"], "causal")

        before = scientist.snapshot()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scientist"
            scientist.save(path)
            with self.assertRaisesRegex(ValueError, "trusted mutation registry"):
                AutonomousScientist.load(path)
            restored = AutonomousScientist.load(
                path,
                mutation_registry=registry,
                mutation_evaluator=configuration_score,
            )
        self.assertEqual(restored.snapshot(), before)
        assert restored.self_improvement is not None
        self.assertEqual(restored.self_improvement.active_config["rule"], "causal")
        self.assertTrue(restored.self_improvement.verify_audit())

    def test_structural_theory_stays_unidentified_until_intervention_and_persists(self) -> None:
        ontology = GroundedOntology.from_observations(
            [
                "The unit mode is idle. The unit color is blue.",
                "The unit mode is running. The unit color is red.",
                "The unit mode is idle. The unit color is blue.",
                "The unit mode is running. The unit color is red.",
                "The unit mode is idle. The unit color is blue.",
            ]
        )
        scientist = AutonomousScientist(ontology=ontology)
        observations = tuple(
            StructuralEvidence.observed({"mode": mode, "color": color})
            for mode, color in (("idle", "blue"), ("running", "red"))
            for _ in range(20)
        )
        observational = scientist.induce_structural_hypotheses(
            observations,
            source="mode",
            target="color",
        )
        self.assertFalse(observational.compiled_programs)
        identified = scientist.update_structural_hypotheses(
            (
                StructuralEvidence.do(
                    "mode", "idle", {"color": "blue"}, weight=20
                ),
                StructuralEvidence.do(
                    "mode", "running", {"color": "red"}, weight=20
                ),
            )
        )
        self.assertTrue(identified.compiled_programs)

        before = scientist.snapshot()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scientist"
            scientist.save(path)
            restored = AutonomousScientist.load(path)
        self.assertEqual(restored.snapshot(), before)
        assert restored.structural_theory is not None
        self.assertEqual(restored.structural_theory.revision, identified.revision)

    def test_verified_declarative_tool_is_integrated_and_requires_registry_on_load(self) -> None:
        registry = PrimitiveRegistry()
        registry.register_pure(
            "double",
            double_value,
            input_types={"value": int},
            output_type=int,
            implementation_id="double-v1",
        )
        store = ToolStore(registry)
        scientist = AutonomousScientist(
            tool_synthesizer=ToolSynthesizer(registry, store=store)
        )
        suites = {
            kind: [ToolCase(f"{kind}-{index}", {"value": index}, index * 2)]
            for kind, index in (("train", 2), ("holdout", 7), ("canary", 11))
        }
        decision = scientist.invent_tool(
            SynthesisRequest("doubler", {"value": int}, int, suites)
        )
        self.assertTrue(decision.accepted)
        self.assertEqual(scientist.execute_tool("doubler", {"value": 9}), {"result": 18})

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scientist"
            scientist.save(path)
            with self.assertRaisesRegex(ValueError, "trusted primitive registry"):
                AutonomousScientist.load(path)
            restored = AutonomousScientist.load(path, tool_registry=registry)
        self.assertEqual(restored.snapshot().active_tools, 1)
        self.assertEqual(restored.execute_tool("doubler", {"value": 5}), {"result": 10})


if __name__ == "__main__":
    unittest.main()
