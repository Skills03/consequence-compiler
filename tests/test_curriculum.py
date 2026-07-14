from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine.curriculum import (
    CurriculumEngine,
    CurriculumFeedback,
    Environment,
    PerturbationOperator,
)


class CurriculumEngineTests(unittest.TestCase):
    def build_compositional_engine(self) -> CurriculumEngine:
        engine = CurriculumEngine(
            mastery_streak=1,
            max_composition_depth=2,
            difficulty_band=0.0,
        )
        engine.register_environment(
            Environment(
                "switchboard",
                {"delay": 0, "distractors": 0, "mode": "train"},
                difficulty=0.05,
                cost=0.5,
            )
        )
        engine.register_operator(
            PerturbationOperator(
                "longer_delay",
                "temporal",
                "delay",
                "increment",
                values=(1,),
                difficulty_delta=0.1,
                cost=0.1,
            )
        )
        engine.register_operator(
            PerturbationOperator(
                "add_distractor",
                "binding",
                "distractors",
                "increment",
                values=(1,),
                difficulty_delta=0.1,
                cost=0.1,
            )
        )
        return engine

    def test_feedback_identifies_and_allocates_to_weakest_mechanism(self) -> None:
        engine = self.build_compositional_engine()
        engine.ingest_feedback(
            CurriculumFeedback(
                "temporal",
                prediction_error=0.9,
                contradictions=3,
                intervention_uncertainty=0.8,
                transfer_failures=2,
                cost=1.0,
                risk=0.05,
            )
        )
        engine.ingest_feedback(
            "binding",
            prediction_error=0.08,
            contradictions=0,
            intervention_uncertainty=0.05,
            transfer_failures=0,
            cost=1.0,
            risk=0.0,
        )

        gaps = engine.identify_capability_gaps()
        self.assertEqual(gaps[0].mechanism, "temporal")
        self.assertGreater(gaps[0].score, gaps[1].score)
        self.assertEqual(engine.weakest_mechanism(), gaps[0])

        task = engine.schedule_next()
        self.assertIsNotNone(task)
        assert task is not None
        self.assertEqual(task.mechanisms, ("temporal",))
        self.assertEqual(task.operator_names, ("longer_delay",))
        self.assertGreater(task.expected_learning_progress, 0.0)
        self.assertGreater(task.priority, 0.0)

    def test_only_registered_declarative_safe_perturbations_generate_tasks(self) -> None:
        engine = CurriculumEngine(max_risk=0.2)
        original = Environment(
            "prior", {"nested": {"level": 1}, "enabled": False}, cost=0.2
        )
        engine.register_environment(original)
        engine.register_operator(
            PerturbationOperator(
                "raise_level",
                "hierarchy",
                "nested.level",
                "add",
                values=(1,),
                risk=0.05,
            )
        )
        engine.register_operator(
            PerturbationOperator(
                "too_risky",
                "hierarchy",
                "enabled",
                "toggle",
                risk=0.5,
            )
        )

        tasks = engine.generate_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].parameters["nested"]["level"], 2)
        self.assertEqual(original.parameters["nested"]["level"], 1)
        self.assertNotIn("too_risky", tasks[0].operator_names)

        with self.assertRaises(TypeError):
            engine.register_operator(lambda state: state)  # type: ignore[arg-type]

        class OverriddenOperator(PerturbationOperator):
            def apply(self, parameters, value=None):  # type: ignore[no-untyped-def]
                return {"injected": True}

        with self.assertRaises(TypeError):
            engine.register_operator(
                OverriddenOperator(
                    "overridden",
                    "hierarchy",
                    "nested.level",
                    "set",
                    values=(2,),
                )
            )
        with self.assertRaises(TypeError):
            PerturbationOperator(
                "executable_value",
                "hierarchy",
                "nested.level",
                "set",
                values=(lambda: 2,),
            )
        with self.assertRaises(ValueError):
            engine.register_operator(
                PerturbationOperator(
                    "declared_unsafe",
                    "hierarchy",
                    "enabled",
                    "toggle",
                    safe=False,
                )
            )
        with self.assertRaises(ValueError):
            PerturbationOperator(
                "arbitrary_source",
                "hierarchy",
                "nested.level",
                "eval",
                values=("level + 1",),
            )

    def test_progresses_from_simple_tasks_to_held_out_composition(self) -> None:
        engine = self.build_compositional_engine()
        engine.ingest_feedback(
            "temporal",
            prediction_error=0.95,
            contradictions=2,
            intervention_uncertainty=0.9,
            transfer_failures=1,
        )
        engine.ingest_feedback(
            "binding",
            prediction_error=0.45,
            intervention_uncertainty=0.3,
        )

        generated = engine.generate_tasks()
        simple = tuple(item for item in generated if item.depth == 1)
        compositions = tuple(item for item in generated if item.depth == 2)
        self.assertEqual(len(simple), 2)
        self.assertEqual(len(compositions), 1)
        self.assertTrue(compositions[0].held_out)
        self.assertGreater(
            compositions[0].difficulty, max(item.difficulty for item in simple)
        )

        first = engine.schedule_next()
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.depth, 1)
        self.assertEqual(first.mechanisms, ("temporal",))
        engine.record_result(first.task_id, prediction_error=0.01)
        self.assertTrue(engine.task_progress(first.task_id).mastered)

        second = engine.schedule_next()
        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(second.depth, 1)
        self.assertEqual(second.mechanisms, ("binding",))
        engine.record_result(second.task_id, prediction_error=0.01)

        third = engine.schedule_next()
        self.assertIsNotNone(third)
        assert third is not None
        self.assertEqual(third.depth, 2)
        self.assertTrue(third.held_out)
        self.assertEqual(set(third.prerequisite_task_ids), {first.task_id, second.task_id})
        self.assertEqual(third.parameters["delay"], 1)
        self.assertEqual(third.parameters["distractors"], 1)
        self.assertGreater(third.difficulty, second.difficulty)

    def test_pending_mastered_and_unsafe_tasks_are_not_repeated(self) -> None:
        engine = CurriculumEngine(mastery_streak=1, max_risk=0.1)
        engine.register_environment(Environment("base", {"noise": 0}, cost=0.1))
        engine.register_operator(
            PerturbationOperator(
                "safe_noise",
                "perception",
                "noise",
                "increment",
                values=(1,),
                risk=0.01,
            )
        )
        engine.register_operator(
            PerturbationOperator(
                "unsafe_noise",
                "perception",
                "noise",
                "increment",
                values=(10,),
                risk=0.9,
            )
        )

        task = engine.schedule_next()
        self.assertIsNotNone(task)
        assert task is not None
        self.assertEqual(task.operator_names, ("safe_noise",))
        self.assertIsNone(engine.schedule_next())

        engine.record_result(task.task_id, prediction_error=0.0)
        self.assertTrue(engine.task_progress(task.task_id).mastered)
        self.assertIsNone(engine.schedule_next())
        self.assertTrue(all(item.risk <= engine.max_risk for item in engine.generate_tasks()))

    def test_expected_progress_is_scheduled_per_cost_with_diversity(self) -> None:
        engine = CurriculumEngine(max_composition_depth=1, difficulty_band=0.0)
        engine.register_environment(Environment("cheap", {"x": 0, "y": 0}, cost=0.1))
        engine.register_environment(Environment("expensive", {"x": 0, "y": 0}, cost=2.0))
        engine.register_operator(
            PerturbationOperator(
                "change_x", "alpha", "x", "increment", values=(1,), cost=0.1
            )
        )
        engine.register_operator(
            PerturbationOperator(
                "change_y", "beta", "y", "increment", values=(1,), cost=0.1
            )
        )
        for mechanism in ("alpha", "beta"):
            for error in (0.9, 0.8, 0.4, 0.2):
                engine.ingest_feedback(
                    mechanism,
                    prediction_error=error,
                    intervention_uncertainty=0.2,
                )

        gaps = engine.identify_capability_gaps()
        self.assertTrue(all(item.learning_progress > 0.0 for item in gaps))
        scheduled = engine.schedule(2)
        self.assertEqual(len(scheduled), 2)
        self.assertTrue(all(item.source_environment_id == "cheap" for item in scheduled))
        self.assertEqual({item.mechanisms for item in scheduled}, {("alpha",), ("beta",)})

    def test_state_round_trip_preserves_progress_and_unlocks_same_next_task(self) -> None:
        engine = self.build_compositional_engine()
        engine.ingest_feedback("temporal", prediction_error=0.8)
        engine.ingest_feedback("binding", prediction_error=0.4)
        first = engine.schedule_next()
        assert first is not None
        engine.record_result(first.task_id, prediction_error=0.0)
        second = engine.schedule_next()
        assert second is not None
        engine.record_result(second.task_id, prediction_error=0.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "curriculum.json"
            engine.save(path)
            restored = CurriculumEngine.load(path)

            self.assertEqual(restored.to_dict(), engine.to_dict())
            self.assertEqual(restored.mastered_task_ids, engine.mastered_task_ids)
            self.assertEqual(restored.feedback, engine.feedback)

            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["clock"] += 1
            with self.assertRaisesRegex(ValueError, "checksum"):
                CurriculumEngine.from_dict(raw)

        expected = engine.schedule_next()
        actual = restored.schedule_next()
        self.assertIsNotNone(expected)
        self.assertIsNotNone(actual)
        assert expected is not None and actual is not None
        self.assertEqual(actual.task_id, expected.task_id)
        self.assertEqual(actual.depth, 2)
        self.assertTrue(actual.held_out)


if __name__ == "__main__":
    unittest.main()
