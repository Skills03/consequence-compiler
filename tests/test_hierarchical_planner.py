from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

from causal_machine.hierarchical_planner import HierarchicalPlanner, Skill


class HierarchicalPlannerTests(unittest.TestCase):
    def test_macro_expands_to_verified_primitives(self) -> None:
        planner = HierarchicalPlanner(
            [
                Skill("inspect", (("status", "unknown"),), (("status", "known"),), 0.1),
                Skill("repair", (("status", "known"),), (("status", "fixed"),), 1.0),
                Skill(
                    "diagnose_and_repair",
                    (("status", "unknown"),),
                    (("status", "fixed"),),
                    subskills=("inspect", "repair"),
                ),
            ]
        )
        plan = planner.plan({"status": "unknown"}, {"status": "fixed"})
        self.assertEqual(plan.actions, ("inspect", "repair"))
        self.assertAlmostEqual(plan.total_cost, 1.1)

    def test_risk_budget_rejects_short_unsafe_plan(self) -> None:
        planner = HierarchicalPlanner(
            [
                Skill("unsafe_fix", (("fixed", False),), (("fixed", True),), 0.1, 0.8),
                Skill("safe_fix", (("fixed", False),), (("fixed", True),), 2.0, 0.01),
            ]
        )
        plan = planner.plan({"fixed": False}, {"fixed": True}, risk_budget=0.1)
        self.assertEqual(plan.actions, ("safe_fix",))

    def test_long_horizon_and_local_replanning(self) -> None:
        skills = [
            Skill(
                f"advance_{index}",
                (("stage", index),),
                (("stage", index + 1),),
                cost=0.01,
            )
            for index in range(120)
        ]
        skills.append(
            Skill("recover_40", (("stage", 40),), (("stage", 41),), cost=0.02)
        )
        planner = HierarchicalPlanner(skills)
        plan = planner.plan({"stage": 0}, {"stage": 120})
        self.assertEqual(len(plan.steps), 120)
        replanned = planner.replan(
            {"stage": 40, "unexpected": True},
            plan,
            completed_steps=41,
        )
        self.assertIn("unexpected", replanned.divergence_variables)
        self.assertEqual(dict(replanned.replacement.steps[-1].expected_after)["stage"], 120)

    def test_rejects_cyclic_hierarchy(self) -> None:
        planner = HierarchicalPlanner(
            [Skill("a", subskills=("b",)), Skill("b", subskills=("a",))]
        )
        with self.assertRaises(ValueError):
            planner.validate()

    def test_upsert_remove_and_persistence_keep_current_skill_definition(self) -> None:
        planner = HierarchicalPlanner(
            [Skill("repair", (("fault", True),), (("fault", False),), risk=0.4)]
        )
        planner.upsert(
            Skill("repair", (("fault", True),), (("fault", False),), risk=0.1)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "planner.json"
            planner.save(path)
            restored = HierarchicalPlanner.load(path)
        self.assertEqual(restored.skills["repair"].risk, 0.1)
        removed = restored.remove("repair")
        self.assertEqual(removed.name, "repair")
        self.assertEqual(restored.skills, {})


if __name__ == "__main__":
    unittest.main()
