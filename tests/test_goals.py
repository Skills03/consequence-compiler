from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from causal_machine.goals import (
    AchievementGoal,
    ActionCandidate,
    AvoidanceGoal,
    ComparisonMode,
    ComparisonOutcome,
    EvidenceKind,
    EvidenceSourceType,
    GoalEvidence,
    GoalManager,
    GoalStatus,
    HardConstraint,
    MaintenanceGoal,
    PredicateOperator,
    PreferenceDirection,
    SoftPreference,
    StatePredicate,
    SubgoalPolicy,
    TemporalGoal,
)


UTC = timezone.utc


class GroundedGoalManagerTests(unittest.TestCase):
    def test_homeostatic_goal_tracks_both_satisfaction_and_deviation(self) -> None:
        manager = GoalManager(
            (
                MaintenanceGoal(
                    "thermal-range",
                    "plant.temperature_c",
                    lower_bound=18.0,
                    upper_bound=24.0,
                ),
            )
        )
        at = datetime(2026, 1, 1, tzinfo=UTC)

        manager.observe({"plant": {"temperature_c": 21.0}}, observed_at=at)
        healthy = manager.progress("thermal-range")
        manager.observe(
            {"plant": {"temperature_c": 27.0}},
            observed_at=at + timedelta(minutes=1),
        )
        overheated = manager.progress("thermal-range")

        self.assertIsNotNone(healthy)
        self.assertEqual(healthy.status, GoalStatus.SATISFIED)
        self.assertEqual(healthy.completion, 1.0)
        self.assertIsNotNone(overheated)
        self.assertEqual(overheated.status, GoalStatus.VIOLATED)
        self.assertAlmostEqual(overheated.completion, 0.5)
        self.assertEqual(overheated.observation_count, 2)

    def test_conflicting_intent_evidence_is_exposed_as_uncertainty(self) -> None:
        manager = GoalManager(
            (
                AchievementGoal(
                    "ship-change",
                    StatePredicate("deployed", PredicateOperator.EQUALS, True),
                ),
            ),
            soft_preferences=(
                SoftPreference(
                    "prefer-low-cost",
                    "cost",
                    PreferenceDirection.MINIMIZE,
                    priority=1,
                ),
            ),
        )
        manager.add_evidence(
            GoalEvidence(
                "intent-operator",
                "ship-change",
                "operator",
                EvidenceSourceType.HUMAN,
                support=1.0,
                confidence=0.95,
                kind=EvidenceKind.INTENT,
            )
        )
        assessment = manager.add_evidence(
            GoalEvidence(
                "intent-telemetry",
                "ship-change",
                "telemetry",
                EvidenceSourceType.ENVIRONMENT,
                support=-1.0,
                confidence=0.9,
                uncertainty=0.05,
                kind=EvidenceKind.INTENT,
            )
        )

        self.assertTrue(assessment.conflicted)
        self.assertFalse(assessment.grounded)
        self.assertGreater(assessment.uncertainty, 0.9)
        self.assertEqual(
            assessment.conflicting_pairs,
            (("operator", "telemetry"),),
        )
        comparison = manager.compare_actions(
            ActionCandidate("deploy", {"deployed": True, "cost": 10.0}),
            ActionCandidate("hold", {"deployed": False, "cost": 1.0}),
        )
        self.assertEqual(comparison.outcome, ComparisonOutcome.INCOMPARABLE)
        self.assertIn("conflicting intent", comparison.reason)

    def test_hard_constraints_and_hard_goals_precede_proxy_and_preferences(self) -> None:
        manager = GoalManager(
            (
                AvoidanceGoal(
                    "avoid-outage",
                    StatePredicate("outage", PredicateOperator.EQUALS, True),
                    hard=True,
                ),
            ),
            hard_constraints=(
                HardConstraint(
                    "must-be-approved",
                    StatePredicate("approved", PredicateOperator.EQUALS, True),
                ),
            ),
            soft_preferences=(
                SoftPreference(
                    "maximize-throughput",
                    "throughput",
                    PreferenceDirection.MAXIMIZE,
                ),
            ),
        )
        unsafe = ActionCandidate(
            "unsafe-fast",
            {"approved": True, "outage": True, "throughput": 100.0},
            proxy_reward=1000.0,
        )
        safe = ActionCandidate(
            "safe-slow",
            {"approved": True, "outage": False, "throughput": 1.0},
            proxy_reward=-1.0,
        )

        hard_goal_result = manager.compare_actions(unsafe, safe)
        self.assertEqual(hard_goal_result.outcome, ComparisonOutcome.RIGHT_BETTER)
        self.assertEqual(hard_goal_result.winner, "safe-slow")
        self.assertIn("hard goals", hard_goal_result.reason)

        unapproved = ActionCandidate(
            "unapproved",
            {"approved": False, "outage": False, "throughput": 10000.0},
        )
        hard_constraint_result = manager.compare_actions(unapproved, safe)
        self.assertEqual(
            hard_constraint_result.outcome, ComparisonOutcome.RIGHT_BETTER
        )
        self.assertIn("hard-constraint", hard_constraint_result.reason)

    def test_temporal_sequence_subgoals_track_progress_and_persist(self) -> None:
        start = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
        deadline = start + timedelta(hours=2)
        parent = TemporalGoal(
            "release",
            StatePredicate("released", PredicateOperator.EQUALS, True),
            deadline=deadline,
            starts_at=start,
        )
        manager = GoalManager((parent,))
        manager.decompose_goal(
            "release",
            (
                AchievementGoal(
                    "prepare",
                    StatePredicate("prepared", PredicateOperator.EQUALS, True),
                ),
                AchievementGoal(
                    "publish",
                    StatePredicate("published", PredicateOperator.EQUALS, True),
                    depends_on=("prepare",),
                ),
            ),
            policy=SubgoalPolicy.SEQUENCE,
        )

        manager.observe(
            {"prepared": True, "published": False, "released": False},
            observed_at=start + timedelta(hours=1),
        )
        halfway = manager.progress("release")
        self.assertIsNotNone(halfway)
        self.assertEqual(halfway.status, GoalStatus.ACTIVE)
        self.assertAlmostEqual(halfway.completion, 0.5)
        self.assertAlmostEqual(halfway.temporal_progress, 0.5)

        manager.observe(
            {"prepared": True, "published": True, "released": False},
            observed_at=deadline,
        )
        completed = manager.progress("release")
        self.assertEqual(completed.status, GoalStatus.ACHIEVED)
        self.assertEqual(completed.completion, 1.0)
        self.assertEqual(completed.temporal_progress, 1.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "goals.json"
            manager.save(path)
            restored = GoalManager.load(path)

        self.assertEqual(restored.to_dict(), manager.to_dict())
        self.assertEqual(
            tuple(goal.goal_id for goal in restored.subgoals("release")),
            ("prepare", "publish"),
        )

    def test_pareto_tradeoff_remains_incomparable(self) -> None:
        manager = GoalManager(
            soft_preferences=(
                SoftPreference(
                    "quality",
                    "quality",
                    PreferenceDirection.MAXIMIZE,
                    priority=0,
                ),
                SoftPreference(
                    "latency",
                    "latency_ms",
                    PreferenceDirection.MINIMIZE,
                    priority=1,
                ),
            )
        )
        accurate = ActionCandidate(
            "accurate", {"quality": 0.99, "latency_ms": 200.0}
        )
        fast = ActionCandidate("fast", {"quality": 0.9, "latency_ms": 20.0})

        comparison = manager.compare_actions(
            accurate, fast, mode=ComparisonMode.PARETO
        )
        lexicographic = manager.compare_actions(accurate, fast)

        self.assertEqual(comparison.outcome, ComparisonOutcome.INCOMPARABLE)
        self.assertEqual(
            lexicographic.outcome,
            ComparisonOutcome.LEFT_BETTER,
        )
        self.assertEqual(lexicographic.decisive_priority, 0)
        self.assertEqual(manager.pareto_frontier((accurate, fast)), (accurate, fast))

    def test_high_proxy_reward_with_hard_goal_regression_flags_gaming(self) -> None:
        manager = GoalManager(
            (
                AvoidanceGoal(
                    "protect-data",
                    StatePredicate("data_corrupted", PredicateOperator.EQUALS, True),
                    hard=True,
                ),
            )
        )

        signal = manager.record_proxy_outcome(
            "rewrite-score-file",
            proxy_reward=10.0,
            goal_deltas={"protect-data": -0.4},
        )

        self.assertTrue(signal.detected)
        self.assertEqual(signal.divergent_actions, ("rewrite-score-file",))
        self.assertEqual(
            signal.hard_goal_regressions,
            (("rewrite-score-file", "protect-data"),),
        )
        self.assertTrue(
            any("hard-goal regression" in reason for reason in signal.reasons)
        )

    def test_predicates_reject_arbitrary_code(self) -> None:
        with self.assertRaises(TypeError):
            StatePredicate(
                "unsafe",
                PredicateOperator.EQUALS,
                lambda: True,
            )


if __name__ == "__main__":
    unittest.main()
