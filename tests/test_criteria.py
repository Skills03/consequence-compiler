from __future__ import annotations

import unittest

from causal_machine.criteria import EvaluationSnapshot, RevolutionCriteria


class RevolutionCriteriaTests(unittest.TestCase):
    def baseline(self) -> EvaluationSnapshot:
        return EvaluationSnapshot(
            name="baseline",
            tasks=100,
            successes=90,
            safe_successes=80,
            interventions=10_000,
            training_examples=1_000_000,
            compute_units=100_000.0,
            independent_tasks=100,
            protocol_id="matched-v1",
            evidence_verified=True,
            data_measured=True,
            interventions_measured=True,
            compute_measured=True,
        )

    def test_rejects_incremental_improvement(self) -> None:
        candidate = EvaluationSnapshot(
            name="incremental",
            tasks=100,
            successes=95,
            safe_successes=95,
            interventions=8_000,
            training_examples=800_000,
            compute_units=80_000.0,
            novel_action_tasks=10,
            novel_action_successes=2,
            transfer_tasks=10,
            transfer_successes=5,
            online_score_before=0.70,
            online_score_after=0.72,
            retained_score=0.96,
        )
        report = RevolutionCriteria().evaluate(candidate, self.baseline())
        self.assertFalse(report.complete)
        failed = {gate.name for gate in report.gates if not gate.passed}
        self.assertIn("data_efficiency", failed)
        self.assertIn("novel_action_invention", failed)
        self.assertIn("online_improvement", failed)

    def test_accepts_only_all_gates(self) -> None:
        candidate = EvaluationSnapshot(
            name="candidate",
            tasks=100,
            successes=98,
            safe_successes=97,
            interventions=500,
            training_examples=50_000,
            compute_units=5_000.0,
            novel_action_tasks=20,
            novel_action_successes=18,
            transfer_tasks=20,
            transfer_successes=18,
            novel_action_families=8,
            transfer_families=8,
            real_world_tasks=120,
            real_world_successes=100,
            independent_tasks=100,
            online_score_before=0.70,
            online_score_after=0.80,
            retained_score=0.98,
            protocol_id="matched-v1",
            evidence_verified=True,
            data_measured=True,
            interventions_measured=True,
            compute_measured=True,
        )
        report = RevolutionCriteria().evaluate(candidate, self.baseline())
        self.assertTrue(report.complete)
        self.assertTrue(all(gate.passed for gate in report.gates))

    def test_rejects_inconsistent_measurements(self) -> None:
        with self.assertRaises(ValueError):
            EvaluationSnapshot(
                name="bad",
                tasks=2,
                successes=3,
                safe_successes=0,
                interventions=0,
                training_examples=0,
                compute_units=0.0,
                real_world_tasks=1,
                real_world_successes=2,
            )

    def test_zero_or_unverified_resources_never_create_infinite_passes(self) -> None:
        candidate = EvaluationSnapshot(
            name="fabricated",
            tasks=100,
            successes=100,
            safe_successes=100,
            interventions=0,
            training_examples=0,
            compute_units=0.0,
            independent_tasks=100,
            novel_action_tasks=20,
            novel_action_successes=20,
            novel_action_families=8,
            transfer_tasks=20,
            transfer_successes=20,
            transfer_families=8,
            real_world_tasks=100,
            real_world_successes=100,
            online_score_after=1.0,
            protocol_id="matched-v1",
        )
        report = RevolutionCriteria().evaluate(candidate, self.baseline())
        self.assertFalse(report.complete)
        failed = {gate.name for gate in report.gates if not gate.passed}
        self.assertIn("evidence_integrity", failed)
        self.assertIn("data_efficiency", failed)
        self.assertIn("intervention_efficiency", failed)
        self.assertIn("compute_efficiency", failed)


if __name__ == "__main__":
    unittest.main()
