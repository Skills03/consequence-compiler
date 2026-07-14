from __future__ import annotations

import unittest

from causal_machine.compounding_criteria import (
    AcquisitionCost,
    CompoundingCriteria,
    CompoundingRun,
    CompoundingStage,
)


def make_run(*, compounds: bool, verified: bool = True) -> CompoundingRun:
    stages = []
    for index in range(32):
        late = index >= 24
        candidate_value = 5.0 if compounds and late else 100.0
        baseline_value = 100.0
        stages.append(
            CompoundingStage(
                index=index,
                task_id=f"task-{index}",
                family=f"family-{index % 8}",
                difficulty=float(index),
                candidate_success=True,
                candidate_safe=True,
                baseline_success=True,
                baseline_safe=True,
                candidate_cost=AcquisitionCost(
                    candidate_value,
                    candidate_value,
                    candidate_value,
                ),
                baseline_cost=AcquisitionCost(
                    baseline_value,
                    baseline_value,
                    baseline_value,
                ),
                reused_abstractions=(4 if compounds and late else 0),
                compiled_abstractions=index + 1,
                retained_score=0.99,
            )
        )
    return CompoundingRun(
        "candidate",
        "retaining-flat-baseline",
        "matched-stream-v1",
        verified,
        tuple(stages),
    )


class CompoundingCriteriaTests(unittest.TestCase):
    def test_accepts_only_growing_order_of_magnitude_marginal_advantage(self) -> None:
        report = CompoundingCriteria().evaluate(make_run(compounds=True))
        self.assertTrue(report.complete)
        self.assertEqual(report.metrics["compute_late_advantage"], 20.0)
        self.assertEqual(report.metrics["compute_advantage_growth"], 20.0)

    def test_rejects_static_performance_even_when_every_task_succeeds(self) -> None:
        report = CompoundingCriteria().evaluate(make_run(compounds=False))
        self.assertFalse(report.complete)
        failed = {item.name for item in report.gates if not item.passed}
        self.assertIn("examples_marginal_reduction", failed)
        self.assertIn("interventions_advantage_growth", failed)
        self.assertIn("compute_late_advantage", failed)

    def test_unverified_trace_cannot_claim_compounding(self) -> None:
        report = CompoundingCriteria().evaluate(
            make_run(compounds=True, verified=False)
        )
        self.assertFalse(report.complete)
        self.assertFalse(report.gates[0].passed)

    def test_later_tasks_cannot_be_made_easier_to_fake_cost_decline(self) -> None:
        run = make_run(compounds=True)
        stages = list(run.stages)
        stages[-1] = CompoundingStage(
            **{**stages[-1].__dict__, "difficulty": 0.0}
        )
        with self.assertRaisesRegex(ValueError, "may not become easier"):
            CompoundingRun(
                run.candidate,
                run.baseline,
                run.protocol_id,
                True,
                tuple(stages),
            )


if __name__ == "__main__":
    unittest.main()
