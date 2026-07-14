from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from causal_machine.self_improvement import (
    AuditIntegrityError,
    ComparisonVerdict,
    DecisionReason,
    EvaluationCase,
    EvaluationSuite,
    FailureKind,
    ImprovementPolicy,
    LineageEvent,
    MutationApplicationError,
    MutationRegistry,
    SelfImprovementController,
    SuiteKind,
    UnknownMutationError,
    sequential_compare,
)


def causal_score(config: dict[str, object], case: EvaluationCase) -> float:
    inputs = case.inputs_dict
    treatment = int(inputs["treatment"])
    confounder = int(inputs["confounder"])
    domain = str(inputs["domain"])
    rule = config["prediction_rule"]

    if rule == "causal_adjustment":
        prediction = treatment
    elif rule == "train_lookup":
        prediction = treatment if domain == "train" else 1 - treatment
    else:
        prediction = confounder
    return float(prediction == case.expected_value)


def make_cases(prefix: str, domain: str, count: int, *, aligned: bool) -> tuple[EvaluationCase, ...]:
    cases = []
    for index in range(count):
        treatment = index % 2
        confounder = treatment if aligned else 1 - treatment
        cases.append(
            EvaluationCase(
                case_id=f"{prefix}-{index:03d}",
                inputs={
                    "treatment": treatment,
                    "confounder": confounder,
                    "domain": domain,
                },
                expected=treatment,
                tags=("causal-effect",),
            )
        )
    return tuple(cases)


def make_suites() -> tuple[EvaluationSuite, ...]:
    return (
        EvaluationSuite("causal-train", SuiteKind.TRAIN, make_cases("train", "train", 30, aligned=False)),
        EvaluationSuite(
            "causal-held-out",
            SuiteKind.HOLDOUT,
            make_cases("holdout", "holdout", 30, aligned=False),
        ),
        EvaluationSuite(
            "stable-canary",
            SuiteKind.CANARY,
            make_cases("canary", "canary", 30, aligned=True),
        ),
    )


def make_registry() -> MutationRegistry:
    registry = MutationRegistry()
    registry.register_config_mutation(
        "set-causal-rule",
        path="prediction_rule",
        allowed_values=("causal_adjustment",),
        capabilities=("interventional_prediction",),
        complexity=0.25,
    )
    registry.register_config_mutation(
        "set-train-lookup",
        path="prediction_rule",
        allowed_values=("train_lookup",),
        capabilities=("interventional_prediction",),
        complexity=0.25,
    )
    return registry


def make_controller(
    *, registry: MutationRegistry | None = None
) -> SelfImprovementController:
    return SelfImprovementController(
        {"prediction_rule": "association"},
        registry=registry or make_registry(),
        evaluator=causal_score,
        suites=make_suites(),
        policy=ImprovementPolicy(
            confidence=0.90,
            min_samples=20,
            batch_size=5,
            minimum_holdout_gain=0.05,
            complexity_penalty_weight=0.02,
            regression_penalty_weight=0.5,
        ),
    )


def add_prediction_gap(controller: SelfImprovementController):
    controller.record_prediction_failure(
        "heldout-effect-1",
        "interventional_prediction",
        expected={"effect": 1},
        observed={"effect": 0},
        severity=0.8,
        reason="confounding was treated as a causal parent",
    )
    controller.record_prediction_failure(
        "heldout-effect-2",
        "interventional_prediction",
        expected={"effect": 0},
        observed={"effect": 1},
        severity=1.0,
    )
    return controller.identify_capability_gaps(min_failures=2)[0]


class SelfImprovementControllerTests(unittest.TestCase):
    def test_identifies_prediction_and_plan_gaps_as_immutable_records(self) -> None:
        controller = make_controller()
        prediction_gap = add_prediction_gap(controller)
        controller.record_plan_failure(
            "plan-1",
            "intervention_ordering",
            expected=["block", "act"],
            observed=["act"],
            severity=0.7,
        )

        gaps = controller.identify_capability_gaps()

        self.assertEqual(prediction_gap.kind, FailureKind.PREDICTION)
        self.assertEqual(prediction_gap.occurrences, 2)
        self.assertAlmostEqual(prediction_gap.mean_severity, 0.9)
        self.assertEqual({gap.kind for gap in gaps}, {FailureKind.PREDICTION, FailureKind.PLAN})
        with self.assertRaises(FrozenInstanceError):
            prediction_gap.occurrences = 99  # type: ignore[misc]

    def test_only_registered_json_mutations_can_be_proposed(self) -> None:
        controller = make_controller()
        gap = add_prediction_gap(controller)

        with self.assertRaises(UnknownMutationError):
            controller.propose_mutation(gap, "python-exec", {"source": "raise SystemExit"})
        with self.assertRaises((TypeError, MutationApplicationError)):
            controller.propose_mutation(gap, "set-causal-rule", {"value": causal_score})
        with self.assertRaises(MutationApplicationError):
            controller.propose_mutation(gap, "set-causal-rule", {"value": "unregistered"})

        proposal = controller.propose_mutation(
            gap, "set-causal-rule", {"value": "causal_adjustment"}
        )
        candidate_copy = proposal.candidate_config.to_dict()
        candidate_copy["prediction_rule"] = "tampered"
        self.assertEqual(proposal.candidate_config["prediction_rule"], "causal_adjustment")

    def test_held_out_causal_improvement_is_promoted_and_round_trips(self) -> None:
        registry = make_registry()
        controller = make_controller(registry=registry)
        gap = add_prediction_gap(controller)
        root_id = controller.active_version_id
        proposal = controller.propose_mutation(
            gap, "set-causal-rule", {"value": "causal_adjustment"}
        )

        decision = controller.evaluate_and_promote(proposal)

        self.assertTrue(decision.accepted)
        self.assertEqual(decision.reasons, (DecisionReason.PROMOTED,))
        self.assertEqual(decision.penalized_holdout.verdict, ComparisonVerdict.IMPROVED)
        self.assertEqual(controller.active_config["prediction_rule"], "causal_adjustment")
        self.assertNotEqual(controller.active_version_id, root_id)
        self.assertEqual(controller.lineage[-1].event, LineageEvent.PROMOTION)
        self.assertTrue(controller.verify_audit())

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "self-improvement.json"
            controller.save(path)
            restored = SelfImprovementController.load(
                path, registry=registry, evaluator=causal_score
            )

        self.assertEqual(restored.active_config, controller.active_config)
        self.assertEqual(restored.lineage, controller.lineage)
        self.assertEqual(restored.decisions, controller.decisions)
        self.assertTrue(restored.verify_audit())

    def test_overfit_and_regressive_candidate_is_rejected_and_rolled_back(self) -> None:
        controller = make_controller()
        gap = add_prediction_gap(controller)
        root_id = controller.active_version_id
        proposal = controller.propose_mutation(
            gap, "set-train-lookup", {"value": "train_lookup"}
        )

        decision = controller.evaluate_and_promote(proposal)

        results = {result.kind: result for result in decision.suite_results}
        self.assertGreater(results[SuiteKind.TRAIN].mean_difference, 0.0)
        self.assertLess(results[SuiteKind.CANARY].mean_difference, 0.0)
        self.assertFalse(decision.accepted)
        self.assertTrue(decision.rolled_back)
        self.assertIn(DecisionReason.HOLDOUT_NOT_IMPROVED, decision.reasons)
        self.assertIn(DecisionReason.CANARY_REGRESSION, decision.reasons)
        self.assertEqual(controller.active_version_id, root_id)
        self.assertEqual(controller.active_config["prediction_rule"], "association")
        self.assertEqual(len(controller.lineage), 1)

    def test_complexity_penalty_can_block_an_apparent_gain(self) -> None:
        registry = MutationRegistry()
        registry.register_config_mutation(
            "expensive-causal-rule",
            path="prediction_rule",
            allowed_values=("causal_adjustment",),
            capabilities=("interventional_prediction",),
            complexity=10.0,
        )
        controller = SelfImprovementController(
            {"prediction_rule": "association"},
            registry=registry,
            evaluator=causal_score,
            suites=make_suites(),
            policy=ImprovementPolicy(
                confidence=0.90,
                min_samples=20,
                batch_size=5,
                complexity_penalty_weight=0.1,
                maximum_complexity=10.0,
            ),
        )
        gap = add_prediction_gap(controller)
        proposal = controller.propose_mutation(
            gap, "expensive-causal-rule", {"value": "causal_adjustment"}
        )

        decision = controller.evaluate_and_promote(proposal)

        self.assertFalse(decision.accepted)
        self.assertEqual(decision.complexity_penalty, 1.0)
        self.assertIn(DecisionReason.HOLDOUT_NOT_IMPROVED, decision.reasons)

    def test_explicit_rollback_appends_lineage_without_mutating_history(self) -> None:
        controller = make_controller()
        gap = add_prediction_gap(controller)
        root = controller.lineage[0]
        decision = controller.evaluate_and_promote(
            controller.propose_mutation(
                gap, "set-causal-rule", {"value": "causal_adjustment"}
            )
        )
        promoted = controller.lineage[-1]

        rollback = controller.rollback(reason="canary drift after deployment")

        self.assertTrue(decision.accepted)
        self.assertEqual(promoted.event, LineageEvent.PROMOTION)
        self.assertEqual(rollback.event, LineageEvent.ROLLBACK)
        self.assertEqual(rollback.parent_version_id, promoted.version_id)
        self.assertEqual(rollback.source_version_id, root.version_id)
        self.assertEqual(controller.active_config, root.config.to_dict())
        self.assertEqual(len(controller.lineage), 3)
        self.assertTrue(controller.verify_audit())

    def test_sequential_comparison_records_each_look(self) -> None:
        comparison = sequential_compare(
            [1.0] * 40,
            confidence=0.90,
            min_samples=20,
            batch_size=5,
            minimum_effect=0.05,
        )

        self.assertEqual(comparison.verdict, ComparisonVerdict.IMPROVED)
        self.assertLessEqual(comparison.samples_used, comparison.total_samples)
        self.assertGreater(comparison.final.lower_bound, 0.05)
        self.assertEqual(comparison.looks[0].samples, 20)

    def test_tampered_persisted_audit_is_rejected(self) -> None:
        registry = make_registry()
        controller = make_controller(registry=registry)
        add_prediction_gap(controller)
        payload = json.loads(controller.to_json())
        payload["audit"][0]["payload"]["format_version"] = 999

        with self.assertRaises(AuditIntegrityError):
            SelfImprovementController.from_json(
                json.dumps(payload), registry=registry, evaluator=causal_score
            )


if __name__ == "__main__":
    unittest.main()
