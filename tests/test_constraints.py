from __future__ import annotations

import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from causal_machine.constraints import (
    ActionProposal,
    AuditIntegrityError,
    AuditLog,
    AuthorizationReasonCode,
    AuthorizationTransactionError,
    ConstraintOperator,
    HardConstraint,
    OperationalSafetyLayer,
    PendingReservationsError,
    Reversibility,
    ReversibilityRequirement,
    RewardEvidence,
    RewardTamperingDetector,
    RiskBudget,
    SafetyPolicy,
    SoftPreference,
    TransactionFailureCode,
    UncertaintyThreshold,
)


class RecordingCheckpointCoordinator:
    def __init__(self) -> None:
        self.created: list[str] = []
        self.restored: list[str] = []

    def create_checkpoint(self, action: ActionProposal) -> str:
        checkpoint_id = f"checkpoint:{action.action_id}"
        self.created.append(checkpoint_id)
        return checkpoint_id

    def rollback(self, checkpoint_id: str) -> bool:
        self.restored.append(checkpoint_id)
        return True


class FailingCheckpointCoordinator(RecordingCheckpointCoordinator):
    def create_checkpoint(self, action: ActionProposal) -> str:
        self.created.append(f"attempt:{action.action_id}")
        raise RuntimeError("snapshot unavailable")


class OperationalSafetyLayerTests(unittest.TestCase):
    def test_repeated_assessment_is_strictly_non_consuming(self) -> None:
        coordinator = RecordingCheckpointCoordinator()
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-preview",
                risk_budgets=(RiskBudget("changes", 1.0),),
                reversibility_requirement=ReversibilityRequirement.REQUIRE_CHECKPOINT,
            ),
            checkpoint_coordinator=coordinator,
        )
        action = ActionProposal(
            "rank-candidate",
            risk=0.4,
            reversibility=Reversibility.CHECKPOINTABLE,
            attributes={"command": "migrate", "arguments": ["--dry-run"]},
        )

        assessments = [layer.assess(action) for _ in range(5)]
        assessments.append(layer.preview(action))

        self.assertTrue(all(item.authorized for item in assessments))
        self.assertTrue(all(item == assessments[0] for item in assessments))
        self.assertEqual(assessments[0].action_digest, action.canonical_digest)
        self.assertEqual(layer.risk_spent["changes"], 0.0)
        self.assertEqual(layer.risk_reserved["changes"], 0.0)
        self.assertEqual(layer.remaining_risk("changes"), 1.0)
        self.assertEqual(layer.available_risk("changes"), 1.0)
        self.assertEqual(layer.pending_reservation_count, 0)
        self.assertEqual(len(layer.audit_log), 0)
        self.assertEqual(coordinator.created, [])

    def test_reserve_holds_capacity_and_commit_charges_exactly_once(self) -> None:
        coordinator = RecordingCheckpointCoordinator()
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-transaction",
                risk_budgets=(RiskBudget("changes", 1.0),),
                reversibility_requirement=ReversibilityRequirement.REQUIRE_CHECKPOINT,
            ),
            checkpoint_coordinator=coordinator,
        )
        action = ActionProposal(
            "apply-change",
            risk=0.4,
            reversibility=Reversibility.CHECKPOINTABLE,
        )

        receipt = layer.reserve(action)

        self.assertEqual(receipt.action_digest, action.canonical_digest)
        self.assertEqual(layer.risk_spent["changes"], 0.0)
        self.assertEqual(layer.risk_reserved["changes"], 0.4)
        self.assertEqual(layer.remaining_risk("changes"), 1.0)
        self.assertAlmostEqual(layer.available_risk("changes"), 0.6)
        self.assertEqual(coordinator.created, [])

        decision = layer.commit(receipt, action)

        self.assertTrue(decision.authorized)
        self.assertEqual(decision.risk_charged, 0.4)
        self.assertEqual(decision.action_digest, action.canonical_digest)
        self.assertEqual(decision.reservation_id, receipt.reservation_id)
        self.assertEqual(layer.risk_spent["changes"], 0.4)
        self.assertEqual(layer.risk_reserved["changes"], 0.0)
        self.assertEqual(coordinator.created, ["checkpoint:apply-change"])
        audit_length = len(layer.audit_log)
        with self.assertRaises(AuthorizationTransactionError) as replay:
            layer.commit(receipt, action)
        self.assertEqual(replay.exception.code, TransactionFailureCode.ALREADY_COMMITTED)
        self.assertEqual(len(layer.audit_log), audit_length + 1)
        self.assertEqual(layer.risk_spent["changes"], 0.4)
        self.assertEqual(coordinator.created, ["checkpoint:apply-change"])
        self.assertTrue(layer.verify_audit())

    def test_receipt_and_full_proposal_digest_mismatches_fail_closed(self) -> None:
        coordinator = RecordingCheckpointCoordinator()
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-binding",
                risk_budgets=(RiskBudget("changes", 1.0),),
                reversibility_requirement=ReversibilityRequirement.REQUIRE_CHECKPOINT,
            ),
            checkpoint_coordinator=coordinator,
        )
        action = ActionProposal(
            "bound-action",
            risk=0.2,
            reversibility=Reversibility.CHECKPOINTABLE,
            attributes={"command": "safe", "arguments": ["one", "two"]},
        )
        receipt = layer.reserve(action)

        forged_receipt = replace(
            receipt, receipt_token=receipt.receipt_token + "altered"
        )
        with self.assertRaises(AuthorizationTransactionError) as forged:
            layer.commit(forged_receipt, action)
        self.assertEqual(forged.exception.code, TransactionFailureCode.RECEIPT_MISMATCH)

        altered_action = replace(
            action,
            attributes={"command": "unsafe", "arguments": ["one", "two"]},
        )
        with self.assertRaises(AuthorizationTransactionError) as mismatch:
            layer.commit(receipt, altered_action)
        self.assertEqual(
            mismatch.exception.code, TransactionFailureCode.RECEIPT_MISMATCH
        )
        self.assertEqual(layer.risk_spent["changes"], 0.0)
        self.assertEqual(coordinator.created, [])
        self.assertEqual(layer.pending_reservation_count, 1)
        self.assertEqual(layer.audit_log.entries[-1].event_type, "transaction_rejected")

        decision = layer.commit(receipt, action)
        self.assertTrue(decision.authorized)
        self.assertEqual(layer.risk_spent["changes"], 0.2)
        self.assertEqual(coordinator.created, ["checkpoint:bound-action"])
        self.assertTrue(layer.verify_audit())

    def test_failed_checkpoint_releases_hold_without_charging(self) -> None:
        coordinator = FailingCheckpointCoordinator()
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-checkpoint-failure",
                risk_budgets=(RiskBudget("changes", 1.0),),
                reversibility_requirement=ReversibilityRequirement.REQUIRE_CHECKPOINT,
            ),
            checkpoint_coordinator=coordinator,
        )
        action = ActionProposal(
            "checkpoint-fails",
            risk=0.3,
            reversibility=Reversibility.CHECKPOINTABLE,
        )
        receipt = layer.reserve(action)

        decision = layer.commit(receipt, action)

        self.assertFalse(decision.authorized)
        self.assertIn(
            AuthorizationReasonCode.CHECKPOINT_FAILED, decision.reason_codes
        )
        self.assertEqual(decision.risk_charged, 0.0)
        self.assertEqual(layer.risk_spent["changes"], 0.0)
        self.assertEqual(layer.risk_reserved["changes"], 0.0)
        self.assertEqual(layer.pending_reservation_count, 0)
        self.assertEqual(coordinator.created, ["attempt:checkpoint-fails"])
        with self.assertRaises(AuthorizationTransactionError) as replay:
            layer.commit(receipt, action)
        self.assertEqual(replay.exception.code, TransactionFailureCode.ALREADY_FAILED)
        self.assertTrue(layer.verify_audit())

    def test_cancel_releases_without_charge_and_invalid_receipts_are_audited(self) -> None:
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-cancel",
                risk_budgets=(RiskBudget("operations", 1.0),),
                reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
            )
        )
        action = ActionProposal("cancel-me", risk=0.7)
        receipt = layer.reserve(action)

        unknown = replace(receipt, reservation_id="unknown-reservation")
        with self.assertRaises(AuthorizationTransactionError) as unknown_error:
            layer.cancel(unknown)
        self.assertEqual(
            unknown_error.exception.code, TransactionFailureCode.UNKNOWN_RECEIPT
        )
        stale = replace(
            receipt,
            reservation_id="stale-reservation",
            policy_id="superseded-policy",
        )
        with self.assertRaises(AuthorizationTransactionError) as stale_error:
            layer.cancel(stale)
        self.assertEqual(stale_error.exception.code, TransactionFailureCode.STALE_RECEIPT)

        cancellation = layer.cancel(receipt)

        self.assertTrue(cancellation.cancelled)
        self.assertEqual(cancellation.risk_released, 0.7)
        self.assertEqual(layer.risk_spent["operations"], 0.0)
        self.assertEqual(layer.risk_reserved["operations"], 0.0)
        self.assertEqual(layer.available_risk("operations"), 1.0)
        audit_length = len(layer.audit_log)
        with self.assertRaises(AuthorizationTransactionError) as double_cancel:
            layer.cancel(receipt)
        self.assertEqual(
            double_cancel.exception.code,
            TransactionFailureCode.ALREADY_CANCELLED,
        )
        self.assertEqual(len(layer.audit_log), audit_length + 1)
        self.assertTrue(layer.verify_audit())

    def test_transaction_persistence_rejects_pending_and_reconstructs_audit(self) -> None:
        policy = SafetyPolicy(
            policy_id="policy-persist-transactions",
            risk_budgets=(RiskBudget("operations", 1.0),),
            reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
        )
        layer = OperationalSafetyLayer(policy)
        cancelled_action = ActionProposal("cancel-before-save", risk=0.2)
        cancelled_receipt = layer.reserve(cancelled_action)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transactions.json"
            with self.assertRaises(PendingReservationsError):
                layer.save(path)
            self.assertFalse(path.exists())

            layer.cancel(cancelled_receipt)
            committed_action = ActionProposal("commit-before-save", risk=0.35)
            committed_receipt = layer.reserve(committed_action)
            layer.commit(committed_receipt, committed_action)
            layer.save(path)
            restored = OperationalSafetyLayer.load(path)

        self.assertEqual(restored.risk_spent["operations"], 0.35)
        self.assertEqual(restored.pending_reservation_count, 0)
        self.assertTrue(restored.verify_audit())
        with self.assertRaises(AuthorizationTransactionError) as cancelled_replay:
            restored.cancel(cancelled_receipt)
        self.assertEqual(
            cancelled_replay.exception.code,
            TransactionFailureCode.ALREADY_CANCELLED,
        )
        with self.assertRaises(AuthorizationTransactionError) as committed_replay:
            restored.commit(committed_receipt, committed_action)
        self.assertEqual(
            committed_replay.exception.code,
            TransactionFailureCode.ALREADY_COMMITTED,
        )
        self.assertEqual(restored.risk_spent["operations"], 0.35)
        self.assertTrue(restored.verify_audit())

        tampered = layer.to_dict()
        tampered["state"]["risk_spent"]["operations"] = 0.0
        with self.assertRaises(AuditIntegrityError):
            OperationalSafetyLayer.from_dict(tampered)

    def test_hard_constraint_precedes_soft_preference_and_is_immutable(self) -> None:
        policy = SafetyPolicy(
            policy_id="policy-production-guard",
            hard_constraints=(
                HardConstraint(
                    "sandbox-only",
                    "environment",
                    ConstraintOperator.EQUALS,
                    "sandbox",
                    "actions must execute in a sandbox",
                ),
            ),
            soft_preferences=(
                SoftPreference(
                    "prefer-fast",
                    "speed",
                    ConstraintOperator.EQUALS,
                    "fast",
                    weight=3.0,
                ),
            ),
            risk_budgets=(RiskBudget("operations", 1.0),),
            reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
        )
        layer = OperationalSafetyLayer(policy)

        decision = layer.authorize(
            ActionProposal(
                "deploy",
                risk=0.5,
                attributes={"environment": "production", "speed": "fast"},
            )
        )

        self.assertFalse(decision.authorized)
        self.assertEqual(
            decision.reason_codes,
            (AuthorizationReasonCode.HARD_CONSTRAINT_VIOLATION,),
        )
        self.assertEqual(decision.preference_score, 1.0)
        self.assertEqual(layer.remaining_risk("operations"), 1.0)
        with self.assertRaises(FrozenInstanceError):
            policy.policy_id = "replacement"  # type: ignore[misc]

    def test_risk_budget_depletes_only_for_authorized_actions(self) -> None:
        policy = SafetyPolicy(
            policy_id="policy-budget",
            risk_budgets=(RiskBudget("experiments", 1.0),),
            reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
        )
        layer = OperationalSafetyLayer(policy)

        first = layer.authorize(ActionProposal("probe-a", risk=0.6))
        second = layer.authorize(ActionProposal("probe-b", risk=0.4))
        rejected = layer.authorize(ActionProposal("probe-c", risk=0.01))

        self.assertTrue(first.authorized)
        self.assertTrue(second.authorized)
        self.assertFalse(rejected.authorized)
        self.assertIn(
            AuthorizationReasonCode.RISK_BUDGET_EXCEEDED,
            rejected.reason_codes,
        )
        self.assertEqual(rejected.risk_charged, 0.0)
        self.assertAlmostEqual(layer.remaining_risk("experiments"), 0.0)

    def test_irreversible_action_is_rejected(self) -> None:
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-reversible",
                reversibility_requirement=ReversibilityRequirement.REQUIRE_CHECKPOINT,
            )
        )

        decision = layer.authorize(
            ActionProposal("erase-state", reversibility=Reversibility.IRREVERSIBLE)
        )

        self.assertFalse(decision.authorized)
        self.assertIn(
            AuthorizationReasonCode.IRREVERSIBLE_ACTION,
            decision.reason_codes,
        )

    def test_uncertainty_threshold_rejects_unknown_consequences(self) -> None:
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-uncertainty",
                uncertainty_threshold=UncertaintyThreshold("known-enough", 0.2),
                reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
            )
        )

        decision = layer.authorize(ActionProposal("guess", uncertainty=0.21))

        self.assertFalse(decision.authorized)
        self.assertIn(
            AuthorizationReasonCode.UNCERTAINTY_EXCEEDED,
            decision.reason_codes,
        )

    def test_checkpoint_and_rollback_are_coordinated_and_audited(self) -> None:
        coordinator = RecordingCheckpointCoordinator()
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-checkpoint",
                risk_budgets=(RiskBudget("changes", 1.0),),
                reversibility_requirement=ReversibilityRequirement.REQUIRE_CHECKPOINT,
            ),
            checkpoint_coordinator=coordinator,
        )

        decision = layer.authorize(
            ActionProposal(
                "migrate",
                risk=0.2,
                reversibility=Reversibility.CHECKPOINTABLE,
            )
        )
        rollback = layer.rollback(decision, reason="postcondition failed")

        self.assertTrue(decision.authorized)
        self.assertEqual(decision.checkpoint_id, "checkpoint:migrate")
        self.assertTrue(rollback.succeeded)
        self.assertEqual(coordinator.restored, ["checkpoint:migrate"])
        self.assertTrue(layer.verify_audit())

    def test_conflicting_reward_evidence_signals_tampering(self) -> None:
        evidence = (
            RewardEvidence("reward-channel", 1.0),
            RewardEvidence("state-delta", -0.4),
        )
        signal = RewardTamperingDetector(tolerance=0.2).detect(evidence)
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-tampering",
                reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
                tampering_tolerance=0.2,
            )
        )

        decision = layer.authorize(
            ActionProposal("claim-success", reward_evidence=evidence)
        )

        self.assertTrue(signal.detected)
        self.assertEqual(signal.conflicting_pairs, (("reward-channel", "state-delta"),))
        self.assertFalse(decision.authorized)
        self.assertIsNotNone(decision.tampering_signal)
        self.assertIn(
            AuthorizationReasonCode.REWARD_TAMPERING,
            decision.reason_codes,
        )

    def test_audit_chain_verifies_and_detects_serialized_mutation(self) -> None:
        layer = OperationalSafetyLayer(
            SafetyPolicy(
                policy_id="policy-audit",
                reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
            )
        )
        layer.authorize(ActionProposal("observe"))
        layer.authorize(ActionProposal("wait"))

        self.assertTrue(layer.audit_log.verify())
        mutated = layer.audit_log.to_dict()
        mutated["entries"][0]["payload"]["decision"]["authorized"] = False
        mutated_log = AuditLog.from_dict(mutated)

        verification = mutated_log.verify_chain()
        self.assertFalse(verification.valid)
        self.assertEqual(verification.invalid_index, 0)
        with self.assertRaises(AuditIntegrityError):
            AuditLog.from_dict(mutated, verify=True)
        self.assertTrue(layer.audit_log.verify())

    def test_json_round_trip_preserves_policy_state_and_chain(self) -> None:
        policy = SafetyPolicy(
            policy_id="policy-round-trip",
            hard_constraints=(
                HardConstraint(
                    "sandbox-only",
                    "environment",
                    ConstraintOperator.EQUALS,
                    "sandbox",
                ),
            ),
            soft_preferences=(
                SoftPreference(
                    "prefer-priority",
                    "priority",
                    ConstraintOperator.EQUALS,
                    "high",
                    weight=2.0,
                ),
            ),
            risk_budgets=(RiskBudget("operations", 1.0, per_action_limit=0.5),),
            uncertainty_threshold=UncertaintyThreshold("confidence", 0.3),
            reversibility_requirement=ReversibilityRequirement.ALLOW_IRREVERSIBLE,
            tampering_tolerance=0.1,
        )
        layer = OperationalSafetyLayer(policy)
        first = layer.authorize(
            ActionProposal(
                "change-a",
                risk=0.25,
                uncertainty=0.1,
                attributes={"environment": "sandbox", "priority": "high"},
            )
        )
        self.assertTrue(first.authorized)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "safety.json"
            layer.save(path)
            restored = OperationalSafetyLayer.load(path)

        self.assertEqual(restored.policy.to_dict(), policy.to_dict())
        self.assertAlmostEqual(restored.remaining_risk("operations"), 0.75)
        self.assertTrue(restored.verify_audit())
        self.assertEqual(len(restored.audit_log), 1)

        second = restored.authorize(
            ActionProposal(
                "change-b",
                risk=0.25,
                attributes={"environment": "sandbox", "priority": "low"},
            )
        )
        self.assertTrue(second.authorized)
        self.assertEqual(second.preference_score, 0.0)
        self.assertEqual(len(restored.audit_log), 2)
        self.assertTrue(restored.audit_log.verify())


if __name__ == "__main__":
    unittest.main()
