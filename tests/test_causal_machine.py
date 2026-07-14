from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine import CausalProcessMachine
from causal_machine.trajectory_io import infer_outcome, ingest_jsonl


class CausalProcessMachineTests(unittest.TestCase):
    def build_binary_machine(self) -> CausalProcessMachine:
        machine = CausalProcessMachine(rebuild_interval=1000, seed=3)
        for index in range(8):
            machine.observe_text(
                f"Service failing. Cobalt lamp bright. Case {index}.",
                "reset_relay",
                "changed",
                "Service healthy.",
                1.0,
            )
            machine.observe_text(
                f"Service failing. Cobalt lamp dim. Case {index + 20}.",
                "reset_relay",
                "no_effect",
                "Service still failing.",
                -1.0,
                risk=0.5,
            )
        machine.rebuild_theory()
        return machine

    def test_synthesizes_executable_text_condition(self) -> None:
        machine = self.build_binary_machine()
        positive = machine.predict_outcomes(
            "Service failing. Cobalt lamp bright.", "reset_relay"
        )
        negative = machine.predict_outcomes(
            "Service failing. Cobalt lamp dim.", "reset_relay"
        )
        self.assertGreater(positive["changed"], positive["no_effect"])
        self.assertGreater(negative["no_effect"], negative["changed"])
        self.assertTrue(machine.reliable_programs())
        self.assertTrue(machine.concepts)

    def test_contradictions_rewrite_theory(self) -> None:
        machine = self.build_binary_machine()
        before_version = machine.structure_version
        for index in range(20):
            text = f"Service failing. Cobalt lamp bright. Revision {index}."
            machine.observe_text(
                text,
                "reset_relay",
                "no_effect",
                text,
                -1.0,
                risk=0.5,
            )
        machine.rebuild_theory()
        prediction = machine.predict_outcomes(
            "Service failing. Cobalt lamp bright.", "reset_relay"
        )
        self.assertGreater(machine.structure_version, before_version)
        self.assertEqual(max(prediction, key=prediction.get), "no_effect")

    def test_information_gain_selects_discriminating_probe(self) -> None:
        machine = CausalProcessMachine(rebuild_interval=1000, seed=4)
        for index in range(8):
            probe_outcome = "left" if index % 2 else "right"
            machine.observe_text(
                f"Unresolved system case {index}.",
                "probe_hidden_switch",
                probe_outcome,
                f"Finding {probe_outcome}.",
                -0.01,
            )
            machine.observe_text(
                f"Unresolved system case {index}.",
                "wait",
                "no_change",
                f"Unresolved system case {index}.",
                0.0,
            )
        machine.rebuild_theory()
        evaluations = machine.evaluate_actions(
            "Unresolved system.", ["wait", "probe_hidden_switch"]
        )
        self.assertEqual(evaluations[0].action, "probe_hidden_switch")
        self.assertGreater(evaluations[0].information_gain, 0.0)
        self.assertLess(evaluations[0].information_gain, 0.2)

    def test_repeated_aleatoric_outcomes_lose_information_value(self) -> None:
        machine = CausalProcessMachine(rebuild_interval=1000)
        early = None
        late = None
        for index in range(200):
            outcome = "heads" if index % 2 else "tails"
            machine.observe_text(
                "Identical unresolved state.",
                "sample_noise",
                outcome,
                f"Observed {outcome}.",
                0.0,
            )
            if index == 3:
                early = machine.evaluate_actions("Identical unresolved state.", ["sample_noise"])[0]
        late = machine.evaluate_actions("Identical unresolved state.", ["sample_noise"])[0]
        assert early is not None
        self.assertLess(late.information_gain, early.information_gain / 20.0)

    def test_information_value_is_discounted_by_intervention_risk(self) -> None:
        machine = CausalProcessMachine(rebuild_interval=1000, seed=5)
        for index in range(10):
            outcome = "left" if index % 2 else "right"
            state = f"Unknown switch sample {index}."
            machine.observe_text(
                state,
                "safe_probe",
                outcome,
                f"Safe finding {outcome}.",
                -0.04,
                risk=0.0,
            )
            machine.observe_text(
                state,
                "risky_probe",
                outcome,
                f"Risky finding {outcome}.",
                0.20,
                risk=0.35,
            )
        machine.rebuild_theory()
        choice = machine.choose_action(
            "Unknown switch.", ["risky_probe", "safe_probe"]
        )
        self.assertEqual(choice, "safe_probe")

    def test_verified_mechanism_executes_before_unrelated_probe(self) -> None:
        machine = CausalProcessMachine(rebuild_interval=1000, seed=6)
        for index in range(10):
            state = f"Service failing. Relay finding abnormal. Sample {index}."
            machine.observe_text(
                state,
                "repair_relay",
                "changed",
                "Service healthy.",
                0.45,
            )
            probe_outcome = "left" if index % 2 else "right"
            machine.observe_text(
                state,
                "probe_other_system",
                probe_outcome,
                f"Finding {probe_outcome}.",
                -0.04,
            )
        machine.rebuild_theory()
        choice = machine.choose_action(
            "Service failing. Relay finding abnormal.",
            ["probe_other_system", "repair_relay"],
        )
        self.assertEqual(choice, "repair_relay")

    def test_persistent_mechanism_memory(self) -> None:
        machine = self.build_binary_machine()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "theory.json"
            machine.save(path)
            restored = CausalProcessMachine.load(path)
        prediction = restored.predict_outcomes(
            "Service failing. Cobalt lamp bright.", "reset_relay"
        )
        self.assertEqual(max(prediction, key=prediction.get), "changed")

    def test_evidence_memory_can_resume_theory_revision(self) -> None:
        machine = self.build_binary_machine()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "theory.json"
            machine.save(path, include_evidence=True)
            restored = CausalProcessMachine.load(path)
        for index in range(20):
            text = f"Service failing. Cobalt lamp bright. New sample {index}."
            restored.observe_text(
                text,
                "reset_relay",
                "no_effect",
                text,
                -1.0,
                risk=0.5,
            )
        restored.rebuild_theory()
        prediction = restored.predict_outcomes(
            "Service failing. Cobalt lamp bright.", "reset_relay"
        )
        self.assertEqual(max(prediction, key=prediction.get), "no_effect")

    def test_inference_only_memory_refuses_unsafe_revision(self) -> None:
        machine = self.build_binary_machine()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            machine.save(path, include_evidence=False)
            restored = CausalProcessMachine.load(path)
        with self.assertRaises(RuntimeError):
            restored.observe_text("new", "act", "outcome", "after", 0.0)

    def test_complete_snapshot_rejects_derived_count_tampering(self) -> None:
        machine = self.build_binary_machine()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "theory.json"
            machine.save(path, include_evidence=True)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["action_counts"]["reset_relay"] += 1
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "action counts"):
                CausalProcessMachine.load(path)

    def test_ingests_existing_trajectory_shape(self) -> None:
        row = {
            "observation": "Tests are failing.",
            "action": "run_target_tests",
            "next_observation": "Tests passed.",
            "reward": 1.0,
            "risk": 0.0,
            "done": True,
            "returncode": 0,
        }
        self.assertEqual(infer_outcome(row), "goal_reached")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            machine = CausalProcessMachine(rebuild_interval=1000)
            report = ingest_jsonl(machine, path)
        self.assertEqual(report.rows_ingested, 1)
        self.assertEqual(len(machine.transitions), 1)


if __name__ == "__main__":
    unittest.main()
