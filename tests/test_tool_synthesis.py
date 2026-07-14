from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine.tool_synthesis import (
    InputRef,
    NodeRef,
    PersistenceIntegrityError,
    PrimitiveRegistry,
    RejectionReason,
    SafetyPolicy,
    StaticAnalyzer,
    SynthesisRequest,
    ToolCase,
    ToolNode,
    ToolProgram,
    ToolStore,
    ToolSynthesizer,
    UnsafeExecutionError,
)


def verification_cases() -> dict[str, list[ToolCase]]:
    return {
        "train": [
            ToolCase("train-short", {"text": "one two"}, 2),
            ToolCase("train-spaces", {"text": " a   b c "}, 3),
        ],
        "holdout": [
            ToolCase("holdout-empty", {"text": ""}, 0),
            ToolCase("holdout-four", {"text": "a b c d"}, 4),
        ],
        "canary": [
            ToolCase("canary-one", {"text": "stable"}, 1),
            ToolCase("canary-five", {"text": "1 2 3 4 5"}, 5),
        ],
    }


def word_registry() -> PrimitiveRegistry:
    registry = PrimitiveRegistry()
    registry.register_pure(
        "tokenize",
        lambda text: text.split(),
        input_types={"text": str},
        output_type=list,
        effects=("tokenized",),
        cost=0.2,
        risk=0.01,
        implementation_id="tokenize-v1",
    )
    registry.register_pure(
        "count_items",
        lambda items: len(items),
        input_types={"items": list},
        output_type=int,
        preconditions=("tokenized",),
        effects=("counted",),
        cost=0.1,
        risk=0.01,
        implementation_id="count-items-v1",
    )
    return registry


class MemorySandbox:
    adapter_id = "memory-sandbox"

    def __init__(self) -> None:
        self.values: list[str] = []
        self.rollbacks = 0

    def checkpoint(self) -> list[str]:
        return list(self.values)

    def invoke(self, operation: str, arguments: dict[str, object]) -> str:
        if operation == "append":
            value = str(arguments["value"])
            self.values.append(value)
            return value
        if operation == "fail":
            raise RuntimeError("sandbox failure")
        raise ValueError("operation is not allow-listed")

    def rollback(self, checkpoint: list[str]) -> None:
        self.values[:] = checkpoint
        self.rollbacks += 1


class ToolSynthesisTests(unittest.TestCase):
    def test_invents_absent_typed_dataflow_tool_and_rejects_duplicate(self) -> None:
        registry = word_registry()
        store = ToolStore(registry)
        synthesizer = ToolSynthesizer(registry, store=store, clock=lambda: 10.0)
        request = SynthesisRequest(
            "word_count",
            {"text": str},
            int,
            verification_cases(),
            min_nodes=2,
            max_nodes=2,
        )

        decision = synthesizer.invent(request)

        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.artifact)
        self.assertEqual(
            [node.primitive for node in decision.candidate.nodes],
            ["tokenize", "count_items"],
        )
        self.assertEqual(decision.analysis.final_facts, ("counted", "tokenized"))
        self.assertAlmostEqual(decision.analysis.total_cost, 0.3)
        self.assertAlmostEqual(decision.analysis.total_risk, 0.02)
        self.assertTrue(decision.analysis.reversible)
        self.assertTrue(decision.verification.passed)
        self.assertEqual(decision.artifact.run(registry, {"text": "a b c"}), 3)
        self.assertIs(store.active("word_count"), decision.artifact)

        duplicate = synthesizer.invent(
            SynthesisRequest(
                "renamed_word_count",
                {"text": str},
                int,
                verification_cases(),
                min_nodes=2,
                max_nodes=2,
            )
        )
        self.assertTrue(duplicate.rejected)
        self.assertIn(RejectionReason.NOT_NOVEL, duplicate.reasons)
        self.assertIsNone(store.active("renamed_word_count"))

    def test_static_analysis_rejects_invalid_and_unsafe_without_invocation(self) -> None:
        calls: list[int] = []
        registry = PrimitiveRegistry()

        def risky(value: int) -> int:
            calls.append(value)
            return value + 1

        registry.register_pure(
            "risky",
            risky,
            input_types={"value": int},
            output_type=int,
            risk=0.9,
            reversible=False,
            implementation_id="risky-v1",
        )
        program = ToolProgram(
            "bad_tool",
            {"text": str},
            (ToolNode("n0", "risky", {"value": InputRef("text")}),),
            {"result": NodeRef("n0")},
        )
        suites = {
            "train": [ToolCase("bad-train", {"text": "1"}, 2)],
            "holdout": [ToolCase("bad-holdout", {"text": "2"}, 3)],
            "canary": [ToolCase("bad-canary", {"text": "3"}, 4)],
        }

        analysis = StaticAnalyzer(registry).analyze(program)
        self.assertFalse(analysis.valid)
        self.assertIn("type_mismatch", {issue.code for issue in analysis.issues})
        self.assertIn("risk_budget", {issue.code for issue in analysis.issues})
        self.assertIn("irreversible", {issue.code for issue in analysis.issues})

        decision = ToolSynthesizer(registry).consider(program, suites)
        self.assertTrue(decision.rejected)
        self.assertIn(RejectionReason.INVALID_PROGRAM, decision.reasons)
        self.assertIn(RejectionReason.UNSAFE, decision.reasons)
        self.assertEqual(calls, [])

    def test_training_only_selection_rejects_overfit_and_never_promotes(self) -> None:
        registry = PrimitiveRegistry()
        registry.register_pure(
            "memorize",
            lambda value: 2 if value == 1 else 0,
            input_types={"value": int},
            output_type=int,
            implementation_id="memorize-v1",
        )
        suites = {
            "train": [ToolCase("fit-one", {"value": 1}, 2)],
            "holdout": [ToolCase("unseen-three", {"value": 3}, 6)],
            "canary": [ToolCase("stable-four", {"value": 4}, 8)],
        }
        store = ToolStore(registry)

        decision = ToolSynthesizer(registry, store=store).invent(
            SynthesisRequest("double", {"value": int}, int, suites)
        )

        self.assertTrue(decision.rejected)
        self.assertEqual(decision.reason, "overfit")
        self.assertTrue(decision.verification.train.passed)
        self.assertFalse(decision.verification.holdout.passed)
        self.assertIsNone(store.active("double"))
        self.assertEqual(len(store.rejections), 1)

    def test_sandbox_adapter_rolls_back_failed_dataflow(self) -> None:
        adapter = MemorySandbox()
        registry = PrimitiveRegistry()
        registry.register_sandbox(
            "sandbox_append",
            adapter,
            operation="append",
            input_types={"value": str},
            output_type=str,
            effects=("written",),
            side_effects=("storage",),
            risk=0.05,
            implementation_id="sandbox-append-v1",
        )
        registry.register_sandbox(
            "sandbox_fail",
            adapter,
            operation="fail",
            input_types={"value": str},
            output_type=str,
            preconditions=("written",),
            side_effects=("storage",),
            risk=0.05,
            implementation_id="sandbox-fail-v1",
        )
        policy = SafetyPolicy(
            max_risk=0.2,
            allowed_side_effects=frozenset({"storage"}),
        )
        program = ToolProgram(
            "sandbox_transaction",
            {"value": str},
            (
                ToolNode("n0", "sandbox_append", {"value": InputRef("value")}),
                ToolNode(
                    "n1",
                    "sandbox_fail",
                    {"value": NodeRef("n0")},
                    after=("n0",),
                ),
            ),
            {"result": NodeRef("n1")},
        )

        with self.assertRaises(UnsafeExecutionError):
            program.execute(registry, {"value": "candidate"}, policy=policy)

        self.assertEqual(adapter.values, [])
        self.assertEqual(adapter.rollbacks, 1)

    def test_content_hash_persistence_tamper_detection_and_rollback(self) -> None:
        registry = word_registry()
        store = ToolStore(registry)
        decision = ToolSynthesizer(
            registry, store=store, clock=lambda: 20.0
        ).invent(
            SynthesisRequest(
                "word_count",
                {"text": str},
                int,
                verification_cases(),
                min_nodes=2,
                max_nodes=2,
            )
        )
        self.assertTrue(decision.accepted)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tools.json"
            store.save(path)
            loaded = ToolStore.load(path, registry=registry)

            self.assertEqual(
                loaded.active("word_count").content_hash,
                decision.artifact.content_hash,
            )
            self.assertEqual(
                loaded.execute("word_count", {"text": "round trip works"}),
                {"result": 3},
            )
            self.assertEqual(
                ToolProgram.from_json(decision.candidate.to_json()).content_hash,
                decision.candidate.content_hash,
            )

            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["active"]["word_count"] = "0" * 64
            with self.assertRaises(PersistenceIntegrityError):
                ToolStore.from_dict(payload, registry=registry)

        rollback = store.rollback("word_count", reason="canary drift")
        self.assertTrue(rollback.deactivated)
        self.assertIsNone(store.active("word_count"))


if __name__ == "__main__":
    unittest.main()
