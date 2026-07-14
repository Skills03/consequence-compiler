from __future__ import annotations

from compiler_demo import build_demo_summary


def test_compiler_demo_summary_has_the_core_contrast() -> None:
    summary = build_demo_summary(
        seed=20260714,
        facts=64,
        noops=24,
        transformer_cache=None,
    )
    live = summary["live_example"]
    passive = summary["paraphrase_gate"]["passive"]
    active = summary["paraphrase_gate"]["active"]

    assert live["unseen_positive"]["passive"] == "NOOP"
    assert live["unseen_positive"]["active"] == "OWN(amber axis -> blue bridge)"
    assert live["dangerous_noop"]["passive"] != "NOOP"
    assert live["dangerous_noop"]["active"] == "NOOP"
    assert live["answer"] == "cedar delta"

    assert passive["heap_isomorphic"] is False
    assert passive["false_noop_writes"] > 0
    assert active["heap_isomorphic"] is True
    assert active["false_noop_writes"] == 0
    assert active["answer_accuracy"] == 1.0
