from __future__ import annotations

from paraphrase_consequence_state_benchmark import run


def test_active_calibration_solves_heldout_paraphrases() -> None:
    result = run(seed=20260714, facts=64, noops=24)
    passive = result["passive"]
    active = result["active"]

    assert passive["positive_answer_accuracy"] == 0.0
    assert passive["false_noop_writes"] > 0
    assert passive["heap_isomorphic"] is False

    assert active["calibration_examples"] == 38
    assert active["heap_isomorphic"] is True
    assert active["false_noop_writes"] == 0
    assert active["positive_answer_accuracy"] == 1.0
    assert active["answer_accuracy"] == 1.0
