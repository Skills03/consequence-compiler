from __future__ import annotations

from pathlib import Path

import pytest

from octonion_lm_gate import (
    DEFAULT_OCTONION_PATH,
    attention_audit,
    load_octonion_module,
    permanent_audit,
    run,
)


def _module():
    if not DEFAULT_OCTONION_PATH.exists():
        pytest.skip(f"missing {DEFAULT_OCTONION_PATH}")
    return load_octonion_module(DEFAULT_OCTONION_PATH)


def test_permanent_claim_is_not_implemented() -> None:
    audit = permanent_audit(_module())

    assert audit["passes_exact_permanent"] is False
    assert audit["relative_error"] > 0.1


def test_short_context_attention_ignores_permanent() -> None:
    audit = attention_audit(_module())

    assert audit["off_diagonal_mass"] > 0.0
    assert audit["max_attention_uniform_deviation"] < 1e-12
    assert audit["max_change_when_permanent_is_patched"] < 1e-12
    assert audit["uses_permanent_in_short_context"] is False


def test_gate_records_failure_against_consequence_control() -> None:
    result = run(
        octonion_path=Path(DEFAULT_OCTONION_PATH),
        seed=20260714,
        programs=8,
        train_episodes=1,
        eval_examples=2,
        compiler_facts=16,
        compiler_noops=6,
    )

    assert result["verdict"] == "fails_current_replacement_gate"
    assert result["codec"]["roundtrip_exact"] is False
    assert result["octonion_lm_probe"]["state_interface"] is False
    assert result["consequence_compiler_control"]["active_answer_accuracy"] == 1.0
