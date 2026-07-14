from __future__ import annotations

from action_quotient_core import NOOP, OWN
from raw_consequence_state_benchmark import (
    ConsequenceTransducer,
    evaluate,
    training_data,
)


def test_raw_consequence_state_erases_transcript_and_answers_exactly() -> None:
    result = evaluate(seed=20260714, facts=64, noops=24)
    assert result["heap_isomorphic"] is True
    assert result["false_noop_writes"] == 0
    assert result["answer_accuracy"] == 1.0
    assert result["state_cells"] == 64
    assert result["transcript_to_state_ratio"] > 8.0


def test_noop_rule_preempts_generic_own_template() -> None:
    statements, queries = training_data(seed=20260714)
    model = ConsequenceTransducer()
    model.train_statements(statements)
    model.train_queries(queries)

    assert model.compile_statement("amber axis owns beta blue")[0] == OWN
    assert model.compile_statement("not amber axis owns beta blue")[0] == NOOP
