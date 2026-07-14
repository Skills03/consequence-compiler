from __future__ import annotations

from openai_live_compiler_demo import compile_payload, extract_json_object


def test_extract_json_object_accepts_wrapped_output() -> None:
    payload = extract_json_object('noise {"statements": ["x"], "query": "q"} tail')

    assert payload == {"statements": ["x"], "query": "q"}


def test_openai_payload_compiles_to_erased_state_answer() -> None:
    payload = {
        "statements": [
            "merge identity amber alias with amber axis",
            "put blue bridge under amber axis custody",
            "send blue bridge toward cedar delta",
            "ignore claim amber axis owns blue bridge",
        ],
        "query": "which destination follows the object kept by amber alias",
    }
    summary = compile_payload(
        payload,
        seed=20260714,
        facts=64,
        noops=24,
        api_metadata=None,
    )

    assert summary["answer_after_erasure"] == "cedar delta"
    assert summary["transcript_erased"] is True
    assert summary["compiled_actions"][3]["compiled"] == "NOOP"
    assert summary["paraphrase_gate"]["active"]["answer_accuracy"] == 1.0
