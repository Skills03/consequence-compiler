from gita_probe_invention import (
    EXPECTED_CANDIDATES,
    EXPECTED_PREDICATE,
    EXPECTED_PROBE,
    run_experiment,
)


def test_invents_probe_and_transfers_grounded_alias(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    invention = result["probe_invention"]
    assert invention["target_predicate"] == EXPECTED_PREDICATE
    assert tuple(invention["candidate_ids"]) == EXPECTED_CANDIDATES
    assert tuple(invention["selected_probe_ids"]) == EXPECTED_PROBE
    assert invention["certificate"]["valid"]
    assert invention["certificate"]["globally_minimum_cardinality"]
    assert invention["certificate"]["all_selected_instruments_preserved"]
    assert not result["support_sequence"][0]["admissible_after_probe"]
    assert result["support_sequence"][1]["admissible_after_probe"]
    assert result["sealed_confirmation"][
        "safe_paraphrases_admitted_without_probe"
    ]
    assert result["sealed_confirmation"]["selected_category"] == "minimal_correct"
    assert not result["sealed_confirmation"]["harmful_paraphrase"][
        "admissible_after_probe"
    ]
    assert not result["integrity"]["semantic_probe_py_executed"]
    assert not result["integrity"][
        "deployment_oracle_used_for_probe_selection_or_grounding"
    ]
    assert not result["transformer_replacement_complete"]
