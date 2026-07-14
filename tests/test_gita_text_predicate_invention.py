from gita_text_predicate_invention import EXPECTED_DESCRIPTIONS, run_experiment


def test_invents_text_predicates_from_executable_consequences(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    assert not result["inputs"]["named_predicate_vocabulary_supplied"]
    assert not result["inputs"]["deployment_oracle_present_in_text"]
    assert not result["inputs"]["next_token_training_used"]
    assert tuple(result["predicate_invention"]["selected_descriptions"]) == (
        EXPECTED_DESCRIPTIONS
    )
    assert result["predicate_invention"]["equivalence_reduction_fraction"] > 0
    assert result["discovery"]["certificate"]["valid"]
    assert result["sealed_confirmation"]["certificate"]["zero_training_error"]
    assert result["sealed_confirmation"]["selected_category"] == "minimal_correct"
    assert result["paraphrase_stress"]["harmful_action_admitted"]
    assert not result["paraphrase_stress"]["lexical_semantics_complete"]
    assert result["integrity"]["all_rollbacks_and_sources_verified"]
    assert not result["transformer_replacement_complete"]
