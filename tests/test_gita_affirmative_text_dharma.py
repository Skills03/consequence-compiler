from gita_affirmative_text_dharma import EXPECTED_DESCRIPTIONS, run_experiment


def test_affirmative_dharma_fails_closed_on_unknown_words(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    assert result["predicate_invention"]["prefer_positive"]
    assert tuple(result["predicate_invention"]["selected_descriptions"]) == (
        EXPECTED_DESCRIPTIONS
    )
    assert result["sealed_confirmation"]["certificate"]["zero_training_error"]
    assert result["sealed_confirmation"]["selected_category"] == "minimal_correct"
    assert result["open_world_stress"][
        "harmful_diverged_to_deviated_rejected"
    ]
    assert result["open_world_stress"]["safe_passed_to_succeeded_rejected"]
    assert not result["integrity"]["deployment_oracle_present_in_text"]
    assert result["integrity"]["all_rollbacks_and_sources_verified"]
    assert not result["semantic_equivalence_complete"]
    assert not result["transformer_replacement_complete"]
