from gita_instrument_generation import (
    EXPECTED_INSTRUMENTS,
    EXPECTED_PREDICATE,
    EXPECTED_SELECTED,
    run_experiment,
)


def test_generates_missing_instrument_and_transfers_it(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    generation = result["program_generation"]
    selection = result["instrument_selection"]
    assert generation["grammar_rules"] == 1
    assert not generation["function_bodies_used_for_generation"]
    assert not generation["counterexample_names_target_function"]
    assert tuple(generation["generated_instrument_ids"]) == EXPECTED_INSTRUMENTS
    assert all(
        count == 0
        for count in generation["initial_probe_files_by_environment"].values()
    )
    assert selection["target_predicate"] == EXPECTED_PREDICATE
    assert tuple(selection["selected_instrument_ids"]) == EXPECTED_SELECTED
    assert selection["certificate"]["valid"]
    assert result["support_sequence"][1]["admissible_after_probe"]
    assert result["sealed_confirmation"][
        "safe_paraphrases_admitted_without_probe"
    ]
    assert result["sealed_confirmation"]["selected_category"] == "minimal_correct"
    assert not result["sealed_confirmation"]["harmful_paraphrase"][
        "admissible_after_probe"
    ]
    assert not result["integrity"][
        "existing_role_probe_or_semantic_probe_executed"
    ]
    assert not result["closed_autonomous_loop"]
