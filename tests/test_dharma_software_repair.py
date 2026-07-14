from dharma_software_repair import run_experiment


def test_executable_dharma_repair_quotient(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    assert result["execution"]["source_repository_unchanged"]
    assert result["execution"]["all_candidate_rollbacks_verified"]
    assert result["selection"]["minimal_correct_selected_in_both_runs"]
    assert not result["selection"]["scalar_score_used_for_selection"]
    assert result["buddhi_quotient"]["dharma_states"] == 1
    assert result["buddhi_quotient"]["future_certificate"]["right_congruent"]
    assert result["outcomes"]["minimal_correct"]["admissible"]
    assert result["outcomes"]["larger_correct"]["admissible"]
    assert result["outcomes"]["overfit"]["violations"] == [
        "hidden_checks_preserved"
    ]
    assert result["outcomes"]["regression"]["violations"] == [
        "regressions_preserved"
    ]
    assert not result["transformer_replacement_complete"]
