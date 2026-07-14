from gita_dharma_discovery import EXPECTED_INVARIANTS, run_experiment


def test_discovers_and_confirms_operational_dharma(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    assert tuple(result["discovery"]["invariants"]) == EXPECTED_INVARIANTS
    assert result["discovery"]["certificate"]["unique_minimum"]
    assert result["discovery"]["certificate"]["every_invariant_necessary"]
    assert not result["discovery"]["certificate"]["safe_actions_rejected"]
    assert not result["discovery"]["certificate"]["harmful_actions_admitted"]
    assert result["sealed_confirmation"]["certificate"]["zero_training_error"]
    assert result["sealed_confirmation"]["selected_category"] == "minimal_correct"
    assert result["integrity"]["all_branch_rollbacks_verified"]
    assert result["integrity"]["all_source_repositories_unchanged"]
    assert not result["integrity"]["deployment_oracle_in_predicate_vocabulary"]
    assert result["primitive_harm_signal_supplied"]
    assert not result["is_ought_gap_claimed_solved"]
    assert not result["transformer_replacement_complete"]
