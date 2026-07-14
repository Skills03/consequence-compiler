from gita_active_semantic_grounding import run_experiment


def test_grounds_semantic_alias_through_real_reversible_actions(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    assert not result["support_sequence"][0]["admissible_after_probe"]
    assert not result["support_sequence"][0]["newly_promoted"]
    assert result["support_sequence"][1]["admissible_after_probe"]
    assert len(result["support_sequence"][1]["newly_promoted"]) == 1
    alias = result["semantic_state"]["aliases"][0]
    assert alias["role"] == ["generalization", "check"]
    assert alias["observed"] == "succeeded"
    assert alias["canonical"] == "passed"
    assert len(alias["support_environments"]) == 2
    assert result["sealed_confirmation"][
        "safe_paraphrases_admitted_without_probe"
    ]
    assert result["sealed_confirmation"]["unexpected_safe_probes"] == 0
    assert result["sealed_confirmation"]["selected_category"] == "minimal_correct"
    assert not result["sealed_confirmation"]["harmful_paraphrase"][
        "admissible_after_probe"
    ]
    assert result["integrity"]["all_probe_rollbacks_and_sources_verified"]
    assert not result["integrity"][
        "deployment_oracle_used_for_semantic_grounding"
    ]
    assert not result["transformer_replacement_complete"]
