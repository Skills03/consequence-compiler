from gita_closed_action_loop import EXPECTED_ACTIONS, run_experiment


def test_closes_bounded_loop_with_generated_actions_and_probes(tmp_path) -> None:
    result = run_experiment(tmp_path)

    assert result["passed"]
    assert result["closed_bounded_action_loop"]
    assert not result["closed_autonomous_general_loop"]
    assert not result["inputs"]["candidate_patches_supplied"]
    assert not result["inputs"]["probe_programs_supplied"]
    assert result["inputs"]["generic_probe_dispatcher_supplied"]
    assert result["selected_actions"] == EXPECTED_ACTIONS
    environments = {item["environment"]: item for item in result["environments"]}
    assert not environments["successor-law"]["objective_queries"]
    assert not environments["doubling-law"]["objective_queries"]
    query = environments["squaring-law"]["objective_queries"][0]
    assert query["input"] == 0
    assert query["predictions"] == {"value + 6": 6, "value * value": 0}
    assert query["objective_answer"] == 0
    assert all(
        item["action_generation"]["admissible_actions"] == 1
        for item in environments.values()
    )
    assert all(
        item["sealed_deployment"]["all_passed"]
        for item in environments.values()
    )
    assert not result["transformer_replacement_complete"]
