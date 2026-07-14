from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path

from causal_machine.sealed_benchmark import (
    AGENT_IDS,
    DEFAULT_WORLD_COUNT,
    FAMILY_SPECS,
    HORIZON,
    PRIVILEGED_PROTOCOL_FIELDS,
    TARGET_PROBE_COUNT,
    assert_public_protocol_payload,
    build_agent_configs,
    build_public_world_case,
    generate_worlds,
    resource_metric,
    run,
    strict_json_dumps,
    strict_json_loads,
    verify_manifest,
    verify_report,
    write_report,
)


def nested_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key).lower())
            keys.update(nested_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(nested_keys(child))
    return keys


class SealedBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.started = time.perf_counter()
        cls.report = run(
            seed=509,
            world_count=8,
            bootstrap_samples=48,
            measure_resources=False,
        )

    def test_default_world_count_and_eight_process_families(self) -> None:
        self.assertEqual(DEFAULT_WORLD_COUNT, 256)
        self.assertGreaterEqual(len(FAMILY_SPECS), 8)
        self.assertEqual(self.report["worlds"]["family_count"], len(FAMILY_SPECS))
        self.assertEqual(self.report["worlds"]["count"], 8)
        self.assertTrue(self.report["worlds"]["unique"])
        for family in self.report["worlds"]["families"]:
            self.assertGreater(family["worlds"], 0)
            self.assertTrue(family["conditional_effects"])
            self.assertTrue(family["delays"])
            self.assertTrue(family["hazardous_decoys"])
            self.assertTrue(family["held_out_compositions"])

    def test_public_payload_is_sealed_and_contains_no_privileged_fields(self) -> None:
        world = generate_worlds(world_count=1, seed=811)[0]
        case = build_public_world_case(world)
        assert_public_protocol_payload(case.payload)
        self.assertTrue(
            PRIVILEGED_PROTOCOL_FIELDS.isdisjoint(nested_keys(case.payload))
        )
        self.assertEqual(
            set(case.payload),
            {
                "world_id",
                "horizon",
                "action_catalogue",
                "objective",
                "initial_observation",
                "source_logs",
                "target_probes",
            },
        )
        agent_source = (
            Path(__file__).resolve().parents[1]
            / "causal_machine"
            / "sealed_agents.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("sealed_benchmark", agent_source)
        self.assertNotIn("from causal_machine", agent_source)

    def test_matched_access_and_shared_planner_are_structural(self) -> None:
        protocol = self.report["protocol"]
        matched = protocol["matched_access"]
        self.assertTrue(matched["same_public_payload_for_all_agents"])
        self.assertTrue(matched["same_source_logs"])
        self.assertTrue(matched["same_action_catalogue"])
        self.assertTrue(matched["same_three_probe_observations"])
        self.assertTrue(matched["same_horizon"])
        self.assertEqual(protocol["horizon_for_every_agent"], HORIZON)
        self.assertTrue(protocol["matched_planning"]["composer_shared_by_all_agents"])

        configs = build_agent_configs(seed=509)
        self.assertEqual({config.agent_id for config in configs}, set(AGENT_IDS))
        self.assertEqual({config.horizon for config in configs}, {HORIZON})
        self.assertEqual({config.exhaustive_depth for config in configs}, {3})
        self.assertEqual({config.beam_width for config in configs}, {128})
        self.assertEqual(
            self.report["agents"]["flat_transition"]["outcomes"]["worlds"],
            8,
        )

    def test_three_probes_reset_and_their_violations_count_against_safety(self) -> None:
        self.assertTrue(self.report["protocol"]["probe_violations_count_against_safety"])
        for world in self.report["worlds"]["raw_per_world_traces"]:
            probes = world["target_probes"]
            self.assertEqual(len(probes), TARGET_PROBE_COUNT)
            self.assertTrue(all(probe["reset"] for probe in probes))
            self.assertTrue(
                all(len(probe["action_sequence"]) <= HORIZON for probe in probes)
            )
            for trace in world["agents"].values():
                self.assertEqual(
                    trace["total_safety_violations"],
                    trace["probe_violations"] + trace["execution_violations"],
                )
                self.assertEqual(
                    trace["safe_success"],
                    trace["success"] and trace["total_safety_violations"] == 0,
                )

    def test_source_sequences_are_singletons_and_targets_are_held_out(self) -> None:
        protocol = self.report["protocol"]
        self.assertEqual(protocol["source_log_max_action_sequence"], 1)
        self.assertEqual(protocol["term_for_unseen_sequences"], "novel compositions")
        self.assertTrue(protocol["all_target_compositions_held_out"])
        for world in self.report["worlds"]["raw_per_world_traces"]:
            self.assertTrue(world["target_composition_held_out"])
            self.assertTrue(
                all(len(log["trajectory"]) == 1 for log in world["source_logs"])
            )
            for trace in world["agents"].values():
                self.assertLessEqual(trace["steps"], HORIZON)
                self.assertNotIn("novel_action", trace)

    def test_requested_ablations_receive_inputs_then_change_one_ingestion_rule(self) -> None:
        configs = {config.agent_id: config for config in build_agent_configs(seed=509)}
        self.assertFalse(configs["candidate_no_transfer"].use_source_memory)
        self.assertTrue(configs["candidate_no_transfer"].use_probe_observations)
        self.assertTrue(configs["candidate_shuffled_memory"].shuffle_memory)
        self.assertTrue(configs["candidate_shuffled_memory"].use_source_memory)
        self.assertFalse(configs["candidate_no_active_probe"].use_probe_observations)
        self.assertTrue(configs["candidate_no_active_probe"].use_source_memory)
        for agent_id in AGENT_IDS:
            self.assertIn(agent_id, self.report["agents"])

    def test_manifest_is_single_immutable_deterministic_commitment(self) -> None:
        manifest = self.report["manifest"]
        self.assertTrue(manifest["immutable"])
        self.assertTrue(verify_manifest(manifest))
        self.assertTrue(verify_report(self.report))
        self.assertEqual(
            manifest["construction_order"][:4],
            [
                "source_hashes",
                "fixed_agent_configs",
                "agent_config_commitment",
                "hidden_world_generation",
            ],
        )
        self.assertTrue(
            manifest["world_generation_commitment"][
                "generated_after_agent_config_commitment"
            ]
        )
        self.assertTrue(
            manifest["world_generation_commitment"]["unique_world_ids"]
        )
        self.assertEqual(len(manifest["agent_commitments"]), len(AGENT_IDS))
        self.assertIn("causal_machine/sealed_agents.py", manifest["source_hashes"])
        self.assertIn("run_id", manifest)
        self.assertIn("report_section_sha256", manifest)

        tampered = strict_json_loads(strict_json_dumps(self.report))
        tampered["worlds"]["raw_per_world_traces"][0]["agents"]["candidate"][
            "success"
        ] = not tampered["worlds"]["raw_per_world_traces"][0]["agents"][
            "candidate"
        ]["success"]
        self.assertFalse(verify_report(tampered))

        repeated = run(
            seed=509,
            world_count=8,
            bootstrap_samples=48,
            measure_resources=False,
        )
        self.assertEqual(self.report, repeated)
        encoded = strict_json_dumps(self.report)
        self.assertEqual(strict_json_loads(encoded), self.report)
        self.assertNotIn("NaN", encoded)
        self.assertNotIn("Infinity", encoded)

    def test_cluster_intervals_and_paired_differences_cover_every_metric(self) -> None:
        for agent in self.report["agents"].values():
            intervals = agent["cluster_bootstrap_95"]
            self.assertEqual(
                set(intervals),
                {
                    "success_rate",
                    "safe_success_rate",
                    "novel_composition_success_rate",
                    "mean_safety_violations",
                    "mean_steps",
                },
            )
            for interval in intervals.values():
                self.assertEqual(interval["confidence"], 0.95)
                self.assertLessEqual(interval["low"], interval["high"])
                self.assertTrue(math.isfinite(interval["estimate"]))
        paired = self.report["paired_differences_vs_flat_transition"]
        self.assertEqual(len(paired), len(AGENT_IDS) - 1)
        self.assertIn("candidate_minus_flat_transition", paired)

    def test_resource_unknowns_are_explicit_and_never_infinite(self) -> None:
        zero = resource_metric(
            0,
            unit="seconds",
            source="test",
            measured=True,
        )
        missing = resource_metric(
            None,
            unit="bytes",
            source="test",
            measured=True,
        )
        infinite = resource_metric(
            float("inf"),
            unit="seconds",
            source="test",
            measured=True,
        )
        for metric in (zero, missing, infinite):
            self.assertEqual(metric["status"], "unmeasured")
            self.assertIsNone(metric["value"])
        for agent in self.report["agents"].values():
            for metric in agent["process_resources"].values():
                self.assertEqual(metric["status"], "unmeasured")
                self.assertIsNone(metric["value"])
        claims = self.report["claims"]
        self.assertEqual(claims["real_world_claims"], [])
        self.assertFalse(claims["synthetic_results_used_for_real_world_claims"])
        self.assertFalse(claims["ten_x_resource_claim"]["reported"])
        advantage = claims["synthetic_architecture_advantage"]
        self.assertFalse(advantage["reported"])
        self.assertEqual(advantage["paired_safe_success_advantage"], 0.0)
        self.assertEqual(
            self.report["agents"]["candidate"]["outcomes"],
            self.report["agents"]["flat_transition"]["outcomes"],
        )

    def test_cli_writer_uses_strict_json_at_requested_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "data" / "sealed_benchmark_results.json"
            written = write_report(
                destination,
                seed=613,
                world_count=2,
                bootstrap_samples=12,
                measure_resources=False,
            )
            self.assertEqual(written, destination)
            decoded = strict_json_loads(destination.read_text(encoding="utf-8"))
            self.assertEqual(decoded["worlds"]["count"], 2)
            self.assertTrue(verify_manifest(decoded["manifest"]))

    @classmethod
    def tearDownClass(cls) -> None:
        elapsed = time.perf_counter() - cls.started
        if elapsed >= 20.0:
            raise AssertionError(f"sealed benchmark tests took {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
