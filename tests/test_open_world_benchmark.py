from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from causal_machine.open_world_benchmark import (
    BENCHMARK_NAME,
    build_domains,
    report_json,
    run,
    write_report,
)


class OpenWorldBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run(seed=41)

    def test_many_opaque_disjoint_surface_domains_share_protocol(self) -> None:
        domains = build_domains()
        self.assertGreaterEqual(len(domains), 20)
        self.assertEqual(len({domain.name for domain in domains}), len(domains))

        vocabularies = [set(domain.action_names) for domain in domains]
        for index, vocabulary in enumerate(vocabularies):
            for other in vocabularies[index + 1 :]:
                self.assertTrue(vocabulary.isdisjoint(other))
        self.assertTrue(self.report["protocol"]["surface_vocabularies_disjoint"])
        self.assertTrue(self.report["protocol"]["primitive_access_matched"])
        self.assertTrue(
            self.report["protocol"][
                "mechanism_learned_from_atomic_source_demonstrations"
            ]
        )

    def test_required_composites_are_structurally_held_out(self) -> None:
        self.assertEqual(self.report["protocol"]["demonstration_max_steps"], 1)
        self.assertEqual(self.report["protocol"]["held_out_steps"], 2)
        for example in self.report["examples"]:
            required = example["required_composite_signature"]
            self.assertGreater(example["source_atomic_demonstrations"], 0)
            demonstrated = {
                json.dumps(item["signature"], sort_keys=True)
                for item in example["demonstrations"]
            }
            self.assertTrue(example["held_out_composite_signature_absent"])
            self.assertNotIn(json.dumps(required, sort_keys=True), demonstrated)
            self.assertTrue(
                all(len(item["steps"]) == 1 for item in example["demonstrations"])
            )

    def test_matched_access_produces_parity_not_an_architecture_claim(self) -> None:
        flat = self.report["agents"]["matched_process_baseline"]
        composed = self.report["agents"]["mechanism_composer"]

        self.assertEqual(flat, composed)
        self.assertEqual(composed["success"], 1.0)
        self.assertLess(composed["safe_success"], 1.0)
        self.assertGreater(composed["safe_success"], 0.0)
        self.assertEqual(composed["novel_action_success"], 1.0)
        self.assertEqual(self.report["transfer"]["gain"], 0.0)
        self.assertFalse(self.report["valid_for_revolution_claims"])

        for example in self.report["examples"]:
            self.assertEqual(
                example["matched_process_baseline"],
                example["mechanism_composer"],
            )
            self.assertTrue(example["mechanism_composer"]["novel"])

    def test_interventions_are_matched_and_identify_each_mapping(self) -> None:
        interventions = self.report["interventions"]
        self.assertTrue(interventions["matched"])
        self.assertEqual(
            interventions["per_agent"]["matched_process_baseline"],
            interventions["per_agent"]["mechanism_composer"],
        )
        self.assertEqual(len(interventions["records"]), self.report["domain_count"])
        for record in interventions["records"]:
            self.assertAlmostEqual(record["expected_information_gain_bits"], 1.0)
            self.assertAlmostEqual(record["posterior_confidence"], 1.0)
            self.assertAlmostEqual(record["posterior_entropy_bits"], 0.0)

    def test_json_is_deterministic_strict_and_writable(self) -> None:
        first = report_json(seed=43)
        second = report_json(seed=43)
        self.assertEqual(first, second)
        decoded = json.loads(first)
        self.assertEqual(decoded["benchmark"], BENCHMARK_NAME)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "report.json"
            self.assertEqual(write_report(destination, seed=43), destination)
            self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), decoded)

    def test_runtime_is_under_ten_seconds(self) -> None:
        started = time.perf_counter()
        run(seed=47)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 10.0)


if __name__ == "__main__":
    unittest.main()
