from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine.revolution_status import evaluate_results


class RevolutionStatusTests(unittest.TestCase):
    def test_current_shape_cannot_claim_completion(self) -> None:
        metrics = {
            "observations": 100,
            "held_out": {
                "flat_consequence_knn": {
                    "episodes": 10,
                    "success_rate": 1.0,
                    "safe_success_rate": 0.3,
                    "mean_steps": 4.0,
                },
                "causal_process_machine": {
                    "episodes": 10,
                    "success_rate": 1.0,
                    "safe_success_rate": 1.0,
                    "mean_steps": 5.0,
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps(metrics), encoding="utf-8")
            (Path(directory) / "open_world_benchmark_results.json").write_text(
                json.dumps(
                    {
                        "agents": {
                            "mechanism_composer": {
                                "episodes": 1000,
                                "novel_action_success": 1.0,
                                "transfer": 1.0,
                            },
                            "flat_memorizer": {
                                "episodes": 1000,
                                "novel_action_success": 0.0,
                                "transfer": 0.0,
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            (Path(directory) / "real_world_benchmark_results.json").write_text(
                json.dumps({"tasks": 1_000_000, "successes": 1_000_000}),
                encoding="utf-8",
            )
            report = evaluate_results(path)
        self.assertFalse(report["complete"])
        failed = {gate["name"] for gate in report["gates"] if not gate["passed"]}
        self.assertIn("novel_action_invention", failed)
        self.assertIn("cross_domain_transfer", failed)
        self.assertIn("data_efficiency", failed)
        self.assertIn("real_world_validation", failed)
        self.assertIn("evidence_integrity", failed)
        self.assertEqual(report["excluded_artifacts"][0], "open_world_benchmark_results.json")


if __name__ == "__main__":
    unittest.main()
