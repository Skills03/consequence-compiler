"""Apply the frozen gates once after active checkpoints have been sealed."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from active_holonomy_discovery import mixture_score
from geometric_ensemble_evaluation import load_model
from predictive_text_benchmark import BenchmarkConfig, generate_benchmark


SPLITS = ("test_long", "test_composition")


def acceptance(
    before: dict[str, dict[str, int | float]],
    after: dict[str, dict[str, int | float]],
    *,
    maximum_relative_regression: float,
) -> dict[str, object]:
    before_kl = {split: float(before[split]["oracle_kl"]) for split in SPLITS}
    after_kl = {split: float(after[split]["oracle_kl"]) for split in SPLITS}
    before_mean = sum(before_kl.values()) / len(SPLITS)
    after_mean = sum(after_kl.values()) / len(SPLITS)
    relative = {
        split: (after_kl[split] - before_kl[split]) / before_kl[split]
        for split in SPLITS
    }
    split_guard = {
        split: value <= maximum_relative_regression
        for split, value in relative.items()
    }
    return {
        "before_mean_oracle_kl": before_mean,
        "after_mean_oracle_kl": after_mean,
        "relative_change": relative,
        "mean_improved": after_mean < before_mean,
        "split_regression_guard": split_guard,
        "passed": after_mean < before_mean and all(split_guard.values()),
    }


def run(
    *,
    original_exponential: Path,
    original_cayley: Path,
    active_exponential: Path,
    active_cayley: Path,
    adaptation_report: Path,
    baselines: Path,
    protocol: Path,
    manifest: Path,
) -> dict[str, object]:
    protocol_bytes = protocol.read_bytes()
    frozen = json.loads(protocol_bytes)
    seed = int(frozen["dataset_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = (
        load_model(original_exponential, "exponential", 5, device),
        load_model(original_cayley, "cayley", 5, device),
    )
    active = (
        load_model(active_exponential, "exponential", 5, device),
        load_model(active_cayley, "cayley", 5, device),
    )
    adaptation = json.loads(adaptation_report.read_text(encoding="utf-8"))
    baseline = json.loads(baselines.read_text(encoding="utf-8"))
    seal = json.loads(manifest.read_text(encoding="utf-8"))
    sealed_files = {
        path.name: sha256(path.read_bytes()).hexdigest()
        for path in (
            original_exponential,
            original_cayley,
            active_exponential,
            active_cayley,
            adaptation_report,
            protocol,
        )
    }
    hashes_match = sealed_files == seal["files"]
    integrity = {
        "manifest_created_before_test": seal["created_before_fresh_test_evaluation"],
        "checkpoint_hashes_match_pretest_manifest": hashes_match,
        "adaptation_was_sealed": adaptation["status"]
        == "sealed_adaptation_checkpoint_no_test_evaluation",
        "adaptation_test_splits_evaluated": adaptation["test_splits_evaluated"],
        "dataset_seed_matches": adaptation["dataset_seed"] == seed,
        "active_seed_matches": adaptation["active_seed"] == frozen["active_seed"],
        "query_count_matches": adaptation["active_queries"]
        == frozen["active_update"]["queries"],
        "oracle_probabilities_used_for_update": adaptation[
            "oracle_probabilities_used_for_update"
        ],
        "targets_used_for_selection": adaptation[
            "target_or_oracle_used_for_selection"
        ],
    }
    integrity_passed = (
        integrity["manifest_created_before_test"]
        and integrity["checkpoint_hashes_match_pretest_manifest"]
        and integrity["adaptation_was_sealed"]
        and not integrity["adaptation_test_splits_evaluated"]
        and integrity["dataset_seed_matches"]
        and integrity["active_seed_matches"]
        and integrity["query_count_matches"]
        and not integrity["oracle_probabilities_used_for_update"]
        and not integrity["targets_used_for_selection"]
    )
    dataset = generate_benchmark(BenchmarkConfig(seed=seed))
    before = {
        split: mixture_score(original, getattr(dataset, split), device)
        for split in SPLITS
    }
    after = {
        split: mixture_score(active, getattr(dataset, split), device)
        for split in SPLITS
    }
    primary = acceptance(
        before,
        after,
        maximum_relative_regression=float(
            frozen["primary_gate"]["maximum_relative_regression_per_split"]
        ),
    )
    references = {
        split: {
            name: float(
                baseline["models"][name]["evaluation"][split]["oracle_kl"]
            )
            for name in ("terminal_transformer", "gru")
        }
        for split in SPLITS
    }
    transformer_gate = all(
        float(after[split]["oracle_kl"])
        < references[split]["terminal_transformer"]
        for split in SPLITS
    )
    strong_gate = all(
        float(after[split]["oracle_kl"]) < reference
        for split in SPLITS
        for reference in references[split].values()
    )
    return {
        "protocol": frozen["protocol"],
        "protocol_sha256": sha256(protocol_bytes).hexdigest(),
        "fresh_seed": seed,
        "integrity": integrity,
        "integrity_passed": integrity_passed,
        "before": before,
        "after": after,
        "primary_active_learning_gate": primary,
        "baseline_oracle_kl": references,
        "controlled_transformer_gate_passed": transformer_gate,
        "strong_transformer_and_gru_gate_passed": strong_gate,
        "fresh_confirmation_passed": integrity_passed
        and bool(primary["passed"])
        and transformer_gate,
        "general_transformer_replacement_complete": False,
        "scope": "controlled synthetic text process only",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-exponential", type=Path, required=True)
    parser.add_argument("--original-cayley", type=Path, required=True)
    parser.add_argument("--active-exponential", type=Path, required=True)
    parser.add_argument("--active-cayley", type=Path, required=True)
    parser.add_argument("--adaptation-report", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    arguments = vars(parser.parse_args())
    output = arguments.pop("output")
    serialized = json.dumps(run(**arguments), indent=2)
    if output is not None:
        output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__ = ["acceptance", "run"]
