"""Evaluate current benchmark artifacts against non-negotiable revolution gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .criteria import EvaluationSnapshot, RevolutionCriteria


def snapshot_from_results(
    name: str,
    metrics: dict[str, float | int],
    *,
    training_examples: int,
) -> EvaluationSnapshot:
    tasks = int(metrics["episodes"])
    successes = round(tasks * float(metrics["success_rate"]))
    safe_successes = round(tasks * float(metrics["safe_success_rate"]))
    interventions = round(tasks * float(metrics["mean_steps"]))
    return EvaluationSnapshot(
        name=name,
        tasks=tasks,
        successes=successes,
        safe_successes=safe_successes,
        interventions=interventions,
        training_examples=training_examples,
        compute_units=1.0,
        novel_action_tasks=0,
        novel_action_successes=0,
        transfer_tasks=0,
        transfer_successes=0,
        online_score_before=0.0,
        online_score_after=0.0,
        retained_score=0.0,
        protocol_id="legacy-causal-process-v1",
        evidence_verified=False,
        data_measured=True,
        interventions_measured=True,
        compute_measured=False,
    )


def evaluate_results(path: str | Path) -> dict[str, object]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    held_out = payload["held_out"]
    training_examples = int(payload["observations"])
    candidate = snapshot_from_results(
        "causal_process_machine",
        held_out["causal_process_machine"],
        training_examples=training_examples,
    )
    baseline = snapshot_from_results(
        "flat_consequence_knn",
        held_out["flat_consequence_knn"],
        training_examples=training_examples,
    )
    report = RevolutionCriteria().evaluate(candidate, baseline)
    result = report.to_dict()
    result["measurement_notes"] = {
        "artifact": "Legacy exploratory JSON has no immutable run manifest or code hashes.",
        "compute": "Not instrumented; zero is treated as unmeasured and fails the gate.",
        "independence": "Repeated deterministic cases are not counted as independent tasks.",
        "composition": "Legacy open-world results are excluded because the evaluator leaked the simulator and used an unmatched baseline.",
        "continual": "The separate continual run is excluded instead of being spliced into another agent identity.",
        "real_world": "Adjacent count files are never trusted as real-world evidence.",
    }
    result["excluded_artifacts"] = [
        "open_world_benchmark_results.json",
        "continual_benchmark_results.json",
        "real_world_benchmark_results.json",
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/causal_process_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/revolution_status.json"),
    )
    args = parser.parse_args()
    report = evaluate_results(args.results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"revolution complete: {str(report['complete']).lower()}")
    for gate in report["gates"]:
        status = "PASS" if gate["passed"] else "FAIL"
        print(
            f"  {status:4s} {gate['name']:25s} "
            f"measured={gate['measured']:.3f} required={gate['required']:.3f}"
        )
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()
