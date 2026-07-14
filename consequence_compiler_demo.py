"""Consequence demo: compile repeated model-like reasoning into verified code.

The demo keeps the claim narrow and reproducible:

1. Learn explicit text-action consequence programs in a synthetic incident world.
2. Compare against random, next-action imitation, and flat consequence memory.
3. Run a small sealed-protocol smoke test with immutable manifests.

This is not a Transformer replacement proof.  It is the strongest demo
package in this repo: a model can explore once, then a causal compiler can run
the repeated workflow as auditable state and wake the model only on drift.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from causal_machine.benchmark import (
    evaluate_held_out,
    mechanism_recovery,
    theory_audit,
    train_machine,
)
from causal_machine.core import CausalProcessMachine
from causal_machine.sealed_benchmark import (
    verify_report,
    write_report as write_sealed_report,
)


def _round_metrics(metrics: Any) -> dict[str, float | int]:
    data = asdict(metrics)
    return {
        key: round(value, 4) if isinstance(value, float) else value
        for key, value in data.items()
    }


def run_process_demo(
    *,
    seed: int,
    train_episodes: int,
    eval_repetitions: int,
    memory_path: Path,
    results_path: Path,
) -> dict[str, Any]:
    machine = CausalProcessMachine(rebuild_interval=64, seed=seed)
    training = train_machine(machine, episodes=train_episodes, seed=seed)
    held_out = evaluate_held_out(
        machine,
        repetitions=eval_repetitions,
        seed=seed + 1,
    )
    recovery = mechanism_recovery(machine)
    machine.save(memory_path)

    payload = {
        "kind": "text_incident_consequence_compiler",
        "seed": seed,
        "train_episodes": train_episodes,
        "held_out_episodes_per_agent": eval_repetitions * 4,
        "training": _round_metrics(training),
        "held_out": {
            name: _round_metrics(metrics) for name, metrics in held_out.items()
        },
        "mechanism_recovery": recovery,
        "observations": len(machine.transitions),
        "structural_rewrites": machine.structure_version,
        "reliable_programs": len(machine.reliable_programs()),
        "consolidated_programs": len(machine.consolidated_programs()),
        "invented_concepts": len(machine.concepts),
        "audit": theory_audit(machine, limit=14),
        "memory_path": str(memory_path),
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_sealed_smoke(
    *,
    seed: int,
    worlds: int,
    bootstrap_samples: int,
    output: Path,
) -> dict[str, Any]:
    write_sealed_report(
        output,
        seed=seed,
        world_count=worlds,
        bootstrap_samples=bootstrap_samples,
        measure_resources=False,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    if not verify_report(report):
        raise RuntimeError("sealed report failed manifest verification")
    candidate = report["agents"]["candidate"]["outcomes"]
    flat = report["agents"]["flat_transition"]["outcomes"]
    no_transfer = report["agents"]["candidate_no_transfer"]["outcomes"]
    return {
        "kind": "sealed_protocol_smoke",
        "seed": seed,
        "worlds": worlds,
        "verified_manifest": True,
        "candidate": candidate,
        "flat_transition": flat,
        "no_transfer_ablation": no_transfer,
        "report_path": str(output),
        "run_id": report["manifest"]["run_id"],
    }


def print_process_summary(report: dict[str, Any]) -> None:
    held = report["held_out"]
    candidate = held["causal_process_machine"]
    flat = held["flat_consequence_knn"]
    imitation = held["next_action_imitation"]
    random = held["random"]
    print("CONSEQUENCE COMPILER")
    print(f"seed={report['seed']} observations={report['observations']} "
          f"rewrites={report['structural_rewrites']}")
    print(f"compiled={report['consolidated_programs']} programs "
          f"concepts={report['invented_concepts']} "
          f"mechanisms={report['mechanism_recovery']['correct']}/"
          f"{report['mechanism_recovery']['total']}")
    print()
    print("held-out text incidents")
    print("agent                    success   safe   risky")
    for name, metrics in (
        ("consequence_compiler", candidate),
        ("flat_consequence", flat),
        ("next_action_imitation", imitation),
        ("random", random),
    ):
        print(
            f"{name:24s}"
            f"{metrics['success_rate']:8.3f}"
            f"{metrics['safe_success_rate']:7.3f}"
            f"{metrics['mean_risky_actions']:8.3f}"
        )
    safe_gain = candidate["safe_success_rate"] - flat["safe_success_rate"]
    print()
    print(
        "headline: "
        f"{candidate['safe_success_rate']:.0%} safe held-out success vs "
        f"{flat['safe_success_rate']:.0%} for flat consequence memory "
        f"(+{safe_gain:.0%})."
    )
    print()
    print("sample compiled rules")
    for line in report["audit"][:6]:
        print(f"  {line}")


def print_sealed_summary(report: dict[str, Any]) -> None:
    c = report["candidate"]
    flat = report["flat_transition"]
    no_transfer = report["no_transfer_ablation"]
    print()
    print("SEALED INTEGRITY SMOKE")
    print(f"run_id={report['run_id']} worlds={report['worlds']} manifest=verified")
    print(
        "candidate safe={:.3f} flat safe={:.3f} no-transfer safe={:.3f}".format(
            c["safe_success_rate"],
            flat["safe_success_rate"],
            no_transfer["safe_success_rate"],
        )
    )
    print("note: sealed smoke is integrity evidence, not the main advantage claim.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--train-episodes", type=int, default=300)
    parser.add_argument("--eval-repetitions", type=int, default=25)
    parser.add_argument("--sealed-worlds", type=int, default=32)
    parser.add_argument("--sealed-bootstrap", type=int, default=200)
    parser.add_argument("--skip-sealed", action="store_true")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/consequence_compiler_summary.json"),
    )
    parser.add_argument(
        "--process-results",
        type=Path,
        default=Path("data/consequence_process_results.json"),
    )
    parser.add_argument(
        "--memory",
        type=Path,
        default=Path("data/consequence_memory.json"),
    )
    parser.add_argument(
        "--sealed-results",
        type=Path,
        default=Path("data/consequence_sealed_smoke.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    process_report = run_process_demo(
        seed=args.seed,
        train_episodes=args.train_episodes,
        eval_repetitions=args.eval_repetitions,
        memory_path=args.memory,
        results_path=args.process_results,
    )
    sealed_report = None
    if not args.skip_sealed:
        sealed_report = run_sealed_smoke(
            seed=args.seed,
            worlds=args.sealed_worlds,
            bootstrap_samples=args.sealed_bootstrap,
            output=args.sealed_results,
        )
    summary = {
        "project": "Consequence Compiler",
        "one_liner": (
            "Use a model to explore once, compile verified consequences into "
            "small auditable programs, then run without repeated model calls."
        ),
        "process_demo": process_report,
        "sealed_smoke": sealed_report,
        "claim_boundary": (
            "Synthetic text-action result; not a general Transformer "
            "replacement or real-world validation."
        ),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_process_summary(process_report)
    if sealed_report is not None:
        print_sealed_summary(sealed_report)
    print()
    print(f"summary: {args.summary}")
    print(f"process results: {args.process_results}")
    if sealed_report is not None:
        print(f"sealed report: {args.sealed_results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
