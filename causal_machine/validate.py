"""Run the complete local validation and regenerate benchmark evidence."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ValidationStep:
    name: str
    arguments: tuple[str, ...]


ROOT_SCRIPTS = (
    "active_revolution_stack.py",
    "causal_process_machine.py",
    "closed_causal_loop_agent.py",
    "gpu_closed_loop_agent.py",
    "latent_world_model.py",
    "swebench_consequence_dataset.py",
    "swebench_real_trajectory_runner.py",
    "text_consequence_agent.py",
)


def build_steps(*, include_primary_benchmark: bool = True) -> tuple[ValidationStep, ...]:
    python = sys.executable
    steps = [
        ValidationStep(
            "compile",
            (
                python,
                "-m",
                "compileall",
                "-q",
                "causal_machine",
                *ROOT_SCRIPTS,
            ),
        ),
        ValidationStep(
            "unit_tests",
            (python, "-m", "unittest", "discover", "-s", "tests", "-v"),
        ),
    ]
    if include_primary_benchmark:
        steps.append(
            ValidationStep("causal_process_benchmark", (python, "-m", "causal_machine.benchmark"))
        )
    steps.extend(
        (
            ValidationStep(
                "open_world_benchmark",
                (
                    python,
                    "-m",
                    "causal_machine.open_world_benchmark",
                    "--output",
                    "data/open_world_benchmark_results.json",
                ),
            ),
            ValidationStep(
                "continual_benchmark",
                (python, "-m", "causal_machine.continual_benchmark"),
            ),
            ValidationStep(
                "sparse_runtime_benchmark",
                (python, "-m", "causal_machine.sparse_benchmark"),
            ),
            ValidationStep(
                "grounding_hardware",
                (python, "-m", "causal_machine.gpu_validation"),
            ),
            ValidationStep(
                "revolution_status",
                (python, "-m", "causal_machine.revolution_status"),
            ),
        )
    )
    return tuple(steps)


def _run_step(step: ValidationStep, root: Path) -> dict[str, object]:
    environment = dict(os.environ)
    environment.setdefault("PYTHONHASHSEED", "0")
    started = time.perf_counter()
    completed = subprocess.run(
        step.arguments,
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.perf_counter() - started
    output = completed.stdout + completed.stderr
    return {
        "name": step.name,
        "command": list(step.arguments),
        "return_code": completed.returncode,
        "passed": completed.returncode == 0,
        "duration_seconds": round(elapsed, 6),
        "output_tail": output[-12_000:],
    }


def run_validation(
    *,
    include_primary_benchmark: bool = True,
    root: str | Path | None = None,
) -> dict[str, object]:
    repository = (
        Path(root).resolve()
        if root is not None
        else Path(__file__).resolve().parent.parent
    )
    results: list[dict[str, object]] = []
    for step in build_steps(include_primary_benchmark=include_primary_benchmark):
        result = _run_step(step, repository)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"{status:4s} {step.name} ({result['duration_seconds']:.3f}s)")
    return {
        "schema": "causal-machine-validation-v1",
        "passed": all(bool(result["passed"]) for result in results),
        "primary_benchmark_included": include_primary_benchmark,
        "python": sys.version,
        "steps": results,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-primary-benchmark",
        action="store_true",
        help="retain the existing primary artifact while running all other checks",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/validation_results.json"),
    )
    args = parser.parse_args(argv)
    report = run_validation(
        include_primary_benchmark=not args.skip_primary_benchmark,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"validation passed: {str(report['passed']).lower()}")
    print(f"report: {args.output}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
