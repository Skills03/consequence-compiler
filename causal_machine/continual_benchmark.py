"""Measure online acquisition, contradiction repair, and retention."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import CausalProcessMachine


@dataclass(frozen=True)
class ContinualResult:
    domain_a_before: float
    domain_b_before: float
    domain_a_after_learning_b: float
    domain_b_after: float
    online_gain: float
    retention: float
    survived_restart: bool
    structure_versions: int
    observations: int


DOMAIN_A = (
    ("Cobalt lamp bright. Relay warm.", "changed"),
    ("Cobalt lamp dim. Relay warm.", "no_effect"),
)
DOMAIN_B = (
    ("Worker backlog deep. Drain pressure high.", "changed"),
    ("Worker backlog empty. Drain pressure low.", "no_effect"),
)


def teach(
    machine: CausalProcessMachine,
    examples: tuple[tuple[str, str], ...],
    action: str,
    repetitions: int,
) -> None:
    for repetition in range(repetitions):
        for text, outcome in examples:
            after = "System healthy." if outcome == "changed" else text
            machine.observe_text(
                f"{text} Sample {repetition}.",
                action,
                outcome,
                after,
                1.0 if outcome == "changed" else -0.5,
                risk=0.0 if outcome == "changed" else 0.2,
            )
    machine.rebuild_theory()


def accuracy(
    machine: CausalProcessMachine,
    examples: tuple[tuple[str, str], ...],
    action: str,
) -> float:
    correct = 0
    for text, expected in examples:
        distribution = machine.predict_outcomes(text, action)
        predicted = max(distribution, key=distribution.get)
        correct += int(predicted == expected)
    return correct / len(examples)


def run(seed: int = 23) -> ContinualResult:
    machine = CausalProcessMachine(rebuild_interval=1000, seed=seed)
    teach(machine, DOMAIN_A, "reset_relay", repetitions=12)
    domain_a_before = accuracy(machine, DOMAIN_A, "reset_relay")
    domain_b_before = accuracy(machine, DOMAIN_B, "drain_workers")

    with TemporaryDirectory() as directory:
        memory = Path(directory) / "continual.json"
        machine.save(memory, include_evidence=True)
        machine = CausalProcessMachine.load(memory, seed=seed)
        survived_restart = accuracy(machine, DOMAIN_A, "reset_relay") == domain_a_before

    teach(machine, DOMAIN_B, "drain_workers", repetitions=12)
    domain_a_after = accuracy(machine, DOMAIN_A, "reset_relay")
    domain_b_after = accuracy(machine, DOMAIN_B, "drain_workers")
    online_gain = domain_b_after - domain_b_before
    retention = domain_a_after / domain_a_before if domain_a_before else 0.0
    return ContinualResult(
        domain_a_before=domain_a_before,
        domain_b_before=domain_b_before,
        domain_a_after_learning_b=domain_a_after,
        domain_b_after=domain_b_after,
        online_gain=online_gain,
        retention=retention,
        survived_restart=survived_restart,
        structure_versions=machine.structure_version,
        observations=len(machine.transitions),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/continual_benchmark_results.json"),
    )
    args = parser.parse_args()
    result = run(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    print("Continual causal learning")
    print(f"  online gain: {result.online_gain:.3f}")
    print(f"  retention: {result.retention:.3f}")
    print(f"  survived restart: {str(result.survived_restart).lower()}")
    print(f"  observations: {result.observations}")
    print(f"  results: {args.output}")


if __name__ == "__main__":
    main()
