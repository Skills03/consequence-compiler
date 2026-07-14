"""Measure sparse versus dense mechanism execution in declared operation units."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .sparse_runtime import Mechanism, SparseRuntime, StateDelta, StateKey


def run(chain_count: int = 100, chain_length: int = 10) -> dict[str, object]:
    mechanisms: list[Mechanism] = []
    initial: dict[StateKey, int] = {}
    for chain in range(chain_count):
        source = StateKey(f"source-{chain}", "value")
        initial[source] = chain
        for step in range(chain_length):
            output = StateKey(f"chain-{chain}", f"step-{step}")

            def evaluate(state, source=source, output=output):
                return {output: state[source] + 1}

            mechanisms.append(
                Mechanism(
                    f"chain-{chain:03d}-step-{step:02d}",
                    dependencies=(source,),
                    outputs=(output,),
                    evaluator=evaluate,
                    operation_count=3,
                )
            )
            source = output
    runtime = SparseRuntime(mechanisms, initial)
    event = StateDelta.set("source-37", "value", 1_000)
    dense = runtime.evaluate_dense(event)
    sparse = runtime.apply_deltas(event)
    equivalent = dense.state.to_flat() == sparse.state.to_flat()
    ratio = dense.metrics.operation_count / max(1, sparse.metrics.operation_count)
    return {
        "mechanisms": len(mechanisms),
        "changed_variables": 1,
        "dense_operations": dense.metrics.operation_count,
        "sparse_operations": sparse.metrics.operation_count,
        "operation_reduction_ratio": ratio,
        "dense_mechanism_evaluations": dense.metrics.mechanism_evaluations,
        "sparse_mechanism_evaluations": sparse.metrics.mechanism_evaluations,
        "outputs_equivalent": equivalent,
        "scope": "synthetic_local_update_only",
        "end_to_end_compute_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=int, default=100)
    parser.add_argument("--length", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/sparse_runtime_results.json"),
    )
    args = parser.parse_args()
    result = run(args.chains, args.length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"outputs equivalent: {str(result['outputs_equivalent']).lower()}")
    print(f"operation reduction: {result['operation_reduction_ratio']:.1f}x")
    print(f"end-to-end compute claim: {str(result['end_to_end_compute_claim']).lower()}")
    print(f"results: {args.output}")


if __name__ == "__main__":
    main()
