"""Validate the optional GPU grounding path without making a speed claim."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from .grounded_encoder import GroundedEncoder, TORCH_AVAILABLE


POSITIVE_PAIRS = (
    ("Relay alpha opened after command.", "Switch A17 is now open."),
    ("Pump cedar stopped after overload.", "Compressor C4 is no longer running."),
    ("Queue amber drained after reset.", "The amber backlog is now empty."),
    ("Service delta recovered after repair.", "Delta is healthy following the fix."),
)
NEGATIVE_PAIRS = tuple(
    (left, right)
    for index, pair in enumerate(POSITIVE_PAIRS)
    for other in POSITIVE_PAIRS[index + 1 :]
    for left in pair
    for right in other
)


def run(*, device: str = "auto", epochs: int = 40) -> dict[str, Any]:
    encoder = GroundedEncoder(
        feature_dim=128,
        hidden_dim=32,
        embedding_dim=12,
        seed=29,
        device=device,
        learning_rate=0.025,
    )
    started = time.perf_counter()
    encoder.fit(POSITIVE_PAIRS, NEGATIVE_PAIRS, epochs=epochs)
    elapsed = time.perf_counter() - started
    positive = statistics.fmean(
        encoder.similarity(left, right) for left, right in POSITIVE_PAIRS
    )
    negative = statistics.fmean(
        encoder.similarity(left, right) for left, right in NEGATIVE_PAIRS
    )
    torch_details: dict[str, Any] = {"available": TORCH_AVAILABLE}
    if TORCH_AVAILABLE:
        import torch

        torch_details.update(
            {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
                "device_name": (
                    torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
                ),
            }
        )
    margin = positive - negative
    return {
        "schema": "causal-machine-grounding-hardware-v1",
        "passed": margin >= 0.30,
        "backend": encoder.backend,
        "device": encoder.device,
        "uses_gpu": encoder.uses_gpu,
        "epochs": epochs,
        "training_steps": encoder.training_steps,
        "training_loss": encoder.training_loss,
        "positive_similarity": positive,
        "negative_similarity": negative,
        "separation_margin": margin,
        "wall_seconds_diagnostic_only": elapsed,
        "wall_time_is_efficiency_claim": False,
        "python": platform.python_version(),
        "torch": torch_details,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gpu_grounding_results.json"),
    )
    args = parser.parse_args(argv)
    report = run(device=args.device, epochs=args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    print(f"grounding validation passed: {str(report['passed']).lower()}")
    print(f"backend: {report['backend']} device: {report['device']}")
    print(f"separation margin: {report['separation_margin']:.3f}")
    print(f"report: {args.output}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
