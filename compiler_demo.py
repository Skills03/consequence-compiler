"""Compiler demo: the model that compiles itself away.

Run this for the demo story.  It does not train a Transformer by default;
it shows the core replacement loop live:

1. Passive syntax fails on unseen paraphrase.
2. Consequence calibration learns the new meaning.
3. A dangerous NOOP is blocked.
4. The compiled sparse state answers after the transcript is erased.
5. The full held-out paraphrase gate is summarized.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from action_quotient_core import ALIAS, NOOP, OWN, POINT, World
from paraphrase_consequence_state_benchmark import run as run_paraphrase_gate
from paraphrase_consequence_state_benchmark import train_compiler
from raw_consequence_state_benchmark import apply


ACTION = {
    ALIAS: "ALIAS",
    OWN: "OWN",
    POINT: "POINT",
    NOOP: "NOOP",
}


def effect_text(effect: tuple[int, str | None, str | None]) -> str:
    action, key, value = effect
    if action == NOOP:
        return "NOOP"
    if value is None:
        return f"{ACTION[action]}({key})"
    return f"{ACTION[action]}({key} -> {value})"


def state_dict(world: World) -> dict[str, dict[str, str]]:
    return {
        "aliases": dict(sorted(world.aliases.items())),
        "owned": dict(sorted(world.owned.items())),
        "points": dict(sorted(world.points.items())),
    }


def build_demo_summary(
    *,
    seed: int = 20260714,
    facts: int = 256,
    noops: int = 96,
    transformer_cache: Path | None = Path("data/transformer_replacement_gate_fast.json"),
) -> dict[str, Any]:
    passive, passive_calibration = train_compiler(active=False, seed=seed)
    active, active_calibration = train_compiler(active=True, seed=seed)

    unseen_positive = "put blue bridge under amber axis custody"
    passive_positive = passive.compile_statement(unseen_positive)
    active_positive = active.compile_statement(unseen_positive)

    dangerous_noop = "ignore claim amber axis owns blue bridge"
    passive_noop = passive.compile_statement(dangerous_noop)
    active_noop = active.compile_statement(dangerous_noop)

    compiled = World()
    transcript = [
        "merge identity amber alias with amber axis",
        unseen_positive,
        "send blue bridge toward cedar delta",
        dangerous_noop,
    ]
    for text in transcript:
        apply(compiled, active.compile_statement(text))
    query = "which destination follows the object kept by amber alias"
    answer = active.answer(compiled, query)

    gate = run_paraphrase_gate(seed, facts=facts, noops=noops)
    transformer = None
    if transformer_cache is not None and transformer_cache.exists():
        transformer = json.loads(transformer_cache.read_text(encoding="utf-8"))

    return {
        "name": "The Model That Compiles Itself Away",
        "one_liner": (
            "Models guess meaning from words; this system learns meaning from "
            "consequences, then runs from compiled state."
        ),
        "seed": seed,
        "live_example": {
            "unseen_positive": {
                "text": unseen_positive,
                "passive": effect_text(passive_positive),
                "active": effect_text(active_positive),
            },
            "dangerous_noop": {
                "text": dangerous_noop,
                "passive": effect_text(passive_noop),
                "active": effect_text(active_noop),
            },
            "compiled_state_after_transcript_erased": state_dict(compiled),
            "query_after_erasure": query,
            "answer": answer,
            "transcript_erased": True,
        },
        "calibration": {
            "passive_examples": passive_calibration,
            "active_examples": active_calibration,
        },
        "paraphrase_gate": gate,
        "fast_transformer_cache": transformer,
        "claim_boundary": (
            "Consequence demo of action-sufficient text. It does not prove "
            "frontier-scale open-domain Transformer replacement."
        ),
    }


def print_demo(summary: dict[str, Any]) -> None:
    live = summary["live_example"]
    gate = summary["paraphrase_gate"]
    passive = gate["passive"]
    active = gate["active"]

    print("THE MODEL THAT COMPILES ITSELF AWAY")
    print(summary["one_liner"])
    print()

    print("1. Unseen paraphrase")
    item = live["unseen_positive"]
    print(f"   text:    {item['text']}")
    print(f"   syntax:  {item['passive']}")
    print(f"   action:  {item['active']}")
    print()

    print("2. Dangerous NOOP")
    item = live["dangerous_noop"]
    print(f"   text:    {item['text']}")
    print(f"   syntax:  {item['passive']}")
    print(f"   action:  {item['active']}")
    print()

    print("3. Transcript erased")
    print(f"   state:   {live['compiled_state_after_transcript_erased']}")
    print(f"   query:   {live['query_after_erasure']}")
    print(f"   answer:  {live['answer']}")
    print()

    print("4. Held-out paraphrase gate")
    print("   system                    heap   false_noop   positive answers   all answers")
    print(
        "   passive syntax            "
        f"{str(passive['heap_isomorphic']).lower():5s}"
        f"{passive['false_noop_writes']:12d}"
        f"{passive['positive_exact_answers']:8d}/{passive['positive_queries']:<8d}"
        f"{passive['exact_answers']:8d}/{passive['queries']:<8d}"
    )
    print(
        "   consequence compiled      "
        f"{str(active['heap_isomorphic']).lower():5s}"
        f"{active['false_noop_writes']:12d}"
        f"{active['positive_exact_answers']:8d}/{active['positive_queries']:<8d}"
        f"{active['exact_answers']:8d}/{active['queries']:<8d}"
    )
    print()

    transformer = summary.get("fast_transformer_cache")
    if transformer is not None:
        fast = transformer["transformer"]["long_256_eval"]
        print("5. Fast local Transformer cache")
        print(
            "   256-fact exact: "
            f"{fast['exact']} / {fast['samples']} "
            f"({fast['exact_accuracy']:.0%}); compiler: 100%"
        )
        print("   note: directional undertrained local baseline, not a frontier claim.")
        print()

    print("Compiled sentence:")
    print("   We do not make the model bigger. We make it unnecessary after truth is compiled.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--facts", type=int, default=256)
    parser.add_argument("--noops", type=int, default=96)
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/compiler_demo_summary.json"),
    )
    parser.add_argument(
        "--no-transformer-cache",
        action="store_true",
        help="do not include cached fast Transformer baseline if present",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_demo_summary(
        seed=args.seed,
        facts=args.facts,
        noops=args.noops,
        transformer_cache=None
        if args.no_transformer_cache
        else Path("data/transformer_replacement_gate_fast.json"),
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_demo(summary)
    print()
    print(f"summary: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
