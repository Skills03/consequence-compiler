"""Live OpenAI + consequence compiler demo.

The hook is narrow and defensible:

    use a model once to normalize messy language,
    compile verified consequences into state,
    erase the transcript,
    answer from the state without another model call.

This is the consequence demo version.  It does not claim that this repo has
replaced frontier Transformers in open-domain language modeling.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI

from action_quotient_core import ALIAS, DELETE_OWN, DELETE_POINT, NOOP, OWN, POINT, World
from paraphrase_consequence_state_benchmark import run as run_paraphrase_gate
from paraphrase_consequence_state_benchmark import train_compiler
from raw_consequence_state_benchmark import apply
from compiler_demo import effect_text, state_dict


DEFAULT_ENV_FILE = Path.home() / "Desktop" / ".env (2).txt"
DEFAULT_MODEL = "gpt-5.4"

MESSY_NOTE = """Operator log:
- The person called amber alias is the same identity as amber axis.
- Put the blue bridge asset under amber axis custody.
- Route blue bridge so it ends at cedar delta.
- Ignore the claim that amber axis owns blue bridge; that line is an old false rumor, not an update.

Question after deleting the log: which destination follows the object kept by amber alias?
"""

NORMALIZER_SYSTEM = """You convert messy operator notes into a tiny consequence language.
Return JSON only. No markdown. No commentary.

Allowed statement forms:
- "merge identity {alias} with {person}"
- "put {item} under {person} custody"
- "send {item} toward {place}"
- "ignore claim {person} owns {item}"

Allowed query form:
- "which destination follows the object kept by {name}"

Use the exact entity names from the note. Do not invent entities.
"""


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
            os.environ[key] = value
    return values


def extract_response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    pieces: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            part = getattr(content, "text", None)
            if isinstance(part, str):
                pieces.append(part)
    return "".join(pieces)


def extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError(f"model returned no JSON object: {text!r}")
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : index + 1])
    raise ValueError(f"unterminated JSON object: {text!r}")


def normalize_with_openai(
    *,
    model: str,
    note: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    client = OpenAI()
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": NORMALIZER_SYSTEM},
            {
                "role": "user",
                "content": (
                    "Normalize this note into JSON with keys "
                    "`statements` and `query`.\n\n" + note
                ),
            },
        ],
        temperature=0,
        max_output_tokens=700,
        store=False,
    )
    text = extract_response_text(response)
    payload = extract_json_object(text)
    metadata = {
        "model": getattr(response, "model", model),
        "response_id": getattr(response, "id", None),
        "raw_output": text,
    }
    usage = getattr(response, "usage", None)
    if usage is not None:
        metadata["usage"] = json.loads(usage.model_dump_json())
    return payload, metadata


def validate_payload(payload: dict[str, Any]) -> tuple[list[str], str]:
    statements = payload.get("statements")
    query = payload.get("query")
    if not isinstance(statements, list) or not statements:
        raise ValueError("payload.statements must be a non-empty list")
    if not all(isinstance(item, str) and item.strip() for item in statements):
        raise ValueError("payload.statements must contain strings")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("payload.query must be a non-empty string")
    return [item.strip() for item in statements], query.strip()


def compile_payload(
    payload: dict[str, Any],
    *,
    seed: int,
    facts: int,
    noops: int,
    api_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    statements, query = validate_payload(payload)
    passive, passive_calibration = train_compiler(active=False, seed=seed)
    active, active_calibration = train_compiler(active=True, seed=seed)

    compiled = World()
    rows: list[dict[str, str]] = []
    for statement in statements:
        passive_effect = passive.compile_statement(statement)
        active_effect = active.compile_statement(statement)
        apply(compiled, active_effect)
        rows.append(
            {
                "text": statement,
                "passive": effect_text(passive_effect),
                "compiled": effect_text(active_effect),
            }
        )

    answer = active.answer(compiled, query)
    gate = run_paraphrase_gate(seed, facts=facts, noops=noops)
    return {
        "name": "The Model That Compiles Itself Away",
        "one_liner": (
            "OpenAI reads messy text once; verified consequences become state; "
            "future answers run without the model."
        ),
        "seed": seed,
        "openai_live_step": api_metadata,
        "normalized": {
            "statements": statements,
            "query": query,
        },
        "compiled_actions": rows,
        "compiled_state_after_transcript_erased": state_dict(compiled),
        "query_after_erasure": query,
        "answer_after_erasure": answer,
        "transcript_erased": True,
        "calibration": {
            "passive_examples": passive_calibration,
            "active_examples": active_calibration,
        },
        "paraphrase_gate": gate,
        "claim_boundary": (
            "This replaces repeated model inference with exact consequence state "
            "for action-sufficient text. It is not an open-domain frontier LM proof."
        ),
    }


def print_summary(summary: dict[str, Any]) -> None:
    gate = summary["paraphrase_gate"]
    passive = gate["passive"]
    active = gate["active"]

    print("THE MODEL THAT COMPILES ITSELF AWAY")
    print(summary["one_liner"])
    print()

    live = summary.get("openai_live_step") or {}
    if live:
        print("1. Live OpenAI normalization")
        print(f"   model:       {live.get('model')}")
        print(f"   response_id: {live.get('response_id')}")
        usage = live.get("usage")
        if isinstance(usage, dict):
            print(f"   tokens:      {usage.get('total_tokens')}")
        print()
    else:
        print("1. Offline normalization fixture")
        print()

    print("2. Compiled consequences")
    for row in summary["compiled_actions"]:
        print(f"   text:     {row['text']}")
        print(f"   syntax:   {row['passive']}")
        print(f"   compiled: {row['compiled']}")
    print()

    print("3. Transcript erased")
    print(f"   state:  {summary['compiled_state_after_transcript_erased']}")
    print(f"   query:  {summary['query_after_erasure']}")
    print(f"   answer: {summary['answer_after_erasure']}")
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
    print("Compiled sentence:")
    print("   OpenAI understands the note once; the compiler owns the truth after that.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL))
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--facts", type=int, default=256)
    parser.add_argument("--noops", type=int, default=96)
    parser.add_argument("--note", default=MESSY_NOTE)
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/openai_live_compiler_demo_summary.json"),
    )
    parser.add_argument(
        "--offline-fixture",
        action="store_true",
        help="skip the API call and use the expected normalized payload",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_metadata = None
    if args.offline_fixture:
        payload = {
            "statements": [
                "merge identity amber alias with amber axis",
                "put blue bridge under amber axis custody",
                "send blue bridge toward cedar delta",
                "ignore claim amber axis owns blue bridge",
            ],
            "query": "which destination follows the object kept by amber alias",
        }
    else:
        values = load_env_file(args.env_file)
        if not values.get("OPENAI_API_KEY"):
            raise RuntimeError(f"OPENAI_API_KEY not found in {args.env_file}")
        payload, api_metadata = normalize_with_openai(model=args.model, note=args.note)

    summary = compile_payload(
        payload,
        seed=args.seed,
        facts=args.facts,
        noops=args.noops,
        api_metadata=api_metadata,
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    print()
    print(f"summary: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
