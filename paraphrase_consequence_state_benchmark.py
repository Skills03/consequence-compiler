"""Held-out paraphrase consequence-state benchmark.

This is the next gate after ``raw_consequence_state_benchmark.py``.  The
passive compiler trains on canonical wording only.  The active compiler receives
a small consequence-labeled calibration set for new wording families, then
freezes and runs on hundreds of fresh names with the transcript erased.

The intended lesson is precise: unseen semantics cannot be guessed from syntax
alone.  They become usable after consequences distinguish the new wording.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from action_quotient_core import (
    ALIAS,
    DELETE_OWN,
    DELETE_POINT,
    NOOP,
    OWN,
    POINT,
    World,
)
from raw_consequence_state_benchmark import (
    Bundle,
    ConsequenceTransducer,
    QueryExample,
    StatementExample,
    apply,
    cells,
    clone,
    name,
    render,
    same_world,
    statement_example,
    tokens,
)


CANONICAL_STATEMENTS = {
    OWN: ("{a} owns {b}",),
    POINT: ("{a} points to {b}",),
    ALIAS: ("{a} is also called {b}",),
    DELETE_OWN: ("remove ownership for {a}",),
    DELETE_POINT: ("clear pointer for {a}",),
    NOOP: ("not {a} owns {b}", "not {a} points to {b}"),
}

HELDOUT_STATEMENTS = {
    OWN: ("{b} is kept by {a}", "put {b} under {a} custody"),
    POINT: ("send {a} toward {b}", "the route from {a} ends at {b}"),
    ALIAS: ("merge identity {a} with {b}", "{a} answers to {b}"),
    DELETE_OWN: ("remove custody record for {a}",),
    DELETE_POINT: ("erase route for {a}",),
    NOOP: (
        "ignore claim {a} owns {b}",
        "rumor says {a} points to {b}",
        "old draft links {a} with {b}",
    ),
}

CANONICAL_QUERIES = (
    ("what does {a} own", (OWN,)),
    ("where does {a} point", (POINT,)),
    ("what is {a} also called", (ALIAS,)),
    ("where does {a} point through ownership", (ALIAS, OWN, POINT)),
)

HELDOUT_QUERIES = (
    ("which object is kept by {a}", (OWN,)),
    ("which destination follows {a}", (POINT,)),
    ("which name is merged with {a}", (ALIAS,)),
    ("which destination follows the object kept by {a}", (ALIAS, OWN, POINT)),
)


@dataclass(frozen=True)
class EvalRow:
    text: str
    target: str | None
    prediction: str | None

    @property
    def exact(self) -> bool:
        return self.target == self.prediction


def statement_examples(
    templates: dict[int, Sequence[str]],
    *,
    seed: int,
    repeats: int,
) -> list[StatementExample]:
    rng = random.Random(seed)
    used: set[str] = set()
    examples: list[StatementExample] = []
    for _ in range(repeats):
        for action, action_templates in templates.items():
            for template in action_templates:
                examples.append(statement_example(action, template, rng, used))
    return examples


def query_examples(
    query_templates: Sequence[tuple[str, tuple[int, ...]]],
    *,
    seed: int,
    repeats: int,
) -> list[QueryExample]:
    rng = random.Random(seed)
    used: set[str] = set()
    examples: list[QueryExample] = []
    for _ in range(repeats):
        world = World()
        person = name(rng, used)
        alias = name(rng, used)
        item = name(rng, used)
        place = name(rng, used)
        world.act(ALIAS, alias, person)
        world.act(OWN, person, item)
        world.act(POINT, item, place)
        for template, program in query_templates:
            starts = (person, alias, item)
            for start in starts:
                target = world.run(start, program)
                if target is not None:
                    examples.append(QueryExample(render(template, start), world, target))
    return examples


def train_compiler(*, active: bool, seed: int) -> tuple[ConsequenceTransducer, int]:
    model = ConsequenceTransducer()
    statements = statement_examples(CANONICAL_STATEMENTS, seed=seed, repeats=5)
    queries = query_examples(CANONICAL_QUERIES, seed=seed + 1, repeats=2)
    calibration = 0
    if active:
        extra_statements = statement_examples(
            HELDOUT_STATEMENTS,
            seed=seed + 2,
            repeats=3,
        )
        extra_queries = query_examples(HELDOUT_QUERIES, seed=seed + 3, repeats=1)
        calibration = len(extra_statements) + len(extra_queries)
        statements.extend(extra_statements)
        queries.extend(extra_queries)
    model.train_statements(statements)
    model.train_queries(queries)
    return model, calibration


def emit_statement(
    model: ConsequenceTransducer,
    oracle: World,
    compiled: World,
    action: int,
    template: str,
    key: str,
    value: str | None,
) -> int:
    text = render(template, key, value)
    before = clone(compiled)
    apply(oracle, (action, key, value))
    predicted = model.compile_statement(text)
    apply(compiled, predicted)
    return int(action == NOOP and not same_world(before, compiled))


def evaluate_compiler(
    model: ConsequenceTransducer,
    *,
    seed: int,
    facts: int,
    noops: int,
) -> dict[str, object]:
    rng = random.Random(seed)
    used: set[str] = set()
    oracle = World()
    compiled = World()
    bundles: list[Bundle] = []
    facts_seen = 0
    noops_seen = 0
    false_noop_writes = 0
    transcript_tokens = 0
    corrections = 0
    deletes = 0

    def run_text(action: int, template: str, key: str, value: str | None) -> None:
        nonlocal facts_seen, noops_seen, false_noop_writes, transcript_tokens
        text = render(template, key, value)
        transcript_tokens += len(tokens(text))
        false_noop_writes += emit_statement(
            model, oracle, compiled, action, template, key, value
        )
        if action == NOOP:
            noops_seen += 1
        else:
            facts_seen += 1

    while facts_seen < facts:
        person = name(rng, used)
        alias = name(rng, used)
        item = name(rng, used)
        place = name(rng, used)
        bundle = Bundle(person, alias, item, place)
        bundles.append(bundle)
        for action, key, value in (
            (ALIAS, alias, person),
            (OWN, person, item),
            (POINT, item, place),
        ):
            if facts_seen >= facts:
                break
            run_text(action, rng.choice(HELDOUT_STATEMENTS[action]), key, value)
        if noops_seen < noops:
            run_text(NOOP, rng.choice(HELDOUT_STATEMENTS[NOOP]), person, item)
        if facts_seen + 2 <= facts and len(bundles) % 7 == 0:
            new_item = name(rng, used)
            new_place = name(rng, used)
            run_text(OWN, rng.choice(HELDOUT_STATEMENTS[OWN]), person, new_item)
            run_text(POINT, rng.choice(HELDOUT_STATEMENTS[POINT]), new_item, new_place)
            bundles[-1] = Bundle(person, alias, new_item, new_place)
            corrections += 1
        if facts_seen < facts and len(bundles) % 11 == 0:
            run_text(
                DELETE_POINT,
                rng.choice(HELDOUT_STATEMENTS[DELETE_POINT]),
                item,
                None,
            )
            deletes += 1

    while noops_seen < noops:
        bundle = rng.choice(bundles)
        run_text(NOOP, rng.choice(HELDOUT_STATEMENTS[NOOP]), bundle.person, bundle.item)

    rows: list[EvalRow] = []
    for bundle in bundles:
        for template, program in HELDOUT_QUERIES:
            for start in (bundle.person, bundle.alias, bundle.item):
                target = oracle.run(start, program)
                text = render(template, start)
                rows.append(EvalRow(text, target, model.answer(compiled, text)))

    positives = [row for row in rows if row.target is not None]
    all_exact = sum(row.exact for row in rows)
    positive_exact = sum(row.exact for row in positives)
    return {
        "heap_isomorphic": same_world(oracle, compiled),
        "false_noop_writes": false_noop_writes,
        "facts": facts_seen,
        "noops": noops_seen,
        "corrections": corrections,
        "deletes": deletes,
        "queries": len(rows),
        "positive_queries": len(positives),
        "exact_answers": all_exact,
        "positive_exact_answers": positive_exact,
        "answer_accuracy": all_exact / max(1, len(rows)),
        "positive_answer_accuracy": positive_exact / max(1, len(positives)),
        "state_cells": cells(compiled),
        "transcript_tokens_erased": transcript_tokens,
        "transcript_to_state_ratio": transcript_tokens / max(1, cells(compiled)),
    }


def run(seed: int, facts: int, noops: int) -> dict[str, object]:
    passive, passive_calibration = train_compiler(active=False, seed=seed)
    active, active_calibration = train_compiler(active=True, seed=seed)
    passive_result = evaluate_compiler(
        passive,
        seed=seed + 10,
        facts=facts,
        noops=noops,
    )
    active_result = evaluate_compiler(
        active,
        seed=seed + 10,
        facts=facts,
        noops=noops,
    )
    return {
        "benchmark": "heldout_paraphrase_consequence_state",
        "seed": seed,
        "train_wording": "canonical_only",
        "test_wording": "heldout_paraphrases",
        "facts": facts,
        "noops": noops,
        "passive": {
            "calibration_examples": passive_calibration,
            "statement_rules": len(passive.statement_rules),
            "noop_rules": len(passive.noop_rules),
            "query_rules": len(passive.query_rules),
            **passive_result,
        },
        "active": {
            "calibration_examples": active_calibration,
            "statement_rules": len(active.statement_rules),
            "noop_rules": len(active.noop_rules),
            "query_rules": len(active.query_rules),
            **active_result,
        },
        "claim": (
            "Held-out wording fails without consequence calibration; with a small "
            "active calibration set, the transcript is erased and future answers "
            "come from exact sparse state. This is still finite synthetic language."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--facts", type=int, default=256)
    parser.add_argument("--noops", type=int, default=96)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/paraphrase_consequence_state_results.json"),
    )
    args = parser.parse_args()
    result = run(args.seed, args.facts, args.noops)
    text = json.dumps(result, indent=2)
    print(text)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
