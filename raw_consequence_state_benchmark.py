"""Raw-text consequence state benchmark.

This file attacks the old supplied-span shortcut directly.  Training examples
contain raw text plus before/after consequences.  The learner induces span
templates, compiles later statements into exact sparse actions, erases the
transcript, and answers queries from state only.

It is a structured synthetic benchmark, not an open-domain language model.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from action_quotient_core import (
    ALIAS,
    DELETE_OWN,
    DELETE_POINT,
    NOOP,
    OWN,
    POINT,
    PROGRAMS,
    World,
)


TOKEN_RE = re.compile(r"[a-z0-9]+")
ACTION_NAMES = {
    ALIAS: "alias",
    OWN: "own",
    POINT: "point",
    DELETE_OWN: "delete_own",
    DELETE_POINT: "delete_point",
    NOOP: "noop",
}

WORDS = (
    "amber axis beta blue bridge cedar delta dusk ember field flux frost green "
    "harbor ion ivory jasper keystone lantern lunar mango meadow nickel north "
    "olive orbit pearl pine quartz river saffron silver stone summit teal tide "
    "umber valley violet willow xenon yellow zenith"
).split()


def tokens(text: str) -> tuple[str, ...]:
    return tuple(TOKEN_RE.findall(text.lower()))


def clone(world: World) -> World:
    return copy.deepcopy(world)


def same_world(left: World, right: World) -> bool:
    return (
        left.aliases == right.aliases
        and left.owned == right.owned
        and left.points == right.points
    )


def cells(world: World) -> int:
    return len(world.aliases) // 2 + len(world.owned) + len(world.points)


def apply(world: World, effect: tuple[int, str | None, str | None]) -> None:
    action, key, value = effect
    if action != NOOP:
        world.act(action, key, value)


def find_spans(parts: Sequence[str], phrase: str | None) -> list[tuple[int, int]]:
    if phrase is None:
        return []
    wanted = tokens(phrase)
    spans: list[tuple[int, int]] = []
    for start in range(0, len(parts) - len(wanted) + 1):
        if tuple(parts[start : start + len(wanted)]) == wanted:
            spans.append((start, start + len(wanted)))
    return spans


def replace_spans(parts: Sequence[str], spans: Sequence[tuple[int, int, int]]) -> tuple[str, ...]:
    result: list[str] = []
    index = 0
    for slot, start, end in sorted(spans, key=lambda item: item[1]):
        if start < index:
            raise ValueError("overlapping slot spans")
        result.extend(parts[index:start])
        result.append(f"${slot}")
        index = end
    result.extend(parts[index:])
    return tuple(result)


def match_pattern(pattern: Sequence[str], parts: Sequence[str]) -> dict[int, str] | None:
    def rec(pi: int, ti: int, slots: dict[int, tuple[str, ...]]) -> dict[int, tuple[str, ...]] | None:
        if pi == len(pattern):
            return slots if ti == len(parts) else None
        piece = pattern[pi]
        if not piece.startswith("$"):
            if ti < len(parts) and parts[ti] == piece:
                return rec(pi + 1, ti + 1, slots)
            return None
        slot = int(piece[1:])
        previous = slots.get(slot)
        for end in range(ti + 1, len(parts) + 1):
            value = tuple(parts[ti:end])
            if previous is not None and previous != value:
                continue
            next_slots = dict(slots)
            next_slots[slot] = value
            matched = rec(pi + 1, end, next_slots)
            if matched is not None:
                return matched
        return None

    matched = rec(0, 0, {})
    if matched is None:
        return None
    return {slot: " ".join(value) for slot, value in matched.items()}


@dataclass(frozen=True)
class StatementExample:
    text: str
    before: World
    after: World


@dataclass(frozen=True)
class QueryExample:
    text: str
    world: World
    target: str | None


@dataclass(frozen=True)
class Rule:
    pattern: tuple[str, ...]
    action: int = NOOP
    key_slot: int | None = None
    value_slot: int | None = None
    program: tuple[int, ...] = ()
    support: int = 1

    @property
    def specificity(self) -> int:
        return sum(not piece.startswith("$") for piece in self.pattern)

    def effect(self, text: str) -> tuple[int, str | None, str | None] | None:
        matched = match_pattern(self.pattern, tokens(text))
        if matched is None:
            return None
        key = matched.get(self.key_slot) if self.key_slot is not None else None
        value = matched.get(self.value_slot) if self.value_slot is not None else None
        return self.action, key, value

    def answer(self, world: World, text: str) -> str | None | object:
        matched = match_pattern(self.pattern, tokens(text))
        if matched is None or self.key_slot is None:
            return _NO_MATCH
        return world.run(matched[self.key_slot], self.program)


_NO_MATCH = object()


def delta(before: World, after: World) -> tuple[int, str | None, str | None]:
    if same_world(before, after):
        return NOOP, None, None
    own_changes = [
        (key, value)
        for key, value in after.owned.items()
        if before.owned.get(key) != value
    ]
    own_deletes = [key for key in before.owned if key not in after.owned]
    point_changes = [
        (key, value)
        for key, value in after.points.items()
        if before.points.get(key) != value
    ]
    point_deletes = [key for key in before.points if key not in after.points]
    alias_pairs = sorted(
        (key, value)
        for key, value in after.aliases.items()
        if key < value and before.aliases.get(key) != value
    )
    candidates: list[tuple[int, str | None, str | None]] = []
    candidates.extend((OWN, key, value) for key, value in own_changes)
    candidates.extend((DELETE_OWN, key, None) for key in own_deletes)
    candidates.extend((POINT, key, value) for key, value in point_changes)
    candidates.extend((DELETE_POINT, key, None) for key in point_deletes)
    candidates.extend((ALIAS, key, value) for key, value in alias_pairs)
    if len(candidates) != 1:
        raise ValueError(f"ambiguous state delta: {candidates!r}")
    return candidates[0]


def lcs(left: Sequence[str], right: Sequence[str]) -> tuple[str, ...]:
    table = [[()] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, item in enumerate(left, 1):
        for j, other in enumerate(right, 1):
            if item == other:
                table[i][j] = table[i - 1][j - 1] + (item,)
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1], key=len)
    return table[-1][-1]


def antiunify(left: Sequence[str], right: Sequence[str]) -> tuple[str, ...] | None:
    constants = lcs(left, right)
    if len(constants) < 2:
        return None
    pattern: list[str] = []
    slot = 0
    i = 0
    for constant in constants:
        j = left.index(constant, i)
        if j > i:
            pattern.append(f"${slot}")
            slot += 1
        pattern.append(constant)
        i = j + 1
    if i < len(left):
        pattern.append(f"${slot}")
    if pattern and not pattern[0].startswith("$"):
        return tuple(pattern)
    return None


class ConsequenceTransducer:
    def __init__(self) -> None:
        self.statement_rules: list[Rule] = []
        self.noop_rules: list[Rule] = []
        self.query_rules: list[Rule] = []

    def train_statements(self, examples: Sequence[StatementExample]) -> None:
        rules: dict[tuple[tuple[str, ...], int, int | None, int | None], int] = {}
        noop_texts: list[tuple[str, ...]] = []
        for example in examples:
            effect = delta(example.before, example.after)
            action, key, value = effect
            parts = tokens(example.text)
            if action == NOOP:
                noop_texts.append(parts)
                continue
            key_spans = find_spans(parts, key)
            if not key_spans:
                continue
            spans: list[tuple[int, int, int]] | None = None
            value_slot = None
            if value is not None:
                value_spans = find_spans(parts, value)
                if not value_spans:
                    continue
                for key_span in key_spans:
                    for value_span in value_spans:
                        if key_span[1] <= value_span[0] or value_span[1] <= key_span[0]:
                            spans = [(0, *key_span), (1, *value_span)]
                            break
                    if spans is not None:
                        break
                if spans is None:
                    continue
                value_slot = 1
            else:
                spans = [(0, *key_spans[0])]
            pattern = replace_spans(parts, spans)
            rules[(pattern, action, 0, value_slot)] = rules.get((pattern, action, 0, value_slot), 0) + 1

        noop_counts: dict[tuple[str, ...], int] = {}
        for index, left in enumerate(noop_texts):
            for right in noop_texts[index + 1 :]:
                pattern = antiunify(left, right)
                if pattern is not None:
                    noop_counts[pattern] = noop_counts.get(pattern, 0) + 1

        self.statement_rules = [
            Rule(pattern, action, key_slot, value_slot, support=support)
            for (pattern, action, key_slot, value_slot), support in rules.items()
        ]
        self.noop_rules = [
            Rule(pattern, NOOP, None, None, support=support)
            for pattern, support in noop_counts.items()
            if support >= 2
        ]
        self.statement_rules.sort(key=lambda rule: (-rule.specificity, -rule.support, rule.pattern))
        self.noop_rules.sort(key=lambda rule: (-rule.specificity, -rule.support, rule.pattern))

    def train_queries(self, examples: Sequence[QueryExample]) -> None:
        counts: dict[tuple[tuple[str, ...], tuple[int, ...]], int] = {}
        programs = tuple(PROGRAMS) + ((OWN,), (POINT,), (ALIAS,))
        for example in examples:
            parts = tokens(example.text)
            candidates: list[tuple[int, int, tuple[int, ...]]] = []
            for start in range(len(parts)):
                for end in range(start + 1, len(parts) + 1):
                    span = " ".join(parts[start:end])
                    for program in programs:
                        if example.world.run(span, program) == example.target:
                            candidates.append((start, end, program))
            if not candidates:
                continue
            start, end, program = min(candidates, key=lambda item: (item[1] - item[0], len(item[2])))
            pattern = replace_spans(parts, ((0, start, end),))
            counts[(pattern, program)] = counts.get((pattern, program), 0) + 1
        self.query_rules = [
            Rule(pattern, NOOP, 0, None, program, support)
            for (pattern, program), support in counts.items()
        ]
        self.query_rules.sort(key=lambda rule: (-rule.specificity, -rule.support, rule.pattern))

    def compile_statement(self, text: str) -> tuple[int, str | None, str | None]:
        for rule in self.noop_rules:
            effect = rule.effect(text)
            if effect is not None:
                return effect
        for rule in self.statement_rules:
            effect = rule.effect(text)
            if effect is not None:
                return effect
        return NOOP, None, None

    def answer(self, world: World, text: str) -> str | None:
        for rule in self.query_rules:
            answer = rule.answer(world, text)
            if answer is not _NO_MATCH:
                return answer  # type: ignore[return-value]
        return None


OWN_TEMPLATES = (
    "{a} owns {b}",
    "the custody record says {a} owns {b}",
    "{b} is now held by {a}",
)
POINT_TEMPLATES = (
    "{a} points to {b}",
    "the pointer from {a} now names {b}",
    "route {a} toward {b}",
)
ALIAS_TEMPLATES = (
    "{a} is also called {b}",
    "{a} and {b} are the same node",
    "record {a} as an alias of {b}",
)
DELETE_OWN_TEMPLATES = (
    "remove ownership for {a}",
    "{a} owns nothing now",
)
DELETE_POINT_TEMPLATES = (
    "clear pointer for {a}",
    "{a} points nowhere now",
)
NOOP_TEMPLATES = (
    "not {a} owns {b}",
    "rumor says {a} owns {b}",
    "ignore note {a} points to {b}",
    "old draft says {a} is also called {b}",
)

QUERY_TEMPLATES = (
    ("what does {a} own", (OWN,)),
    ("where does {a} point", (POINT,)),
    ("what is {a} also called", (ALIAS,)),
    ("where does {a} point through ownership", (ALIAS, OWN, POINT)),
)


def name(rng: random.Random, used: set[str]) -> str:
    for _ in range(1000):
        size = rng.choice((1, 2, 2, 3))
        candidate = " ".join(rng.sample(WORDS, size))
        if candidate not in used:
            used.add(candidate)
            return candidate
    raise RuntimeError("name space exhausted")


def render(template: str, a: str, b: str | None = None) -> str:
    return template.format(a=a, b=b or "")


def statement_example(
    action: int,
    template: str,
    rng: random.Random,
    used: set[str],
) -> StatementExample:
    before = World()
    a = name(rng, used)
    b = name(rng, used)
    if action == DELETE_OWN:
        before.act(OWN, a, b)
        effect = (DELETE_OWN, a, None)
    elif action == DELETE_POINT:
        before.act(POINT, a, b)
        effect = (DELETE_POINT, a, None)
    elif action == NOOP:
        effect = (NOOP, None, None)
    else:
        effect = (action, a, b)
    after = clone(before)
    apply(after, effect)
    return StatementExample(render(template, a, b), before, after)


def training_data(seed: int, repeats: int = 5) -> tuple[list[StatementExample], list[QueryExample]]:
    rng = random.Random(seed)
    used: set[str] = set()
    statements: list[StatementExample] = []
    for _ in range(repeats):
        for action, templates in (
            (OWN, OWN_TEMPLATES),
            (POINT, POINT_TEMPLATES),
            (ALIAS, ALIAS_TEMPLATES),
            (DELETE_OWN, DELETE_OWN_TEMPLATES),
            (DELETE_POINT, DELETE_POINT_TEMPLATES),
            (NOOP, NOOP_TEMPLATES),
        ):
            for template in templates:
                statements.append(statement_example(action, template, rng, used))

    world = World()
    person = name(rng, used)
    alias = name(rng, used)
    item = name(rng, used)
    place = name(rng, used)
    world.act(ALIAS, alias, person)
    world.act(OWN, person, item)
    world.act(POINT, item, place)
    queries = [
        QueryExample(render(template, start), world, world.run(start, program))
        for template, program in QUERY_TEMPLATES
        for start in (person, alias, item)
        if world.run(start, program) is not None
    ]
    return statements, queries


@dataclass(frozen=True)
class Bundle:
    person: str
    alias: str
    item: str
    place: str


def evaluate(seed: int, facts: int, noops: int) -> dict[str, object]:
    statement_examples, query_examples = training_data(seed)
    model = ConsequenceTransducer()
    model.train_statements(statement_examples)
    model.train_queries(query_examples)

    rng = random.Random(seed + 1)
    used: set[str] = set()
    oracle = World()
    compiled = World()
    transcript_tokens = 0
    bundles: list[Bundle] = []
    state_changes = 0
    noop_seen = 0
    false_writes = 0

    def run_noop(person: str, item: str) -> None:
        nonlocal transcript_tokens, noop_seen, false_writes
        text = render(rng.choice(NOOP_TEMPLATES), person, item)
        before = clone(compiled)
        transcript_tokens += len(tokens(text))
        predicted = model.compile_statement(text)
        apply(compiled, predicted)
        false_writes += int(not same_world(before, compiled))
        noop_seen += 1

    while state_changes < facts:
        person = name(rng, used)
        alias = name(rng, used)
        item = name(rng, used)
        place = name(rng, used)
        bundle = Bundle(person, alias, item, place)
        bundles.append(bundle)
        plan = [
            (ALIAS, rng.choice(ALIAS_TEMPLATES), alias, person),
            (OWN, rng.choice(OWN_TEMPLATES), person, item),
            (POINT, rng.choice(POINT_TEMPLATES), item, place),
        ]
        for action, template, key, value in plan:
            if state_changes >= facts:
                break
            text = render(template, key, value)
            transcript_tokens += len(tokens(text))
            effect = (action, key, value)
            apply(oracle, effect)
            predicted = model.compile_statement(text)
            apply(compiled, predicted)
            state_changes += 1
        if noop_seen < noops:
            run_noop(person, item)

    while noop_seen < noops:
        bundle = rng.choice(bundles)
        run_noop(bundle.person, bundle.item)

    query_rows: list[dict[str, object]] = []
    for bundle in bundles:
        for template, program in QUERY_TEMPLATES:
            for start in (bundle.person, bundle.alias, bundle.item):
                target = oracle.run(start, program)
                if target is None:
                    continue
                text = render(template, start)
                predicted = model.answer(compiled, text)
                query_rows.append(
                    {
                        "query": text,
                        "target": target,
                        "prediction": predicted,
                        "exact": predicted == target,
                    }
                )

    exact_answers = sum(int(row["exact"]) for row in query_rows)
    state_exact = same_world(oracle, compiled)
    return {
        "benchmark": "raw_text_consequence_state",
        "seed": seed,
        "train_statement_examples": len(statement_examples),
        "train_query_examples": len(query_examples),
        "statement_rules": len(model.statement_rules),
        "noop_rules": len(model.noop_rules),
        "query_rules": len(model.query_rules),
        "eval_state_changing_facts": facts,
        "eval_noops": noop_seen,
        "heap_isomorphic": state_exact,
        "false_noop_writes": false_writes,
        "queries": len(query_rows),
        "exact_answers": exact_answers,
        "answer_accuracy": exact_answers / max(1, len(query_rows)),
        "state_cells": cells(compiled),
        "transcript_tokens_erased": transcript_tokens,
        "transcript_to_state_ratio": transcript_tokens / max(1, cells(compiled)),
        "claim": (
            "Raw text spans are induced from consequences and later execution uses "
            "only exact sparse state. This is not open-domain Transformer replacement."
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
        default=Path("data/raw_consequence_state_results.json"),
    )
    args = parser.parse_args()
    result = evaluate(args.seed, args.facts, args.noops)
    text = json.dumps(result, indent=2)
    print(text)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
