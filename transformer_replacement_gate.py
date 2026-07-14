"""Transformer-vs-consequence-state gate for action-sufficient text.

The consequence compiler has an exact sparse state.  This script trains a small
encoder Transformer to answer from the raw transcript and query, then evaluates
length extrapolation on the same held-out paraphrase grammar.

This is a local baseline, not a claim about frontier LLMs.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from action_quotient_core import ALIAS, DELETE_POINT, NOOP, OWN, POINT, World
from paraphrase_consequence_state_benchmark import (
    HELDOUT_QUERIES,
    HELDOUT_STATEMENTS,
    run as run_compiler_gate,
)
from raw_consequence_state_benchmark import Bundle, apply, name, render, tokens, WORDS


SPECIAL = ("<pad>", "<cls>", "<sep>", "<none>")


def build_vocab() -> dict[str, int]:
    terms = set(WORDS)
    for templates in HELDOUT_STATEMENTS.values():
        for template in templates:
            terms.update(tokens(template.replace("{a}", "").replace("{b}", "")))
    for template, _ in HELDOUT_QUERIES:
        terms.update(tokens(template.replace("{a}", "")))
    return {token: index for index, token in enumerate((*SPECIAL, *sorted(terms)))}


TOKEN_TO_ID = build_vocab()
WORD_TO_ID = {word: index + 1 for index, word in enumerate(WORDS)}
ID_TO_WORD = {index + 1: word for index, word in enumerate(WORDS)}
PAD = TOKEN_TO_ID["<pad>"]
CLS = TOKEN_TO_ID["<cls>"]
SEP = TOKEN_TO_ID["<sep>"]


@dataclass(frozen=True)
class Example:
    ids: tuple[int, ...]
    answer: tuple[int, int, int]
    positions: tuple[int, int, int]
    length: int


def encode_text(text: str) -> list[int]:
    return [TOKEN_TO_ID.get(token, PAD) for token in tokens(text)]


def encode_answer(answer: str | None) -> tuple[tuple[int, int, int], int]:
    if answer is None:
        return (0, 0, 0), 0
    parts = answer.split()
    return tuple((WORD_TO_ID[part] for part in parts)) + (0,) * (3 - len(parts)), len(parts)


def answer_positions(ids: list[int], answer: str | None) -> tuple[int, int, int]:
    if answer is None:
        return (-100, -100, -100)
    wanted = [TOKEN_TO_ID[part] for part in answer.split()]
    for start in range(0, len(ids) - len(wanted) + 1):
        if ids[start : start + len(wanted)] == wanted:
            return tuple(start + offset for offset in range(len(wanted))) + (-100,) * (3 - len(wanted))
    return (-100, -100, -100)


def make_episode(
    rng: random.Random,
    *,
    facts: int,
    noops: int,
) -> tuple[list[str], World, list[Bundle]]:
    used: set[str] = set()
    world = World()
    statements: list[str] = []
    bundles: list[Bundle] = []
    facts_seen = 0
    noops_seen = 0

    def emit(action: int, template: str, key: str, value: str | None) -> None:
        nonlocal facts_seen, noops_seen
        text = render(template, key, value)
        statements.append(text)
        apply(world, (action, key, value))
        if action == NOOP:
            noops_seen += 1
        else:
            facts_seen += 1

    while facts_seen < facts:
        person = name(rng, used)
        alias = name(rng, used)
        item = name(rng, used)
        place = name(rng, used)
        bundles.append(Bundle(person, alias, item, place))
        for action, key, value in (
            (ALIAS, alias, person),
            (OWN, person, item),
            (POINT, item, place),
        ):
            if facts_seen >= facts:
                break
            emit(action, rng.choice(HELDOUT_STATEMENTS[action]), key, value)
        if noops_seen < noops:
            emit(NOOP, rng.choice(HELDOUT_STATEMENTS[NOOP]), person, item)
        if facts_seen + 2 <= facts and len(bundles) % 7 == 0:
            new_item = name(rng, used)
            new_place = name(rng, used)
            emit(OWN, rng.choice(HELDOUT_STATEMENTS[OWN]), person, new_item)
            emit(POINT, rng.choice(HELDOUT_STATEMENTS[POINT]), new_item, new_place)
            bundles[-1] = Bundle(person, alias, new_item, new_place)
        if facts_seen < facts and len(bundles) % 11 == 0:
            emit(DELETE_POINT, rng.choice(HELDOUT_STATEMENTS[DELETE_POINT]), item, None)

    while noops_seen < noops:
        bundle = rng.choice(bundles)
        emit(NOOP, rng.choice(HELDOUT_STATEMENTS[NOOP]), bundle.person, bundle.item)
    return statements, world, bundles


def make_example(
    rng: random.Random,
    *,
    facts: int,
    noops: int,
    max_len: int,
) -> Example:
    statements, world, bundles = make_episode(rng, facts=facts, noops=noops)
    positives: list[tuple[str, str | None]] = []
    for bundle in bundles:
        for template, program in HELDOUT_QUERIES:
            for start in (bundle.person, bundle.alias, bundle.item):
                target = world.run(start, program)
                if target is not None:
                    positives.append((render(template, start), target))
    query, target = rng.choice(positives)
    ids = [CLS]
    for statement in statements:
        ids.extend(encode_text(statement))
        ids.append(SEP)
    ids.extend(encode_text(query))
    ids = ids[-max_len:]
    answer, length = encode_answer(target)
    return Example(tuple(ids), answer, answer_positions(ids, target), length)


class PointerTransformer(nn.Module):
    def __init__(
        self,
        *,
        vocab: int,
        answer_vocab: int,
        max_len: int,
        dim: int = 128,
        heads: int = 4,
        layers: int = 3,
    ) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.position = nn.Embedding(max_len, dim)
        block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            batch_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.length_head = nn.Linear(dim, 4)
        self.pointer_queries = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.pointer_projection = nn.Linear(dim, dim, bias=False)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
        hidden = self.token(ids) + self.position(positions)
        mask = ids == PAD
        encoded = self.encoder(hidden, src_key_padding_mask=mask)
        pooled = encoded[:, 0]
        query = self.pointer_projection(pooled)[:, None, :] + self.pointer_queries[None, :, :]
        logits = torch.einsum("bsd,bkd->bks", encoded, query)
        logits = logits.masked_fill(mask[:, None, :], -1e9)
        return self.length_head(pooled), [logits[:, index, :] for index in range(3)]


def collate(
    examples: list[Example],
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.full((len(examples), max_len), PAD, dtype=torch.long)
    answers = torch.zeros((len(examples), 3), dtype=torch.long)
    positions = torch.full((len(examples), 3), -100, dtype=torch.long)
    lengths = torch.zeros(len(examples), dtype=torch.long)
    for row, example in enumerate(examples):
        clipped = example.ids[-max_len:]
        ids[row, : len(clipped)] = torch.tensor(clipped)
        answers[row] = torch.tensor(example.answer)
        positions[row] = torch.tensor(example.positions)
        lengths[row] = example.length
    return ids.to(device), answers.to(device), positions.to(device), lengths.to(device)


def train_transformer(args: argparse.Namespace, device: torch.device) -> PointerTransformer:
    rng = random.Random(args.seed)
    model = PointerTransformer(
        vocab=len(TOKEN_TO_ID),
        answer_vocab=len(WORD_TO_ID) + 1,
        max_len=args.max_len,
        dim=args.dim,
        heads=args.heads,
        layers=args.layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        examples = [
            make_example(
                rng,
                facts=rng.randint(args.train_min_facts, args.train_max_facts),
                noops=rng.randint(0, args.train_max_noops),
                max_len=args.max_len,
            )
            for _ in range(args.batch)
        ]
        ids, _answers, positions, lengths = collate(examples, args.max_len, device)
        length_logits, pointer_logits = model(ids)
        loss = nn.functional.cross_entropy(length_logits, lengths)
        for index, logits in enumerate(pointer_logits):
            loss = loss + nn.functional.cross_entropy(
                logits,
                positions[:, index],
                ignore_index=-100,
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if args.verbose and step % max(1, args.steps // 5) == 0:
            print(f"step={step} loss={float(loss):.4f}")
    return model


@torch.no_grad()
def evaluate_transformer(
    model: PointerTransformer,
    *,
    seed: int,
    facts: int,
    noops: int,
    samples: int,
    max_len: int,
    device: torch.device,
) -> dict[str, float | int]:
    rng = random.Random(seed)
    exact = 0
    length_exact = 0
    examples = [
        make_example(rng, facts=facts, noops=noops, max_len=max_len)
        for _ in range(samples)
    ]
    for start in range(0, samples, 64):
        batch = examples[start : start + 64]
        ids, answers, _positions, lengths = collate(batch, max_len, device)
        length_logits, pointer_logits = model(ids)
        predicted_length = length_logits.argmax(1)
        predicted_positions = torch.stack([logits.argmax(1) for logits in pointer_logits], 1)
        predicted_words = torch.zeros_like(answers)
        for row in range(ids.shape[0]):
            for slot in range(3):
                position = int(predicted_positions[row, slot])
                token_id = int(ids[row, position])
                token = next((key for key, value in TOKEN_TO_ID.items() if value == token_id), "")
                predicted_words[row, slot] = WORD_TO_ID.get(token, 0)
        length_exact += int((predicted_length == lengths).sum())
        exact += int(((predicted_length == lengths) & (predicted_words == answers).all(1)).sum())
    return {
        "facts": facts,
        "noops": noops,
        "samples": samples,
        "exact": exact,
        "length_exact": length_exact,
        "exact_accuracy": exact / samples,
        "length_accuracy": length_exact / samples,
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    model = train_transformer(args, device)
    short = evaluate_transformer(
        model,
        seed=args.seed + 100,
        facts=args.train_max_facts,
        noops=args.train_max_noops,
        samples=args.eval_samples,
        max_len=args.max_len,
        device=device,
    )
    long64 = evaluate_transformer(
        model,
        seed=args.seed + 200,
        facts=64,
        noops=24,
        samples=args.eval_samples,
        max_len=args.max_len,
        device=device,
    )
    long256 = evaluate_transformer(
        model,
        seed=args.seed + 300,
        facts=256,
        noops=96,
        samples=args.eval_samples,
        max_len=args.max_len,
        device=device,
    )
    compiler = run_compiler_gate(args.seed, facts=256, noops=96)["active"]
    return {
        "benchmark": "transformer_replacement_gate",
        "seed": args.seed,
        "device": str(device),
        "transformer": {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "steps": args.steps,
            "batch": args.batch,
            "max_len": args.max_len,
            "train_facts": [args.train_min_facts, args.train_max_facts],
            "short_eval": short,
            "long_64_eval": long64,
            "long_256_eval": long256,
        },
        "consequence_compiler_256": {
            "calibration_examples": compiler["calibration_examples"],
            "heap_isomorphic": compiler["heap_isomorphic"],
            "false_noop_writes": compiler["false_noop_writes"],
            "answer_accuracy": compiler["answer_accuracy"],
            "positive_answer_accuracy": compiler["positive_answer_accuracy"],
        },
        "seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Local Transformer baseline on a finite synthetic grammar; not a "
            "frontier-model or optimized scaling-law comparison."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--train-min-facts", type=int, default=4)
    parser.add_argument("--train-max-facts", type=int, default=16)
    parser.add_argument("--train-max-noops", type=int, default=6)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/transformer_replacement_gate_results.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args)
    text = json.dumps(result, indent=2)
    print(text)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
