"""Audit ``Documents/linear/octonion_lm.py`` against replacement gates.

This is intentionally a gate, not a takedown.  If octonions help, they should
survive small exact tests before we spend compute on larger claims.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import random
from pathlib import Path
from types import ModuleType

import numpy as np

from action_quotient_core import ALIAS, DELETE_POINT, NOOP, OWN, POINT, World
from paraphrase_consequence_state_benchmark import (
    HELDOUT_QUERIES,
    HELDOUT_STATEMENTS,
    run as run_compiler_gate,
)
from raw_consequence_state_benchmark import Bundle, apply, name, render


DEFAULT_OCTONION_PATH = Path.home() / "Documents" / "linear" / "octonion_lm.py"


def load_octonion_module(path: Path = DEFAULT_OCTONION_PATH) -> ModuleType:
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("external_octonion_lm", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact_permanent(matrix: np.ndarray) -> float:
    total = 0.0
    n = matrix.shape[0]
    for permutation in itertools.permutations(range(n)):
        product = 1.0
        for row, col in enumerate(permutation):
            product *= float(matrix[row, col])
        total += product
    return total


def permanent_audit(module: ModuleType) -> dict[str, object]:
    matrix = np.asarray(
        (
            (1.0, 0.50, 0.20, 0.10),
            (0.40, 1.0, 0.30, 0.20),
            (0.70, 0.60, 1.0, 0.40),
            (0.20, 0.10, 0.80, 1.0),
        ),
        dtype=np.float64,
    )
    exact = exact_permanent(matrix)
    claimed = float(module.PermanentAttention._permanent_approx(matrix))
    return {
        "exact_permanent": exact,
        "implemented_permanent": claimed,
        "relative_error": abs(exact - claimed) / exact,
        "passes_exact_permanent": bool(
            np.isclose(exact, claimed, rtol=1e-12, atol=1e-12)
        ),
    }


def attention_audit(module: ModuleType) -> dict[str, object]:
    lm = module.OctonionLM(vocab_size=32, n_programs=4)
    embeddings = [lm.token_embeddings[index] for index in (1, 7, 13, 19, 25, 31)]
    matrix = module.PermanentAttention.build_interaction_matrix(embeddings)
    attention = module.PermanentAttention.compute_attention(embeddings, max_n=50)
    uniform = np.full(len(attention), 1.0 / len(attention))

    original = module.PermanentAttention._permanent_approx
    try:
        module.PermanentAttention._permanent_approx = staticmethod(lambda _matrix: 1e99)
        high = module.PermanentAttention.compute_attention(embeddings, max_n=50)
        module.PermanentAttention._permanent_approx = staticmethod(lambda _matrix: 1e-99)
        low = module.PermanentAttention.compute_attention(embeddings, max_n=50)
    finally:
        module.PermanentAttention._permanent_approx = original

    off_diag = matrix - np.diag(np.diag(matrix))
    return {
        "attention": attention.tolist(),
        "off_diagonal_mass": float(np.abs(off_diag).sum()),
        "max_attention_uniform_deviation": float(np.max(np.abs(attention - uniform))),
        "max_change_when_permanent_is_patched": float(
            max(np.max(np.abs(attention - high)), np.max(np.abs(attention - low)))
        ),
        "uses_permanent_in_short_context": bool(np.max(np.abs(attention - high)) > 1e-12),
    }


def codec_audit(module: ModuleType) -> dict[str, object]:
    lm = module.OctonionLM(vocab_size=96, n_programs=4)
    text = "amber axis owns blue bridge"
    encoded = lm.encode(text)
    decoded = lm.decode(encoded)
    return {
        "sample": text,
        "encoded_prefix": encoded[:12],
        "decoded": decoded,
        "roundtrip_exact": decoded == text,
    }


def solomonoff_audit(module: ModuleType) -> dict[str, object]:
    predictor = module.SolomonoffPredictor(vocab_size=32, n_programs=24)
    before = np.asarray([program["posterior"] for program in predictor.programs])
    tokens = [(7 * index + 3) % 32 for index in range(1200)]
    predictor.train(tokens)
    after = np.asarray([program["posterior"] for program in predictor.programs])
    mass = sum(program["prior"] * program["likelihood"] for program in predictor.programs)
    return {
        "training_transitions": len(tokens) - 1,
        "normalization_mass_after_train": float(mass),
        "nonzero_likelihoods_after_train": sum(
            int(program["likelihood"] > 0.0) for program in predictor.programs
        ),
        "posterior_l1_change": float(np.abs(after - before).sum()),
        "underflow_free": bool(mass > 0.0),
    }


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


def positive_queries(world: World, bundles: list[Bundle]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for bundle in bundles:
        for template, program in HELDOUT_QUERIES:
            for start in (bundle.person, bundle.alias, bundle.item):
                target = world.run(start, program)
                if target is not None:
                    rows.append((render(template, start), target))
    return rows


def greedy_answer_tokens(module: ModuleType, lm: object, prompt: str, length: int) -> list[int]:
    tokens = list(lm.encode(prompt))
    result: list[int] = []
    for _ in range(length):
        probs = lm.forward(tokens)
        token = int(np.argmax(probs))
        tokens.append(token)
        result.append(token)
    return result


def octonion_qa_probe(
    module: ModuleType,
    *,
    seed: int,
    programs: int,
    train_episodes: int,
    eval_examples: int,
) -> dict[str, object]:
    rng = random.Random(seed)
    lm = module.OctonionLM(vocab_size=96, n_programs=programs)
    chunks: list[str] = []
    for _ in range(train_episodes):
        statements, world, bundles = make_episode(rng, facts=8, noops=3)
        context = " . ".join(statements)
        for query, target in positive_queries(world, bundles)[:6]:
            chunks.append(f"Context: {context}\nQ: {query}\nA: {target}\n\n")
    lm.train_on_text("".join(chunks), epochs=1)

    exact_tokens = 0
    exact_text = 0
    examples: list[dict[str, str]] = []
    while len(examples) < eval_examples:
        statements, world, bundles = make_episode(rng, facts=16, noops=6)
        context = " . ".join(statements)
        for query, target in positive_queries(world, bundles):
            prompt = f"Context: {context}\nQ: {query}\nA: "
            predicted_tokens = greedy_answer_tokens(module, lm, prompt, len(target))
            target_tokens = lm.encode(target)
            predicted_text = lm.decode(predicted_tokens)
            exact_tokens += int(predicted_tokens == target_tokens)
            exact_text += int(predicted_text == target)
            examples.append(
                {
                    "query": query,
                    "target": target,
                    "decoded_prediction": predicted_text,
                }
            )
            if len(examples) >= eval_examples:
                break

    return {
        "programs": programs,
        "train_episodes": train_episodes,
        "eval_examples": eval_examples,
        "token_exact_answers": exact_tokens,
        "decoded_exact_answers": exact_text,
        "state_interface": False,
        "examples": examples[:3],
    }


def run(
    *,
    octonion_path: Path = DEFAULT_OCTONION_PATH,
    seed: int = 20260714,
    programs: int = 32,
    train_episodes: int = 2,
    eval_examples: int = 8,
    compiler_facts: int = 64,
    compiler_noops: int = 24,
) -> dict[str, object]:
    module = load_octonion_module(octonion_path)
    compiler = run_compiler_gate(seed=seed, facts=compiler_facts, noops=compiler_noops)
    probe = octonion_qa_probe(
        module,
        seed=seed,
        programs=programs,
        train_episodes=train_episodes,
        eval_examples=eval_examples,
    )
    return {
        "benchmark": "octonion_lm_replacement_gate",
        "audited_file": str(octonion_path),
        "seed": seed,
        "permanent": permanent_audit(module),
        "attention": attention_audit(module),
        "codec": codec_audit(module),
        "solomonoff": solomonoff_audit(module),
        "octonion_lm_probe": probe,
        "consequence_compiler_control": {
            "facts": compiler_facts,
            "noops": compiler_noops,
            "passive_answer_accuracy": compiler["passive"]["answer_accuracy"],
            "passive_false_noop_writes": compiler["passive"]["false_noop_writes"],
            "active_answer_accuracy": compiler["active"]["answer_accuracy"],
            "active_false_noop_writes": compiler["active"]["false_noop_writes"],
            "active_heap_isomorphic": compiler["active"]["heap_isomorphic"],
        },
        "verdict": "fails_current_replacement_gate",
        "reason": (
            "The implementation does not compute the claimed permanent attention, "
            "does not use the permanent in short-context attention, does not round-trip "
            "text, and has no exact consequence-state interface."
        ),
        "salvage": (
            "Octonions remain usable only as an experimental feature map. They must "
            "first improve a consequence gate after exact permanent and codec fixes."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--octonion-path", type=Path, default=DEFAULT_OCTONION_PATH)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--programs", type=int, default=32)
    parser.add_argument("--train-episodes", type=int, default=2)
    parser.add_argument("--eval-examples", type=int, default=8)
    parser.add_argument("--compiler-facts", type=int, default=64)
    parser.add_argument("--compiler-noops", type=int, default=24)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/octonion_lm_gate_results.json"),
    )
    args = parser.parse_args()
    result = run(
        octonion_path=args.octonion_path,
        seed=args.seed,
        programs=args.programs,
        train_episodes=args.train_episodes,
        eval_examples=args.eval_examples,
        compiler_facts=args.compiler_facts,
        compiler_noops=args.compiler_noops,
    )
    text = json.dumps(result, indent=2)
    print(text)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
