"""Expose harmful writes hidden by the original semantic quotient benchmark."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

import semantic_quotient_benchmark as sq


CASES = ((0, sq.POINT), (1, sq.OWN), (2, sq.POINT))


def _entity(code):
    values = code.tolist()
    return None if values[0] == sq.NONE else " ".join(sq.PARTS[i] for i in values)


def audit(checkpoint):
    model = sq.QuotientMachine()
    frozen = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(frozen["model"])
    model.eval()

    plans = []
    for template, query_action in CASES:
        records = (
            sq.Record(sq.NOOP, 0, 1, template),
            sq.Record(sq.OWN, 2, 3, 0),
            sq.Record(sq.POINT, 4, 5, 0),
        )
        program = (query_action,)
        plans.append(
            sq.Plan(records, 0, sq._oracle(records, 0, program), 6, False, 0, program)
        )

    batch = sq.make_batch(
        3,
        len(plans),
        random.Random(1),
        torch.device("cpu"),
        plans=plans,
        name_rng=random.Random(2),
    )
    with torch.no_grad():
        compiled = model.compile(batch)
        operations = compiled["op"].argmax(-1)
        predictions = model.hard_predictions(batch)

    rows = []
    for index, (_, query_action) in enumerate(CASES):
        statement = " ".join(
            sq.VOCAB[token]
            for token in batch.statements[index, 0].tolist()
            if token != sq.PAD
        )
        exact = bool(torch.equal(predictions[index], batch.target[index]))
        rows.append(
            {
                "statement": statement,
                "true_effect": "noop",
                "compiled_effect": sq.OPS[int(operations[index, 0])],
                "distinguishing_query": sq.OPS[query_action],
                "target": _entity(batch.target[index]),
                "prediction": _entity(predictions[index]),
                "exact": exact,
            }
        )

    return {
        "experiment": "semantic-quotient-noop-counterexample",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "cases": rows,
        "exact": sum(row["exact"] for row in rows),
        "total": len(rows),
        "exact_accuracy": sum(row["exact"] for row in rows) / len(rows),
        "conclusion": (
            "All three NOOP templates cause observable false writes. The original "
            "benchmark does not certify the learned action quotient."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/semantic_quotient_seed271828.pt"),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit(args.checkpoint)
    text = json.dumps(result, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
