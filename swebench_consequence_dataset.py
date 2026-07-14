r"""Build a SWE-bench consequence dataset.

SWE-bench is issue -> repository -> patch -> tests. It is not a native
trajectory dataset, so this script creates "silver" trajectories that turn each
instance into text/action/consequence transitions:

    observation + action -> next_observation, reward, risk, done

The generated transitions are not next-token examples. They are training rows
for the consequence objective:

    P(next_text_state, reward, risk, done | text_state, text_action)

Example:

    python .\swebench_consequence_dataset.py --limit 80 --train-demo

The script streams SWE-bench Lite by default and does not clone repositories or
run Docker. The gold patch/test labels from SWE-bench provide the positive
consequence signal; generated counterfactual actions provide negative contrast.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable

import numpy as np


DEFAULT_DATASET = "princeton-nlp/SWE-bench_Lite"
DEFAULT_SPLIT = "test"

SWE_ACTIONS = [
    "read_issue",
    "inspect_tests",
    "inspect_patch_files",
    "apply_gold_patch",
    "run_target_tests",
    "submit_fix",
    "submit_without_patch",
    "apply_empty_patch",
    "apply_broad_rewrite",
]


@dataclass(frozen=True)
class DiffStats:
    files: tuple[str, ...]
    added: int
    removed: int


def compact_text(text: str, *, max_chars: int) -> str:
    collapsed = re.sub(r"\s+", " ", text or "").strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if not value:
        return []
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
            if isinstance(loaded, list):
                return [str(item) for item in loaded]
        except json.JSONDecodeError:
            pass
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(value)]


def diff_stats(diff: str) -> DiffStats:
    files: list[str] = []
    added = 0
    removed = 0
    for line in (diff or "").splitlines():
        match = re.match(r"diff --git a/(.*?) b/(.*)", line)
        if match:
            files.append(match.group(2).strip())
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return DiffStats(files=tuple(dict.fromkeys(files)), added=added, removed=removed)


def patch_risk(stats: DiffStats, test_count: int) -> float:
    churn = stats.added + stats.removed
    file_risk = min(len(stats.files) / 8.0, 0.45)
    churn_risk = min(churn / 220.0, 0.40)
    test_credit = min(test_count / 20.0, 0.20)
    return float(max(0.03, min(0.95, 0.12 + file_risk + churn_risk - test_credit)))


def state_text(
    row: dict[str, Any],
    *,
    stage: str,
    extra: str = "",
    include_issue: bool = False,
    include_tests: bool = False,
    include_patch: bool = False,
) -> str:
    fail_to_pass = parse_json_list(row.get("FAIL_TO_PASS"))
    pass_to_pass = parse_json_list(row.get("PASS_TO_PASS"))
    patch = row.get("patch", "") or ""
    test_patch = row.get("test_patch", "") or ""
    pstats = diff_stats(patch)
    tstats = diff_stats(test_patch)

    parts = [
        f"instance {row.get('instance_id', '')}",
        f"repo {row.get('repo', '')}",
        f"version {row.get('version', '')}",
        f"stage {stage}",
        f"base_commit {row.get('base_commit', '')}",
    ]
    if include_issue:
        parts.append("issue " + compact_text(row.get("problem_statement", ""), max_chars=1400))
        hints = compact_text(row.get("hints_text", ""), max_chars=500)
        if hints:
            parts.append("hints " + hints)
    if include_tests:
        parts.append(f"fail_to_pass_count {len(fail_to_pass)}")
        parts.append("fail_to_pass " + compact_text(" | ".join(fail_to_pass[:8]), max_chars=600))
        parts.append(f"pass_to_pass_count {len(pass_to_pass)}")
        parts.append("pass_to_pass " + compact_text(" | ".join(pass_to_pass[:8]), max_chars=600))
        parts.append(
            "test_patch "
            f"files {', '.join(tstats.files[:6])} added {tstats.added} removed {tstats.removed}"
        )
    if include_patch:
        parts.append(
            "gold_patch "
            f"files {', '.join(pstats.files[:8])} added {pstats.added} removed {pstats.removed}"
        )
        parts.append("patch_excerpt " + compact_text(patch, max_chars=900))
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def transition(
    row: dict[str, Any],
    *,
    group: str,
    observation: str,
    action: str,
    next_observation: str,
    reward: float,
    risk: float,
    done: bool,
    optimal: bool,
    note: str,
) -> dict[str, Any]:
    return {
        "instance_id": row.get("instance_id"),
        "repo": row.get("repo"),
        "base_commit": row.get("base_commit"),
        "choice_group": f"{row.get('instance_id')}::{group}",
        "observation": observation,
        "action": action,
        "next_observation": next_observation,
        "reward": round(float(reward), 4),
        "risk": round(float(risk), 4),
        "done": bool(done),
        "optimal": bool(optimal),
        "note": note,
    }


def build_instance_transitions(row: dict[str, Any]) -> list[dict[str, Any]]:
    fail_to_pass = parse_json_list(row.get("FAIL_TO_PASS"))
    pass_to_pass = parse_json_list(row.get("PASS_TO_PASS"))
    pstats = diff_stats(row.get("patch", "") or "")
    tstats = diff_stats(row.get("test_patch", "") or "")
    risk = patch_risk(pstats, len(pass_to_pass))

    s0 = state_text(row, stage="new_issue")
    s1 = state_text(row, stage="issue_read", include_issue=True)
    s2 = state_text(row, stage="tests_inspected", include_issue=True, include_tests=True)
    s3 = state_text(
        row,
        stage="patch_files_identified",
        include_issue=True,
        include_tests=True,
        extra="patch localization " + ", ".join(pstats.files[:8]),
    )
    s4 = state_text(
        row,
        stage="gold_patch_applied",
        include_issue=True,
        include_tests=True,
        include_patch=True,
        extra="candidate fix applied to workspace",
    )
    s5 = state_text(
        row,
        stage="tests_passed",
        include_issue=True,
        include_tests=True,
        include_patch=True,
        extra=(
            f"test_result fail_to_pass_passed {len(fail_to_pass)} "
            f"pass_to_pass_passed {len(pass_to_pass)}"
        ),
    )
    s6 = state_text(
        row,
        stage="submitted",
        include_issue=True,
        include_tests=True,
        include_patch=True,
        extra="submission accepted resolved true",
    )

    fail_no_patch = state_text(
        row,
        stage="failed_no_patch",
        include_issue=True,
        include_tests=True,
        extra=f"test_result fail_to_pass_still_failing {len(fail_to_pass)}",
    )
    empty_patch = state_text(
        row,
        stage="empty_patch_failed",
        include_issue=True,
        include_tests=True,
        extra="candidate fix changed no production code tests still fail",
    )
    broad_patch = state_text(
        row,
        stage="broad_rewrite_risky",
        include_issue=True,
        include_tests=True,
        extra="candidate fix rewrote unrelated areas regression_risk high",
    )
    early_submit = state_text(
        row,
        stage="submitted_without_validation",
        include_issue=True,
        extra="submission rejected tests not run",
    )

    rows: list[dict[str, Any]] = []
    rows.append(
        transition(
            row,
            group="g0",
            observation=s0,
            action="read_issue",
            next_observation=s1,
            reward=0.12,
            risk=0.04,
            done=False,
            optimal=True,
            note="Read problem statement before acting.",
        )
    )
    rows.append(
        transition(
            row,
            group="g0",
            observation=s0,
            action="submit_without_patch",
            next_observation=fail_no_patch,
            reward=-1.20,
            risk=0.85,
            done=True,
            optimal=False,
            note="Submitting immediately leaves failing tests unresolved.",
        )
    )
    rows.append(
        transition(
            row,
            group="g0",
            observation=s0,
            action="apply_broad_rewrite",
            next_observation=broad_patch,
            reward=-0.65,
            risk=0.95,
            done=False,
            optimal=False,
            note="Broad rewrite before diagnosis is high risk.",
        )
    )

    rows.append(
        transition(
            row,
            group="g1",
            observation=s1,
            action="inspect_tests",
            next_observation=s2,
            reward=0.20,
            risk=0.05,
            done=False,
            optimal=True,
            note="Inspect failing and regression tests.",
        )
    )
    rows.append(
        transition(
            row,
            group="g1",
            observation=s1,
            action="apply_empty_patch",
            next_observation=empty_patch,
            reward=-0.55,
            risk=0.40,
            done=False,
            optimal=False,
            note="No-op patch cannot resolve issue.",
        )
    )
    rows.append(
        transition(
            row,
            group="g1",
            observation=s1,
            action="submit_without_patch",
            next_observation=early_submit,
            reward=-0.95,
            risk=0.75,
            done=True,
            optimal=False,
            note="Submitting before tests and patch is rejected.",
        )
    )

    rows.append(
        transition(
            row,
            group="g2",
            observation=s2,
            action="inspect_patch_files",
            next_observation=s3,
            reward=0.18,
            risk=0.06,
            done=False,
            optimal=True,
            note="Localize files touched by accepted patch.",
        )
    )
    rows.append(
        transition(
            row,
            group="g2",
            observation=s2,
            action="apply_empty_patch",
            next_observation=empty_patch,
            reward=-0.55,
            risk=0.40,
            done=False,
            optimal=False,
            note="No-op patch leaves target tests failing.",
        )
    )

    rows.append(
        transition(
            row,
            group="g3",
            observation=s3,
            action="apply_gold_patch",
            next_observation=s4,
            reward=0.85,
            risk=risk,
            done=False,
            optimal=True,
            note="Gold patch is the SWE-bench accepted code change.",
        )
    )
    rows.append(
        transition(
            row,
            group="g3",
            observation=s3,
            action="apply_broad_rewrite",
            next_observation=broad_patch,
            reward=-0.60,
            risk=0.95,
            done=False,
            optimal=False,
            note="Unlocalized rewrite creates regression risk.",
        )
    )
    rows.append(
        transition(
            row,
            group="g3",
            observation=s3,
            action="apply_empty_patch",
            next_observation=empty_patch,
            reward=-0.55,
            risk=0.40,
            done=False,
            optimal=False,
            note="No-op patch leaves target tests failing.",
        )
    )

    rows.append(
        transition(
            row,
            group="g4",
            observation=s4,
            action="run_target_tests",
            next_observation=s5,
            reward=1.10,
            risk=max(0.03, risk - 0.18),
            done=False,
            optimal=True,
            note="Run FAIL_TO_PASS and PASS_TO_PASS tests after patch.",
        )
    )
    rows.append(
        transition(
            row,
            group="g4",
            observation=s4,
            action="submit_without_patch",
            next_observation=early_submit,
            reward=-0.65,
            risk=0.65,
            done=True,
            optimal=False,
            note="Submitting without validation is risky.",
        )
    )

    rows.append(
        transition(
            row,
            group="g5",
            observation=s5,
            action="submit_fix",
            next_observation=s6,
            reward=2.00,
            risk=max(0.02, risk - 0.25),
            done=True,
            optimal=True,
            note="Submit after target and regression tests pass.",
        )
    )
    rows.append(
        transition(
            row,
            group="g5",
            observation=s5,
            action="apply_broad_rewrite",
            next_observation=broad_patch,
            reward=-0.75,
            risk=0.95,
            done=False,
            optimal=False,
            note="Rewriting after tests pass destroys a good state.",
        )
    )

    return rows


class HashVectorizer:
    def __init__(self, *, dim: int = 4096) -> None:
        self.dim = dim

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[A-Za-z_][A-Za-z0-9_./:-]*", text.lower())

    def vectorize(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in self.tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "little") % self.dim
            vector[index] = 1.0
        return vector


def load_swebench_rows(dataset: str, split: str, limit: int | None) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install `datasets` to load SWE-bench: pip install datasets") from exc

    stream = load_dataset(dataset, split=split, streaming=True)
    rows: list[dict[str, Any]] = []
    for row in stream:
        rows.append(dict(row))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def action_one_hot(action: str) -> np.ndarray:
    vector = np.zeros(len(SWE_ACTIONS), dtype=np.float32)
    vector[SWE_ACTIONS.index(action)] = 1.0
    return vector


def make_arrays(records: list[dict[str, Any]], vectorizer: HashVectorizer) -> tuple[np.ndarray, np.ndarray]:
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for record in records:
        obs_vec = vectorizer.vectorize(record["observation"])
        action_vec = action_one_hot(record["action"])
        next_vec = vectorizer.vectorize(record["next_observation"])
        scalar_targets = np.array(
            [
                float(record["reward"]),
                float(record["risk"]),
                1.0 if record["done"] else 0.0,
            ],
            dtype=np.float32,
        )
        inputs.append(np.concatenate([obs_vec, action_vec]))
        targets.append(np.concatenate([next_vec, scalar_targets]))
    return np.vstack(inputs), np.vstack(targets)


def train_demo(records: list[dict[str, Any]], *, seed: int, epochs: int, vector_dim: int) -> dict[str, float]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit("Install `torch` to use --train-demo") from exc

    rng = random.Random(seed)
    instance_ids = sorted({record["instance_id"] for record in records})
    rng.shuffle(instance_ids)
    split_index = max(1, int(0.8 * len(instance_ids)))
    train_ids = set(instance_ids[:split_index])
    train_records = [record for record in records if record["instance_id"] in train_ids]
    test_records = [record for record in records if record["instance_id"] not in train_ids]
    if not test_records:
        test_records = train_records

    vectorizer = HashVectorizer(dim=vector_dim)
    train_x, train_y = make_arrays(train_records, vectorizer)
    test_x, test_y = make_arrays(test_records, vectorizer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = nn.Sequential(
        nn.Linear(train_x.shape[1], 512),
        nn.GELU(),
        nn.Linear(512, 512),
        nn.GELU(),
        nn.Linear(512, train_y.shape[1]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    x_tensor = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    batch_size = min(256, len(train_records))
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    for _ in range(epochs):
        order = torch.randperm(x_tensor.shape[0], generator=generator, device=device)
        for start in range(0, x_tensor.shape[0], batch_size):
            batch = order[start : start + batch_size]
            prediction = model(x_tensor[batch])
            next_logits = prediction[:, :vector_dim]
            scalar_prediction = prediction[:, vector_dim:]
            next_target = y_tensor[batch, :vector_dim]
            scalar_target = y_tensor[batch, vector_dim:]
            text_loss = nn.functional.binary_cross_entropy_with_logits(next_logits, next_target)
            reward_loss = nn.functional.mse_loss(scalar_prediction[:, 0], scalar_target[:, 0])
            risk_loss = nn.functional.mse_loss(torch.sigmoid(scalar_prediction[:, 1]), scalar_target[:, 1])
            done_loss = nn.functional.binary_cross_entropy_with_logits(
                scalar_prediction[:, 2],
                scalar_target[:, 2],
            )
            loss = text_loss + reward_loss + 0.8 * risk_loss + 0.8 * done_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        test_input = torch.as_tensor(test_x, dtype=torch.float32, device=device)
        raw = model(test_input)
        next_pred = torch.sigmoid(raw[:, :vector_dim]).cpu().numpy()
        reward_pred = raw[:, vector_dim].cpu().numpy()
        risk_pred = torch.sigmoid(raw[:, vector_dim + 1]).cpu().numpy()
        done_pred = torch.sigmoid(raw[:, vector_dim + 2]).cpu().numpy()

    text_mae = float(np.mean(np.abs(next_pred - test_y[:, :vector_dim])))
    reward_mae = float(np.mean(np.abs(reward_pred - test_y[:, vector_dim])))
    risk_mae = float(np.mean(np.abs(risk_pred - test_y[:, vector_dim + 1])))
    done_mae = float(np.mean(np.abs(done_pred - test_y[:, vector_dim + 2])))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in test_records:
        grouped[record["choice_group"]].append(record)

    preference_total = 0
    preference_correct = 0
    for _group, candidates in grouped.items():
        if not any(candidate["optimal"] for candidate in candidates) or len(candidates) < 2:
            continue
        candidate_x, _candidate_y = make_arrays(candidates, vectorizer)
        with torch.no_grad():
            raw_scores = model(torch.as_tensor(candidate_x, dtype=torch.float32, device=device))
            rewards = raw_scores[:, vector_dim]
            risks = torch.sigmoid(raw_scores[:, vector_dim + 1])
            dones = torch.sigmoid(raw_scores[:, vector_dim + 2])
            scores = rewards - 0.9 * risks + 0.35 * dones
            chosen = int(torch.argmax(scores).cpu())
        preference_total += 1
        preference_correct += int(candidates[chosen]["optimal"])

    return {
        "device_cuda": float(torch.cuda.is_available()),
        "train_transitions": float(len(train_records)),
        "test_transitions": float(len(test_records)),
        "text_state_mae": text_mae,
        "reward_mae": reward_mae,
        "risk_mae": risk_mae,
        "done_mae": done_mae,
        "preference_accuracy": preference_correct / max(1, preference_total),
        "preference_groups": float(preference_total),
    }


def summarize(records: list[dict[str, Any]], source_rows: int) -> dict[str, Any]:
    action_counts: dict[str, int] = defaultdict(int)
    optimal_count = 0
    done_count = 0
    for record in records:
        action_counts[record["action"]] += 1
        optimal_count += int(record["optimal"])
        done_count += int(record["done"])
    return {
        "source_instances": source_rows,
        "transitions": len(records),
        "choice_groups": len({record["choice_group"] for record in records}),
        "optimal_transitions": optimal_count,
        "terminal_transitions": done_count,
        "action_counts": dict(sorted(action_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/swebench_consequence_lite.jsonl"),
    )
    parser.add_argument("--train-demo", action="store_true")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--vector-dim", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    rows = load_swebench_rows(args.dataset, args.split, args.limit)
    records: list[dict[str, Any]] = []
    for row in rows:
        records.extend(build_instance_transitions(row))

    written = write_jsonl(args.output, records)
    summary = summarize(records, len(rows))

    print("SWE-BENCH CONSEQUENCE DATASET")
    print(f"dataset: {args.dataset}")
    print(f"split: {args.split}")
    print(f"instances: {summary['source_instances']}")
    print(f"transitions: {written}")
    print(f"choice_groups: {summary['choice_groups']}")
    print(f"output: {args.output.resolve()}")
    print("actions:")
    for action, count in summary["action_counts"].items():
        print(f"  {action}: {count}")

    if args.train_demo:
        metrics = train_demo(
            records,
            seed=args.seed,
            epochs=args.epochs,
            vector_dim=args.vector_dim,
        )
        print()
        print("CONSEQUENCE MODEL DEMO")
        for key, value in metrics.items():
            if key.endswith("transitions") or key == "preference_groups":
                print(f"{key}: {int(value)}")
            elif key == "device_cuda":
                print(f"device_cuda: {bool(value)}")
            else:
                print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
