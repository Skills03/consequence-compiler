"""Adapters for learning causal programs from existing JSONL trajectories."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .core import CausalProcessMachine


@dataclass(frozen=True)
class IngestionReport:
    path: str
    rows_read: int
    rows_ingested: int
    rows_skipped: int
    actions: int
    outcomes: int


def infer_outcome(row: dict[str, Any]) -> str:
    """Create a reusable consequence symbol when a trajectory lacks one."""

    explicit = row.get("outcome")
    if explicit:
        return str(explicit)

    action = str(row.get("action", "")).lower()
    reward = float(row.get("reward", 0.0) or 0.0)
    risk = float(row.get("risk", 0.0) or 0.0)
    done = bool(row.get("done", False))
    returncode = row.get("returncode")

    if done and reward > 0.0:
        return "goal_reached"
    if "test" in action and returncode is not None:
        return "tests_passed" if int(returncode) == 0 else "tests_failed"
    if returncode is not None:
        return "tool_succeeded" if int(returncode) == 0 else "tool_failed"
    if reward >= 0.5:
        return "progress"
    if risk >= 0.5 or reward <= -0.5:
        return "harmful"
    before = str(row.get("observation", "")).strip()
    after = str(row.get("next_observation", "")).strip()
    if before == after:
        return "no_change"
    return "state_changed"


def ingest_jsonl(
    machine: CausalProcessMachine,
    path: str | Path,
    *,
    limit: int | None = None,
    rebuild: bool = True,
) -> IngestionReport:
    source = Path(path)
    rows_read = 0
    ingested = 0
    skipped = 0
    seen_actions: set[str] = set()
    seen_outcomes: set[str] = set()

    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and rows_read >= limit:
                break
            rows_read += 1
            try:
                row = json.loads(line)
                before = str(row["observation"])
                after = str(row["next_observation"])
                action = str(row["action"])
            except (json.JSONDecodeError, KeyError, TypeError):
                skipped += 1
                continue
            outcome = infer_outcome(row)
            machine.observe_text(
                before,
                action,
                outcome,
                after,
                float(row.get("reward", 0.0) or 0.0),
                float(row.get("risk", 0.0) or 0.0),
                bool(row.get("done", False)),
            )
            ingested += 1
            seen_actions.add(action)
            seen_outcomes.add(outcome)

    if rebuild and ingested:
        machine.rebuild_theory()
    return IngestionReport(
        path=str(source),
        rows_read=rows_read,
        rows_ingested=ingested,
        rows_skipped=skipped,
        actions=len(seen_actions),
        outcomes=len(seen_outcomes),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Induce executable causal programs from a trajectory JSONL file."
    )
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--memory",
        type=Path,
        default=Path("data/imported_causal_memory.json"),
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    machine = CausalProcessMachine(rebuild_interval=100_000, seed=args.seed)
    report = ingest_jsonl(machine, args.trajectory, limit=args.limit)
    machine.save(args.memory, include_evidence=False)
    print("Trajectory causal induction")
    print(f"  rows: {report.rows_ingested}/{report.rows_read}")
    print(f"  actions: {report.actions}")
    print(f"  outcomes: {report.outcomes}")
    print(f"  candidate programs: {sum(map(len, machine.programs.values()))}")
    print(f"  reliable programs: {len(machine.reliable_programs())}")
    print(f"  consolidated programs: {len(machine.consolidated_programs())}")
    print(f"  memory: {args.memory}")


if __name__ == "__main__":
    main()
