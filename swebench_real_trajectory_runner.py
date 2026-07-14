r"""Run real SWE-bench text/action/consequence trajectories.

This is the next step after `swebench_consequence_dataset.py`.

The silver dataset used SWE-bench metadata. This runner interacts with a real
repository checkout:

    clone repo -> checkout base commit -> inspect files -> run tests
    -> apply patch -> run tests -> emit JSONL transitions

Each row is shaped for consequence learning:

    observation + action -> next_observation, reward, risk, done

Docker is not required. Without Docker, tests run in the local Python
environment, so dependency failures are expected and are still useful
consequences. When a SWE-bench Docker environment is available later, this
script can keep the same output schema and swap the command executor.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from swebench_consequence_dataset import (
    DEFAULT_DATASET,
    DEFAULT_SPLIT,
    compact_text,
    diff_stats,
    load_swebench_rows,
    parse_json_list,
    patch_risk,
)


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float


def run_command(
    command: list[str],
    *,
    cwd: Path | None,
    timeout: int,
    env: dict[str, str] | None = None,
) -> CommandResult:
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        return CommandResult(
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_s=time.perf_counter() - start,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            command=command,
            returncode=124,
            stdout=exc.stdout or "",
            stderr=(exc.stderr or "") + f"\nTIMEOUT after {timeout}s",
            duration_s=time.perf_counter() - start,
        )


def command_text(result: CommandResult) -> str:
    return " ".join(result.command)


def tail(text: str, max_chars: int = 2500) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def record_transition(
    row: dict[str, Any],
    *,
    action: str,
    observation: str,
    next_observation: str,
    reward: float,
    risk: float,
    done: bool,
    note: str,
    result: CommandResult | None = None,
    files: list[str] | None = None,
    output_path: Path,
) -> None:
    payload: dict[str, Any] = {
        "instance_id": row.get("instance_id"),
        "repo": row.get("repo"),
        "base_commit": row.get("base_commit"),
        "action": action,
        "observation": observation,
        "next_observation": next_observation,
        "reward": round(float(reward), 4),
        "risk": round(float(risk), 4),
        "done": bool(done),
        "note": note,
        "files": files or [],
        "real_tool_output": result is not None,
    }
    if result is not None:
        payload.update(
            {
                "command": command_text(result),
                "returncode": result.returncode,
                "duration_s": round(result.duration_s, 3),
                "stdout_tail": tail(result.stdout),
                "stderr_tail": tail(result.stderr),
            }
        )
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def find_row(dataset: str, split: str, instance_id: str | None, limit: int) -> list[dict[str, Any]]:
    rows = load_swebench_rows(dataset, split, None if instance_id else limit)
    if instance_id is None:
        return rows[:limit]
    for row in rows:
        if row.get("instance_id") == instance_id:
            return [row]
    raise SystemExit(f"Instance not found in {dataset}/{split}: {instance_id}")


def clone_url(repo: str) -> str:
    return f"https://github.com/{repo}.git"


def instance_dir(root: Path, instance_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", instance_id)
    return root / safe


def prepare_checkout(row: dict[str, Any], repo_dir: Path, *, timeout: int) -> tuple[str, CommandResult]:
    repo = str(row["repo"])
    base_commit = str(row["base_commit"])
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    if not repo_dir.exists():
        clone = run_command(
            [
                "git",
                "clone",
                "--no-tags",
                "--filter=blob:none",
                clone_url(repo),
                str(repo_dir),
            ],
            cwd=None,
            timeout=timeout,
        )
        if clone.returncode != 0:
            return "clone", clone

    fetch = run_command(
        ["git", "fetch", "--no-tags", "origin", base_commit],
        cwd=repo_dir,
        timeout=timeout,
    )
    if fetch.returncode != 0:
        return "fetch", fetch

    checkout = run_command(
        ["git", "checkout", "--force", base_commit],
        cwd=repo_dir,
        timeout=timeout,
    )
    if checkout.returncode != 0:
        return "checkout", checkout

    clean = run_command(["git", "clean", "-fdx"], cwd=repo_dir, timeout=timeout)
    if clean.returncode != 0:
        return "clean", clean

    return "clean", clean


def file_excerpt(path: Path, *, max_chars: int = 3000) -> str:
    if not path.exists():
        return f"[missing] {path.name}"
    if path.is_dir():
        return f"[directory] {path.name}"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"[unreadable] {path}: {exc}"
    return compact_text(text, max_chars=max_chars)


def patch_files(row: dict[str, Any]) -> list[str]:
    return list(diff_stats(row.get("patch", "") or "").files)


def observation_header(row: dict[str, Any], stage: str) -> str:
    return "\n".join(
        [
            f"instance {row.get('instance_id')}",
            f"repo {row.get('repo')}",
            f"base_commit {row.get('base_commit')}",
            f"stage {stage}",
        ]
    )


def issue_observation(row: dict[str, Any]) -> str:
    hints = compact_text(row.get("hints_text", ""), max_chars=800)
    parts = [
        observation_header(row, "issue_read"),
        "problem_statement " + compact_text(row.get("problem_statement", ""), max_chars=2400),
    ]
    if hints:
        parts.append("hints " + hints)
    return "\n".join(parts)


def tests_observation(row: dict[str, Any]) -> str:
    fail_to_pass = parse_json_list(row.get("FAIL_TO_PASS"))
    pass_to_pass = parse_json_list(row.get("PASS_TO_PASS"))
    test_patch = row.get("test_patch", "") or ""
    tstats = diff_stats(test_patch)
    return "\n".join(
        [
            observation_header(row, "tests_inspected"),
            f"fail_to_pass_count {len(fail_to_pass)}",
            "fail_to_pass " + compact_text(" | ".join(fail_to_pass[:10]), max_chars=900),
            f"pass_to_pass_count {len(pass_to_pass)}",
            "pass_to_pass " + compact_text(" | ".join(pass_to_pass[:10]), max_chars=900),
            f"test_patch_files {', '.join(tstats.files[:10])}",
            f"test_patch_added {tstats.added} removed {tstats.removed}",
            "test_patch_excerpt " + compact_text(test_patch, max_chars=1600),
        ]
    )


def patch_file_observation(row: dict[str, Any], repo_dir: Path) -> str:
    files = patch_files(row)
    parts = [
        observation_header(row, "patch_files_inspected"),
        "patch_files " + ", ".join(files),
    ]
    for file_name in files[:8]:
        parts.append(f"file {file_name}\n" + file_excerpt(repo_dir / file_name))
    return "\n".join(parts)


def apply_diff_text(diff_text: str, repo_dir: Path, *, timeout: int) -> CommandResult:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".patch", delete=False) as handle:
        handle.write(diff_text)
        patch_path = Path(handle.name)
    try:
        check = run_command(
            ["git", "apply", "--check", "--whitespace=nowarn", str(patch_path)],
            cwd=repo_dir,
            timeout=timeout,
        )
        if check.returncode != 0:
            return check
        return run_command(
            ["git", "apply", "--whitespace=nowarn", str(patch_path)],
            cwd=repo_dir,
            timeout=timeout,
        )
    finally:
        try:
            patch_path.unlink()
        except OSError:
            pass


def apply_gold_patch(row: dict[str, Any], repo_dir: Path, *, timeout: int) -> CommandResult:
    return apply_diff_text(row.get("patch", "") or "", repo_dir, timeout=timeout)


def apply_test_patch(row: dict[str, Any], repo_dir: Path, *, timeout: int) -> CommandResult:
    return apply_diff_text(row.get("test_patch", "") or "", repo_dir, timeout=timeout)


def django_label(raw: str) -> str:
    match = re.match(r"(.+?) \((.+?)\)", raw)
    if not match:
        return raw
    test_name, class_path = match.groups()
    return f"{class_path}.{test_name}"


def test_command(row: dict[str, Any], *, max_tests: int) -> list[str]:
    tests = parse_json_list(row.get("FAIL_TO_PASS"))[:max_tests]
    repo = str(row.get("repo", ""))
    if repo == "django/django":
        labels = [django_label(test) for test in tests]
        return [sys.executable, "tests/runtests.py", *labels, "--verbosity", "1"]
    if not tests:
        return [sys.executable, "-m", "pytest", "-q"]
    return [sys.executable, "-m", "pytest", "-q", *tests]


def run_target_tests(row: dict[str, Any], repo_dir: Path, *, timeout: int, max_tests: int) -> CommandResult:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir) + os.pathsep + env.get("PYTHONPATH", "")
    return run_command(
        test_command(row, max_tests=max_tests),
        cwd=repo_dir,
        timeout=timeout,
        env=env,
    )


def status_observation(row: dict[str, Any], stage: str, result: CommandResult) -> str:
    return "\n".join(
        [
            observation_header(row, stage),
            f"command {command_text(result)}",
            f"returncode {result.returncode}",
            f"duration_s {result.duration_s:.3f}",
            "stdout_tail " + compact_text(tail(result.stdout, 1800), max_chars=1800),
            "stderr_tail " + compact_text(tail(result.stderr, 1800), max_chars=1800),
        ]
    )


def run_instance(
    row: dict[str, Any],
    *,
    work_root: Path,
    output_path: Path,
    git_timeout: int,
    test_timeout: int,
    patch_timeout: int,
    run_tests: bool,
    apply_tests_patch: bool,
    max_tests: int,
) -> None:
    repo_dir = instance_dir(work_root, str(row["instance_id"]))
    files = patch_files(row)
    risk = patch_risk(diff_stats(row.get("patch", "") or ""), len(parse_json_list(row.get("PASS_TO_PASS"))))
    observation = observation_header(row, "new_instance")

    stage, checkout_result = prepare_checkout(row, repo_dir, timeout=git_timeout)
    checkout_observation = status_observation(row, f"checkout_{stage}", checkout_result)
    record_transition(
        row,
        action="clone_repo_checkout_base",
        observation=observation,
        next_observation=checkout_observation,
        reward=0.10 if checkout_result.returncode == 0 else -1.0,
        risk=0.05 if checkout_result.returncode == 0 else 0.90,
        done=checkout_result.returncode != 0,
        note="Clone/fetch checkout at base commit.",
        result=checkout_result,
        output_path=output_path,
    )
    if checkout_result.returncode != 0:
        return

    observation = checkout_observation
    issue_next = issue_observation(row)
    record_transition(
        row,
        action="read_issue",
        observation=observation,
        next_observation=issue_next,
        reward=0.12,
        risk=0.04,
        done=False,
        note="Read SWE-bench problem statement.",
        output_path=output_path,
    )

    observation = issue_next
    tests_next = tests_observation(row)
    record_transition(
        row,
        action="inspect_target_tests",
        observation=observation,
        next_observation=tests_next,
        reward=0.20,
        risk=0.05,
        done=False,
        note="Inspect FAIL_TO_PASS, PASS_TO_PASS, and test patch metadata.",
        output_path=output_path,
    )

    observation = tests_next
    if run_tests and apply_tests_patch and (row.get("test_patch") or "").strip():
        test_patch_result = apply_test_patch(row, repo_dir, timeout=patch_timeout)
        test_patch_next = status_observation(row, "test_patch_applied", test_patch_result)
        record_transition(
            row,
            action="apply_test_patch",
            observation=observation,
            next_observation=test_patch_next,
            reward=0.18 if test_patch_result.returncode == 0 else -0.75,
            risk=0.05 if test_patch_result.returncode == 0 else 0.75,
            done=test_patch_result.returncode != 0,
            note="Apply SWE-bench test patch so FAIL_TO_PASS tests exist in the checkout.",
            result=test_patch_result,
            files=list(diff_stats(row.get("test_patch", "") or "").files),
            output_path=output_path,
        )
        if test_patch_result.returncode != 0:
            return
        observation = test_patch_next

    files_next = patch_file_observation(row, repo_dir)
    record_transition(
        row,
        action="inspect_patch_files",
        observation=observation,
        next_observation=files_next,
        reward=0.22,
        risk=0.06,
        done=False,
        note="Read real repository files touched by the accepted patch.",
        files=files,
        output_path=output_path,
    )

    observation = files_next
    if run_tests:
        before = run_target_tests(row, repo_dir, timeout=test_timeout, max_tests=max_tests)
        before_next = status_observation(row, "target_tests_before_patch", before)
        record_transition(
            row,
            action="run_target_tests_before_patch",
            observation=observation,
            next_observation=before_next,
            reward=0.10 if before.returncode != 0 else -0.10,
            risk=0.25 if before.returncode != 0 else 0.15,
            done=False,
            note="Run target tests before applying the patch; failures are expected for FAIL_TO_PASS.",
            result=before,
            output_path=output_path,
        )
        observation = before_next

    patch_result = apply_gold_patch(row, repo_dir, timeout=patch_timeout)
    patch_next = status_observation(row, "gold_patch_applied", patch_result)
    record_transition(
        row,
        action="apply_gold_patch",
        observation=observation,
        next_observation=patch_next,
        reward=0.85 if patch_result.returncode == 0 else -0.85,
        risk=risk if patch_result.returncode == 0 else 0.85,
        done=patch_result.returncode != 0,
        note="Apply SWE-bench gold patch to the real checkout.",
        result=patch_result,
        files=files,
        output_path=output_path,
    )
    if patch_result.returncode != 0:
        return

    observation = patch_next
    tests_after_ok = False
    if run_tests:
        after = run_target_tests(row, repo_dir, timeout=test_timeout, max_tests=max_tests)
        tests_after_ok = after.returncode == 0
        after_next = status_observation(row, "target_tests_after_patch", after)
        record_transition(
            row,
            action="run_target_tests_after_patch",
            observation=observation,
            next_observation=after_next,
            reward=1.20 if tests_after_ok else -0.45,
            risk=max(0.02, risk - 0.20) if tests_after_ok else min(0.95, risk + 0.35),
            done=False,
            note="Run target tests after applying the gold patch.",
            result=after,
            output_path=output_path,
        )
        observation = after_next

    submit_next = "\n".join(
        [
            observation_header(row, "submitted"),
            f"resolved {str((not run_tests) or tests_after_ok).lower()}",
            f"tests_executed {str(run_tests).lower()}",
            f"patch_files {', '.join(files)}",
        ]
    )
    record_transition(
        row,
        action="submit_fix",
        observation=observation,
        next_observation=submit_next,
        reward=2.0 if ((not run_tests) or tests_after_ok) else -1.0,
        risk=max(0.02, risk - 0.25) if ((not run_tests) or tests_after_ok) else 0.75,
        done=True,
        note="Submit the patch trajectory outcome.",
        files=files,
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--instance-id")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--work-root", type=Path, default=Path(".swebench_work"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/swebench_real_trajectories.jsonl"),
    )
    parser.add_argument("--run-tests", action="store_true")
    parser.add_argument("--skip-test-patch", action="store_true")
    parser.add_argument("--max-tests", type=int, default=1)
    parser.add_argument("--git-timeout", type=int, default=240)
    parser.add_argument("--test-timeout", type=int, default=120)
    parser.add_argument("--patch-timeout", type=int, default=60)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    output_path = args.output
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")

    work_root = args.work_root
    if not work_root.is_absolute():
        work_root = Path.cwd() / work_root
    if args.fresh and work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    rows = find_row(args.dataset, args.split, args.instance_id, args.limit)
    print("SWE-BENCH REAL TRAJECTORY RUNNER")
    print(f"dataset: {args.dataset}")
    print(f"split: {args.split}")
    print(f"instances: {len(rows)}")
    print(f"run_tests: {args.run_tests}")
    print(f"work_root: {work_root}")
    print(f"output: {output_path}")

    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['instance_id']} {row['repo']}")
        run_instance(
            row,
            work_root=work_root,
            output_path=output_path,
            git_timeout=args.git_timeout,
            test_timeout=args.test_timeout,
            patch_timeout=args.patch_timeout,
            run_tests=args.run_tests,
            apply_tests_patch=not args.skip_test_patch,
            max_tests=args.max_tests,
        )

    with output_path.open("r", encoding="utf-8") as handle:
        transition_count = sum(1 for line in handle if line.strip())
    print(f"transitions_written: {transition_count}")


if __name__ == "__main__":
    main()
