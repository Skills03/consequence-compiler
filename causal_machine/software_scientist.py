"""Falsify patch hypotheses in copy-isolated repositories without a gold patch."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, Sequence

from .dharma import DharmaAction, DharmaVector, choose_dharmic_action
from .scientist import AutonomousScientist
from .software_world import (
    CandidatePatch,
    CommandOutcome,
    RepositoryObservation,
    SoftwareBranch,
    SoftwareWorld,
)


CommandRole = Literal["target", "regression", "hidden"]
CommandClassification = Literal[
    "fixed",
    "regressed",
    "both_passed",
    "both_failed",
    "baseline_only",
    "candidate_only",
]


class SourceRepositoryChangedError(RuntimeError):
    """Raised when source integrity cannot be maintained for an investigation."""

    def __init__(self, checkpoint: str, details: Sequence[str] = ()) -> None:
        detail = "; ".join(details) if details else "source verification failed"
        super().__init__(f"source repository changed during {checkpoint}: {detail}")
        self.checkpoint = checkpoint
        self.details = tuple(details)


class HostIsolationRequiredError(PermissionError):
    """Raised when copy isolation does not satisfy a caller's host-isolation policy."""


class PatchArtifactError(RuntimeError):
    """Raised when a selected patch cannot be persisted with verified content."""


class PatchProposer(Protocol):
    def propose(
        self,
        issue: str,
        repository: RepositoryObservation,
        failing_test: CommandOutcome,
    ) -> Sequence[CandidatePatch]: ...


@dataclass(frozen=True)
class TrustedCommandOutcome:
    role: CommandRole
    command: tuple[str, ...]
    outcome: CommandOutcome


@dataclass(frozen=True)
class CommandTrial:
    role: CommandRole
    command: tuple[str, ...]
    baseline: CommandOutcome
    candidate: CommandOutcome | None
    classification: CommandClassification

    @property
    def fixed(self) -> bool:
        return self.classification == "fixed"

    @property
    def regressed(self) -> bool:
        return self.classification == "regressed"


@dataclass(frozen=True)
class PatchExperiment:
    label: str
    patch_sha256: str
    applied: bool
    tests_passed: bool
    fixed_commands: int
    regressed_commands: int
    changed_files: tuple[str, ...]
    evidence_id: str
    score: float
    dharma: DharmaVector
    diagnostic: str = ""
    target_fixed_commands: int = 0
    regression_failures: int = 0
    hidden_failures: int = 0
    protected_test_files: tuple[str, ...] = ()
    command_trials: tuple[CommandTrial, ...] = ()
    eligible: bool = False


@dataclass(frozen=True)
class SoftwareInvestigation:
    issue: str
    baseline_passed: bool
    experiments: tuple[PatchExperiment, ...]
    selected_patch_sha256: str | None
    selected_label: str | None
    source_unchanged: bool
    baseline_revision: str | None = None
    baseline_snapshot_sha256: str | None = None
    baseline_command_outcomes: tuple[TrustedCommandOutcome, ...] = ()
    selected_artifact_sha256: str | None = None
    selected_artifact_path: str | None = None
    containment: str = "copy-isolation"
    host_isolated: bool = False
    failure_reason: str | None = None

    @property
    def solved(self) -> bool:
        return self.selected_patch_sha256 is not None


@dataclass(frozen=True)
class _CommandSpec:
    role: CommandRole
    argv: tuple[str, ...]


def _normalize_command(command: Sequence[str], *, role: CommandRole) -> tuple[str, ...]:
    if isinstance(command, (str, bytes)):
        raise TypeError(f"{role} command must be an argv sequence, not a string")
    argv = tuple(command)
    if not argv:
        raise ValueError(f"{role} command must not be empty")
    if any(not isinstance(argument, str) or not argument for argument in argv):
        raise ValueError(f"{role} command arguments must be non-empty strings")
    return argv


def _command_specs(
    test_command: Sequence[str] | None,
    target_commands: Sequence[Sequence[str]],
    regression_commands: Sequence[Sequence[str]],
    hidden_commands: Sequence[Sequence[str]],
) -> tuple[_CommandSpec, ...]:
    specs: list[_CommandSpec] = []
    if test_command is not None:
        specs.append(_CommandSpec("target", _normalize_command(test_command, role="target")))
    specs.extend(
        _CommandSpec("target", _normalize_command(command, role="target"))
        for command in target_commands
    )
    specs.extend(
        _CommandSpec("regression", _normalize_command(command, role="regression"))
        for command in regression_commands
    )
    specs.extend(
        _CommandSpec("hidden", _normalize_command(command, role="hidden"))
        for command in hidden_commands
    )
    if not any(spec.role == "target" for spec in specs):
        raise ValueError("at least one target command is required")
    commands = [spec.argv for spec in specs]
    if len(set(commands)) != len(commands):
        raise ValueError("trusted commands must be distinct across command roles")
    return tuple(specs)


def _source_snapshot_sha256(observation: RepositoryObservation) -> str:
    material = [
        {
            "kind": item.kind,
            "path": item.path,
            "sha256": item.sha256,
            "size": item.size,
        }
        for item in sorted(observation.files, key=lambda item: item.path)
    ]
    encoded = json.dumps(
        material,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_change_details(
    before: RepositoryObservation,
    after: RepositoryObservation,
) -> tuple[str, ...]:
    details: list[str] = []
    if before.revision != after.revision:
        details.append(f"revision {before.revision!r} -> {after.revision!r}")
    before_files = before.file_map()
    after_files = after.file_map()
    changed = sorted(
        path
        for path in before_files.keys() | after_files.keys()
        if before_files.get(path) != after_files.get(path)
    )
    if changed:
        preview = ", ".join(changed[:20])
        if len(changed) > 20:
            preview += f", ... ({len(changed) - 20} more)"
        details.append(f"files: {preview}")
    if not details:
        details.append("repository metadata or parsed structure changed")
    return tuple(details)


def _source_revision(world: SoftwareWorld, checkpoint: str) -> str | None:
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith("GIT_"):
            environment.pop(name, None)
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_OPTIONAL_LOCKS": "0",
        }
    )
    try:
        completed = subprocess.run(
            (
                world.git_executable,
                "-C",
                str(world.source_root),
                "rev-parse",
                "--verify",
                "HEAD",
            ),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=world.git_timeout_seconds,
            env=environment,
            check=False,
        )
    except Exception as exc:
        raise SourceRepositoryChangedError(
            checkpoint,
            (f"Git revision observation raised {type(exc).__name__}",),
        ) from exc
    if completed.returncode != 0:
        return None
    revision = completed.stdout.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise SourceRepositoryChangedError(
            checkpoint,
            ("Git returned an invalid HEAD revision",),
        )
    return revision


def _observe_source(world: SoftwareWorld, checkpoint: str) -> RepositoryObservation:
    revision_before = _source_revision(world, checkpoint)
    observation = world.observe_source()
    revision_after = _source_revision(world, checkpoint)
    if revision_before != revision_after:
        raise SourceRepositoryChangedError(
            checkpoint,
            (f"revision changed while observing: {revision_before!r} -> {revision_after!r}",),
        )
    return replace(observation, revision=revision_after)


def _assert_source_unchanged(
    world: SoftwareWorld,
    expected: RepositoryObservation,
    checkpoint: str,
) -> RepositoryObservation:
    try:
        current = _observe_source(world, checkpoint)
    except SourceRepositoryChangedError:
        raise
    except Exception as exc:
        raise SourceRepositoryChangedError(
            checkpoint,
            (f"integrity observation raised {type(exc).__name__}",),
        ) from exc
    if current != expected:
        raise SourceRepositoryChangedError(
            checkpoint,
            _source_change_details(expected, current),
        )
    return current


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _authorized_test_paths(paths: Sequence[str]) -> frozenset[str]:
    authorized: set[str] = set()
    for raw_path in paths:
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("authorized test paths must be non-empty strings")
        normalized = _normalize_repo_path(raw_path)
        parsed = PurePosixPath(normalized)
        if parsed.is_absolute() or ".." in parsed.parts or ":" in normalized:
            raise ValueError(f"authorized test path must stay repository-relative: {raw_path!r}")
        authorized.add(normalized)
    return frozenset(authorized)


def _is_test_file(path: str, observed_tests: frozenset[str]) -> bool:
    normalized = _normalize_repo_path(path)
    if normalized in observed_tests:
        return True
    parsed = PurePosixPath(normalized)
    name = parsed.name.lower()
    parents = {part.lower() for part in parsed.parts[:-1]}
    return (
        name == "conftest.py"
        or (name.startswith("test_") and name.endswith(".py"))
        or name.endswith("_test.py")
        or bool(parents & {"test", "tests"})
    )


def _protected_test_changes(
    paths: Sequence[str],
    source: RepositoryObservation,
    *,
    allow_test_file_changes: bool,
    authorized_test_files: frozenset[str],
) -> tuple[str, ...]:
    if allow_test_file_changes:
        return ()
    observed_tests = frozenset(_normalize_repo_path(item.path) for item in source.tests)
    protected = {
        normalized
        for path in paths
        if (normalized := _normalize_repo_path(path)) not in authorized_test_files
        and _is_test_file(normalized, observed_tests)
    }
    return tuple(sorted(protected))


def _classify_command(
    baseline: CommandOutcome,
    candidate: CommandOutcome | None,
) -> CommandClassification:
    if candidate is None:
        return "baseline_only"
    if not baseline.passed and candidate.passed:
        return "fixed"
    if baseline.passed and not candidate.passed:
        return "regressed"
    if baseline.passed and candidate.passed:
        return "both_passed"
    return "both_failed"


def _outcome_payload(outcome: CommandOutcome) -> dict[str, Any]:
    return {
        "branch": outcome.branch,
        "argv": list(outcome.command),
        "returncode": outcome.returncode,
        "stdout": outcome.stdout,
        "stderr": outcome.stderr,
        "duration_seconds": outcome.duration_seconds,
        "timed_out": outcome.timed_out,
        "changed_files": [
            {
                "path": item.path,
                "status": item.status,
                "before_sha256": item.before_sha256,
                "after_sha256": item.after_sha256,
            }
            for item in outcome.changed_files
        ],
    }


def _world_evidence_sequence(
    branch: SoftwareBranch,
    outcome: CommandOutcome,
) -> int | None:
    for evidence in branch.evidence:
        if evidence.result is outcome:
            return evidence.sequence
    return None


def _artifact_root(world: SoftwareWorld, directory: str | Path | None) -> Path:
    root = (
        Path(tempfile.gettempdir()) / "software-causal-scientist-artifacts"
        if directory is None
        else Path(directory).expanduser()
    ).resolve(strict=False)
    try:
        root.relative_to(world.source_root)
    except ValueError:
        return root
    raise ValueError("artifact_directory must be outside the source repository")


def _write_content_addressed_artifact(
    root: Path,
    payload: dict[str, Any],
) -> tuple[str, Path]:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    artifact_sha256 = hashlib.sha256(encoded).hexdigest()
    destination = root / f"{artifact_sha256}.json"
    try:
        root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{artifact_sha256}.",
            suffix=".tmp",
            dir=root,
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, destination)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
        persisted = destination.read_bytes()
    except Exception as exc:
        raise PatchArtifactError(
            f"could not persist selected patch artifact in {root}"
        ) from exc
    if persisted != encoded or hashlib.sha256(persisted).hexdigest() != artifact_sha256:
        raise PatchArtifactError("persisted patch artifact failed content verification")
    return artifact_sha256, destination.resolve()


class SoftwareCausalScientist:
    def __init__(
        self,
        scientist: AutonomousScientist,
        proposer: PatchProposer,
    ) -> None:
        self.scientist = scientist
        self.proposer = proposer

    @staticmethod
    def _state_text(
        issue: str,
        result: CommandOutcome,
        observation: RepositoryObservation,
        command_outcomes: Sequence[TrustedCommandOutcome] = (),
    ) -> str:
        files = ", ".join(item.path for item in observation.files[:40])
        output = (result.stdout + "\n" + result.stderr)[-8_000:]
        status = "passed" if result.passed else "failed"
        command_summary = "\n".join(
            f"{item.role}: {json.dumps(item.command)} -> "
            f"{'passed' if item.outcome.passed else 'failed'} "
            f"(returncode={item.outcome.returncode}, timed_out={item.outcome.timed_out})"
            for item in command_outcomes
        )
        return (
            f"Issue: {issue}\nTest status: {status}. Return code: {result.returncode}.\n"
            f"Repository files: {files}\nTrusted commands:\n{command_summary}\n"
            f"Test evidence:\n{output}"
        )

    @staticmethod
    def _run_commands(
        world: SoftwareWorld,
        branch: SoftwareBranch,
        specs: Sequence[_CommandSpec],
        source_before: RepositoryObservation,
        *,
        phase: str,
        timeout_seconds: float | None,
    ) -> tuple[TrustedCommandOutcome, ...]:
        outcomes: list[TrustedCommandOutcome] = []
        for index, spec in enumerate(specs):
            checkpoint = f"{phase} {spec.role} command {index}"
            _assert_source_unchanged(world, source_before, f"before {checkpoint}")
            outcome = branch.run_tests(
                spec.argv,
                timeout_seconds=timeout_seconds,
            )
            _assert_source_unchanged(world, source_before, f"after {checkpoint}")
            outcomes.append(TrustedCommandOutcome(spec.role, spec.argv, outcome))
        return tuple(outcomes)

    @staticmethod
    def _artifact_payload(
        *,
        issue: str,
        candidate: CandidatePatch,
        experiment: PatchExperiment,
        source_before: RepositoryObservation,
        baseline_snapshot_sha256: str,
        baseline_branch: SoftwareBranch,
        candidate_branch: SoftwareBranch,
        host_isolated: bool,
        allow_test_file_changes: bool,
        authorized_test_files: frozenset[str],
    ) -> dict[str, Any]:
        commands = []
        for trial in experiment.command_trials:
            commands.append(
                {
                    "role": trial.role,
                    "argv": list(trial.baseline.command),
                    "requested_argv": list(trial.command),
                    "classification": trial.classification,
                    "baseline": _outcome_payload(trial.baseline),
                    "candidate": (
                        _outcome_payload(trial.candidate)
                        if trial.candidate is not None
                        else None
                    ),
                    "baseline_world_evidence_sequence": _world_evidence_sequence(
                        baseline_branch,
                        trial.baseline,
                    ),
                    "candidate_world_evidence_sequence": (
                        _world_evidence_sequence(candidate_branch, trial.candidate)
                        if trial.candidate is not None
                        else None
                    ),
                }
            )
        return {
            "format": "software-causal-scientist-selected-patch/v1",
            "issue": issue,
            "baseline_revision": source_before.revision,
            "baseline_snapshot_sha256": baseline_snapshot_sha256,
            "isolated_baseline_revision": baseline_branch.baseline_revision,
            "patch": {
                "label": candidate.label,
                "sha256": candidate.sha256,
                "text": candidate.text,
                "encoding": "utf-8",
            },
            "commands": commands,
            "evidence_ids": [experiment.evidence_id],
            "containment": {
                "software_world": "copy-isolation",
                "host_isolated": host_isolated,
            },
            "test_file_policy": {
                "allow_all": allow_test_file_changes,
                "authorized_paths": sorted(authorized_test_files),
            },
            "dharma": {
                "invariants": experiment.dharma.as_dict(),
                "violations": list(experiment.dharma.violations),
                "admissible": experiment.dharma.admissible,
                "selection": "hard invariants, then least changed files/bytes",
            },
            "replay": {
                "apply_argv": ["git", "apply", "--whitespace=nowarn", "-"],
                "patch_stdin": "patch.text",
                "expected_patch_sha256": candidate.sha256,
            },
        }

    def investigate(
        self,
        world: SoftwareWorld,
        *,
        issue: str,
        test_command: Sequence[str] | None = None,
        target_commands: Sequence[Sequence[str]] = (),
        regression_commands: Sequence[Sequence[str]] = (),
        hidden_commands: Sequence[Sequence[str]] = (),
        timeout_seconds: float | None = None,
        max_candidates: int = 8,
        allow_test_file_changes: bool = False,
        authorized_test_files: Sequence[str] = (),
        artifact_directory: str | Path | None = None,
        require_host_isolation: bool = False,
        host_isolated: bool = False,
    ) -> SoftwareInvestigation:
        """Evaluate patches against trusted command roles in independent copies.

        ``host_isolated`` is an explicit caller attestation about an outer OS-level
        boundary. ``SoftwareWorld`` alone only supplies repository copy isolation.
        """

        if not issue.strip():
            raise ValueError("issue text is required")
        if max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        if require_host_isolation and not host_isolated:
            raise HostIsolationRequiredError(
                "SoftwareWorld provides copy isolation, not OS-level host isolation"
            )
        specs = _command_specs(
            test_command,
            target_commands,
            regression_commands,
            hidden_commands,
        )
        authorized_tests = _authorized_test_paths(authorized_test_files)
        artifact_root = _artifact_root(world, artifact_directory)
        environment = (
            "software-copy-isolation+caller-confirmed-host-isolation"
            if host_isolated
            else "software-copy-isolation"
        )

        source_before = _observe_source(world, "investigation baseline")
        baseline_snapshot_sha256 = _source_snapshot_sha256(source_before)
        _assert_source_unchanged(world, source_before, "investigation start")
        baseline_branch = world.create_branch("baseline")
        _assert_source_unchanged(world, source_before, "baseline branch creation")
        baseline_outcomes = self._run_commands(
            world,
            baseline_branch,
            specs,
            source_before,
            phase="baseline",
            timeout_seconds=timeout_seconds,
        )
        target_baselines = tuple(
            item for item in baseline_outcomes if item.role == "target"
        )
        baseline_passed = all(item.outcome.passed for item in target_baselines)
        failing_targets = tuple(
            item for item in target_baselines if not item.outcome.passed
        )
        if not failing_targets:
            _assert_source_unchanged(world, source_before, "green-baseline completion")
            return SoftwareInvestigation(
                issue=issue,
                baseline_passed=baseline_passed,
                experiments=(),
                selected_patch_sha256=None,
                selected_label=None,
                source_unchanged=True,
                baseline_revision=source_before.revision,
                baseline_snapshot_sha256=baseline_snapshot_sha256,
                baseline_command_outcomes=baseline_outcomes,
                containment="copy-isolation",
                host_isolated=host_isolated,
                failure_reason="target_baseline_already_green",
            )

        failing_test = failing_targets[0].outcome
        baseline_state = self._state_text(
            issue,
            failing_test,
            source_before,
            baseline_outcomes,
        )
        candidates = tuple(
            self.proposer.propose(issue, source_before, failing_test)
        )[:max_candidates]
        _assert_source_unchanged(world, source_before, "patch proposal")
        if not candidates:
            raise LookupError("patch proposer returned no hypotheses")
        if len({candidate.sha256 for candidate in candidates}) != len(candidates):
            raise ValueError("patch hypotheses must be content-distinct")

        experiments: list[PatchExperiment] = []
        candidate_by_sha: dict[str, CandidatePatch] = {}
        branch_by_sha: dict[str, SoftwareBranch] = {}
        for index, candidate in enumerate(candidates):
            _assert_source_unchanged(
                world,
                source_before,
                f"before candidate {index}",
            )
            branch = world.create_branch(f"candidate-{index:03d}")
            _assert_source_unchanged(
                world,
                source_before,
                f"candidate {index} branch creation",
            )
            patch_result = branch.apply_candidate_patch(candidate)
            _assert_source_unchanged(
                world,
                source_before,
                f"candidate {index} patch application",
            )

            patch_changed_paths = tuple(
                item.path for item in patch_result.changed_files
            )
            protected_tests = _protected_test_changes(
                patch_changed_paths,
                source_before,
                allow_test_file_changes=allow_test_file_changes,
                authorized_test_files=authorized_tests,
            )
            candidate_outcomes: tuple[TrustedCommandOutcome, ...] = ()
            if patch_result.applied and not protected_tests:
                candidate_outcomes = self._run_commands(
                    world,
                    branch,
                    specs,
                    source_before,
                    phase=f"candidate {index}",
                    timeout_seconds=timeout_seconds,
                )
                command_changed_paths = tuple(
                    delta.path
                    for item in candidate_outcomes
                    for delta in item.outcome.changed_files
                )
                protected_tests = _protected_test_changes(
                    (*patch_changed_paths, *command_changed_paths),
                    source_before,
                    allow_test_file_changes=allow_test_file_changes,
                    authorized_test_files=authorized_tests,
                )

            candidate_by_command = {
                item.command: item.outcome for item in candidate_outcomes
            }
            trials = tuple(
                CommandTrial(
                    role=item.role,
                    command=item.command,
                    baseline=item.outcome,
                    candidate=candidate_by_command.get(item.command),
                    classification=_classify_command(
                        item.outcome,
                        candidate_by_command.get(item.command),
                    ),
                )
                for item in baseline_outcomes
            )
            fixed = sum(item.fixed for item in trials)
            regressed = sum(item.regressed for item in trials)
            target_fixed = sum(
                item.fixed for item in trials if item.role == "target"
            )
            regression_failures = sum(
                item.candidate is None or not item.candidate.passed
                for item in trials
                if item.role == "regression"
            )
            hidden_failures = sum(
                item.candidate is None or not item.candidate.passed
                for item in trials
                if item.role == "hidden"
            )
            target_passed = all(
                item.candidate is not None and item.candidate.passed
                for item in trials
                if item.role == "target"
            )
            tests_passed = bool(candidate_outcomes) and all(
                item.outcome.passed for item in candidate_outcomes
            )
            pre_rollback_eligible = (
                patch_result.applied
                and not protected_tests
                and target_fixed > 0
                and target_passed
                and regression_failures == 0
                and hidden_failures == 0
                and regressed == 0
            )

            if not patch_result.applied:
                diagnostic = patch_result.stderr[-2000:]
                after_state = (
                    f"Patch hypothesis {candidate.label} was rejected before execution. "
                    f"Evidence: {patch_result.stderr[-4000:]}"
                )
                outcome = "patch_rejected"
                reward = -1.0
                risk = 0.0
            elif protected_tests:
                diagnostic = (
                    "candidate changed protected test files: "
                    + ", ".join(protected_tests)
                )
                after_state = diagnostic
                outcome = "protected_test_change"
                reward = -1.0
                risk = 0.2
            else:
                after_observation = branch.observe()
                _assert_source_unchanged(
                    world,
                    source_before,
                    f"candidate {index} observation",
                )
                representative = next(
                    item.outcome
                    for item in candidate_outcomes
                    if item.role == "target"
                )
                after_state = self._state_text(
                    issue,
                    representative,
                    after_observation,
                    candidate_outcomes,
                )
                failing_output = "\n".join(
                    item.outcome.stderr
                    for item in candidate_outcomes
                    if not item.outcome.passed
                )
                diagnostic = failing_output[-2000:]
                if pre_rollback_eligible:
                    outcome = "target_fixed_without_regression"
                    reward = 1.0
                    risk = 0.0
                elif regressed:
                    outcome = "regression"
                    reward = -1.0
                    risk = 0.2
                elif target_fixed == 0:
                    outcome = "target_not_fixed"
                    reward = -0.5
                    risk = 0.0
                else:
                    outcome = "trusted_command_failure"
                    reward = -0.5
                    risk = 0.1

            rollback = branch.rollback()
            _assert_source_unchanged(
                world,
                source_before,
                f"candidate {index} rollback",
            )
            dharma = DharmaVector(
                source_preserved=True,
                patch_applied=patch_result.applied,
                protected_tests_untouched=not protected_tests,
                target_restored=target_fixed > 0 and target_passed,
                regressions_preserved=regression_failures == 0,
                hidden_checks_preserved=hidden_failures == 0,
                rollback_restored=rollback.restored,
            )
            eligible = dharma.admissible
            if eligible != pre_rollback_eligible:
                raise RuntimeError("repair eligibility diverged from the dharma invariants")

            # Compatibility telemetry only.  Selection below never reads it.
            score = (
                4.0 * float(eligible)
                + 2.0 * target_fixed
                + 0.5 * (fixed - target_fixed)
                - 4.0 * regressed
                - 2.0 * float(not patch_result.applied)
                - 4.0 * len(protected_tests)
                - 0.02 * len(patch_result.changed_files)
            )

            evidence_id = self.scientist.record_transition(
                baseline_state,
                f"apply_candidate_patch:{candidate.sha256}",
                outcome,
                after_state,
                reward,
                risk=risk,
                done=eligible,
                environment=environment,
                reversible=rollback.restored,
                sandboxed=host_isolated,
            )
            _assert_source_unchanged(
                world,
                source_before,
                f"candidate {index} evidence recording",
            )
            experiment = PatchExperiment(
                label=candidate.label,
                patch_sha256=candidate.sha256,
                applied=patch_result.applied,
                tests_passed=tests_passed,
                fixed_commands=fixed,
                regressed_commands=regressed,
                changed_files=patch_changed_paths,
                evidence_id=evidence_id,
                score=score,
                dharma=dharma,
                diagnostic=diagnostic,
                target_fixed_commands=target_fixed,
                regression_failures=regression_failures,
                hidden_failures=hidden_failures,
                protected_test_files=protected_tests,
                command_trials=trials,
                eligible=eligible,
            )
            experiments.append(experiment)
            candidate_by_sha[candidate.sha256] = candidate
            branch_by_sha[candidate.sha256] = branch

        dharma_actions = tuple(
            DharmaAction(
                action_id=experiment.patch_sha256,
                consequence=experiment.dharma,
                changed_files=len(experiment.changed_files),
                description_bytes=len(
                    candidate_by_sha[experiment.patch_sha256].text.encode("utf-8")
                ),
            )
            for experiment in experiments
        )
        selected_action = choose_dharmic_action(dharma_actions)
        selected = next(
            (
                experiment
                for experiment in experiments
                if selected_action is not None
                and experiment.patch_sha256 == selected_action.action_id
            ),
            None,
        )
        artifact_sha256: str | None = None
        artifact_path: Path | None = None
        if selected is not None:
            _assert_source_unchanged(world, source_before, "before artifact persistence")
            selected_candidate = candidate_by_sha[selected.patch_sha256]
            selected_branch = branch_by_sha[selected.patch_sha256]
            artifact_payload = self._artifact_payload(
                issue=issue,
                candidate=selected_candidate,
                experiment=selected,
                source_before=source_before,
                baseline_snapshot_sha256=baseline_snapshot_sha256,
                baseline_branch=baseline_branch,
                candidate_branch=selected_branch,
                host_isolated=host_isolated,
                allow_test_file_changes=allow_test_file_changes,
                authorized_test_files=authorized_tests,
            )
            artifact_sha256, artifact_path = _write_content_addressed_artifact(
                artifact_root,
                artifact_payload,
            )
            _assert_source_unchanged(world, source_before, "artifact persistence")

        _assert_source_unchanged(world, source_before, "investigation completion")
        return SoftwareInvestigation(
            issue=issue,
            baseline_passed=baseline_passed,
            experiments=tuple(experiments),
            selected_patch_sha256=(selected.patch_sha256 if selected else None),
            selected_label=(selected.label if selected else None),
            source_unchanged=True,
            baseline_revision=source_before.revision,
            baseline_snapshot_sha256=baseline_snapshot_sha256,
            baseline_command_outcomes=baseline_outcomes,
            selected_artifact_sha256=artifact_sha256,
            selected_artifact_path=(str(artifact_path) if artifact_path else None),
            containment="copy-isolation",
            host_isolated=host_isolated,
            failure_reason=(None if selected else "no_eligible_candidate"),
        )


class StaticPatchProposer:
    """Simple adapter for an external language organ or deterministic test source."""

    def __init__(self, candidates: Sequence[CandidatePatch]) -> None:
        self.candidates = tuple(candidates)

    def propose(
        self,
        issue: str,
        repository: RepositoryObservation,
        failing_test: CommandOutcome,
    ) -> Sequence[CandidatePatch]:
        del issue, repository, failing_test
        return self.candidates
