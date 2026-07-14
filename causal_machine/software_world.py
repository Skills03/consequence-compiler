"""A contained causal laboratory for experiments on real software repositories.

The laboratory copies a repository into independent temporary sandboxes.  Each
sandbox has its own Git baseline, so candidate patches and test side effects can
be observed and rolled back without writing to the source repository.

This module deliberately does not provide a general-purpose command runner.
Test commands must be supplied up front and are authorized by exact argv match.
Candidate patches are passed to ``git apply`` on stdin; they are never placed in
a shell command.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import tokenize
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, Literal, Sequence


DEFAULT_EXCLUDED_DIRECTORIES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "node_modules",
        "venv",
    }
)

_BLOCKED_COMMANDS = frozenset(
    {
        "bash",
        "cmd",
        "cmd.exe",
        "dash",
        "fish",
        "ksh",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "sh",
        "zsh",
    }
)
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
_PATCH_MODE_RE = re.compile(r"^(?:new|old) mode (?:120000|160000)$", re.MULTILINE)
_PATCH_INDEX_MODE_RE = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+ (?:120000|160000)$", re.MULTILINE)


class SoftwareWorldError(RuntimeError):
    """Base error for laboratory failures."""


class SecurityViolation(ValueError):
    """Raised when an operation crosses a laboratory security boundary."""


class PathContainmentError(SecurityViolation):
    """Raised when a path is absolute, traverses upward, or escapes by symlink."""


class CommandNotAllowedError(SecurityViolation):
    """Raised when a test command is not an exact allowlist entry."""


class UnsafePatchError(SecurityViolation):
    """Raised before Git sees a patch with unsafe or uninspectable paths."""


class SandboxClosedError(SoftwareWorldError):
    """Raised when an intervention targets a closed sandbox."""


class ObservationLimitError(SoftwareWorldError):
    """Raised when repository inventory exceeds configured safety limits."""


@dataclass(frozen=True)
class FileObservation:
    path: str
    kind: Literal["file", "symlink"]
    size: int
    sha256: str


@dataclass(frozen=True)
class PythonSymbol:
    path: str
    qualified_name: str
    name: str
    kind: Literal["class", "function", "async_function", "method", "async_method"]
    line: int
    end_line: int


@dataclass(frozen=True)
class PythonImport:
    path: str
    module: str
    name: str | None
    alias: str | None
    level: int
    line: int


@dataclass(frozen=True)
class TestObservation:
    path: str
    qualified_name: str
    framework: Literal["pytest", "unittest"]
    line: int


@dataclass(frozen=True)
class PythonParseIssue:
    path: str
    message: str
    line: int | None


@dataclass(frozen=True)
class FileDelta:
    path: str
    status: Literal["added", "deleted", "modified"]
    before_sha256: str | None
    after_sha256: str | None


@dataclass(frozen=True)
class CommandOutcome:
    branch: str
    command: tuple[str, ...]
    returncode: int | None
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    changed_files: tuple[FileDelta, ...]

    @property
    def passed(self) -> bool:
        return not self.timed_out and self.returncode == 0

    @property
    def combined_output(self) -> str:
        return self.stdout + self.stderr


@dataclass(frozen=True)
class RepositoryObservation:
    root: str
    revision: str | None
    files: tuple[FileObservation, ...]
    python_symbols: tuple[PythonSymbol, ...]
    python_imports: tuple[PythonImport, ...]
    tests: tuple[TestObservation, ...]
    parse_issues: tuple[PythonParseIssue, ...]
    command_outcomes: tuple[CommandOutcome, ...] = ()

    def file_map(self) -> dict[str, FileObservation]:
        return {item.path: item for item in self.files}


@dataclass(frozen=True)
class ReadOutcome:
    branch: str
    path: str
    content: str
    size: int
    sha256: str
    truncated: bool
    binary: bool


@dataclass(frozen=True)
class SearchMatch:
    path: str
    line: int
    column: int
    text: str


@dataclass(frozen=True)
class SearchOutcome:
    branch: str
    query: str
    path: str
    matches: tuple[SearchMatch, ...]
    truncated: bool
    skipped_binary_files: int


@dataclass(frozen=True)
class CandidatePatch:
    text: str
    label: str = "candidate"

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("candidate patch text must be a string")
        if "\x00" in self.text:
            raise UnsafePatchError("candidate patch contains a NUL byte")
        if not self.text.strip():
            raise UnsafePatchError("candidate patch is empty")
        if not self.label or len(self.label) > 100 or "\x00" in self.label:
            raise ValueError("candidate patch label must contain 1-100 safe characters")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PatchOutcome:
    branch: str
    label: str
    patch_sha256: str
    paths: tuple[str, ...]
    applied: bool
    stdout: str
    stderr: str
    duration_seconds: float
    changed_files: tuple[FileDelta, ...]


@dataclass(frozen=True)
class RollbackOutcome:
    branch: str
    restored: bool
    changed_before: tuple[FileDelta, ...]
    changed_after: tuple[FileDelta, ...]


@dataclass(frozen=True)
class EvidenceRecord:
    sequence: int
    branch: str
    intervention: Literal["observe", "read", "search", "test", "apply_patch", "rollback"]
    success: bool
    result: object


@dataclass(frozen=True)
class CommandDelta:
    command: tuple[str, ...]
    baseline: CommandOutcome | None
    candidate: CommandOutcome | None
    classification: Literal[
        "fixed",
        "regressed",
        "both_passed",
        "both_failed",
        "baseline_only",
        "candidate_only",
    ]


@dataclass(frozen=True)
class BranchComparison:
    baseline_branch: str
    candidate_branch: str
    file_deltas: tuple[FileDelta, ...]
    command_deltas: tuple[CommandDelta, ...]
    baseline_evidence: tuple[EvidenceRecord, ...]
    candidate_evidence: tuple[EvidenceRecord, ...]

    @property
    def fixes(self) -> tuple[CommandDelta, ...]:
        return tuple(item for item in self.command_deltas if item.classification == "fixed")

    @property
    def regressions(self) -> tuple[CommandDelta, ...]:
        return tuple(item for item in self.command_deltas if item.classification == "regressed")

    @property
    def candidate_improved(self) -> bool:
        return bool(self.fixes) and not self.regressions


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _relative_parts(path: str | os.PathLike[str], *, allow_root: bool = False) -> tuple[str, ...]:
    raw = os.fspath(path)
    if not isinstance(raw, str):
        raise TypeError("paths must be text")
    if "\x00" in raw:
        raise PathContainmentError("path contains a NUL byte")
    if PurePosixPath(raw.replace("\\", "/")).is_absolute() or PureWindowsPath(raw).is_absolute():
        raise PathContainmentError(f"absolute paths are forbidden: {raw!r}")
    if PureWindowsPath(raw).drive:
        raise PathContainmentError(f"drive-qualified paths are forbidden: {raw!r}")

    normalized = raw.replace("\\", "/")
    if allow_root and normalized in {"", "."}:
        return ()
    parts = normalized.split("/")
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise PathContainmentError(f"path traversal or ambiguous path is forbidden: {raw!r}")
    for part in parts:
        if part.casefold() == ".git":
            raise PathContainmentError("Git metadata is outside the experiment surface")
        if ":" in part or part.endswith((" ", ".")):
            raise PathContainmentError(f"non-portable path component is forbidden: {part!r}")
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise PathContainmentError(f"reserved path component is forbidden: {part!r}")
    return tuple(parts)


def _contained_path(
    root: Path,
    relative_path: str | os.PathLike[str],
    *,
    must_exist: bool,
    allow_directory: bool = False,
    allow_root: bool = False,
) -> Path:
    parts = _relative_parts(relative_path, allow_root=allow_root)
    candidate = root.joinpath(*parts)
    try:
        resolved = candidate.resolve(strict=must_exist)
    except (OSError, RuntimeError) as exc:
        raise PathContainmentError(f"cannot resolve contained path: {relative_path!r}") from exc
    if not _is_within(resolved, root):
        raise PathContainmentError(f"path escapes sandbox: {relative_path!r}")
    if must_exist and not allow_directory and resolved.is_dir():
        raise PathContainmentError(f"expected a file, got a directory: {relative_path!r}")
    return candidate


def _relative_name(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    attributes = getattr(info, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and attributes & reparse_flag)


def _validate_symlink(path: Path, root: Path) -> None:
    target = os.readlink(path)
    if Path(target).is_absolute() or PureWindowsPath(target).is_absolute() or PureWindowsPath(target).drive:
        raise PathContainmentError(f"absolute symlink target is forbidden: {_relative_name(path, root)}")
    resolved = (path.parent / target).resolve(strict=False)
    if not _is_within(resolved, root):
        raise PathContainmentError(f"symlink escapes repository: {_relative_name(path, root)}")


def _repository_paths(
    root: Path,
    *,
    excluded_directories: frozenset[str],
    max_files: int,
) -> list[Path]:
    paths: list[Path] = []
    for current, directory_names, file_names in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        kept_directories: list[str] = []
        for name in sorted(directory_names):
            path = current_path / name
            if name in excluded_directories:
                continue
            if path.is_symlink():
                _validate_symlink(path, root)
                paths.append(path)
            elif _is_reparse_point(path):
                raise PathContainmentError(f"unsupported reparse point: {_relative_name(path, root)}")
            else:
                kept_directories.append(name)
        directory_names[:] = kept_directories

        for name in sorted(file_names):
            path = current_path / name
            if name == ".git":
                continue
            if path.is_symlink():
                _validate_symlink(path, root)
            elif _is_reparse_point(path):
                raise PathContainmentError(f"unsupported reparse point: {_relative_name(path, root)}")
            elif not path.is_file():
                raise PathContainmentError(f"special filesystem entry is forbidden: {_relative_name(path, root)}")
            paths.append(path)

        if len(paths) > max_files:
            raise ObservationLimitError(f"repository contains more than {max_files} observable files")
    paths.sort(key=lambda item: _relative_name(item, root))
    return paths


class _PythonInventory(ast.NodeVisitor):
    def __init__(self, path: str) -> None:
        self.path = path
        self.symbols: list[PythonSymbol] = []
        self.imports: list[PythonImport] = []
        self.tests: list[TestObservation] = []
        self._scope: list[tuple[str, bool]] = []

    def _qualified_name(self, name: str) -> str:
        return ".".join([*(scope_name for scope_name, _ in self._scope), name])

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualified_name = self._qualified_name(node.name)
        self.symbols.append(
            PythonSymbol(
                path=self.path,
                qualified_name=qualified_name,
                name=node.name,
                kind="class",
                line=node.lineno,
                end_line=node.end_lineno or node.lineno,
            )
        )
        is_unittest = any(self._base_name(base).endswith("TestCase") for base in node.bases)
        self._scope.append((node.name, is_unittest))
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, is_async=True)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, *, is_async: bool) -> None:
        inside_class = bool(self._scope and self._scope[-1][1]) or any(
            isinstance(parent, ast.ClassDef) for parent in ()
        )
        # A scope entry with either unittest flag can still be a class.  Nested
        # functions are classified as functions; class methods are identified
        # from the nearest scope name by checking the AST parent in traversal.
        nearest_is_class = bool(self._scope) and not self._scope[-1][0].startswith("<function:")
        is_method = nearest_is_class
        if is_async:
            kind: Literal["function", "async_function", "method", "async_method"] = (
                "async_method" if is_method else "async_function"
            )
        else:
            kind = "method" if is_method else "function"
        qualified_name = self._qualified_name(node.name)
        self.symbols.append(
            PythonSymbol(
                path=self.path,
                qualified_name=qualified_name,
                name=node.name,
                kind=kind,
                line=node.lineno,
                end_line=node.end_lineno or node.lineno,
            )
        )
        if node.name.startswith("test_"):
            framework: Literal["pytest", "unittest"] = "unittest" if inside_class else "pytest"
            self.tests.append(
                TestObservation(
                    path=self.path,
                    qualified_name=qualified_name,
                    framework=framework,
                    line=node.lineno,
                )
            )
        self._scope.append((f"<function:{node.name}>", False))
        self.generic_visit(node)
        self._scope.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(
                PythonImport(
                    path=self.path,
                    module=alias.name,
                    name=None,
                    alias=alias.asname,
                    level=0,
                    line=node.lineno,
                )
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.imports.append(
                PythonImport(
                    path=self.path,
                    module=node.module or "",
                    name=alias.name,
                    alias=alias.asname,
                    level=node.level,
                    line=node.lineno,
                )
            )

    @staticmethod
    def _base_name(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            prefix = _PythonInventory._base_name(node.value)
            return f"{prefix}.{node.attr}" if prefix else node.attr
        return ""


def observe_repository(
    root: str | os.PathLike[str],
    *,
    revision: str | None = None,
    command_outcomes: Sequence[CommandOutcome] = (),
    excluded_directories: Iterable[str] = DEFAULT_EXCLUDED_DIRECTORIES,
    max_files: int = 20_000,
    max_python_bytes: int = 2 * 1024 * 1024,
) -> RepositoryObservation:
    """Build a deterministic file, Python, import, and test inventory."""

    root_path = Path(root).expanduser().resolve(strict=True)
    if not root_path.is_dir():
        raise ValueError(f"repository root is not a directory: {root_path}")
    if max_files <= 0 or max_python_bytes <= 0:
        raise ValueError("observation limits must be positive")
    excluded = frozenset(excluded_directories)
    paths = _repository_paths(root_path, excluded_directories=excluded, max_files=max_files)

    files: list[FileObservation] = []
    symbols: list[PythonSymbol] = []
    imports: list[PythonImport] = []
    tests: list[TestObservation] = []
    parse_issues: list[PythonParseIssue] = []
    for path in paths:
        relative = _relative_name(path, root_path)
        if path.is_symlink():
            target = os.readlink(path).encode("utf-8", errors="surrogateescape")
            files.append(
                FileObservation(
                    path=relative,
                    kind="symlink",
                    size=len(target),
                    sha256=hashlib.sha256(target).hexdigest(),
                )
            )
            resolved = path.resolve(strict=True)
            if not resolved.is_file():
                continue
            content_path = resolved
            content_size = resolved.stat().st_size
        else:
            content_path = path
            content_size = path.stat().st_size
            files.append(
                FileObservation(
                    path=relative,
                    kind="file",
                    size=content_size,
                    sha256=_sha256_file(path),
                )
            )

        if path.suffix != ".py" or content_size > max_python_bytes:
            continue
        try:
            with tokenize.open(content_path) as handle:
                source = handle.read()
            tree = ast.parse(source, filename=relative)
        except (OSError, SyntaxError, UnicodeError) as exc:
            parse_issues.append(
                PythonParseIssue(
                    path=relative,
                    message=str(exc),
                    line=getattr(exc, "lineno", None),
                )
            )
            continue
        inventory = _PythonInventory(relative)
        inventory.visit(tree)
        symbols.extend(inventory.symbols)
        imports.extend(inventory.imports)
        tests.extend(inventory.tests)

    return RepositoryObservation(
        root=str(root_path),
        revision=revision,
        files=tuple(files),
        python_symbols=tuple(sorted(symbols, key=lambda item: (item.path, item.line, item.qualified_name))),
        python_imports=tuple(sorted(imports, key=lambda item: (item.path, item.line, item.module, item.name or ""))),
        tests=tuple(sorted(tests, key=lambda item: (item.path, item.line, item.qualified_name))),
        parse_issues=tuple(sorted(parse_issues, key=lambda item: (item.path, item.line or 0))),
        command_outcomes=tuple(command_outcomes),
    )


def _snapshot_delta(before: RepositoryObservation, after: RepositoryObservation) -> tuple[FileDelta, ...]:
    before_files = before.file_map()
    after_files = after.file_map()
    deltas: list[FileDelta] = []
    for path in sorted(before_files.keys() | after_files.keys()):
        old = before_files.get(path)
        new = after_files.get(path)
        if old is None and new is not None:
            deltas.append(FileDelta(path, "added", None, new.sha256))
        elif old is not None and new is None:
            deltas.append(FileDelta(path, "deleted", old.sha256, None))
        elif old is not None and new is not None and (old.sha256, old.kind) != (new.sha256, new.kind):
            deltas.append(FileDelta(path, "modified", old.sha256, new.sha256))
    return tuple(deltas)


def _resolve_executable(executable: str, source_root: Path) -> str:
    candidate = Path(executable)
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=True)
    else:
        found = shutil.which(executable)
        if found is None:
            raise ValueError(f"command executable was not found: {executable!r}")
        resolved = Path(found).resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"command executable is not a file: {resolved}")
    if _is_within(resolved, source_root):
        raise SecurityViolation("allowed executables may not come from the source repository")
    if resolved.name.casefold() in _BLOCKED_COMMANDS:
        raise SecurityViolation(f"shell interpreters cannot be test commands: {resolved.name}")
    return str(resolved)


def _normalize_command(command: Sequence[str], source_root: Path) -> tuple[str, ...]:
    if isinstance(command, (str, bytes)) or not command:
        raise TypeError("commands must be non-empty argv sequences, not shell strings")
    argv: list[str] = []
    for item in command:
        if not isinstance(item, str):
            raise TypeError("every command argument must be text")
        if "\x00" in item or "\r" in item or "\n" in item:
            raise SecurityViolation("command arguments may not contain control characters")
        argv.append(item)
    argv[0] = _resolve_executable(argv[0], source_root)
    for argument in argv[1:]:
        path_candidate = argument.split("=", 1)[-1]
        normalized = path_candidate.replace("\\", "/")
        if ".." in normalized.split("/"):
            raise SecurityViolation(f"command argument contains path traversal: {argument!r}")
        if PurePosixPath(normalized).is_absolute() or PureWindowsPath(path_candidate).is_absolute():
            raise SecurityViolation(f"absolute command arguments are forbidden: {argument!r}")
    executable_name = Path(argv[0]).name.casefold()
    if executable_name.startswith(("python", "pypy")) and "-c" in argv[1:]:
        raise SecurityViolation("inline Python commands are not test-runner commands")
    return tuple(argv)


class CommandAllowlist:
    """An exact-argv allowlist for test execution."""

    def __init__(self, commands: Iterable[Sequence[str]], *, source_root: Path) -> None:
        self._source_root = source_root
        self._commands = tuple(dict.fromkeys(_normalize_command(command, source_root) for command in commands))

    @property
    def commands(self) -> tuple[tuple[str, ...], ...]:
        return self._commands

    def authorize(self, command: Sequence[str] | None) -> tuple[str, ...]:
        if command is None:
            if len(self._commands) != 1:
                raise CommandNotAllowedError(
                    "omit the command only when exactly one test command is allowlisted"
                )
            return self._commands[0]
        normalized = _normalize_command(command, self._source_root)
        if normalized not in self._commands:
            raise CommandNotAllowedError(f"test command is not allowlisted: {normalized!r}")
        return normalized


def _patch_header_path(raw: str) -> str:
    value = raw.strip()
    if value.startswith('"'):
        try:
            tokens = shlex.split(value, posix=True)
        except ValueError as exc:
            raise UnsafePatchError("malformed quoted patch path") from exc
        if not tokens:
            raise UnsafePatchError("empty quoted patch path")
        return tokens[0]
    return value.split("\t", 1)[0]


def _strip_patch_prefix(path: str) -> str | None:
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _validate_patch_paths(text: str, root: Path, *, max_patch_bytes: int) -> tuple[str, ...]:
    encoded_size = len(text.encode("utf-8"))
    if encoded_size > max_patch_bytes:
        raise UnsafePatchError(f"candidate patch exceeds {max_patch_bytes} bytes")
    if "GIT binary patch" in text or "Binary files " in text:
        raise UnsafePatchError("binary patches are not accepted")
    if _PATCH_MODE_RE.search(text) or _PATCH_INDEX_MODE_RE.search(text):
        raise UnsafePatchError("symlink and submodule patches are not accepted")

    raw_paths: list[str] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("diff --git "):
            try:
                tokens = shlex.split(line[len("diff --git ") :], posix=True)
            except ValueError as exc:
                raise UnsafePatchError("malformed diff --git path") from exc
            if len(tokens) != 2:
                raise UnsafePatchError("diff --git paths with spaces must be quoted")
            raw_paths.extend(tokens)
        elif line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            raw_paths.append(line.split(" ", 2)[2])
        elif line.startswith("--- ") and index + 1 < len(lines) and lines[index + 1].startswith("+++ "):
            raw_paths.append(_patch_header_path(line[4:]))
            raw_paths.append(_patch_header_path(lines[index + 1][4:]))

    safe_paths: set[str] = set()
    for raw_path in raw_paths:
        stripped = _strip_patch_prefix(raw_path)
        if stripped is None:
            continue
        parts = _relative_parts(stripped)
        candidate = _contained_path(root, stripped, must_exist=False, allow_directory=True)
        cursor = root
        for part in parts:
            cursor = cursor / part
            if cursor.is_symlink() or _is_reparse_point(cursor):
                raise UnsafePatchError(f"patch path crosses a link: {stripped!r}")
            if not cursor.exists():
                break
        if not _is_within(candidate.resolve(strict=False), root):
            raise UnsafePatchError(f"patch path escapes sandbox: {stripped!r}")
        safe_paths.add("/".join(parts))
    if not safe_paths:
        raise UnsafePatchError("candidate patch contains no inspectable file paths")
    return tuple(sorted(safe_paths))


def _minimal_environment(home: Path) -> dict[str, str]:
    allowed_keys = {
        "APPDATA",
        "COMSPEC",
        "LANG",
        "LC_ALL",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
    }
    environment = {key: value for key, value in os.environ.items() if key.upper() in allowed_keys}
    environment.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "HOME": str(home),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "USERPROFILE": str(home),
        }
    )
    return environment


def _copy_repository(
    source: Path,
    destination: Path,
    *,
    excluded_directories: frozenset[str],
    max_files: int,
) -> None:
    _repository_paths(source, excluded_directories=excluded_directories, max_files=max_files)

    def ignored(_directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name in excluded_directories or name == ".git"}

    shutil.copytree(source, destination, symlinks=True, ignore=ignored)


def _terminate_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            shell=False,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.kill()
    except OSError:
        pass


class SoftwareBranch:
    """One reversible, isolated experimental branch."""

    def __init__(self, world: SoftwareWorld, name: str) -> None:
        self._world = world
        self.name = name
        self._lock = threading.RLock()
        self._closed = False
        self._evidence: list[EvidenceRecord] = []
        self._command_outcomes: list[CommandOutcome] = []
        self._patch_active = False
        self._temporary = tempfile.TemporaryDirectory(prefix=f"software-world-{name}-")
        self._temporary_root = Path(self._temporary.name).resolve()
        if _is_within(self._temporary_root, world.source_root):
            self._temporary.cleanup()
            raise SoftwareWorldError("temporary sandbox unexpectedly falls inside source repository")
        self.root = self._temporary_root / "repository"
        self._home = self._temporary_root / "home"
        self._hooks = self._temporary_root / "empty-hooks"
        self._home.mkdir()
        self._hooks.mkdir()
        self._empty_git_config = self._home / "gitconfig"
        self._empty_git_config.touch()
        try:
            _copy_repository(
                world.source_root,
                self.root,
                excluded_directories=world.excluded_directories,
                max_files=world.max_files,
            )
            self._initialize_git_baseline()
            self._baseline_observation = observe_repository(
                self.root,
                revision=self._baseline_revision,
                excluded_directories=world.excluded_directories,
                max_files=world.max_files,
                max_python_bytes=world.max_python_bytes,
            )
        except BaseException:
            self._temporary.cleanup()
            self._closed = True
            raise

    @property
    def evidence(self) -> tuple[EvidenceRecord, ...]:
        return tuple(self._evidence)

    @property
    def command_outcomes(self) -> tuple[CommandOutcome, ...]:
        return tuple(self._command_outcomes)

    @property
    def baseline_revision(self) -> str:
        return self._baseline_revision

    @property
    def closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise SandboxClosedError(f"sandbox branch is closed: {self.name}")

    def _git_environment(self) -> dict[str, str]:
        environment = _minimal_environment(self._home)
        environment["GIT_CONFIG_GLOBAL"] = str(self._empty_git_config)
        return environment

    def _run_git(
        self,
        arguments: Sequence[str],
        *,
        input_text: str | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        command = [
            self._world.git_executable,
            "-c",
            f"core.hooksPath={self._hooks}",
            *arguments,
        ]
        completed_bytes = subprocess.run(
            command,
            cwd=self.root,
            input=None if input_text is None else input_text.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self._world.git_timeout_seconds,
            check=False,
            shell=False,
            env=self._git_environment(),
        )
        completed = subprocess.CompletedProcess(
            args=completed_bytes.args,
            returncode=completed_bytes.returncode,
            stdout=completed_bytes.stdout.decode("utf-8", errors="replace"),
            stderr=completed_bytes.stderr.decode("utf-8", errors="replace"),
        )
        if check and completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "unknown Git failure"
            raise SoftwareWorldError(f"isolated Git operation failed: {message}")
        return completed

    def _initialize_git_baseline(self) -> None:
        self._run_git(("init", "--quiet"))
        self._run_git(("config", "core.autocrlf", "false"))
        self._run_git(("config", "core.filemode", "false"))
        self._run_git(("add", "--force", "--all", "--", "."))
        self._run_git(
            (
                "-c",
                "user.name=Software World",
                "-c",
                "user.email=software-world.invalid",
                "-c",
                "commit.gpgSign=false",
                "commit",
                "--quiet",
                "--allow-empty",
                "-m",
                "software-world baseline",
            )
        )
        revision = self._run_git(("rev-parse", "HEAD")).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
            raise SoftwareWorldError("isolated Git repository returned an invalid baseline revision")
        self._baseline_revision = revision

    def _record(
        self,
        intervention: Literal["observe", "read", "search", "test", "apply_patch", "rollback"],
        success: bool,
        result: object,
    ) -> None:
        self._evidence.append(
            EvidenceRecord(
                sequence=len(self._evidence) + 1,
                branch=self.name,
                intervention=intervention,
                success=success,
                result=result,
            )
        )

    def _current_observation(self) -> RepositoryObservation:
        return observe_repository(
            self.root,
            revision=self._baseline_revision,
            command_outcomes=self._command_outcomes,
            excluded_directories=self._world.excluded_directories,
            max_files=self._world.max_files,
            max_python_bytes=self._world.max_python_bytes,
        )

    def _changes_from_baseline(self) -> tuple[FileDelta, ...]:
        return _snapshot_delta(self._baseline_observation, self._current_observation())

    def observe(self) -> RepositoryObservation:
        with self._lock:
            self._ensure_open()
            result = self._current_observation()
            self._record("observe", True, result)
            return result

    observe_repository = observe

    def read_file(self, path: str | os.PathLike[str], *, max_bytes: int = 256 * 1024) -> ReadOutcome:
        with self._lock:
            self._ensure_open()
            if max_bytes <= 0 or max_bytes > self._world.max_read_bytes:
                raise ValueError(f"max_bytes must be between 1 and {self._world.max_read_bytes}")
            contained = _contained_path(self.root, path, must_exist=True)
            data = contained.read_bytes()
            truncated = len(data) > max_bytes
            visible = data[:max_bytes]
            binary = b"\x00" in visible
            result = ReadOutcome(
                branch=self.name,
                path=_relative_name(contained, self.root),
                content=visible.decode("utf-8", errors="replace"),
                size=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                truncated=truncated,
                binary=binary,
            )
            self._record("read", True, result)
            return result

    read = read_file

    def search(
        self,
        query: str,
        *,
        path: str | os.PathLike[str] = ".",
        suffixes: Iterable[str] | None = None,
        case_sensitive: bool = True,
        max_matches: int = 500,
    ) -> SearchOutcome:
        with self._lock:
            self._ensure_open()
            if not query or "\x00" in query or len(query) > 2_000:
                raise ValueError("search query must contain 1-2000 non-NUL characters")
            if max_matches <= 0 or max_matches > self._world.max_search_matches:
                raise ValueError(
                    f"max_matches must be between 1 and {self._world.max_search_matches}"
                )
            start = _contained_path(
                self.root,
                path,
                must_exist=True,
                allow_directory=True,
                allow_root=True,
            )
            wanted_suffixes = None if suffixes is None else frozenset(suffixes)
            if wanted_suffixes is not None and any(not item.startswith(".") for item in wanted_suffixes):
                raise ValueError("search suffixes must include their leading dot")
            if start.is_dir():
                candidates = _repository_paths(
                    start.resolve(),
                    excluded_directories=self._world.excluded_directories,
                    max_files=self._world.max_files,
                )
            else:
                candidates = [start]

            needle = query if case_sensitive else query.casefold()
            matches: list[SearchMatch] = []
            skipped_binary = 0
            truncated = False
            for candidate in candidates:
                if candidate.is_dir() or (wanted_suffixes is not None and candidate.suffix not in wanted_suffixes):
                    continue
                if candidate.stat().st_size > self._world.max_search_file_bytes:
                    continue
                data = candidate.read_bytes()
                if b"\x00" in data:
                    skipped_binary += 1
                    continue
                text = data.decode("utf-8", errors="replace")
                for line_number, line in enumerate(text.splitlines(), start=1):
                    haystack = line if case_sensitive else line.casefold()
                    column = haystack.find(needle)
                    if column < 0:
                        continue
                    matches.append(
                        SearchMatch(
                            path=_relative_name(candidate.resolve(), self.root),
                            line=line_number,
                            column=column + 1,
                            text=line,
                        )
                    )
                    if len(matches) >= max_matches:
                        truncated = True
                        break
                if truncated:
                    break
            result = SearchOutcome(
                branch=self.name,
                query=query,
                path="/".join(_relative_parts(path, allow_root=True)) or ".",
                matches=tuple(matches),
                truncated=truncated,
                skipped_binary_files=skipped_binary,
            )
            self._record("search", True, result)
            return result

    def run_tests(
        self,
        command: Sequence[str] | None = None,
        *,
        cwd: str | os.PathLike[str] = ".",
        timeout_seconds: float | None = None,
    ) -> CommandOutcome:
        with self._lock:
            self._ensure_open()
            authorized = self._world.command_allowlist.authorize(command)
            working_directory = _contained_path(
                self.root,
                cwd,
                must_exist=True,
                allow_directory=True,
                allow_root=True,
            )
            if not working_directory.is_dir():
                raise PathContainmentError(f"test cwd is not a directory: {cwd!r}")
            timeout = self._world.max_command_seconds if timeout_seconds is None else timeout_seconds
            if timeout <= 0 or timeout > self._world.max_command_seconds:
                raise ValueError(
                    f"timeout_seconds must be between 0 and {self._world.max_command_seconds}"
                )

            environment = _minimal_environment(self._home)
            environment["GIT_CONFIG_GLOBAL"] = str(self._empty_git_config)
            temporary = self._temporary_root / "command-tmp"
            temporary.mkdir(exist_ok=True)
            environment.update({"TEMP": str(temporary), "TMP": str(temporary), "TMPDIR": str(temporary)})
            creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            started = time.monotonic()
            process = subprocess.Popen(
                authorized,
                cwd=working_directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                env=environment,
                start_new_session=os.name != "nt",
                creationflags=creation_flags,
            )
            timed_out = False
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process(process)
                stdout, stderr = process.communicate()
            duration = time.monotonic() - started
            stdout = self._world._truncate_output(stdout)
            stderr = self._world._truncate_output(stderr)
            result = CommandOutcome(
                branch=self.name,
                command=authorized,
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration,
                timed_out=timed_out,
                changed_files=self._changes_from_baseline(),
            )
            self._command_outcomes.append(result)
            self._record("test", result.passed, result)
            return result

    run_test = run_tests

    def apply_candidate_patch(self, patch: CandidatePatch | str) -> PatchOutcome:
        with self._lock:
            self._ensure_open()
            candidate = patch if isinstance(patch, CandidatePatch) else CandidatePatch(patch)
            if self._patch_active:
                raise SoftwareWorldError("rollback the active candidate patch before applying another")
            if self._changes_from_baseline():
                raise SoftwareWorldError("candidate patches require a clean sandbox baseline")
            paths = _validate_patch_paths(
                candidate.text,
                self.root,
                max_patch_bytes=self._world.max_patch_bytes,
            )
            started = time.monotonic()
            checked = self._run_git(
                ("apply", "--check", "--whitespace=nowarn", "-"),
                input_text=candidate.text,
                check=False,
            )
            if checked.returncode != 0:
                result = PatchOutcome(
                    branch=self.name,
                    label=candidate.label,
                    patch_sha256=candidate.sha256,
                    paths=paths,
                    applied=False,
                    stdout=checked.stdout,
                    stderr=checked.stderr,
                    duration_seconds=time.monotonic() - started,
                    changed_files=(),
                )
                self._record("apply_patch", False, result)
                return result
            applied = self._run_git(
                ("apply", "--whitespace=nowarn", "-"),
                input_text=candidate.text,
                check=False,
            )
            changes = self._changes_from_baseline()
            if applied.returncode != 0:
                self._restore_baseline()
                changes = ()
            else:
                unexpected = {item.path for item in changes} - set(paths)
                if unexpected:
                    self._restore_baseline()
                    raise UnsafePatchError(
                        f"candidate patch changed paths absent from its headers: {sorted(unexpected)!r}"
                    )
                self._patch_active = True
            result = PatchOutcome(
                branch=self.name,
                label=candidate.label,
                patch_sha256=candidate.sha256,
                paths=paths,
                applied=applied.returncode == 0,
                stdout=applied.stdout,
                stderr=applied.stderr,
                duration_seconds=time.monotonic() - started,
                changed_files=changes,
            )
            self._record("apply_patch", result.applied, result)
            return result

    apply_patch = apply_candidate_patch

    def _restore_baseline(self) -> None:
        self._run_git(("reset", "--hard", "--quiet", self._baseline_revision))
        self._run_git(("clean", "-f", "-d", "-x", "--quiet"))

    def rollback(self) -> RollbackOutcome:
        with self._lock:
            self._ensure_open()
            changed_before = self._changes_from_baseline()
            self._restore_baseline()
            self._patch_active = False
            changed_after = self._changes_from_baseline()
            result = RollbackOutcome(
                branch=self.name,
                restored=not changed_after,
                changed_before=changed_before,
                changed_after=changed_after,
            )
            self._record("rollback", result.restored, result)
            if not result.restored:
                raise SoftwareWorldError("isolated Git rollback did not restore the baseline")
            return result

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._temporary.cleanup()

    def __enter__(self) -> SoftwareBranch:
        self._ensure_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()


class SoftwareWorld:
    """Factory and comparator for isolated real-software experiments."""

    def __init__(
        self,
        source_root: str | os.PathLike[str],
        *,
        allowed_commands: Iterable[Sequence[str]] = (),
        excluded_directories: Iterable[str] = DEFAULT_EXCLUDED_DIRECTORIES,
        max_files: int = 20_000,
        max_python_bytes: int = 2 * 1024 * 1024,
        max_read_bytes: int = 2 * 1024 * 1024,
        max_search_file_bytes: int = 2 * 1024 * 1024,
        max_search_matches: int = 2_000,
        max_patch_bytes: int = 2 * 1024 * 1024,
        max_command_seconds: float = 120.0,
        max_output_chars: int = 200_000,
        git_timeout_seconds: float = 60.0,
    ) -> None:
        source = Path(source_root).expanduser().resolve(strict=True)
        if not source.is_dir():
            raise ValueError(f"source repository is not a directory: {source}")
        numeric_limits = {
            "max_files": max_files,
            "max_python_bytes": max_python_bytes,
            "max_read_bytes": max_read_bytes,
            "max_search_file_bytes": max_search_file_bytes,
            "max_search_matches": max_search_matches,
            "max_patch_bytes": max_patch_bytes,
            "max_command_seconds": max_command_seconds,
            "max_output_chars": max_output_chars,
            "git_timeout_seconds": git_timeout_seconds,
        }
        if any(value <= 0 for value in numeric_limits.values()):
            raise ValueError("all safety limits must be positive")
        self.source_root = source
        self.excluded_directories = frozenset(excluded_directories)
        if ".git" not in self.excluded_directories:
            raise ValueError(".git must remain excluded from copied sandboxes")
        self.max_files = max_files
        self.max_python_bytes = max_python_bytes
        self.max_read_bytes = max_read_bytes
        self.max_search_file_bytes = max_search_file_bytes
        self.max_search_matches = max_search_matches
        self.max_patch_bytes = max_patch_bytes
        self.max_command_seconds = float(max_command_seconds)
        self.max_output_chars = max_output_chars
        self.git_timeout_seconds = float(git_timeout_seconds)
        self.git_executable = _resolve_executable("git", source)
        self.command_allowlist = CommandAllowlist(allowed_commands, source_root=source)
        self._branches: dict[str, SoftwareBranch] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._source_observation = observe_repository(
            source,
            excluded_directories=self.excluded_directories,
            max_files=max_files,
            max_python_bytes=max_python_bytes,
        )

    @property
    def source_observation(self) -> RepositoryObservation:
        return self._source_observation

    @property
    def branches(self) -> tuple[SoftwareBranch, ...]:
        return tuple(self._branches.values())

    def _ensure_open(self) -> None:
        if self._closed:
            raise SandboxClosedError("software world is closed")

    def observe_source(self) -> RepositoryObservation:
        self._ensure_open()
        return observe_repository(
            self.source_root,
            excluded_directories=self.excluded_directories,
            max_files=self.max_files,
            max_python_bytes=self.max_python_bytes,
        )

    observe = observe_source

    def create_branch(self, name: str) -> SoftwareBranch:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
            raise ValueError("branch names must contain 1-64 letters, digits, dots, dashes, or underscores")
        with self._lock:
            self._ensure_open()
            if name in self._branches:
                raise ValueError(f"branch name already exists: {name}")
            branch = SoftwareBranch(self, name)
            self._branches[name] = branch
            return branch

    branch = create_branch
    new_branch = create_branch

    def _resolve_branch(self, branch: SoftwareBranch | str) -> SoftwareBranch:
        if isinstance(branch, str):
            try:
                resolved = self._branches[branch]
            except KeyError as exc:
                raise ValueError(f"unknown experiment branch: {branch}") from exc
        else:
            resolved = branch
        if resolved._world is not self:
            raise ValueError("cannot compare a branch owned by another software world")
        resolved._ensure_open()
        return resolved

    def compare(
        self,
        baseline: SoftwareBranch | str,
        candidate: SoftwareBranch | str,
    ) -> BranchComparison:
        with self._lock:
            self._ensure_open()
            baseline_branch = self._resolve_branch(baseline)
            candidate_branch = self._resolve_branch(candidate)
            baseline_observation = baseline_branch._current_observation()
            candidate_observation = candidate_branch._current_observation()
            file_deltas = _snapshot_delta(baseline_observation, candidate_observation)

            baseline_commands = {item.command: item for item in baseline_branch.command_outcomes}
            candidate_commands = {item.command: item for item in candidate_branch.command_outcomes}
            command_deltas: list[CommandDelta] = []
            for command in sorted(baseline_commands.keys() | candidate_commands.keys()):
                old = baseline_commands.get(command)
                new = candidate_commands.get(command)
                if old is None:
                    classification = "candidate_only"
                elif new is None:
                    classification = "baseline_only"
                elif not old.passed and new.passed:
                    classification = "fixed"
                elif old.passed and not new.passed:
                    classification = "regressed"
                elif old.passed and new.passed:
                    classification = "both_passed"
                else:
                    classification = "both_failed"
                command_deltas.append(
                    CommandDelta(
                        command=command,
                        baseline=old,
                        candidate=new,
                        classification=classification,
                    )
                )
            return BranchComparison(
                baseline_branch=baseline_branch.name,
                candidate_branch=candidate_branch.name,
                file_deltas=file_deltas,
                command_deltas=tuple(command_deltas),
                baseline_evidence=baseline_branch.evidence,
                candidate_evidence=candidate_branch.evidence,
            )

    compare_branches = compare

    def _truncate_output(self, output: str) -> str:
        if len(output) <= self.max_output_chars:
            return output
        removed = len(output) - self.max_output_chars
        return output[: self.max_output_chars] + f"\n[software-world truncated {removed} characters]\n"

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for branch in reversed(tuple(self._branches.values())):
                branch.close()
            self._closed = True

    def __enter__(self) -> SoftwareWorld:
        self._ensure_open()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()


__all__ = [
    "BranchComparison",
    "CandidatePatch",
    "CommandAllowlist",
    "CommandDelta",
    "CommandNotAllowedError",
    "CommandOutcome",
    "EvidenceRecord",
    "FileDelta",
    "FileObservation",
    "ObservationLimitError",
    "PatchOutcome",
    "PathContainmentError",
    "PythonImport",
    "PythonParseIssue",
    "PythonSymbol",
    "ReadOutcome",
    "RepositoryObservation",
    "RollbackOutcome",
    "SandboxClosedError",
    "SearchMatch",
    "SearchOutcome",
    "SecurityViolation",
    "SoftwareBranch",
    "SoftwareWorld",
    "SoftwareWorldError",
    "TestObservation",
    "UnsafePatchError",
    "observe_repository",
]
