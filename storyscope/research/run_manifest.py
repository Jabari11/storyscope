"""Reproducible records and preserved snapshots for local research runs."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any
from uuid import uuid4

from storyscope.research.artifacts import REPO_ROOT, fingerprint
from storyscope.research.io import write_json


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=30,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    ).stdout


def git_state(root: Path) -> tuple[dict, bytes]:
    """Read Git state only; binary patches include staged and unstaged changes."""
    root = Path(root).resolve()
    try:
        revision = _git(root, "rev-parse", "HEAD").decode().strip()
        status = _git(root, "status", "--porcelain=v1", "--untracked-files=all", "-z")
        patch = _git(root, "diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD", "--")
        untracked = []
        for raw in _git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0"):
            if not raw:
                continue
            name = os.fsdecode(raw)
            path = root / name
            # Do not follow an untracked symlink outside the workspace.
            if path.is_symlink() or not path.is_file():
                untracked.append({"path": name, "status": "not_regular_file"})
            else:
                untracked.append({"path": name, **{key: value for key, value in fingerprint(path).items()
                                                    if key != "path"}})
        return {
            "status": "available", "revision": revision, "dirty": bool(status),
            "status_porcelain_v1_z": os.fsdecode(status),
            "working_tree_patch_sha256": _sha(patch), "untracked_files": untracked,
        }, patch
    except (OSError, subprocess.SubprocessError) as error:
        # Code snapshots and raw input hashes still permit inspection without Git.
        return {"status": "unavailable", "revision": None, "dirty": None,
                "error": str(error)}, b""


def environment_snapshot() -> dict:
    packages = {}
    for distribution in distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages.setdefault(name.lower().replace("_", "-"), set()).add(distribution.version)
    return {
        "python_version": platform.python_version(), "python_executable": sys.executable,
        "implementation": platform.python_implementation(), "platform": platform.platform(),
        "machine": platform.machine(),
        "installed_distributions": {name: sorted(versions) for name, versions in sorted(packages.items())},
        # Only numerical/runtime controls; credentials and arbitrary environment
        # variables are deliberately excluded.
        "runtime_controls": {key: os.environ[key] for key in (
            "PYTHONHASHSEED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS") if key in os.environ},
    }


def source_snapshot(root: Path) -> dict[str, bytes]:
    """Capture research sources and their local encoder/package dependencies."""
    root = Path(root).resolve()
    paths = {root / "storyscope/__init__.py", root / "requirements.txt",
             root / "requirements-research-windows-py313.txt"}
    for folder in (root / "storyscope/research", root / "storyscope/utils"):
        paths.update(folder.rglob("*.py"))
        paths.update(folder.rglob("*.json"))
    sources = {}
    for path in sorted(paths):
        if path.is_file():
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Source snapshot escapes the repository: {path}")
            sources[path.relative_to(root).as_posix()] = path.read_bytes()
    return sources


@dataclass
class RunContext:
    run_id: str
    started_at: str
    root: Path
    operation: str
    configuration: dict
    invocation: list[str]
    randomness: dict
    git: dict
    patch: bytes
    environment: dict
    sources: dict[str, bytes]


def start_run(operation: str, configuration: dict, *, invocation: list[str] | None = None,
              root: Path = REPO_ROOT, seeds: dict[str, int] | None = None,
              randomness_used: bool = False) -> RunContext:
    """Freeze resolved settings and code before an operation starts."""
    seeds = seeds or {}
    if any(not isinstance(value, int) or isinstance(value, bool) for value in seeds.values()):
        raise ValueError("Random seeds must be named integers")
    if seeds and not randomness_used:
        raise ValueError("Seeds were supplied for an operation declared nonrandom")
    started = _now()
    # JSON round-trip prevents later mutation of the caller's configuration.
    configuration = json.loads(json.dumps(configuration, allow_nan=False))
    root = Path(root).resolve()
    git, patch = git_state(root)
    return RunContext(
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}",
        started, root, operation, configuration, list(invocation or []),
        {"used": randomness_used, "seeds": dict(seeds)}, git, patch,
        environment_snapshot(), source_snapshot(root),
    )


def finish_run(context: RunContext, report: dict, output: Path, *, baseline: dict,
               inputs: dict[str, Path], policy: dict[str, Any], attachments: dict[str, bytes] | None = None) -> dict:
    """Preserve a run, then refresh the requested report and manifest copies.

    Run directories are exclusively created and never reused. Their manifest is
    written last; its presence marks a complete snapshot. A report hash detects
    stale/mixed pairs if refreshing the convenient copies is interrupted.
    """
    output = Path(output).resolve()
    archive = output.parent / "runs" / context.run_id
    archive.mkdir(parents=True, exist_ok=False)
    archived_report = archive / "report.json"
    write_json(archived_report, report)
    attachment_records = {}
    for name, content in (attachments or {}).items():
        destination = archive / "attachments" / name
        if not destination.resolve().is_relative_to((archive / "attachments").resolve()):
            raise ValueError("Attachment path escapes the run directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        attachment_records[name] = {"snapshot": destination.relative_to(archive).as_posix(),
                                    "size_bytes": len(content), "sha256": _sha(content)}
    source_files = {}
    for name, content in context.sources.items():
        destination = archive / "sources" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        source_files[name] = {"snapshot": destination.relative_to(archive).as_posix(),
                              "size_bytes": len(content), "sha256": _sha(content)}
    patch_record = None
    if context.patch:
        patch_path = archive / "working-tree.patch"
        patch_path.write_bytes(context.patch)
        patch_record = {"snapshot": patch_path.name, "sha256": _sha(context.patch),
                        "size_bytes": len(context.patch)}
    final_sources = source_snapshot(context.root)
    changed = sorted(name for name in set(context.sources) | set(final_sources)
                     if context.sources.get(name) != final_sources.get(name))
    artifact_records = {}
    for name, path in inputs.items():
        try:
            artifact_records[name] = {"status": "available", **fingerprint(path)}
        except OSError as error:
            artifact_records[name] = {"status": "unavailable", "path": str(Path(path).resolve()),
                                      "error": str(error)}
    input_changes = []
    # Successful audits already record the exact inputs verified by the loader.
    for name, original in report.get("artifacts", {}).items():
        current = artifact_records.get(name, {})
        if current.get("sha256") != original["sha256"]:
            input_changes.append(name)
    manifest = {
        "schema_version": 1, "run_id": context.run_id, "operation": context.operation,
        "status": "completed" if report.get("compatible") else "failed",
        "started_at_utc": context.started_at, "finished_at_utc": _now(),
        "configuration": context.configuration, "invocation": context.invocation,
        "randomness": context.randomness, "baseline": baseline,
        "analysis_policy": policy, "git": context.git, "environment": context.environment,
        "input_artifacts": artifact_records,
        "execution_sources": {"files": source_files, "changed_during_run": changed},
        "inputs_changed_after_loading": input_changes,
        "reproduction_status": "unstable_inputs_or_sources" if changed or input_changes else "recorded",
        "working_tree_patch": patch_record,
        "attachments": attachment_records,
        "output": {"report": {"snapshot": archived_report.name,
                               **{key: value for key, value in fingerprint(archived_report).items()
                                  if key != "path"}},
                   "requested_report_path": str(output)},
    }
    write_json(archive / "manifest.json", manifest)
    # These two files are convenience copies; the run snapshot remains complete
    # even if either refresh fails. The manifest hash covers the archived report.
    write_json(output, report)
    write_json(output.with_name(f"{output.stem}.manifest.json"), manifest)
    return {"manifest": manifest, "directory": archive, "manifest_path": archive / "manifest.json"}
