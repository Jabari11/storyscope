"""Identify the pinned upstream release without changing its implementation."""

import hashlib
import json
from pathlib import Path

from storyscope.research.artifacts import ArtifactPaths, REPO_ROOT, fingerprint


PROFILE_PATH = Path(__file__).with_name("baselines") / "released_2026_09.json"
INPUT_BINDINGS = {
    "taxonomy": "data/taxonomy.json",
    "corpus": "data/storyscope_features.parquet",
    "full_model": "data/models/binary_full.json",
    "narrative_model": "data/models/binary_narrative.json",
}


def content_hash(path: Path, mode: str) -> str:
    """Permit platform line endings in text; hash binary artifacts byte for byte."""
    if mode == "raw":
        return fingerprint(path)["sha256"]
    if mode != "lf":
        raise ValueError(f"Unknown baseline hash mode: {mode}")
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_baseline(paths: ArtifactPaths, *, choice: str = "released", root: Path = REPO_ROOT,
                    profile_path: Path = PROFILE_PATH) -> dict:
    """Check upstream files and selected inputs, or explicitly label a custom run.

    A copied input can match the released baseline; its path need not match.
    The baseline profile pins all four model files even though the current audit
    loads only the two binary models. This is identity checking, not validation
    of multiclass inference or of training/test membership.
    """
    if choice not in {"released", "custom"}:
        raise ValueError(f"Unknown baseline choice: {choice}")
    with Path(profile_path).open(encoding="utf-8") as stream:
        profile = json.load(stream)
    if profile.get("schema_version") != 1:
        raise ValueError("Unsupported baseline profile schema")
    result = {
        "id": profile["id"] if choice == "released" else "custom",
        "requested": choice,
        "status": "not_checked" if choice == "custom" else "matched",
        "reference_id": profile["id"],
        "upstream_revision": profile["upstream_revision"],
        "profile": fingerprint(profile_path),
        "checks": [],
    }
    if choice == "custom":
        return result
    root = Path(root).resolve()
    references = profile["reference_files"]
    checks = [("repository", name, root / name) for name in references]
    checks.extend(("selected_input", name, getattr(paths, attribute))
                  for attribute, name in INPUT_BINDINGS.items())
    for scope, name, path in checks:
        if not (root / name).resolve().is_relative_to(root):
            raise ValueError(f"Baseline reference escapes the repository: {name}")
        expected = references[name]
        check = {"scope": scope, "reference": name, "path": str(Path(path).resolve()),
                 "hash_mode": expected["hash_mode"], "expected_sha256": expected["sha256"]}
        try:
            actual = content_hash(path, expected["hash_mode"])
            check.update(actual_sha256=actual, status="matched" if actual == expected["sha256"] else "mismatch")
        except OSError as error:
            check.update(status="unavailable", error=str(error))
        result["checks"].append(check)
    if any(check["status"] != "matched" for check in result["checks"]):
        result["status"] = "mismatch"
    return result
