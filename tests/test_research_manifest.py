"""Baseline identity, Git provenance, and preserved run snapshot contracts."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from storyscope.research.artifacts import ArtifactPaths, fingerprint
from storyscope.research.baseline import content_hash, verify_baseline
from storyscope.research.run_manifest import environment_snapshot, finish_run, git_state, start_run


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        contents = {
            "data/taxonomy.json": b'{"example": true}\n',
            "data/storyscope_features.parquet": b'PAR1\r\n\x00binary',
            "data/models/binary_full.json": b'{"model": "full"}\n',
            "data/models/binary_narrative.json": b'{"model": "narrative"}\n',
            "storyscope/utils/feature_encoder.py": b'baseline = True\n',
        }
        references = {}
        for name, content in contents.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            mode = "raw" if name.endswith(".parquet") else "lf"
            references[name] = {"sha256": content_hash(path, mode), "hash_mode": mode}
        self.profile = self.root / "profile.json"
        self.profile.write_text(json.dumps({"schema_version": 1, "id": "fixture-release",
                                           "upstream_revision": "fixture-revision",
                                           "reference_files": references}), encoding="utf-8")
        self.paths = ArtifactPaths(*(self.root / name for name in list(contents)[:4]))

    def verify(self, paths=None, **kwargs):
        return verify_baseline(paths or self.paths, root=self.root, profile_path=self.profile, **kwargs)

    def test_release_identity_and_text_line_endings(self):
        self.assertEqual(self.verify()["status"], "matched")
        path = self.root / "storyscope/utils/feature_encoder.py"
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        self.assertEqual(self.verify()["status"], "matched")
        # Raw fingerprints still preserve exact on-disk byte identity.
        self.assertNotEqual(content_hash(path, "lf"), fingerprint(path)["sha256"])

    def test_binary_changes_and_missing_files_are_detected(self):
        path = self.paths.corpus
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        self.assertEqual(self.verify()["status"], "mismatch")
        path.unlink()
        checks = self.verify()["checks"]
        self.assertTrue(any(item["status"] == "unavailable" for item in checks))

    def test_selected_inputs_checked_even_if_repository_matches(self):
        copy = self.root / "copy.json"
        copy.write_bytes(self.paths.taxonomy.read_bytes())
        paths = replace(self.paths, taxonomy=copy)
        self.assertEqual(self.verify(paths)["status"], "matched")
        copy.write_bytes(b'{}')
        result = self.verify(paths)
        self.assertEqual(result["status"], "mismatch")
        self.assertTrue(any(item["scope"] == "selected_input" and item["status"] == "mismatch"
                            for item in result["checks"]))

    def test_custom_identity_is_explicit_and_not_certified(self):
        self.paths.taxonomy.unlink()
        result = self.verify(choice="custom")
        self.assertEqual((result["id"], result["status"]), ("custom", "not_checked"))
        self.assertEqual(result["checks"], [])

    def test_unsafe_profile_path_rejected(self):
        profile = json.loads(self.profile.read_text())
        profile["reference_files"]["../outside"] = {"hash_mode": "raw", "sha256": "0" * 64}
        self.profile.write_text(json.dumps(profile))
        with self.assertRaisesRegex(ValueError, "escapes the repository"):
            self.verify()


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "--quiet")
        for name, content in {
            ".gitignore": "outputs/\n",
            "requirements.txt": "example==1.0\n",
            "storyscope/__init__.py": '__version__ = "test"\n',
            "storyscope/research/example.py": "value = 1\n",
            "storyscope/utils/feature_encoder.py": "encoder = 1\n",
            "input.json": '{"input": true}',
        }.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        self.git("add", ".")
        self.git("-c", "user.name=Research Test", "-c", "user.email=test@example.invalid",
                 "-c", "commit.gpgsign=false", "-c", "core.hooksPath=" + str(self.root / "no-hooks"),
                 "commit", "--quiet", "-m", "Fixture baseline")
        self.output = self.root / "outputs/audit.json"
        self.source = self.root / "storyscope/research/example.py"
        self.input_path = self.root / "input.json"

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout

    def context(self, configuration=None):
        return start_run("fixture-audit", configuration or {"policy": "fixture-v1"},
                         invocation=["fixture", "--example"], root=self.root)

    def finish(self, context, report=None):
        return finish_run(context, report or {"compatible": True}, self.output,
                          baseline={"id": "fixture"}, inputs={"example": self.input_path},
                          policy={"id": "fixture-v1", "assignment_accuracy": "not_assessed"})

    def test_manifest_freezes_settings_and_preserves_exact_sources(self):
        configuration = {"filters": ["human"]}
        context = self.context(configuration)
        configuration["filters"].append("gpt")
        run = self.finish(context)
        manifest = json.loads(run["manifest_path"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["configuration"], {"filters": ["human"]})
        self.assertEqual(manifest["randomness"], {"used": False, "seeds": {}})
        self.assertEqual(manifest["git"]["revision"], self.git("rev-parse", "HEAD").decode().strip())
        self.assertFalse(manifest["git"]["dirty"])
        self.assertEqual(manifest["reproduction_status"], "recorded")
        for name, record in manifest["execution_sources"]["files"].items():
            copy = run["directory"] / record["snapshot"]
            self.assertEqual(copy.read_bytes(), (self.root / name).read_bytes())
            self.assertEqual(fingerprint(copy)["sha256"], record["sha256"])
        report = run["directory"] / manifest["output"]["report"]["snapshot"]
        self.assertEqual(fingerprint(report)["sha256"], manifest["output"]["report"]["sha256"])
        self.assertEqual(report.read_bytes(), self.output.read_bytes())
        self.assertEqual(json.loads(self.output.with_name("audit.manifest.json").read_text()), manifest)

    def test_dirty_staged_unstaged_and_untracked_code_are_recorded(self):
        self.source.write_text("value = 2\n")
        self.git("add", "storyscope/research/example.py")
        self.source.write_text("value = 3\n")
        extra = self.source.with_name("untracked.py")
        extra.write_text("experiment = True\n")
        context = self.context()
        self.assertTrue(context.git["dirty"])
        self.assertIn(b"value = 3", context.patch)
        self.assertTrue(any(item["path"] == "storyscope/research/untracked.py"
                            for item in context.git["untracked_files"]))
        run = self.finish(context)
        self.assertEqual((run["directory"] / "working-tree.patch").read_bytes(), context.patch)
        copy = run["directory"] / "sources/storyscope/research/untracked.py"
        self.assertEqual(copy.read_bytes(), extra.read_bytes())

    def test_repeated_runs_preserve_previous_outputs(self):
        first = self.finish(self.context())
        before = first["manifest_path"].read_bytes()
        first_report = (first["directory"] / "report.json").read_bytes()
        second = self.finish(self.context(), {"compatible": False, "error": "fixture failure"})
        self.assertNotEqual(first["directory"], second["directory"])
        self.assertEqual(first["manifest_path"].read_bytes(), before)
        self.assertEqual((first["directory"] / "report.json").read_bytes(), first_report)
        self.assertEqual(second["manifest"]["status"], "failed")
        self.assertFalse(json.loads(self.output.read_text())["compatible"])

    def test_changes_during_run_are_reported(self):
        original = {"compatible": True, "artifacts": {"example": fingerprint(self.input_path)}}
        context = self.context()
        self.source.write_text("value = 99\n")
        self.input_path.write_text('{"input": false}')
        manifest = self.finish(context, original)["manifest"]
        self.assertEqual(manifest["reproduction_status"], "unstable_inputs_or_sources")
        self.assertIn("storyscope/research/example.py", manifest["execution_sources"]["changed_during_run"])
        self.assertEqual(manifest["inputs_changed_after_loading"], ["example"])

    def test_missing_input_and_git_unavailable_are_explicit(self):
        other = self.root / "not-a-repository"
        other.mkdir()
        # A nested path is still part of the parent repository; use a separate
        # directory to exercise the genuine no-Git case.
        with tempfile.TemporaryDirectory() as outside:
            state, patch_bytes = git_state(Path(outside))
            self.assertEqual(state["status"], "unavailable")
            self.assertEqual(patch_bytes, b"")
        context = self.context()
        self.input_path.unlink()
        manifest = self.finish(context, {"compatible": False, "error": "missing"})["manifest"]
        self.assertEqual(manifest["input_artifacts"]["example"]["status"], "unavailable")

    def test_seeds_are_explicit_and_must_match_randomness_declaration(self):
        with self.assertRaisesRegex(ValueError, "nonrandom"):
            start_run("fixture", {}, root=self.root, seeds={"bootstrap": 42})
        with self.assertRaisesRegex(ValueError, "named integers"):
            start_run("fixture", {}, root=self.root, seeds={"bootstrap": True}, randomness_used=True)
        context = start_run("fixture", {}, root=self.root, seeds={"bootstrap": 42}, randomness_used=True)
        self.assertEqual(context.randomness, {"used": True, "seeds": {"bootstrap": 42}})

    def test_environment_records_versions_without_arbitrary_secrets(self):
        secret = "do-not-copy-this-value"
        with patch.dict(os.environ, {"STORYSCOPE_TEST_SECRET": secret}):
            snapshot = environment_snapshot()
        self.assertTrue(snapshot["installed_distributions"])
        self.assertNotIn(secret, json.dumps(snapshot))
        self.assertNotIn("STORYSCOPE_TEST_SECRET", json.dumps(snapshot))


if __name__ == "__main__":
    unittest.main()
