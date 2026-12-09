"""Small, offline fixtures for artifact compatibility and data-quality behavior."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import xgboost as xgb

from storyscope.research.artifacts import (
    ArtifactError, ArtifactPaths, fingerprint, load_artifacts, load_taxonomy,
)
from storyscope.research.audit import audit_bundle, main, write_report
from storyscope.research.normalization import normalize_assignment


def definition(fid, kind, values):
    return {"id": fid, "name": fid, "question": "Which value applies?", "type": kind,
            "values": values, "detection_method": "Inspect the relevant text."}


def fixture_taxonomy():
    agents = [definition("B", "binary", ["absent", "present"]),
              definition("O", "ordinal", ["low", "moderate", "high"]),
              definition("S", "scale", [1, 2, 3, 4, 5]),
              definition("M", "multi_select", ["dialogue", "action", "blue__green"]),
              definition("C", "categorical", ["quest", "slice_of_life"])]
    style = [definition("STY", "categorical", ["plain", "ornate"])]
    return {
        "taxonomy_metadata": {"total_features": 6, "dimension_coverage": {"agents": 5, "style": 1},
                              "feature_type_counts": {"binary": 1, "ordinal": 1, "scale": 1,
                                                      "multi_select": 1, "categorical": 2}},
        "feature_taxonomy": {
            "agents": {"dimension_name": "Agents", "aspects": {"example": {"features": agents}}},
            "style": {"dimension_name": "Style", "aspects": {"example": {"features": style}}},
        },
    }


class NormalizationTests(unittest.TestCase):
    def test_missing_and_not_applicable_are_distinct(self):
        feature = definition("O", "ordinal", ["low", "high"])
        for raw in (None, np.nan, pd.NA):
            self.assertEqual(normalize_assignment(raw, feature).status, "missing")
        result = normalize_assignment("n/a", feature)
        self.assertEqual((result.status, result.canonical), ("not_applicable", "n/a"))
        self.assertIn("not_applicable_without_condition", result.issues)
        feature["condition"] = "Only when a frame narrator exists"
        self.assertFalse(normalize_assignment("n/a", feature).issues)

    def test_fuzzy_matches_retain_raw_values(self):
        feature = definition("O", "ordinal", ["low", "moderate", "high"])
        result = normalize_assignment(" High ", feature)
        self.assertEqual((result.raw, result.canonical, result.status), (" High ", "high", "normalized"))
        self.assertIn("legacy_fuzzy_match", result.issues)
        self.assertEqual(normalize_assignment("official", feature).status, "unrecognized")

    def test_numeric_scale_matches_label_prefix(self):
        feature = definition("S", "scale", ["1_minimal", "2_sparse", "3_moderate"])
        self.assertEqual(normalize_assignment("2", feature).canonical, "2_sparse")
        self.assertEqual(normalize_assignment(1, definition("S", "scale", [1, 2, 3])).canonical, "1")

    def test_multi_select_partial_and_unknown_are_never_empty_successes(self):
        feature = definition("M", "multi_select", ["dialogue", "action"])
        result = normalize_assignment("action|unknown", feature)
        self.assertEqual(result.status, "partially_recognized")
        self.assertEqual(result.canonical, ("action",))
        self.assertEqual(result.unrecognized, ("unknown",))
        result = normalize_assignment("unknown", feature)
        self.assertEqual((result.status, result.canonical), ("unrecognized", ()))
        for raw in ("", []):
            result = normalize_assignment(raw, feature)
            self.assertEqual((result.status, result.canonical), ("valid", ()))

    def test_multi_select_order_deduplication_and_markers(self):
        feature = definition("M", "multi_select", ["dialogue", "action"])
        raw = ["action", "dialogue", "action"]
        original = list(raw)
        result = normalize_assignment(raw, feature)
        self.assertEqual(raw, original)
        self.assertEqual(result.canonical, ("dialogue", "action"))
        self.assertIn("duplicate_selection", result.issues)
        self.assertEqual(normalize_assignment("n/a|action", feature).status, "invalid")
        self.assertIn("empty_selection_token", normalize_assignment("action||", feature).issues)

    def test_malformed_and_blank_inputs(self):
        scalar = definition("O", "ordinal", ["low", "high"])
        multi = definition("M", "multi_select", ["dialogue", "action"])
        for raw in ("", "   ", [], ["low"], {"value": "low"}):
            self.assertEqual(normalize_assignment(raw, scalar).status, "invalid")
        for raw in ([["action"]], [None], {"value": "action"}):
            self.assertEqual(normalize_assignment(raw, multi).status, "invalid")
        self.assertEqual(normalize_assignment(" ", multi).status, "unrecognized")

    def test_json_has_no_nan(self):
        result = normalize_assignment(np.nan, definition("O", "ordinal", ["low", "high"]))
        self.assertEqual(json.loads(json.dumps(result.to_dict(), allow_nan=False))["raw"], None)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.paths = ArtifactPaths(cls.root / "taxonomy.json", cls.root / "vectors.parquet",
                                  cls.root / "full.json", cls.root / "narrative.json")
        cls.document = fixture_taxonomy()
        cls.paths.taxonomy.write_text(json.dumps(cls.document), encoding="utf-8")
        cls.raw = pd.DataFrame({
            "prompt_id": [0, 0, 1, 1], "story_title": ["First", "First", "Second", "Second"],
            "source": ["human", "gpt", "human", "gpt"],
            "B": ["absent", "present", "absent", "present"],
            "O": ["low", " High ", None, "n/a"], "S": ["1", "2", "3", "4"],
            "M": ["dialogue|action", "dialogue|unknown", "unknown", ""],
            "C": ["quest", "quest", "slice_of_life", "slice_of_life"],
            "STY": ["plain", "ornate", "plain", "ornate"],
        })
        cls.raw.to_parquet(cls.paths.corpus, index=False)
        taxonomy = load_taxonomy(cls.paths.taxonomy)
        for variant, path in (("full", cls.paths.full_model), ("narrative", cls.paths.narrative_model)):
            columns = taxonomy.encoded_columns(variant)
            matrix = pd.DataFrame(np.array([[0] * len(columns), [1] * len(columns)] * 2), columns=columns)
            dtrain = xgb.DMatrix(matrix, label=[1, 0, 1, 0])
            model = xgb.train({"objective": "binary:logistic", "max_depth": 1, "nthread": 1,
                               "seed": 0}, dtrain, num_boost_round=2)
            model.save_model(path)
        cls.bundle = load_artifacts(cls.paths)

    @classmethod
    def tearDownClass(cls):
        cls.bundle = None
        cls.temporary.cleanup()

    def taxonomy_path(self, mutate):
        document = deepcopy(self.document)
        mutate(document)
        path = self.root / "changed_taxonomy.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def corpus_path(self, frame):
        path = self.root / "changed_vectors.parquet"
        frame.to_parquet(path, index=False)
        return path

    def test_load_preserves_raw_and_has_canonical_row_access(self):
        pd.testing.assert_frame_equal(self.bundle.raw_vectors, pd.read_parquet(self.paths.corpus))
        assignment = self.bundle.assignments_for_row(1)["O"]
        self.assertEqual((assignment.raw, assignment.canonical), (" High ", "high"))
        self.assertEqual(self.bundle.raw_vectors.iloc[1]["O"], " High ")
        self.assertEqual(len(self.bundle.models["full"].encoded_columns), 8)
        self.assertEqual(len(self.bundle.models["narrative"].encoded_columns), 7)
        model = self.bundle.models["full"]
        self.assertEqual(model.column_feature_ids[model.encoded_columns.index("M__blue__green")], "M")

    def test_audit_census_and_provenance(self):
        report = audit_bundle(self.bundle, expected_features=6, expected_dimensions=2)
        self.assertTrue(report["compatible"])
        self.assertEqual(sum(report["corpus"]["status_counts"].values()), 24)
        for status in ("missing", "not_applicable", "normalized", "partially_recognized", "unrecognized"):
            self.assertEqual(report["corpus"]["status_counts"][status], 1)
        catalog = report["features"]["O"]["value_catalog"]
        self.assertIn({"raw": " High ", "canonical": "high", "status": "normalized",
                       "unrecognized": [], "issues": ["legacy_fuzzy_match"], "count": 1}, catalog)
        self.assertEqual(report["features"]["B"]["definition"], self.document["feature_taxonomy"]["agents"]["aspects"]["example"]["features"][0])
        self.assertIn("not assessed", report["normalization_policy"]["assignment_validity"])
        self.assertIn("unknown", report["corpus"]["training_membership"])
        for artifact in report["artifacts"].values():
            self.assertEqual(len(artifact["sha256"]), 64)
        self.assertEqual(report, audit_bundle(self.bundle, expected_features=6, expected_dimensions=2))
        path = self.root / "report.json"
        write_report(path, report)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)

    def test_profile_counts_are_enforced(self):
        with self.assertRaisesRegex(ArtifactError, "304 features"):
            audit_bundle(self.bundle)

    def test_duplicate_taxonomy_id_rejected(self):
        def mutate(document):
            fs = document["feature_taxonomy"]["agents"]["aspects"]["example"]["features"]
            fs[1]["id"] = fs[0]["id"]
        with self.assertRaisesRegex(ArtifactError, "Duplicate feature ID"):
            load_taxonomy(self.taxonomy_path(mutate))

    def test_metadata_and_definition_errors_rejected(self):
        mutations = [
            (lambda doc: doc["taxonomy_metadata"].update(total_features=999), "metadata mismatch"),
            (lambda doc: doc["feature_taxonomy"]["agents"]["aspects"]["example"]["features"][0].pop("detection_method"), "detection_method"),
            (lambda doc: doc["feature_taxonomy"]["agents"]["aspects"]["example"]["features"][0].update(values=["absent"]), "exactly two"),
            (lambda doc: doc["feature_taxonomy"]["agents"]["aspects"]["example"]["features"][2].update(values=[1, "1"]), "duplicate"),
            (lambda doc: doc["feature_taxonomy"]["agents"]["aspects"]["example"]["features"][2].update(type=[]), "unsupported type"),
        ]
        for mutation, message in mutations:
            with self.subTest(message=message), self.assertRaisesRegex(ArtifactError, message):
                load_taxonomy(self.taxonomy_path(mutation))

    def test_corpus_schema_source_and_identity_errors_rejected(self):
        frames = [
            (self.raw.drop(columns="O"), "columns mismatch"),
            (self.raw.assign(extra="unexpected"), "columns mismatch"),
            (self.raw.assign(source="unknown"), "unknown source"),
            (self.raw.assign(source=123), "labels must be strings"),
            (self.raw.assign(source=None), "missing row metadata"),
            (self.raw.assign(prompt_id=0, source="human"), "duplicate"),
            (self.raw.assign(prompt_id=0.5), "nonnegative integers"),
            (self.raw.assign(story_title=" "), "nonempty strings"),
            (self.raw.assign(S=123), "strings or nulls"),
            (self.raw.iloc[:0], "no vectors"),
        ]
        for frame, message in frames:
            with self.subTest(message=message), self.assertRaisesRegex(ArtifactError, message):
                load_artifacts(replace(self.paths, corpus=self.corpus_path(frame)))

    def test_reordered_model_columns_rejected(self):
        model = xgb.Booster()
        model.load_model(self.paths.full_model)
        model.feature_names = list(reversed(model.feature_names))
        path = self.root / "reordered_model.json"
        model.save_model(path)
        with self.assertRaisesRegex(ArtifactError, "full model encoded columns mismatch"):
            load_artifacts(replace(self.paths, full_model=path))

    def test_swapped_full_and_narrative_models_rejected(self):
        with self.assertRaisesRegex(ArtifactError, "full model encoded columns mismatch"):
            load_artifacts(replace(self.paths, full_model=self.paths.narrative_model))

    def test_wrong_model_objective_rejected(self):
        model = xgb.Booster()
        model.load_model(self.paths.full_model)
        model.set_param({"objective": "reg:squarederror"})
        path = self.root / "regression_model.json"
        model.save_model(path)
        with self.assertRaisesRegex(ArtifactError, "binary:logistic"):
            load_artifacts(replace(self.paths, full_model=path))

    def test_fingerprint_tracks_content(self):
        path = self.root / "fingerprint.txt"
        path.write_text("first", encoding="utf-8")
        first = fingerprint(path)
        self.assertEqual(first, fingerprint(path))
        path.write_text("other", encoding="utf-8")
        self.assertNotEqual(first["sha256"], fingerprint(path)["sha256"])

    def test_cli_success_failure_and_input_protection(self):
        report_path = self.root / "cli_report.json"
        args = ["--taxonomy", str(self.paths.taxonomy), "--corpus", str(self.paths.corpus),
                "--full-model", str(self.paths.full_model), "--narrative-model", str(self.paths.narrative_model),
                "--output", str(report_path), "--baseline", "custom"]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(args + ["--expected-features", "6", "--expected-dimensions", "2"]), 0)
            self.assertTrue(json.loads(report_path.read_text())["compatible"])
            manifest = json.loads(report_path.with_name("cli_report.manifest.json").read_text())
            self.assertEqual(manifest["baseline"]["id"], "custom")
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(main(args), 2)
            self.assertFalse(json.loads(report_path.read_text())["compatible"])
            self.assertEqual(json.loads(report_path.with_name("cli_report.manifest.json").read_text())["status"], "failed")
            archived = report_path.parent / "runs" / manifest["run_id"] / "report.json"
            self.assertTrue(json.loads(archived.read_text())["compatible"])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(args + ["--corpus", str(self.root / "absent.parquet")]), 2)
        before = fingerprint(self.paths.taxonomy)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(args + ["--output", str(self.paths.taxonomy)])
        self.assertEqual(before, fingerprint(self.paths.taxonomy))

    def test_cli_rejects_mislabeled_released_baseline_and_records_failure(self):
        path = self.root / "rejected.json"
        baseline = {"id": "fixture-release", "requested": "released", "status": "mismatch",
                    "checks": [{"reference": "data/taxonomy.json", "status": "mismatch"}]}
        with patch("storyscope.research.audit.verify_baseline", return_value=baseline), \
                patch("storyscope.research.audit.load_artifacts") as loader, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(main(["--output", str(path)]), 2)
        loader.assert_not_called()
        report = json.loads(path.read_text())
        manifest = json.loads(path.with_name("rejected.manifest.json").read_text())
        self.assertIn("Released baseline mismatch", report["error"])
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["baseline"]["status"], "mismatch")


if __name__ == "__main__":
    unittest.main()
