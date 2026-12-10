"""Fixed released-weight parity, metric hand calculations, and split provenance."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, REPO_ROOT, load_taxonomy
from storyscope.research.classification import main
from storyscope.research.classification_metrics import evaluate_scores
from storyscope.research.classifiers import (
    BINARY_CLASSES, MULTICLASS_CLASSES, FixedClassifier, class_indices,
    default_model_paths, encode_raw_vectors,
)
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.partitions import reconstruct_partitions
from storyscope.utils.feature_encoder import encode_features


class FixedWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy = load_taxonomy(REPO_ROOT / "data/taxonomy.json")
        # A tiny real-vector fixture exercises existing weights. No training.
        cls.raw = pd.read_parquet(REPO_ROOT / "data/storyscope_features.parquet").groupby("source",sort=False).head(2).reset_index(drop=True)
        cls.models = {key:FixedClassifier(key,path,cls.taxonomy) for key,path in default_model_paths().items()}
        cls.encoded = {variant:encode_raw_vectors(cls.raw,cls.taxonomy,variant) for variant in ("full","narrative")}

    def test_all_four_native_wrapper_and_batch_interfaces_agree(self):
        for key,model in self.models.items():
            with self.subTest(model=key):
                result = model.verify_interfaces(self.raw,self.taxonomy)
                self.assertEqual(result["status"],"passed")
                self.assertLessEqual(result["max_wrapper_score_error"],2e-6)
                self.assertEqual(result["human_class_index"],1 if model.task=="binary" else 4)

    def test_multiclass_scores_use_human_index_four_and_all_classes(self):
        model = self.models["multiclass_full"]
        prediction = model.predict_encoded(self.encoded["full"],3)
        self.assertEqual(prediction.probabilities.shape,(len(self.raw),6))
        self.assertEqual(model.classes,MULTICLASS_CLASSES)
        self.assertEqual(model.classes[model.human_index],"human")
        np.testing.assert_allclose(prediction.probabilities.sum(axis=1),1,atol=2e-6)
        self.assertTrue(((prediction.probabilities>=0)&(prediction.probabilities<=1)).all())

    def test_native_multiclass_near_tie_is_not_changed_by_softmax_rounding(self):
        model=self.models["multiclass_full"]
        encoded=encode_raw_vectors(self.raw.iloc[:1],self.taxonomy,"full")
        margin=np.zeros((1,6),dtype=np.float32);margin[0,1]=1e-8
        def native(matrix,output_margin=False,**kwargs):
            return margin if output_margin else np.array([1],dtype=np.float32)
        with patch.object(model.booster,"predict",side_effect=native):
            prediction=model.predict_encoded(encoded)
        self.assertEqual(prediction.predicted_indices[0],1)
        self.assertEqual(np.argmax(prediction.probabilities[0]),0)
        evaluation=evaluate_scores(np.array([1]),prediction.probabilities,MULTICLASS_CLASSES,"multiclass",np.array([0]),
                                   predicted_indices=prediction.predicted_indices)
        self.assertEqual(evaluation["metrics"]["accuracy"],1)

    def test_binary_tie_rule_matches_upstream_default(self):
        scores=np.array([[.5,.5],[.49,.51],[.51,.49]])
        np.testing.assert_array_equal(class_indices(scores,"binary"),[0,1,0])
        np.testing.assert_array_equal(class_indices(np.full((1,6),1/6),"multiclass"),[0])

    def test_metadata_is_not_a_model_feature(self):
        raw=self.raw.copy()
        raw["source"]="human"
        raw["story_title"]="changed metadata"
        raw["prompt_id"]=-999
        other=encode_raw_vectors(raw,self.taxonomy,"full")
        np.testing.assert_allclose(other.values,self.encoded["full"].values,equal_nan=True)
        first=self.models["binary_full"].predict_encoded(self.encoded["full"])
        second=self.models["binary_full"].predict_encoded(other)
        np.testing.assert_array_equal(first.probabilities,second.probabilities)

    def test_statistical_decoder_is_not_called_and_raw_values_are_preserved(self):
        raw=self.raw.copy(deep=True);before=raw.copy(deep=True)
        with patch("storyscope.research.statistical_normalization.decode",side_effect=AssertionError("statistical decoder used")), \
                patch("storyscope.research.classifiers.encode_features",wraps=encode_features) as encoder:
            result=self.models["binary_full"].predict_raw(raw,self.taxonomy)
        self.assertEqual(len(result.probabilities),len(raw))
        self.assertEqual(encoder.call_args.kwargs["mode"],"multi_hot")
        pd.testing.assert_frame_equal(raw,before)

    def test_missing_unknown_na_and_zeroed_multiselect_stay_visible(self):
        raw=self.raw.iloc[:3].copy()
        raw["PLT_THM_004"]="identity/selfhood"
        raw.loc[raw.index[0],"PLT_THM_004"]="zzzxqv_unlisted"
        raw.loc[raw.index[0],"PLT_MOR_001"]=None
        raw.loc[raw.index[1],"PLT_MOR_001"]="n/a"
        raw.loc[raw.index[2],"PLT_MOR_001"]="zzzxqv_unlisted"
        encoded=encode_raw_vectors(raw,self.taxonomy,"full")
        col=encoded.columns.index("PLT_MOR_001")
        self.assertTrue(np.isnan(encoded.values[0,col]))
        self.assertEqual(encoded.values[1,col],-1)
        self.assertTrue(np.isnan(encoded.values[2,col]))
        group=[i for i,fid in enumerate(encoded.column_feature_ids) if fid=="PLT_THM_004"]
        self.assertTrue((encoded.values[0,group]==0).all())
        self.assertGreaterEqual(encoded.diagnostics.nonempty_multiselect_all_zero_features.iloc[0],1)
        result=self.models["binary_full"].predict_encoded(encoded)
        self.assertEqual(len(result.probabilities),3)
        self.assertTrue(np.isfinite(result.probabilities).all())

    def test_variant_missing_columns_and_reordering_rejected(self):
        with self.assertRaisesRegex(ArtifactError,"columns mismatch"):
            encode_raw_vectors(self.raw.drop(columns="PLT_MOR_001"),self.taxonomy,"full")
        with self.assertRaisesRegex(ArtifactError,"variant, column names, or order"):
            self.models["binary_full"].predict_encoded(self.encoded["narrative"])
        wrong=replace(self.encoded["full"],columns=tuple(reversed(self.encoded["full"].columns)))
        with self.assertRaises(ArtifactError):
            self.models["binary_full"].predict_encoded(wrong)

    def test_narrative_columns_equal_the_matching_full_columns(self):
        full=self.encoded["full"];narrative=self.encoded["narrative"]
        indices=[full.columns.index(column) for column in narrative.columns]
        np.testing.assert_allclose(full.values[:,indices],narrative.values,equal_nan=True)

    def test_wrong_objective_rejected_without_training(self):
        with self.assertRaisesRegex(ArtifactError,"multi:softmax"):
            FixedClassifier("multiclass_full",default_model_paths()["binary_full"],self.taxonomy)

    def test_reversed_rows_do_not_change_row_scores(self):
        model=self.models["multiclass_narrative"]
        normal=model.predict_raw(self.raw,self.taxonomy,5)
        reversed_result=model.predict_raw(self.raw.iloc[::-1],self.taxonomy,1)
        np.testing.assert_allclose(normal.probabilities,reversed_result.probabilities[::-1],atol=2e-6)

    def test_cli_predict_and_evaluate_export_recorded_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            corpus=root/"vectors.parquet";self.raw.to_parquet(corpus,index=False)
            common=["--baseline","custom","--corpus",str(corpus),"--models","binary_full"]
            for command in ("predict","evaluate"):
                out=root/(command+".json")
                with redirect_stdout(io.StringIO()):
                    code=main([command,*common,"--output",str(out),"--no-ci"])
                self.assertEqual(code,0)
                report=json.loads(out.read_text())
                manifest=json.loads(out.with_name(command+".manifest.json").read_text())
                self.assertFalse(manifest["randomness"]["used"])
                self.assertFalse(report["verified_held_out_evaluation"])
                self.assertFalse(report["training_performed"])
                scores=pd.read_parquet(out.with_name(command+".predictions.parquet"))
                self.assertEqual(len(scores),len(self.raw))
                self.assertTrue(scores.verified_model_membership.eq("unknown").all())
                self.assertIn("membership.parquet",manifest["attachments"])
                self.assertIn("summary.md",manifest["attachments"])


class EvaluationTests(unittest.TestCase):
    def test_binary_metrics_match_hand_calculation(self):
        y=np.array([0,0,1,1]);human=np.array([.1,.8,.7,.9])
        result=evaluate_scores(y,np.column_stack([1-human,human]),BINARY_CLASSES,"binary",np.arange(4))
        metrics=result["metrics"]
        self.assertEqual(result["confusion_matrix"]["counts"],[[1,1],[0,2]])
        self.assertAlmostEqual(metrics["accuracy"],.75)
        self.assertAlmostEqual(metrics["macro_f1"],(.6666666666666666+.8)/2)
        self.assertAlmostEqual(metrics["balanced_accuracy"],.75)
        self.assertAlmostEqual(metrics["brier"],.1875)
        self.assertAlmostEqual(metrics["log_loss"],-np.log([.9,.2,.7,.9]).mean())
        self.assertAlmostEqual(metrics["human_one_vs_rest_auroc"],.75)
        self.assertAlmostEqual(metrics["human_one_vs_rest_average_precision"],5/6)
        self.assertAlmostEqual(result["reliability"]["expected_calibration_error"],.325)

    def test_multiclass_log_loss_brier_and_human_class_direction(self):
        y=np.arange(6)
        p=np.full((6,6),.04);np.fill_diagonal(p,.8)
        result=evaluate_scores(y,p,MULTICLASS_CLASSES,"multiclass",np.arange(6))
        self.assertEqual(result["human_class_index"],4)
        self.assertEqual(result["metrics"]["accuracy"],1)
        self.assertAlmostEqual(result["metrics"]["log_loss"],-np.log(.8))
        self.assertAlmostEqual(result["metrics"]["brier"],.04+5*.0016)
        self.assertAlmostEqual(result["metrics"]["human_prevalence"],1/6)
        self.assertEqual(len(result["reliability"]["bins"]),10)

    def test_single_class_ranking_metrics_are_not_reported_as_perfect(self):
        p=np.array([[.1,.9],[.2,.8]])
        result=evaluate_scores(np.array([1,1]),p,BINARY_CLASSES,"binary",np.arange(2))
        self.assertIsNone(result["metrics"]["human_one_vs_rest_auroc"])
        self.assertIsNone(result["metrics"]["human_one_vs_rest_average_precision"])
        self.assertEqual(result["metrics"]["macro_f1"],.5)

    def test_invalid_scores_targets_and_class_orders_rejected(self):
        for p in (np.array([[.4,.4]]),np.array([[np.nan,.5]]),np.array([[-.1,1.1]])):
            with self.subTest(p=p),self.assertRaises(ArtifactError):
                evaluate_scores(np.array([1]),p,BINARY_CLASSES,"binary",np.array([0]))
        with self.assertRaises(ArtifactError):
            evaluate_scores(np.array([2]),np.array([[.5,.5]]),BINARY_CLASSES,"binary",np.array([0]))
        with self.assertRaises(ArtifactError):
            evaluate_scores(np.array([0]),np.array([[.5,.5]]),BINARY_CLASSES[::-1],"binary",np.array([0]))

    def test_prompt_bootstrap_is_seeded_and_uses_distinct_prompt_groups(self):
        y=np.tile([0,1],40);prompts=np.repeat(np.arange(40),2)
        human=np.tile([.2,.8,.7,.4],20)
        p=np.column_stack([1-human,human])
        first=evaluate_scores(y,p,BINARY_CLASSES,"binary",prompts,bootstrap=ClusterBootstrap(99,17))
        second=evaluate_scores(y,p,BINARY_CLASSES,"binary",prompts,bootstrap=ClusterBootstrap(99,17))
        self.assertEqual(first["prompt_groups"],40)
        self.assertEqual(first["confidence_intervals"],second["confidence_intervals"])
        self.assertEqual(first["confidence_interval_status"],"estimated")
        self.assertIsNotNone(first["confidence_intervals"]["macro_f1"]["low"])
        self.assertNotIn("human_one_vs_rest_average_precision",first["confidence_intervals"])

    def test_extreme_scores_have_finite_explicitly_clipped_loss(self):
        result=evaluate_scores(np.array([0,1]),np.array([[0,1],[1,0]]),BINARY_CLASSES,"binary",np.arange(2))
        self.assertTrue(np.isfinite(result["metrics"]["log_loss"]))
        self.assertAlmostEqual(result["metrics"]["log_loss"],-np.log(result["log_loss_clipping_epsilon"]))


class PartitionTests(unittest.TestCase):
    def test_actual_trainer_reconstruction_remains_candidate_not_verified(self):
        raw=pd.read_parquet(REPO_ROOT/"data/storyscope_features.parquet",columns=["prompt_id","source","story_title"])
        dev=pd.read_parquet(REPO_ROOT/"data/stories_dev.parquet",columns=["prompt_id"])
        membership,diagnostics=reconstruct_partitions(raw,dev.prompt_id)
        self.assertEqual(diagnostics["partition_counts"],{"candidate_train":49067,"candidate_test":12264,"excluded_by_title_filter":244})
        self.assertEqual(diagnostics["candidate_train_test_prompt_overlap"],0)
        self.assertEqual(diagnostics["discovery_counts_by_candidate_partition"],{"candidate_train":492,"candidate_test":108})
        self.assertTrue(membership.verified_model_membership.eq("unknown").all())
        self.assertEqual(diagnostics["verified_held_out_rows"],0)

    def test_insufficient_groups_do_not_fabricate_a_test_partition(self):
        raw=pd.DataFrame([{"prompt_id":0,"source":"human","story_title":"A"},
                          {"prompt_id":0,"source":"gpt","story_title":"A"}])
        frame,diagnostics=reconstruct_partitions(raw,[0])
        self.assertTrue(frame.candidate_partition.eq("not_reconstructed").all())
        self.assertTrue(frame.published_partition.eq("dev").all())
        self.assertIn("unavailable",diagnostics["status"])


if __name__ == "__main__":
    unittest.main()
