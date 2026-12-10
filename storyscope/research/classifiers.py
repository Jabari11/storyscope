"""Inference through fixed released weights and the untouched StoryScope encoder."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
import xgboost as xgb

from storyscope.research.artifacts import ArtifactError, METADATA_COLUMNS, REPO_ROOT, Taxonomy, fingerprint
from storyscope.utils.feature_encoder import build_feature_type_map, encode_features, get_taxonomy_feature_ids


BINARY_CLASSES = ("AI", "human")
MULTICLASS_CLASSES = ("claude", "deepseek", "gemini", "gpt", "human", "kimi")
MODEL_IDS = ("binary_full", "binary_narrative", "multiclass_full", "multiclass_narrative")


@dataclass
class EncodedVectors:
    variant: str
    values: np.ndarray
    columns: tuple[str, ...]
    feature_ids: tuple[str, ...]
    column_feature_ids: tuple[str, ...]
    diagnostics: pd.DataFrame


def encode_raw_vectors(raw: pd.DataFrame, taxonomy: Taxonomy, variant: str) -> EncodedVectors:
    """Do not use statistical normalization, exclusions, or imputation here."""
    ids = get_taxonomy_feature_ids(taxonomy.dimensions, variant)
    if raw.columns.duplicated().any():
        raise ArtifactError("Duplicate input column names")
    missing = set(ids)-set(raw.columns)
    extra = set(raw.columns)-set(taxonomy.features)-set(METADATA_COLUMNS)
    if missing or extra:
        raise ArtifactError(f"Classifier input columns mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")
    values, columns = encode_features(raw, ids, build_feature_type_map(taxonomy.dimensions), mode="multi_hot")
    if np.isinf(values).any():
        raise ArtifactError("Infinite encoded values are not supported")
    mapping = []
    zero_nonempty = np.zeros(len(raw), dtype=int)
    offset = 0
    for fid in ids:
        definition = taxonomy.features[fid].definition
        width = len(definition["values"]) if definition["type"] == "multi_select" else 1
        mapping.extend([fid]*width)
        if definition["type"] == "multi_select":
            def nonempty(cell):
                if isinstance(cell, (list, tuple, np.ndarray)):
                    return len(cell)>0 and list(cell)!=["n/a"]
                if cell is None or cell is pd.NA or bool(pd.isna(cell)):
                    return False
                return str(cell) not in {"", "n/a"}
            active = raw[fid].map(nonempty).to_numpy(dtype=bool)
            zero_nonempty += active & np.all(values[:, offset:offset+width] == 0, axis=1)
        offset += width
    observed_na = np.zeros(len(raw), dtype=int)
    for fid in ids:
        observed_na += raw[fid].map(lambda value: isinstance(value, str) and value == "n/a").to_numpy(dtype=int)
    diagnostics = pd.DataFrame({
        "raw_missing_features": raw[ids].isna().sum(axis=1).to_numpy(dtype=int),
        "observed_na_features": observed_na,
        "encoded_missing_columns": np.isnan(values).sum(axis=1),
        "encoded_na_scalar_columns": (values == -1).sum(axis=1),
        "nonempty_multiselect_all_zero_features": zero_nonempty,
    })
    return EncodedVectors(variant, values, tuple(columns), tuple(ids), tuple(mapping), diagnostics)


def class_indices(probabilities: np.ndarray, task: str) -> np.ndarray:
    if task == "binary":
        # Matches XGBClassifier.predict: exactly 0.5 remains class zero (AI).
        return (probabilities[:, 1] > .5).astype(int)
    return np.argmax(probabilities, axis=1)


@dataclass
class Predictions:
    probabilities: np.ndarray
    margins: np.ndarray
    predicted_indices: np.ndarray


class FixedClassifier:
    def __init__(self, model_id: str, path: Path, taxonomy: Taxonomy):
        if model_id not in MODEL_IDS:
            raise ArtifactError(f"Unknown supplied-model identity {model_id}")
        self.model_id, self.path = model_id, Path(path)
        self.task, self.variant = model_id.split("_", 1)
        self.classes = BINARY_CLASSES if self.task == "binary" else MULTICLASS_CLASSES
        self.human_index = self.classes.index("human")
        self.fingerprint = fingerprint(self.path)
        self.booster = xgb.Booster()
        self.booster.load_model(self.path)
        config = json.loads(self.booster.save_config())["learner"]
        expected_objective = "binary:logistic" if self.task == "binary" else "multi:softmax"
        if config["objective"]["name"] != expected_objective:
            raise ArtifactError(f"{model_id} requires objective {expected_objective}")
        params = config["learner_model_param"]
        if int(params.get("num_target", 1)) != 1:
            raise ArtifactError("Only single-target classifiers are supported")
        if self.task == "multiclass" and int(params["num_class"]) != len(self.classes):
            raise ArtifactError("Six-way model must have six classes in the declared upstream order")
        if "c" in (self.booster.feature_types or []):
            raise ArtifactError("Native categorical models do not match the released numeric encoder")
        self.columns = tuple(taxonomy.encoded_columns(self.variant))
        self.feature_ids = tuple(get_taxonomy_feature_ids(taxonomy.dimensions, self.variant))
        self.column_feature_ids = tuple(fid for fid in self.feature_ids for _ in range(
            len(taxonomy.features[fid].definition["values"])
            if taxonomy.features[fid].definition["type"] == "multi_select" else 1))
        if len(set(self.columns)) != len(self.columns):
            raise ArtifactError("Taxonomy produces duplicate encoded columns")
        if tuple(self.booster.feature_names or []) != self.columns or self.booster.num_features() != len(self.columns):
            raise ArtifactError(f"{model_id} model/taxonomy column names or order mismatch")
        if fingerprint(self.path) != self.fingerprint:
            raise ArtifactError("Model file changed during loading")

    def predict_encoded(self, encoded: EncodedVectors, batch_size=4096) -> Predictions:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if encoded.variant != self.variant or encoded.columns != self.columns:
            raise ArtifactError("Encoded model input variant, column names, or order mismatch")
        if encoded.values.ndim != 2 or encoded.values.shape[1] != len(self.columns):
            raise ArtifactError("Encoded matrix shape mismatch")
        margins, native_outputs = [], []
        for start in range(0, len(encoded.values), batch_size):
            matrix = xgb.DMatrix(encoded.values[start:start+batch_size], feature_names=list(self.columns), missing=np.nan)
            margin = self.booster.predict(matrix, output_margin=True, validate_features=True)
            margins.append(margin[:, None] if margin.ndim == 1 else margin)
            native_outputs.append(self.booster.predict(matrix, validate_features=True))
        width = 1 if self.task == "binary" else len(self.classes)
        margin = np.concatenate(margins) if margins else np.empty((0, width), dtype=np.float32)
        if margin.shape != (len(encoded.values), width) or not np.isfinite(margin).all():
            raise ArtifactError("Model returned an invalid margin matrix")
        native = np.concatenate(native_outputs) if native_outputs else np.empty(0,dtype=np.float32)
        if native.shape != (len(encoded.values),) or not np.isfinite(native).all():
            raise ArtifactError("Model returned invalid native predictions")
        if self.task == "binary":
            human = native
            if not np.allclose(human,expit(margin[:,0]),atol=2e-6,rtol=2e-6):
                raise ArtifactError("Native binary scores do not match logistic margins")
            probabilities = np.column_stack([1-human, human])
            indices = class_indices(probabilities,self.task)
        else:
            probabilities = softmax(margin, axis=1)
            indices = native.astype(int)
            # Softmax float32 rounding can hide a near tie. Preserve the native
            # class decision, whose argmax is taken over logits, not rounded scores.
            if not np.array_equal(indices,np.argmax(margin,axis=1)):
                raise ArtifactError("Native multiclass decisions do not match class-logit argmax")
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=2e-6):
            raise ArtifactError("Model returned invalid class scores")
        return Predictions(probabilities, margin, indices)

    def predict_raw(self, raw: pd.DataFrame, taxonomy: Taxonomy, batch_size=4096) -> Predictions:
        return self.predict_encoded(encode_raw_vectors(raw, taxonomy, self.variant), batch_size)

    def verify_interfaces(self, raw: pd.DataFrame, taxonomy: Taxonomy) -> dict:
        """Compare batch/single, native outputs, and upstream sklearn interface."""
        if raw.empty:
            return {"status": "not_checked_empty_input"}
        encoded = encode_raw_vectors(raw, taxonomy, self.variant)
        batch = self.predict_encoded(encoded, max(1, len(raw)))
        singles = self.predict_encoded(encoded, 1)
        matrix = xgb.DMatrix(encoded.values, feature_names=list(encoded.columns), missing=np.nan)
        native = self.booster.predict(matrix)
        wrapper = xgb.XGBClassifier()
        wrapper.load_model(self.path)
        frame = pd.DataFrame(encoded.values, columns=encoded.columns)
        expected = wrapper.predict_proba(frame)
        error = float(np.max(np.abs(expected-batch.probabilities)))
        single_error = float(np.max(np.abs(singles.probabilities-batch.probabilities)))
        if not np.allclose(expected, batch.probabilities, atol=2e-6, rtol=2e-6) or single_error > 2e-6:
            raise ArtifactError(f"{self.model_id} wrapper or batch/single parity failed")
        if not np.array_equal(wrapper.predict(frame).astype(int), batch.predicted_indices):
            raise ArtifactError(f"{self.model_id} default decision rule mismatch")
        if self.task == "binary":
            if not np.allclose(native, batch.probabilities[:, 1], atol=2e-6):
                raise ArtifactError("Binary native logistic/sigmoid parity failed")
        elif not np.array_equal(native.astype(int), batch.predicted_indices):
            raise ArtifactError("Multiclass native class-index/softmax parity failed")
        return {"status": "passed", "rows": len(raw), "max_wrapper_score_error": error,
                "max_batch_single_score_error": single_error,
                "human_class_index": self.human_index,
                "label_semantics_source": "declared by upstream training code, not independently encoded in weights"}


def default_model_paths(directory: Path | None = None) -> dict[str, Path]:
    directory = Path(directory) if directory is not None else REPO_ROOT / "data/models"
    return {model_id: directory / f"{model_id}.json" for model_id in MODEL_IDS}
