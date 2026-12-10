"""Exact, fixed-weight TreeSHAP in raw-margin units; no training or background fit."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from storyscope.research.artifacts import ArtifactError, Taxonomy
from storyscope.research.classifiers import EncodedVectors, FixedClassifier, Predictions
from storyscope.research.statistical_normalization import decode


ADDITIVITY_ATOL = 1e-4
ADDITIVITY_RTOL = 1e-5
AI_CLASSES = ("claude", "deepseek", "gemini", "gpt", "kimi")


@dataclass
class ExplanationTarget:
    name: str
    units: str
    positive_means: str
    values: np.ndarray                 # story x encoded column, signed
    base_values: np.ndarray            # story
    margins: np.ndarray                # story


@dataclass
class FixedExplanations:
    classes: tuple[str, ...]           # only human raw margin for binary
    values: np.ndarray                # story x output x encoded column
    base_values: np.ndarray            # story x output
    prediction: Predictions
    validation: dict

    def targets(self, model: FixedClassifier, *, all_classes=False, contrasts=True):
        if model.task == "binary":
            return [ExplanationTarget("human", "binary_human_log_odds",
                                      "higher human-versus-pooled-AI log-odds relative to the SHAP base",
                                      self.values[:, 0], self.base_values[:, 0], self.prediction.margins[:, 0])]
        names = model.classes if all_classes else ("human",)
        targets = []
        for name in names:
            j = model.classes.index(name)
            targets.append(ExplanationTarget(name, "class_logit",
                           f"higher {name} class logit relative to its SHAP base; not necessarily higher class probability",
                           self.values[:, j], self.base_values[:, j], self.prediction.margins[:, j]))
        if contrasts:
            h = model.human_index
            for source in AI_CLASSES:
                j = model.classes.index(source)
                # Linearity of Shapley values: exact explanation of m_h - m_j.
                targets.append(ExplanationTarget("human_vs_"+source, "pairwise_human_source_log_odds",
                               f"higher human-versus-{source} log-odds relative to the contrast SHAP base",
                               self.values[:, h].astype(float)-self.values[:, j],
                               self.base_values[:, h].astype(float)-self.base_values[:, j],
                               self.prediction.margins[:, h].astype(float)-self.prediction.margins[:, j]))
        return targets


def check_additivity(values, base_values, margins) -> dict:
    reconstructed = np.asarray(values, dtype=float).sum(axis=-1)+base_values
    margins = np.asarray(margins)
    if reconstructed.shape != margins.shape or not np.isfinite(reconstructed).all() or not np.isfinite(margins).all():
        raise ArtifactError("Invalid SHAP output or margin shape/values")
    residual = np.abs(reconstructed-margins)
    if np.any(residual > ADDITIVITY_ATOL+ADDITIVITY_RTOL*np.abs(margins)):
        raise ArtifactError(f"SHAP margin additivity failed: maximum absolute residual {residual.max():.6g}")
    return {"status":"passed", "max_absolute_residual":float(residual.max()) if residual.size else 0.,
            "absolute_tolerance":ADDITIVITY_ATOL,"relative_tolerance":ADDITIVITY_RTOL,
            "summation":"float64; no correction or residual redistribution"}


def explain_encoded(model: FixedClassifier, encoded: EncodedVectors, batch_size=128) -> FixedExplanations:
    """Native exact TreeSHAP, path-dependent expectations from saved tree covers.

    No reference sample is fitted as a background. The cohort affects only the
    global summary, never local explanations. All class margins are checked even
    when a caller exports only the human class. No approximate contributions.
    """
    prediction = model.predict_encoded(encoded, batch_size)
    if len(encoded.values) == 0:
        raise ArtifactError("Cannot explain an empty cohort")
    if tuple(encoded.feature_ids) != model.feature_ids or tuple(encoded.column_feature_ids) != model.column_feature_ids:
        raise ArtifactError("Encoded structural feature mapping mismatch")
    groups = 1 if model.task == "binary" else len(model.classes)
    pieces = []
    for start in range(0, len(encoded.values), batch_size):
        matrix = xgb.DMatrix(encoded.values[start:start+batch_size], feature_names=list(model.columns), missing=np.nan)
        values = model.booster.predict(matrix, pred_contribs=True, approx_contribs=False,
                                       strict_shape=True, validate_features=True)
        expected = (min(batch_size,len(encoded.values)-start),groups,len(model.columns)+1)
        if values.shape != expected or not np.isfinite(values).all():
            raise ArtifactError(f"Unexpected exact TreeSHAP shape/values: expected {expected}, got {values.shape}")
        pieces.append(values)
    contributions = np.concatenate(pieces)
    values, base = contributions[:, :, :-1], contributions[:, :, -1]
    validation = check_additivity(values, base, prediction.margins)
    if not np.allclose(base,base[0],atol=1e-6,rtol=0):
        raise ArtifactError("Path-dependent SHAP base unexpectedly varies across rows")
    return FixedExplanations(("human",) if model.task == "binary" else model.classes,
                             values,base,prediction,validation)


def aggregate_columns(values, encoded: EncodedVectors):
    """Sum SIGNED expanded columns first; retain absolute column mass separately.

    This is a post-hoc sum of encoded-column Shapley values, not a recomputation
    treating each multi-select taxonomy feature as one coalition/player.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim < 2 or values.shape[-1] != len(encoded.columns):
        raise ArtifactError("Contribution columns do not match the encoded schema")
    ids = tuple(encoded.feature_ids)
    mapping = tuple(encoded.column_feature_ids)
    if len(set(ids)) != len(ids) or len(mapping) != len(encoded.columns) or set(mapping) != set(ids):
        raise ArtifactError("Invalid structural column-to-feature map")
    signed = np.zeros((*values.shape[:-1],len(ids)))
    mass = np.zeros_like(signed)
    for j,fid in enumerate(ids):
        columns = np.array([k for k,item in enumerate(mapping) if item == fid])
        signed[...,j] = values[...,columns].sum(axis=-1)
        mass[...,j] = np.abs(values[...,columns]).sum(axis=-1)
    return signed,mass


def assignment_diagnostics(raw: pd.DataFrame, taxonomy: Taxonomy, encoded: EncodedVectors):
    """Annotation for review, not a test of literary assignment truth.

    Strict decoding is used only here, after model encoding. It never changes
    model inputs, feature selection, local contributions, or cohort denominators.
    """
    tables = []
    if len(raw) != len(encoded.values):
        raise ArtifactError("Assignment and encoded row counts must align")
    for fid in encoded.feature_ids:
        definition = taxonomy.features[fid].definition
        positions = [i for i,item in enumerate(encoded.column_feature_ids) if item == fid]
        matrix = encoded.values[:,positions]
        series = raw[fid]
        if not series.dropna().map(lambda value:isinstance(value,str)).all():
            raise ArtifactError("Assignment diagnostics require reference strings or nulls")
        lookup = {value:decode(value,definition,"strict") for value in series.dropna().unique()}
        records = []
        for i,value in enumerate(series):
            result = lookup[value] if pd.notna(value) else decode(None,definition,"strict")
            agrees = None
            if result.eligible:
                allowed = tuple(str(label) for label in definition["values"])
                expected = ([float(label in result.values) for label in allowed] if definition["type"] == "multi_select"
                            else [float(allowed.index(result.values[0]))])
                agrees = bool(np.array_equal(matrix[i],expected))
            missing = int(np.isnan(matrix[i]).sum())
            sentinel = int((matrix[i] == -1).sum())
            zero = bool(definition["type"] == "multi_select" and pd.notna(value) and value not in {"", "n/a"}
                        and np.all(matrix[i] == 0))
            review = bool(not result.eligible or agrees is False or missing or sentinel or zero)
            records.append({"raw_value":value if pd.notna(value) else None,
                            "statistical_status":result.status,"normalization_methods":"|".join(result.methods),
                            "strict_encoding_agrees":agrees,"encoded_missing_columns":missing,
                            "encoded_na_scalar_columns":sentinel,"nonempty_multiselect_all_zero":zero,
                            "input_review_flag":review})
        table = pd.DataFrame(records)
        table.insert(0,"feature_id",fid)
        table.insert(0,"source",raw.source.to_numpy())
        table.insert(0,"prompt_id",raw.prompt_id.to_numpy())
        tables.append(table)
    return pd.concat(tables,ignore_index=True)


def global_importance(values, column_mass, raw, encoded, taxonomy, assignments):
    """Row-weighted cohort summaries; no pooling of model/class units or sources."""
    values, column_mass = np.asarray(values), np.asarray(column_mass)
    if values.shape != column_mass.shape or values.shape != (len(raw),len(encoded.feature_ids)):
        raise ArtifactError("Feature contribution, row, and schema shape mismatch")
    flags = assignments.pivot(index=["prompt_id","source"],columns="feature_id",values="input_review_flag")
    flags = flags.reindex(pd.MultiIndex.from_frame(raw[["prompt_id","source"]]))[list(encoded.feature_ids)].to_numpy(dtype=bool)
    records = []
    cohorts = [("all_selected",np.ones(len(raw),dtype=bool))]
    cohorts += [(source,raw.source.eq(source).to_numpy()) for source in sorted(raw.source.unique())]
    for cohort,mask in cohorts:
        v, mass, f = values[mask],column_mass[mask],flags[mask]
        count = int(mask.sum())
        ranks = np.argsort(-np.abs(v).mean(axis=0),kind="stable")
        for rank,j in enumerate(ranks,1):
            fid = encoded.feature_ids[j]
            feature = taxonomy.features[fid]
            flagged = f[:,j]
            records.append({"cohort":cohort,"rows":count,"prompt_groups":int(raw.loc[mask,"prompt_id"].nunique()),
                            "rank":rank,"feature_id":fid,"name":feature.definition["name"],"dimension":feature.dimension,
                            "response_type":feature.definition["type"],"mean_abs_contribution":float(np.abs(v[:,j]).mean()),
                            "mean_signed_contribution":float(v[:,j].mean()),
                            "mean_absolute_encoded_column_mass":float(mass[:,j].mean()),
                            "positive_rows":int((v[:,j]>0).sum()),"negative_rows":int((v[:,j]<0).sum()),
                            "zero_rows":int((v[:,j]==0).sum()),"input_review_rows":int(flagged.sum()),
                            "mean_abs_review_flagged":float(np.abs(v[flagged,j]).mean()) if flagged.any() else None,
                            "mean_abs_unflagged":float(np.abs(v[~flagged,j]).mean()) if (~flagged).any() else None})
    return pd.DataFrame(records)


def top_drivers(values, raw, encoded, taxonomy, assignments, top_k=10):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    records = []
    prompts, sources = raw.prompt_id.to_numpy(),raw.source.to_numpy()
    for i,row in enumerate(np.asarray(values)):
        for rank,j in enumerate(np.argsort(-np.abs(row),kind="stable")[:top_k],1):
            fid = encoded.feature_ids[j]
            feature = taxonomy.features[fid]
            records.append({"prompt_id":int(prompts[i]),"source":sources[i],
                            "feature_id":fid,"name":feature.definition["name"],"dimension":feature.dimension,
                            "rank":rank,"contribution":float(row[j])})
    return pd.DataFrame(records).merge(assignments,on=["prompt_id","source","feature_id"],validate="many_to_one")
