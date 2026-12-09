"""Load and validate local taxonomy, corpus, and binary classifier artifacts."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from storyscope.research.normalization import Assignment, normalize_assignment
from storyscope.utils.feature_encoder import (
    build_feature_type_map, encode_features, get_taxonomy_feature_ids,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("human", "claude", "deepseek", "gemini", "gpt", "kimi")
METADATA_COLUMNS = ("prompt_id", "story_title", "source")
FEATURE_TYPES = {"binary", "categorical", "ordinal", "scale", "multi_select"}


class ArtifactError(ValueError):
    """An artifact cannot be safely interpreted with the supplied schema."""


@dataclass(frozen=True)
class ArtifactPaths:
    taxonomy: Path = REPO_ROOT / "data/taxonomy.json"
    corpus: Path = REPO_ROOT / "data/storyscope_features.parquet"
    full_model: Path = REPO_ROOT / "data/models/binary_full.json"
    narrative_model: Path = REPO_ROOT / "data/models/binary_narrative.json"


def fingerprint(path: Path) -> dict:
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


@dataclass(frozen=True)
class Feature:
    dimension: str
    aspect: str
    definition: dict


@dataclass
class Taxonomy:
    document: dict
    dimensions: dict
    features: dict[str, Feature]

    def encoded_columns(self, variant: str) -> list[str]:
        """Use the shipped encoder itself to establish column order."""
        ids = get_taxonomy_feature_ids(self.dimensions, variant)
        empty = pd.DataFrame({fid: pd.Series(dtype=object) for fid in ids})
        _, columns = encode_features(empty, ids, build_feature_type_map(self.dimensions),
                                     mode="multi_hot")
        return columns


def load_taxonomy(path: Path) -> Taxonomy:
    with Path(path).open(encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("feature_taxonomy"), dict):
        raise ArtifactError("Taxonomy must contain a feature_taxonomy object")
    dimensions = document["feature_taxonomy"]
    features = {}
    dimension_counts = {}
    type_counts = {}
    for dimension, data in dimensions.items():
        if not isinstance(data, dict) or not isinstance(data.get("aspects"), dict):
            raise ArtifactError(f"Dimension {dimension!r} must contain an aspects object")
        dimension_counts[dimension] = 0
        for aspect, aspect_data in data["aspects"].items():
            if not isinstance(aspect_data, dict) or not isinstance(aspect_data.get("features"), list):
                raise ArtifactError(f"Aspect {dimension}/{aspect} must contain a features list")
            for definition in aspect_data["features"]:
                if not isinstance(definition, dict):
                    raise ArtifactError(f"Invalid feature in {dimension}/{aspect}")
                fid = definition.get("id")
                if not isinstance(fid, str) or not fid.strip():
                    raise ArtifactError(f"Missing feature ID in {dimension}/{aspect}")
                if fid in features:
                    raise ArtifactError(f"Duplicate feature ID: {fid}")
                for key in ("name", "question", "detection_method"):
                    if not isinstance(definition.get(key), str) or not definition[key].strip():
                        raise ArtifactError(f"Feature {fid} requires a nonempty {key}")
                kind = definition.get("type")
                if not isinstance(kind, str) or kind not in FEATURE_TYPES:
                    raise ArtifactError(f"Feature {fid} has unsupported type {kind!r}")
                values = definition.get("values")
                if not isinstance(values, list) or not values:
                    raise ArtifactError(f"Feature {fid} needs a nonempty values list")
                if any(isinstance(value, (dict, list)) or value is None for value in values):
                    raise ArtifactError(f"Feature {fid} has invalid allowed values")
                labels = [str(value) for value in values]
                if len(set(labels)) != len(labels) or any(not label.strip() for label in labels):
                    raise ArtifactError(f"Feature {fid} has duplicate or blank allowed values")
                if kind == "binary" and len(labels) != 2:
                    raise ArtifactError(f"Binary feature {fid} must have exactly two values")
                if kind == "multi_select" and any("|" in label for label in labels):
                    raise ArtifactError(f"Multi-select feature {fid} contains the pipe delimiter")
                features[fid] = Feature(dimension, aspect, definition)
                dimension_counts[dimension] += 1
                type_counts[kind] = type_counts.get(kind, 0) + 1
    if not features:
        raise ArtifactError("Taxonomy contains no features")
    metadata = document.get("taxonomy_metadata")
    if not isinstance(metadata, dict):
        raise ArtifactError("Taxonomy requires taxonomy_metadata")
    for key, actual in (("total_features", len(features)),
                        ("dimension_coverage", dimension_counts),
                        ("feature_type_counts", type_counts)):
        if metadata.get(key) != actual:
            raise ArtifactError(f"Taxonomy metadata mismatch for {key}: expected {actual!r}")
    return Taxonomy(document, dimensions, features)


@dataclass
class BinaryModel:
    booster: xgb.Booster
    feature_ids: tuple[str, ...]
    encoded_columns: tuple[str, ...]
    column_feature_ids: tuple[str, ...]


@dataclass
class ArtifactBundle:
    paths: ArtifactPaths
    taxonomy: Taxonomy
    raw_vectors: pd.DataFrame
    models: dict[str, BinaryModel]
    fingerprints: dict[str, dict]

    def assignments_for_row(self, position: int) -> dict[str, Assignment]:
        """Inspect one vector by positional row index; never mutate raw cells."""
        row = self.raw_vectors.iloc[position]
        return {fid: normalize_assignment(row[fid], feature.definition)
                for fid, feature in self.taxonomy.features.items()}


def load_artifacts(paths: ArtifactPaths | None = None) -> ArtifactBundle:
    """Load an offline bundle, rejecting structural or model incompatibilities.

    Missing/unknown feature *values* are audit findings. Missing feature columns,
    unknown sources, ambiguous row identities, and wrong model schemas are errors.
    """
    paths = paths or ArtifactPaths()
    artifact_paths = {
        "taxonomy": paths.taxonomy, "corpus": paths.corpus,
        "binary_full": paths.full_model, "binary_narrative": paths.narrative_model,
    }
    fingerprints = {name: fingerprint(path) for name, path in artifact_paths.items()}
    taxonomy = load_taxonomy(paths.taxonomy)
    columns = pq.ParquetFile(paths.corpus).schema_arrow.names
    if len(set(columns)) != len(columns):
        raise ArtifactError("Corpus contains duplicate column names")
    expected = set(METADATA_COLUMNS) | set(taxonomy.features)
    if set(columns) != expected:
        raise ArtifactError(f"Corpus columns mismatch: missing={sorted(expected - set(columns))}, "
                            f"unexpected={sorted(set(columns) - expected)}")
    raw = pd.read_parquet(paths.corpus)
    if raw.empty:
        raise ArtifactError("Corpus contains no vectors")
    if raw[list(METADATA_COLUMNS)].isna().any().any():
        raise ArtifactError("Corpus contains missing row metadata")
    if not pd.api.types.is_integer_dtype(raw["prompt_id"]) or raw["prompt_id"].lt(0).any():
        raise ArtifactError("Corpus prompt_id must contain nonnegative integers")
    if not raw["story_title"].map(lambda title: isinstance(title, str) and bool(title.strip())).all():
        raise ArtifactError("Corpus story_title must contain nonempty strings")
    if not raw["source"].map(lambda source: isinstance(source, str)).all():
        raise ArtifactError("Corpus source labels must be strings")
    unknown = set(raw["source"].unique()) - set(SOURCES)
    if unknown:
        raise ArtifactError(f"Corpus contains unknown source labels: {sorted(unknown)}")
    if raw.duplicated(["prompt_id", "source"]).any():
        raise ArtifactError("Corpus contains duplicate (prompt_id, source) identities")
    for fid in taxonomy.features:
        if not raw[fid].dropna().map(lambda value: isinstance(value, str)).all():
            raise ArtifactError(f"Corpus feature {fid} must contain strings or nulls")

    models = {}
    for variant, path in (("full", paths.full_model), ("narrative", paths.narrative_model)):
        booster = xgb.Booster()
        booster.load_model(path)
        config = json.loads(booster.save_config())["learner"]
        if config["objective"]["name"] != "binary:logistic":
            raise ArtifactError(f"{variant} model must have binary:logistic objective")
        if int(config["learner_model_param"].get("num_target", "1")) != 1:
            raise ArtifactError(f"{variant} model must have a single prediction target")
        expected_columns = taxonomy.encoded_columns(variant)
        if len(set(expected_columns)) != len(expected_columns):
            raise ArtifactError(f"{variant} taxonomy produces duplicate encoded column names")
        actual = booster.feature_names
        if actual != expected_columns or booster.num_features() != len(expected_columns):
            first = next((i for i, (a, b) in enumerate(zip(actual or [], expected_columns))
                          if a != b), min(len(actual or []), len(expected_columns)))
            raise ArtifactError(f"{variant} model encoded columns mismatch at position {first}: "
                                f"expected {len(expected_columns)}, got {booster.num_features()}")
        ids = get_taxonomy_feature_ids(taxonomy.dimensions, variant)
        # Build the mapping structurally: feature IDs/values may contain '__'.
        column_ids = tuple(fid for fid in ids for _ in (
            taxonomy.features[fid].definition["values"]
            if taxonomy.features[fid].definition["type"] == "multi_select" else [None]))
        models[variant] = BinaryModel(booster, tuple(ids), tuple(expected_columns), column_ids)
    # Catch accidental replacement of a file while the bundle was being loaded.
    if fingerprints != {name: fingerprint(path) for name, path in artifact_paths.items()}:
        raise ArtifactError("Artifacts changed while loading; retry with stable input files")
    return ArtifactBundle(paths, taxonomy, raw, models, fingerprints)
