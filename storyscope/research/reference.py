"""Reference vectors, typed statistical views, filters, and prompt relationships."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, METADATA_COLUMNS, SOURCES, Taxonomy, load_taxonomy
from storyscope.research.statistical_normalization import QUALITY_STATUSES, decode, numeric_value


@dataclass
class FeatureView:
    labels: tuple[str, ...]
    values: np.ndarray
    eligible: np.ndarray
    statuses: np.ndarray
    catalog: list[dict]
    # Single-valued codes are meaningful as order ONLY for ordinal/scale.
    codes: np.ndarray | None


class ReferenceCorpus:
    def __init__(self, raw: pd.DataFrame, taxonomy: Taxonomy, policy: str = "strict"):
        if policy not in {"strict", "legacy"}:
            raise ArtifactError("Unknown statistical normalization policy")
        self.raw = raw.copy(deep=False).reset_index(drop=True)
        self.taxonomy, self.policy = taxonomy, policy
        expected = set(METADATA_COLUMNS) | set(taxonomy.features)
        if set(raw.columns) != expected or raw.columns.duplicated().any():
            raise ArtifactError("Reference corpus columns do not match the taxonomy")
        if raw.empty or raw[list(METADATA_COLUMNS)].isna().any().any():
            raise ArtifactError("Empty corpus or missing identity metadata")
        if not pd.api.types.is_integer_dtype(raw.prompt_id) or raw.prompt_id.lt(0).any():
            raise ArtifactError("Prompt IDs must be nonnegative integers")
        if not set(raw.source.unique()) <= set(SOURCES):
            raise ArtifactError("Unknown source labels")
        if raw.duplicated(["prompt_id", "source"]).any():
            raise ArtifactError("Duplicate prompt/source identity")
        if raw.groupby("prompt_id").story_title.nunique().gt(1).any():
            raise ArtifactError("A prompt ID maps to inconsistent titles")
        self._views = {}
        self._pairs = {}
        self.lengths = None
        self.length_provenance = None

    @classmethod
    def load(cls, corpus: Path, taxonomy: Path, policy="strict"):
        return cls(pd.read_parquet(corpus), load_taxonomy(taxonomy), policy)

    def view(self, fid: str) -> FeatureView:
        if fid in self._views:
            return self._views[fid]
        definition = self.taxonomy.features[fid].definition
        labels = tuple(str(value) for value in definition["values"])
        series = self.raw[fid]
        if not series.dropna().map(lambda value: isinstance(value, str)).all():
            raise ArtifactError(f"Feature {fid} must contain raw strings or nulls")
        raw_codes, unique = pd.factorize(series, sort=False)
        results = [decode(value, definition, self.policy) for value in unique]
        results.append(decode(None, definition, self.policy))
        # Factorize's -1 indexes the missing entry at the end.
        eligible = np.array([item.eligible for item in results])[raw_codes]
        statuses = np.array([QUALITY_STATUSES.index(item.status) for item in results], dtype=np.int8)[raw_codes]
        lookup = np.zeros((len(results), len(labels)), dtype=np.float32)
        for i, result in enumerate(results):
            lookup[i] = [float(label in result.values) for label in labels]
        values = lookup[raw_codes]
        codes = None if definition["type"] == "multi_select" else np.argmax(values, axis=1).astype(np.int16)
        if codes is not None:
            codes[~eligible] = -1
        catalog = []
        for i, result in enumerate(results):
            mask = raw_codes == (i if i < len(unique) else -1)
            if not mask.any():
                continue
            catalog.append({"raw": str(unique[i]) if i < len(unique) else None,
                            "canonical": list(result.values), "status": result.status,
                            "methods": list(result.methods), "unknown": list(result.unknown),
                            "proposals": list(result.proposals), "count": int(mask.sum()),
                            "source_counts": self.raw.loc[mask, "source"].value_counts().astype(int).to_dict()})
        view = FeatureView(labels, values, eligible, statuses, catalog, codes)
        self._views[fid] = view
        return view

    def numeric_labels(self, fid: str) -> np.ndarray:
        definition = self.taxonomy.features[fid].definition
        if definition["type"] == "ordinal":
            return np.arange(len(definition["values"]), dtype=float)
        if definition["type"] != "scale":
            raise ArtifactError(f"Feature {fid} is nominal, not a numerical scale")
        values = [numeric_value(str(label)) for label in definition["values"]]
        if any(value is None for value in values) or len(set(values)) != len(values):
            raise ArtifactError(f"Scale {fid} lacks unique explicit numeric levels")
        return np.array(values, dtype=float)

    def select(self, filters: list[dict] | None = None, *, min_words=None, max_words=None) -> np.ndarray:
        mask = np.ones(len(self.raw), dtype=bool)
        for condition in filters or []:
            fid = condition["feature"]
            view = self.view(fid)
            op = condition.get("op", "in")
            wanted = condition.get("values", [])
            if op == "between":
                levels = self.numeric_labels(fid)
                values = levels[np.maximum(view.codes, 0)]
                chosen = (values >= float(condition["min"])) & (values <= float(condition["max"]))
            elif op in {"in", "contains_any", "contains_all"}:
                canonical = []
                for value in wanted:
                    result = decode(str(value), self.taxonomy.features[fid].definition, "strict")
                    if not result.eligible or len(result.values) != 1:
                        raise ArtifactError(f"Invalid filter value {value!r} for {fid}")
                    canonical.append(view.labels.index(result.values[0]))
                if not canonical:
                    raise ArtifactError("A filter requires at least one value")
                selected = view.values[:, canonical] > 0
                chosen = selected.all(axis=1) if op == "contains_all" else selected.any(axis=1)
            else:
                raise ArtifactError(f"Unsupported filter operation {op}")
            mask &= view.eligible & chosen
        if min_words is not None or max_words is not None:
            if self.lengths is None:
                raise ArtifactError("Length filtering requires reliable source-specific length metadata")
            mask &= np.isfinite(self.lengths)
            if min_words is not None:
                mask &= self.lengths >= min_words
            if max_words is not None:
                mask &= self.lengths <= max_words
        return mask

    def attach_lengths(self, metadata: pd.DataFrame) -> dict:
        required = {"prompt_id", "source", "word_count", "measurement"}
        if not required <= set(metadata):
            raise ArtifactError(f"Length metadata requires {sorted(required)}")
        metadata = metadata.copy()
        metadata["word_count"] = pd.to_numeric(metadata.word_count,errors="raise")
        if not set(metadata.source)<=set(SOURCES):
            raise ArtifactError("Unknown source in length metadata")
        if metadata.duplicated(["prompt_id", "source"]).any():
            raise ArtifactError("Duplicate length metadata identities")
        valid_methods = {"source_text_whitespace_tokens", "published_human_word_count"}
        if not set(metadata.measurement) <= valid_methods:
            raise ArtifactError("Length measurement provenance is not recognized")
        if metadata[list(required)].isna().any().any() or not np.isfinite(metadata.word_count).all() or metadata.word_count.le(0).any():
            raise ArtifactError("Lengths and provenance must be present and positive")
        if ((metadata.measurement == "published_human_word_count") & metadata.source.ne("human")).any():
            raise ArtifactError("A human reference length cannot be assigned to an AI story")
        join = self.raw[list(METADATA_COLUMNS)].merge(metadata[list(required)], on=["prompt_id", "source"],
                                                     how="left", validate="one_to_one")
        self.lengths = join.word_count.to_numpy(dtype=float)
        self.length_provenance = {"covered_rows": int(join.word_count.notna().sum()), "total_rows": len(join),
                                  "measurements": metadata.measurement.value_counts().astype(int).to_dict()}
        return self.length_provenance

    def prompt_relationships(self, dev: pd.DataFrame | None = None) -> dict:
        counts = self.raw.groupby("prompt_id").source.nunique()
        result = {
            "interpretation": "Matched premise: human original and AI stories generated from its reverse-engineered prompt; not revisions or randomized treatments",
            "evidence": ["data/README.md prompt_id schema", "storyscope/1_story_generation/generate_stories.py metadata",
                         "https://arxiv.org/html/2604.03136v1#S2", "https://huggingface.co/datasets/jjrussell10/storyscope"],
            "rows": len(self.raw), "prompt_count": len(counts),
            "unique_prompt_source": True, "title_consistent_within_prompt": True,
            "groups_by_source_count": {str(key): int(value) for key, value in counts.value_counts().sort_index().items()},
            "complete_groups": int(counts.eq(len(SOURCES)).sum()),
            "incomplete_groups": int(counts.ne(len(SOURCES)).sum()),
            "pair_counts": {},
        }
        human = set(self.raw.loc[self.raw.source.eq("human"), "prompt_id"])
        for source in SOURCES[1:]:
            ai = set(self.raw.loc[self.raw.source.eq(source), "prompt_id"])
            result["pair_counts"][source] = {"paired": len(human & ai), "human_only": len(human-ai), "ai_only": len(ai-human)}
        if dev is not None:
            if dev.prompt_id.duplicated().any():
                raise ArtifactError("Duplicate development prompt IDs")
            joined = self.raw.merge(dev[["prompt_id", "title", "prompt"]], on="prompt_id", how="inner", validate="many_to_one")
            if joined.empty or joined.story_title.ne(joined.title).any() or joined.prompt.fillna("").eq("").any():
                raise ArtifactError("Development metadata does not corroborate prompt identities")
            result["development_crosscheck"] = {"prompts": int(joined.prompt_id.nunique()), "rows": len(joined),
                                                   "titles_agree": True, "prompts_present": True}
        return result


def development_lengths(dev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in dev.iterrows():
        if pd.notna(row.get("human_word_count")):
            rows.append({"prompt_id": int(row.prompt_id), "source": "human", "word_count": float(row.human_word_count),
                         "measurement": "published_human_word_count"})
        for source in SOURCES[1:]:
            text = row.get(f"story_{source}")
            if isinstance(text, str) and text.strip():
                rows.append({"prompt_id": int(row.prompt_id), "source": source, "word_count": len(text.split()),
                             "measurement": "source_text_whitespace_tokens"})
    return pd.DataFrame(rows)
