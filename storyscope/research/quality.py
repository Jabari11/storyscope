"""Source-specific quality census and exhaustive binary encoder round trips."""

from collections import Counter

import numpy as np
import pandas as pd

from storyscope.research.artifacts import SOURCES
from storyscope.research.inference import apply_fdr, component_interval, group_totals, probability_contrasts
from storyscope.research.normalization import normalize_assignment
from storyscope.research.statistical_normalization import QUALITY_STATUSES
from storyscope.utils.feature_encoder import build_feature_type_map, encode_features


def binary_roundtrips(corpus) -> list[dict]:
    fmap = build_feature_type_map(corpus.taxonomy.dimensions)
    result = []
    for fid, feature in corpus.taxonomy.features.items():
        definition = feature.definition
        if definition["type"] != "binary":
            continue
        allowed = list(map(str, definition["values"]))
        fixtures = pd.DataFrame({fid: [*allowed, "n/a", None]})
        encoded, _ = encode_features(fixtures, [fid], fmap, mode="multi_hot")
        expected = np.array([0, 1, -1, np.nan], dtype=float)
        if not np.allclose(encoded[:, 0], expected, equal_nan=True):
            raise ValueError(f"Binary encoding contract failed for {fid}")
        view = corpus.view(fid)
        raw = [item["raw"] for item in view.catalog]
        observed, _ = encode_features(pd.DataFrame({fid: raw}), [fid], fmap, mode="multi_hot")
        observations = []
        for item, code in zip(view.catalog, observed[:, 0]):
            decoded = None if np.isnan(code) else ("n/a" if code == -1 else allowed[int(code)])
            observations.append({"raw": item["raw"], "count": item["count"],
                                 "source_counts": item["source_counts"],
                                 "classifier_code": None if np.isnan(code) else int(code),
                                 "classifier_decoded": decoded, "statistical_decoded": item["canonical"],
                                 "statistical_status": item["status"]})
        result.append({"feature": fid, "labels_in_encoder_order": allowed,
                       "literal_yes_no": set(allowed) == {"yes", "no"},
                       "positive_label_assumed": False,
                       "synthetic_roundtrip_passed": True, "observed_values": observations})
    return result


def quality_report(corpus, bootstrap, *, fdr="by", features=None, progress=None) -> dict:
    rows, feature_reports = [], {}
    raw = corpus.raw
    prompts = np.sort(raw.prompt_id.unique())
    groups = np.searchsorted(prompts, raw.prompt_id.to_numpy())
    for index, fid in enumerate(features or corpus.taxonomy.features):
        view = corpus.view(fid)
        legacy_by_source = {source: Counter({status: 0 for status in QUALITY_STATUSES}) for source in SOURCES}
        methods_by_source={source:Counter() for source in SOURCES}
        for item in view.catalog:
            legacy = normalize_assignment(item["raw"], corpus.taxonomy.features[fid].definition)
            item["legacy_status"] = legacy.status
            for source, n in item["source_counts"].items():
                legacy_by_source[source][legacy.status] += n
                for method in item["methods"]:
                    methods_by_source[source][method]+=n
        by_source = {}
        for source in SOURCES:
            mask = raw.source.eq(source).to_numpy()
            by_source[source] = {status: int(np.sum(view.statuses[mask] == j)) for j,status in enumerate(QUALITY_STATUSES)}
        feature_reports[fid] = {"statistical_status_counts_by_source": by_source,
                                "legacy_status_counts_by_source": {source: dict(counts) for source,counts in legacy_by_source.items()},
                                "normalization_methods_by_source":{source:dict(counts) for source,counts in methods_by_source.items()},
                                "method_counts_are_nonexclusive":True,
                                "value_catalog": view.catalog}
        values = np.eye(len(QUALITY_STATUSES))[view.statuses]
        h = raw.source.eq("human").to_numpy()
        hg = group_totals(values[h], groups[h], len(prompts))
        for source in ("pooled", *SOURCES[1:]):
            a = (raw.source.ne("human") if source == "pooled" else raw.source.eq(source)).to_numpy()
            ag = group_totals(values[a], groups[a], len(prompts))
            stats = probability_contrasts(hg, ag, prompts, bootstrap)
            if stats["status"] == "insufficient_data":
                rows.append({"feature":fid,"source":source,"design":"quality_state_association",
                             "status":"insufficient_data","categories":[],"omnibus":{"p":None}})
                continue
            ci = stats["difference_ci"]
            rows.append({"feature": fid, "source": source, "design": "quality_state_association",
                         "omnibus": stats["omnibus"], "discrimination": stats["discrimination"],
                         "categories": [{"label": status, "human_count": stats["human_counts"][j],
                                          "ai_count": stats["ai_counts"][j],
                                          "human_denominator": stats["human_n"], "ai_denominator": stats["ai_n"],
                                          "ai_minus_human": stats["ai_minus_human"][j],
                                          "ci": component_interval(ci,j),
                                          "p": stats["category_p_values"][j]}
                                         for j,status in enumerate(QUALITY_STATUSES)]})
        if progress:
            progress(index+1, fid)
    thematic = {}
    if "PLT_THM_004" in feature_reports:
        tokens = {source: Counter() for source in SOURCES}
        partial = Counter()
        for item in feature_reports["PLT_THM_004"]["value_catalog"]:
            legacy = normalize_assignment(item["raw"], corpus.taxonomy.features["PLT_THM_004"].definition)
            for source,n in item["source_counts"].items():
                if legacy.status == "partially_recognized":
                    partial[source] += n
                for token in legacy.unrecognized:
                    tokens[source][token] += n
        thematic = {"legacy_partially_recognized_by_source": {source: partial[source] for source in SOURCES},
                    "legacy_partially_recognized_total": sum(partial.values()),
                    "unrecognized_tokens_by_source": {source: dict(counts.most_common()) for source,counts in tokens.items()},
                    "interpretation": "Schema/answer mismatch, not confirmed thematic absence; primary statistics exclude whole partially recognized responses"}
    return {"normalization_policy": corpus.policy, "features": feature_reports,
            "authorship_associations": rows, "multiplicity": apply_fdr(rows, fdr),
            "binary_verification": binary_roundtrips(corpus), "thematic_domains": thematic}
