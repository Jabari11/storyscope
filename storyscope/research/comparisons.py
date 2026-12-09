"""Ordinary and premise-matched feature comparisons with explicit denominators."""

import numpy as np
from scipy.stats import norm

from storyscope.research.artifacts import SOURCES
from storyscope.research.inference import component_interval, group_totals, intervals, probability_contrasts, reported_p
from storyscope.research.statistical_normalization import QUALITY_STATUSES


def _summary(corpus, fid, indices):
    view = corpus.view(fid)
    eligible = indices[view.eligible[indices]]
    result = {"selected_rows": len(indices), "eligible_rows": len(eligible),
              "excluded_rows": len(indices)-len(eligible),
              "status_counts": {status: int(np.sum(view.statuses[indices] == i))
                                for i, status in enumerate(QUALITY_STATUSES)}}
    kind = corpus.taxonomy.features[fid].definition["type"]
    if kind in {"ordinal", "scale"} and len(eligible):
        codes = view.codes[eligible]
        quantiles = np.quantile(codes, [.25, .5, .75], method="inverted_cdf").astype(int)
        result["ordered_quantile_labels"] = [view.labels[code] for code in quantiles]
        if kind == "scale":
            values = corpus.numeric_labels(fid)[codes]
            result.update(mean=float(values.mean()), median=float(np.median(values)),
                          min=float(values.min()), max=float(values.max()))
    return result


def paired_indices(corpus, source, mask, filter_mode="both", completeness="available"):
    if filter_mode not in {"both", "human_anchor"}:
        raise ValueError("Matched filter mode must be both or human_anchor")
    if completeness not in {"available", "complete"}:
        raise ValueError("Completeness must be available or complete")
    import pandas as pd
    raw = corpus.raw
    key = (source, completeness)
    if key not in corpus._pairs:
        hi = np.flatnonzero(raw.source.eq("human").to_numpy())
        ai_sources = SOURCES[1:] if source == "pooled" else (source,)
        a = np.flatnonzero(raw.source.isin(ai_sources).to_numpy())
        locations = pd.Index(raw.prompt_id.iloc[hi]).get_indexer(raw.prompt_id.iloc[a])
        good = locations >= 0
        a, h = a[good], hi[locations[good]]
        if completeness == "complete":
            complete = raw.groupby("prompt_id").source.nunique().loc[lambda s: s.eq(len(SOURCES))].index
            good = raw.prompt_id.iloc[h].isin(complete).to_numpy()
            h, a = h[good], a[good]
        corpus._pairs[key] = (h, a)
    h, a = corpus._pairs[key]
    good = mask[h] & (mask[a] if filter_mode == "both" else True)
    return h[good], a[good], len(h)


def compare_feature(corpus, fid, source, bootstrap, *, filters=None, matched=False,
                    completeness="available", matched_filter="both", min_words=None, max_words=None):
    if source not in (*SOURCES[1:], "pooled"):
        raise ValueError("Comparison source must be pooled or a named AI source")
    raw, view = corpus.raw, corpus.view(fid)
    kind = corpus.taxonomy.features[fid].definition["type"]
    mask = corpus.select(filters, min_words=min_words, max_words=max_words)
    pair_coverage = None
    if matched:
        h, a, available = paired_indices(corpus, source, mask, matched_filter, completeness)
        pair_coverage = {"available_before_filters": available, "after_filters": len(h)}
        candidate_h, candidate_a = h, a
        valid = view.eligible[h] & view.eligible[a]
        h, a = h[valid], a[valid]
        pair_coverage.update(eligible_pairs=len(h), excluded_assignment_pairs=int((~valid).sum()),
                             eligible_prompt_groups=int(raw.prompt_id.iloc[h].nunique()))
    else:
        cohort = mask.copy()
        if completeness == "complete":
            complete = raw.groupby("prompt_id").source.nunique().loc[lambda s: s.eq(len(SOURCES))].index
            cohort &= raw.prompt_id.isin(complete).to_numpy()
        candidate_h = np.flatnonzero(cohort & raw.source.eq("human").to_numpy())
        candidate_a = np.flatnonzero(cohort & (raw.source.ne("human") if source == "pooled" else raw.source.eq(source)).to_numpy())
        h, a = candidate_h[view.eligible[candidate_h]], candidate_a[view.eligible[candidate_a]]
    result = {"feature": fid, "name": corpus.taxonomy.features[fid].definition["name"], "type": kind,
              "source": source, "design": "matched_prompt" if matched else "ordinary_marginal",
              "normalization_policy": corpus.policy, "filters": filters or [],
              "completeness": completeness, "matched_filter": matched_filter if matched else None,
              "human": _summary(corpus, fid, candidate_h), "ai": _summary(corpus, fid, candidate_a),
              "pair_coverage": pair_coverage,
              "length_filter": {"min": min_words, "max": max_words, "coverage": corpus.length_provenance}}
    if matched:
        for key,indices in (("human",h),("ai",a)):
            summary=result[key]
            summary["individually_eligible_rows"]=summary["eligible_rows"]
            summary["excluded_due_to_counterpart"]=summary["eligible_rows"]-len(indices)
            summary["eligible_rows"]=len(indices)
            summary["excluded_rows"]=summary["selected_rows"]-len(indices)
    if not len(h) or not len(a):
        return {**result, "status": "insufficient_data", "categories": []}
    prompt_ids = np.unique(raw.prompt_id.iloc[np.concatenate([candidate_h, candidate_a])].to_numpy())
    hg = np.searchsorted(prompt_ids, raw.prompt_id.iloc[h].to_numpy())
    ag = np.searchsorted(prompt_ids, raw.prompt_id.iloc[a].to_numpy())
    human = group_totals(view.values[h], hg, len(prompt_ids))
    ai = group_totals(view.values[a], ag, len(prompt_ids))
    stats = probability_contrasts(human, ai, prompt_ids, bootstrap, multi=kind == "multi_select")
    result.update(status=stats["status"], prompt_clusters=stats["prompt_clusters"], omnibus=stats["omnibus"],
                  discrimination=stats["discrimination"])
    result["categories"] = []
    ci = stats["difference_ci"]
    for j, label in enumerate(view.labels):
        result["categories"].append({
            "label": label, "human_count": stats["human_counts"][j], "ai_count": stats["ai_counts"][j],
            "human_denominator": len(h), "ai_denominator": len(a),
            "human_proportion": stats["human_proportions"][j], "ai_proportion": stats["ai_proportions"][j],
            "ai_minus_human": stats["ai_minus_human"][j],
            "ci": component_interval(ci,j),
            "p": stats["category_p_values"][j],
            "support_warning": "rare_or_unobserved_category" if min(stats["human_counts"][j], stats["ai_counts"][j]) < 5 else None,
        })
    if matched:
        if kind == "multi_select":
            result["transitions"] = [{"label": label,
                                      "added_in_ai": int(((view.values[a, j] == 1) & (view.values[h, j] == 0)).sum()),
                                      "removed_in_ai": int(((view.values[a, j] == 0) & (view.values[h, j] == 1)).sum()),
                                      "both_present": int(((view.values[a, j] == 1) & (view.values[h, j] == 1)).sum()),
                                      "both_absent": int(((view.values[a, j] == 0) & (view.values[h, j] == 0)).sum())}
                                     for j, label in enumerate(view.labels)]
        else:
            k = len(view.labels)
            matrix = np.bincount(view.codes[h]*k+view.codes[a], minlength=k*k).reshape(k, k)
            result["transitions"] = {"rows": "human", "columns": "ai", "labels": list(view.labels),
                                     "counts": matrix.tolist(), "unchanged": int(np.trace(matrix))}
    if kind in {"ordinal", "scale"}:
        levels = corpus.numeric_labels(fid)
        difference = levels[view.codes[a]]-levels[view.codes[h]] if matched else None
        bph, bpa = stats["_bootstrap_human"], stats["_bootstrap_ai"]
        if matched:
            # Each selected pair contributes once; pooled pairs are clustered
            # by prompt, so repeated human counterparts are not independent.
            effect_values = np.sign(difference) if kind == "ordinal" else difference
            grouped = np.bincount(hg, weights=effect_values, minlength=len(prompt_ids))
            denoms = np.bincount(hg, minlength=len(prompt_ids))
            weights = bootstrap.weights(prompt_ids)
            with np.errstate(divide="ignore", invalid="ignore"):
                draws = (weights @ grouped)/(weights @ denoms)
            estimate = float(effect_values.mean())
            influence = (grouped-estimate*denoms)/len(h)
            variance = float(influence @ influence * len(prompt_ids)/max(1, len(prompt_ids)-1))
            unique, counts = np.unique(difference, return_counts=True)
            result["paired_differences"] = {"units": "ordered_category_steps" if kind == "ordinal" else "declared_scale_units",
                                             "histogram": [{"difference": float(x), "count": int(n)} for x,n in zip(unique,counts)],
                                             "median": float(np.median(difference)), "mean": float(difference.mean()),
                                             "ordinal_spacing_caveat": kind == "ordinal"}
            metric = "net_increase_rate" if kind == "ordinal" else "paired_mean_difference"
        else:
            ph, pa = np.array(stats["human_proportions"]), np.array(stats["ai_proportions"])
            if kind == "scale":
                estimate = float((pa-ph) @ levels)
                draws = (bpa-bph) @ levels
                influence = stats["_scores"] @ levels
                metric = "mean_difference"
            else:
                signs = np.sign(levels[None, :]-levels[:, None])
                estimate = float(ph @ signs @ pa)
                draws = np.einsum("bi,ij,bj->b", bph, signs, bpa)
                hd, ad = human.toarray(), ai.toarray()
                sh = (hd[:, :-1]-hd[:, -1:]*ph)/len(h)
                sa = (ad[:, :-1]-ad[:, -1:]*pa)/len(a)
                influence = sh @ (signs @ pa) + sa @ (ph @ signs)
                metric = "rank_biserial_ai_higher"
            variance = float(influence @ influence * len(prompt_ids)/max(1, len(prompt_ids)-1))
        p = reported_p(2*norm.sf(abs(estimate)/np.sqrt(variance))) if stats["status"]=="estimated" and variance > 1e-20 else None
        result["ordered_effect"] = {"metric": metric, "estimate": estimate, "ci": intervals(draws, estimate), "p": p,
                                     "positive_direction": "higher values in AI"}
    return result
