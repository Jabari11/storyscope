"""Prompt-cluster resampling, distribution effects, and multiplicity control."""

from collections import OrderedDict
import hashlib

import numpy as np
from scipy import sparse
from scipy.special import rel_entr
from scipy.stats import chi2, norm


def reported_p(value: float) -> float:
    """Conservative reporting floor avoids representing tail underflow as p=0."""
    return max(1e-300,min(1.0,float(value)))


def component_interval(interval: dict, index: int) -> dict:
    result={**interval,"low":interval["low"][index] if interval["low"] is not None else None,
            "high":interval["high"][index] if interval["high"] is not None else None}
    if result["low"] is not None and abs(result["high"]-result["low"])<1e-14:
        result["status"]="degenerate_empirical_interval"
    return result


def js_divergence(human: np.ndarray, ai: np.ndarray, multi=False) -> np.ndarray:
    if multi:
        human = np.stack([human, 1-human], axis=-1)
        ai = np.stack([ai, 1-ai], axis=-1)
        middle = (human+ai)/2
        return (0.5*(rel_entr(human, middle)+rel_entr(ai, middle)).sum(axis=-1)/np.log(2)).mean(axis=-1)
    middle = (human+ai)/2
    return 0.5*(rel_entr(human, middle)+rel_entr(ai, middle)).sum(axis=-1)/np.log(2)


class ClusterBootstrap:
    def __init__(self, resamples=399, seed=1729):
        if resamples < 99:
            raise ValueError("Use at least 99 bootstrap resamples")
        self.resamples, self.seed = int(resamples), int(seed)
        self._cache = OrderedDict()

    def weights(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        digest = hashlib.sha256(ids.tobytes()).hexdigest()
        key = (len(ids), digest)
        if key not in self._cache:
            seed = int.from_bytes(hashlib.sha256(f"{self.seed}:{digest}".encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            # Draw whole prompts WITH multiplicity, unlike a membership mask.
            weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), self.resamples).astype(np.float64)
            self._cache[key] = weights
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        return self._cache[key]


def group_totals(values: np.ndarray, groups: np.ndarray, group_count: int) -> sparse.csr_matrix:
    """Category/selection counts plus a separate eligible-row denominator."""
    values = np.asarray(values, dtype=float)
    rows, columns = np.nonzero(values)
    data = values[rows, columns]
    result = sparse.coo_matrix((data, (groups[rows], columns)), shape=(group_count, values.shape[1])).tocsr()
    denom = np.bincount(groups, minlength=group_count).reshape(-1, 1)
    return sparse.hstack([result, sparse.csr_matrix(denom)], format="csr")


def intervals(draws: np.ndarray, point, confidence=0.95) -> dict:
    draws = np.asarray(draws)
    if draws.ndim == 1:
        draws = draws[:, None]
    finite = np.isfinite(draws).all(axis=1)
    good = draws[finite]
    if len(good) < max(50, int(0.9*len(draws))):
        return {"level": confidence, "low": None, "high": None, "valid_resamples": int(len(good)),
                "status": "insufficient_defined_resamples", "method": "prompt_cluster_percentile"}
    low, high = np.quantile(good, [(1-confidence)/2, (1+confidence)/2], axis=0)
    scalar = np.asarray(point).ndim == 0
    return {"level": confidence, "low": float(low[0]) if scalar else low.tolist(),
            "high": float(high[0]) if scalar else high.tolist(), "valid_resamples": len(good),
            "status": "degenerate_empirical_interval" if np.allclose(low, high, atol=1e-14) else "estimated",
            "method": "prompt_cluster_percentile"}


def probability_contrasts(human: sparse.csr_matrix, ai: sparse.csr_matrix,
                          prompt_ids: np.ndarray, bootstrap: ClusterBootstrap, multi=False) -> dict:
    h = np.asarray(human.sum(axis=0)).ravel()
    a = np.asarray(ai.sum(axis=0)).ravel()
    nh, na = h[-1], a[-1]
    if not nh or not na:
        return {"status": "insufficient_data", "human_n": int(nh), "ai_n": int(na)}
    ph, pa = h[:-1]/nh, a[:-1]/na
    difference = pa-ph
    weights = bootstrap.weights(prompt_ids)
    bh = np.asarray(human.T @ weights.T).T
    ba = np.asarray(ai.T @ weights.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        bph, bpa = bh[:, :-1]/bh[:, -1:], ba[:, :-1]/ba[:, -1:]
    hd, ad = human.toarray(), ai.toarray()
    scores = (ad[:, :-1]-ad[:, -1:]*pa)/na - (hd[:, :-1]-hd[:, -1:]*ph)/nh
    g = int(((hd[:,-1]+ad[:,-1])>0).sum())
    covariance = scores.T @ scores * (g/(g-1) if g > 1 else 1)
    supported = g >= 30 and nh >= 30 and na >= 30
    p_values = []
    for value, variance in zip(difference, np.diag(covariance)):
        p_values.append(reported_p(2*norm.sf(abs(value)/np.sqrt(variance))) if supported and variance > 1e-20 else None)
    covariance_test = covariance if multi else covariance[:-1, :-1]
    difference_test = difference if multi else difference[:-1]
    rank = int(np.linalg.matrix_rank(covariance_test, tol=1e-14)) if covariance_test.size else 0
    statistic = float(difference_test @ np.linalg.pinv(covariance_test, rcond=1e-12) @ difference_test) if rank else None
    p = reported_p(chi2.sf(max(0, statistic), rank)) if supported and rank else None
    divergence = float(js_divergence(ph, pa, multi))
    return {
        "status": "estimated" if supported else "small_sample_descriptive",
        "human_n": int(nh), "ai_n": int(na), "prompt_clusters": g,
        "resampling_universe_prompts":len(prompt_ids),
        "human_counts": h[:-1].astype(int).tolist(), "ai_counts": a[:-1].astype(int).tolist(),
        "human_proportions": ph.tolist(), "ai_proportions": pa.tolist(),
        "ai_minus_human": difference.tolist(), "difference_ci": intervals(bpa-bph, difference),
        "category_p_values": p_values,
        "omnibus": {"method": "prompt_cluster_wald", "statistic": statistic, "df": rank, "p": p},
        "discrimination": {"metric": "mean_binary_js_bits" if multi else "js_bits",
                           "estimate": divergence,
                           "ci": intervals(js_divergence(bph, bpa, multi), divergence)},
        "_bootstrap_human": bph, "_bootstrap_ai": bpa, "_scores": scores,
    }


def adjust_pvalues(values: list[float | None], method="by") -> list[float | None]:
    """Benjamini–Yekutieli by default; supports dependent exploratory tests."""
    if method not in {"bh", "by"}:
        raise ValueError("FDR method must be bh or by")
    indices = [i for i, value in enumerate(values) if value is not None and np.isfinite(value)]
    result = [None]*len(values)
    if not indices:
        return result
    ordered = sorted(indices, key=lambda i: values[i])
    n = len(ordered)
    factor = sum(1/i for i in range(1, n+1)) if method == "by" else 1
    previous = 1.0
    for rank in range(n, 0, -1):
        index = ordered[rank-1]
        previous = min(previous, float(values[index])*n*factor/rank)
        result[index] = max(0, min(1, previous))
    return result


def apply_fdr(results: list[dict], method="by") -> dict:
    families = {"feature_omnibus": [], "category_contrasts": [], "ordered_contrasts": []}
    for row in results:
        if "omnibus" in row:
            families["feature_omnibus"].append(row["omnibus"])
        families["category_contrasts"].extend(row.get("categories", []))
        if "ordered_effect" in row:
            families["ordered_contrasts"].append(row["ordered_effect"])
    sizes = {}
    for name, objects in families.items():
        values = [obj.get("p") for obj in objects]
        sizes[name] = sum(value is not None for value in values)
        for obj, q in zip(objects, adjust_pvalues(values, method)):
            obj.update(q=q, fdr_family=name, fdr_method=method,
                       significant_fdr_05=q is not None and q <= 0.05)
    return {"method": method, "families": sizes, "confidence_intervals": "pointwise 95%; not simultaneous"}
