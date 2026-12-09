"""Direct standardization to shared narrative-context strata; no model fitting."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import chi2, norm

from storyscope.research.artifacts import SOURCES
from storyscope.research.inference import component_interval, intervals, js_divergence, reported_p


def standardized_comparison(corpus, fid, source, controls, bootstrap, *, filters=None, min_cell=20):
    """Compare all response categories in a fixed balanced overlap population.

    Each stratum must have min_cell eligible rows in both arms. Target weights
    average the two empirical stratum distributions within common support.
    Whole-prompt resampling preserves cross-source dependence. Support and target
    weights stay fixed across draws; intervals are conditional on that target.
    """
    if min_cell < 5:
        raise ValueError("Use at least five observations per arm in adjusted strata")
    if not controls or fid in controls:
        raise ValueError("Controls must be nonempty and exclude the outcome feature")
    raw, outcome = corpus.raw, corpus.view(fid)
    mask = corpus.select(filters) & outcome.eligible
    matrix = []
    for control in controls:
        view = corpus.view(control)
        if view.codes is None:
            raise ValueError("Use single-valued features as standardization controls")
        mask &= view.eligible
        matrix.append(view.codes)
    strata_values = np.column_stack(matrix)
    hmask = mask & raw.source.eq("human").to_numpy()
    amask = mask & (raw.source.ne("human") if source == "pooled" else raw.source.eq(source)).to_numpy()
    selected = np.flatnonzero(hmask | amask)
    base = {"feature": fid, "source": source, "design": "context_standardized",
            "controls": list(controls), "filters": filters or [], "minimum_per_arm_per_stratum": min_cell,
            "human_before_support": int(hmask.sum()), "ai_before_support": int(amask.sum()),
            "target": "equal mixture of human and AI stratum distributions within common support; fixed in bootstrap",
            "causal_interpretation": False, "length_adjusted": False}
    if not len(selected):
        return {**base,"status": "insufficient_common_support","categories": []}
    strata, mapping = np.unique(strata_values[selected], axis=0, return_inverse=True)
    stratum = np.full(len(raw), -1, dtype=int)
    stratum[selected] = mapping
    hn = np.bincount(stratum[hmask], minlength=len(strata))
    an = np.bincount(stratum[amask], minlength=len(strata))
    hg= pd.DataFrame({"stratum":stratum[hmask],"prompt":raw.prompt_id.to_numpy()[hmask]}).groupby("stratum").prompt.nunique()
    ag= pd.DataFrame({"stratum":stratum[amask],"prompt":raw.prompt_id.to_numpy()[amask]}).groupby("stratum").prompt.nunique()
    hp_groups=np.array([hg.get(i,0) for i in range(len(strata))])
    ap_groups=np.array([ag.get(i,0) for i in range(len(strata))])
    support = (hn >= min_cell) & (an >= min_cell) & (hp_groups>=min_cell) & (ap_groups>=min_cell)
    base["minimum_prompt_groups_per_arm_per_stratum"]=min_cell
    base.update(strata_before_support=len(strata), strata_retained=int(support.sum()),
                human_retained=int(hn[support].sum()), ai_retained=int(an[support].sum()))
    if not support.any():
        return {**base,"status": "insufficient_common_support","categories": []}
    keep = np.flatnonzero(support)
    remap = np.full(len(strata), -1, dtype=int)
    remap[keep] = np.arange(len(keep))
    h = np.flatnonzero(hmask & np.isin(stratum, keep))
    a = np.flatnonzero(amask & np.isin(stratum, keep))
    prompt_ids = np.unique(raw.prompt_id.iloc[np.concatenate([h,a])])
    weights = bootstrap.weights(prompt_ids)
    k, s = len(outcome.labels), len(keep)

    def tables(indices):
        groups = np.searchsorted(prompt_ids, raw.prompt_id.iloc[indices])
        si = remap[stratum[indices]]
        values = np.column_stack([outcome.values[indices], np.ones(len(indices))])
        ri, ci = np.nonzero(values)
        table = sparse.coo_matrix((values[ri,ci],(groups[ri],si[ri]*(k+1)+ci)),
                                  shape=(len(prompt_ids),s*(k+1))).tocsr()
        totals = np.asarray(table.sum(axis=0)).reshape(s,k+1)
        draws = np.asarray(table.T @ weights.T).T.reshape(bootstrap.resamples,s,k+1)
        with np.errstate(divide="ignore",invalid="ignore"):
            probabilities = totals[:,:-1]/totals[:,-1:]
            draws = draws[:,:,:-1]/draws[:,:,-1:]
        return totals, probabilities, draws

    ht,hp,bh = tables(h)
    at,ap,ba = tables(a)
    target = .5*(ht[:,-1]/ht[:,-1].sum()+at[:,-1]/at[:,-1].sum())
    ph,pa = target @ hp,target @ ap
    bph = np.einsum("s,bsk->bk",target,bh)
    bpa = np.einsum("s,bsk->bk",target,ba)
    differences, draws = pa-ph,bpa-bph
    good = draws[np.isfinite(draws).all(axis=1)]
    covariance = np.atleast_2d(np.cov(good,rowvar=False)) if len(good)>1 else np.zeros((k,k))
    multi = corpus.taxonomy.features[fid].definition["type"] == "multi_select"
    covtest = covariance if multi else covariance[:-1,:-1]
    delta = differences if multi else differences[:-1]
    rank = int(np.linalg.matrix_rank(covtest,tol=1e-14))
    stat = float(delta @ np.linalg.pinv(covtest,rcond=1e-12) @ delta) if rank else None
    sufficient = len(good)>=.9*bootstrap.resamples and len(prompt_ids)>=30
    p = reported_p(chi2.sf(max(0,stat),rank)) if sufficient and rank else None
    ci = intervals(draws,differences)
    categories = []
    for j,label in enumerate(outcome.labels):
        variance = covariance[j,j]
        categories.append({"label":label,"human_proportion":float(ph[j]),"ai_proportion":float(pa[j]),
                           "human_count":int(ht[:,j].sum()),"ai_count":int(at[:,j].sum()),
                           "human_denominator":len(h),"ai_denominator":len(a),
                           "ai_minus_human":float(differences[j]),
                           "ci":component_interval(ci,j),
                           "support_warning":"rare_or_unobserved_category" if min(ht[:,j].sum(),at[:,j].sum())<5 else None,
                           "p":reported_p(2*norm.sf(abs(differences[j])/np.sqrt(variance))) if sufficient and variance>1e-20 else None})
    base.update(status="estimated" if sufficient else "insufficient_defined_resamples",categories=categories,
                omnibus={"method":"standardized_prompt_bootstrap_wald","statistic":stat,"df":rank,"p":p},
                discrimination={"metric":"mean_binary_js_bits" if multi else "js_bits",
                                "estimate":float(js_divergence(ph,pa,multi)),
                                "ci":intervals(js_divergence(bph,bpa,multi),js_divergence(ph,pa,multi))},
                strata=[{"values":{fid:corpus.view(fid).labels[int(value)] for fid,value in zip(controls,strata[index])},
                         "human_n":int(hn[index]),"ai_n":int(an[index]),"target_weight":float(target[j])}
                        for j,index in enumerate(keep)])
    return base
