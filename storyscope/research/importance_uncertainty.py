"""Prompt-resampled fixed-SHAP summaries and human-reference standardization."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from storyscope.research.artifacts import ArtifactError, SOURCES


DEFAULT_COHORTS=[
    {'name':'all_selected','filters':[]},
    {'name':'first_person','filters':[{'feature':'PER_POV_001','values':['first_person']}]},
    {'name':'third_person','filters':[{'feature':'PER_POV_001','values':['third_person']}]},
    {'name':'fantasy','filters':[{'feature':'SIT_GEN_001','values':['fantasy']}]},
    {'name':'fantasy_first_person','filters':[{'feature':'SIT_GEN_001','values':['fantasy']},{'feature':'PER_POV_001','values':['first_person']}]},
    {'name':'fantasy_third_person','filters':[{'feature':'SIT_GEN_001','values':['fantasy']},{'feature':'PER_POV_001','values':['third_person']}]},
    {'name':'single_focal_character','filters':[{'feature':'PER_FOC_002','values':['single_focal_character']}]},
]


def cohort_masks(corpus, definitions):
    masks={}
    for item in definitions:
        if not isinstance(item,dict):
            raise ArtifactError('Each cohort definition must be an object')
        name=item.get('name')
        if not isinstance(name,str) or not name.strip() or name in masks or not isinstance(item.get('filters',[]),list):
            raise ArtifactError('Cohort definitions require distinct nonempty names and filter arrays')
        masks[name]=corpus.select(item.get('filters',[]))
    if 'all_selected' not in masks or not masks['all_selected'].all():
        raise ArtifactError('Require an unfiltered all_selected cohort')
    return {'all_selected':masks['all_selected'],**{key:value for key,value in masks.items() if key!='all_selected'}}


def source_masks(raw):
    return {'all_sources':np.ones(len(raw),bool),'pooled_ai':raw.source.ne('human').to_numpy(),
            **{source:raw.source.eq(source).to_numpy() for source in SOURCES}}


def fractional_topk(values,k):
    """Average ranks and fractional membership at tied positive top-k boundaries."""
    x=np.asarray(values,dtype=float)
    if k<1 or x.ndim not in (1,2):
        raise ValueError('Use positive top-k and one/two-dimensional importance')
    ranks=rankdata(-x,method='average',axis=-1)
    lower=rankdata(-x,method='min',axis=-1)
    upper=rankdata(-x,method='max',axis=-1)
    member=np.clip((k-lower+1)/(upper-lower+1),0,1)
    return ranks,np.where(x>0,member,0.)


def percentile_columns(draws, *, supported=True):
    draws=np.asarray(draws,dtype=float)
    if draws.ndim!=2:
        raise ArtifactError('Bootstrap summaries require draws by features')
    good=np.isfinite(draws).all(axis=1)
    count=int(good.sum());p=draws.shape[1]
    if not supported or count<max(50,int(np.ceil(.9*len(draws)))):
        status='fewer_than_minimum_prompt_groups' if not supported else 'insufficient_defined_resamples'
        return np.full(p,np.nan),np.full(p,np.nan),np.full(p,status,dtype=object),good
    low,high=np.quantile(draws[good],[.025,.975],axis=0)
    status=np.where(np.abs(high-low)<=1e-14,'degenerate_empirical_interval','estimated')
    return low,high,status,good


@dataclass
class ImportanceEstimate:
    absolute: np.ndarray
    signed: np.ndarray
    absolute_draws: np.ndarray
    signed_draws: np.ndarray
    rows: int
    prompts: int
    uncertainty_prompts: int | None = None


def draw_sums(values, indices, group_index, weights):
    """Aggregate a selected story set, preserving whole-prompt multiplicities."""
    indices=np.asarray(indices,dtype=int)
    p=values.shape[1]
    if not len(indices):
        return np.zeros(p),np.zeros((len(weights),p)),np.zeros(len(weights)),0
    active,inverse=np.unique(group_index[indices],return_inverse=True)
    tally=sparse.coo_matrix((np.ones(len(indices)),(inverse,np.arange(len(indices)))),shape=(len(active),len(indices))).tocsr()
    sums=np.asarray(tally@values[indices])
    w=weights[:,active]
    counts=np.bincount(inverse,minlength=len(active))
    return sums.sum(axis=0),w@sums,w@counts,len(active)


def estimate_rows(values, indices, group_index, weights):
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or not np.isfinite(values).all():
        raise ArtifactError('Fixed SHAP values must be a finite story/feature matrix')
    p=values.shape[1]
    point,sums,denom,prompts=draw_sums(np.concatenate([np.abs(values),values],axis=1),indices,group_index,weights)
    if len(indices):
        point=point/len(indices)
    else:
        point[:]=np.nan
    with np.errstate(divide='ignore',invalid='ignore'):
        draws=sums/denom[:,None]
    return ImportanceEstimate(point[:p],point[p:],draws[:,:p],draws[:,p:],len(indices),prompts)


def summarize_importance(estimate, feature_ids, *, top_k=10,min_prompts=30):
    p=len(feature_ids)
    if len(estimate.absolute)!=p:
        raise ArtifactError('Importance estimate/schema mismatch')
    uncertainty_prompts=estimate.prompts if estimate.uncertainty_prompts is None else estimate.uncertainty_prompts
    supported=uncertainty_prompts>=min_prompts and estimate.rows>0
    low,high,status,good=percentile_columns(estimate.absolute_draws,supported=supported)
    slow,shigh,sstatus,_=percentile_columns(estimate.signed_draws,supported=supported)
    ranks=np.full(p,np.nan);frequency=np.full(p,np.nan);rlo=np.full(p,np.nan);rhi=np.full(p,np.nan)
    if np.isfinite(estimate.absolute).all():
        ranks,_=fractional_topk(estimate.absolute,top_k)
    if supported and good.sum()>=max(50,int(np.ceil(.9*len(good)))):
        dr,dm=fractional_topk(estimate.absolute_draws[good],top_k)
        rlo,rhi=np.quantile(dr,[.025,.975],axis=0)
        frequency=dm.mean(axis=0)
    return pd.DataFrame({'feature_id':feature_ids,'rows':estimate.rows,'prompt_groups':estimate.prompts,
                         'uncertainty_prompt_groups':uncertainty_prompts,
                         'mean_abs_contribution':estimate.absolute,'mean_signed_contribution':estimate.signed,
                         'abs_ci_low':low,'abs_ci_high':high,'abs_interval_status':status,
                         'signed_ci_low':slow,'signed_ci_high':shigh,'signed_interval_status':sstatus,
                         'valid_resamples':int(good.sum()),'point_rank_midrank':ranks,
                         'rank_perturbation_p025':rlo,'rank_perturbation_p975':rhi,
                         'positive_top_k_frequency':frequency,'zero_mean_absolute':estimate.absolute==0})


def estimate_contrast(left,right,feature_ids, *, min_prompts=30):
    left_support=left.prompts if left.uncertainty_prompts is None else left.uncertainty_prompts
    right_support=right.prompts if right.uncertainty_prompts is None else right.uncertainty_prompts
    supported=min(left_support,right_support)>=min_prompts and min(left.rows,right.rows)>0
    delta=left.absolute-right.absolute
    low,high,status,good=percentile_columns(left.absolute_draws-right.absolute_draws,supported=supported)
    signed=left.signed-right.signed
    slow,shigh,_,_=percentile_columns(left.signed_draws-right.signed_draws,supported=supported)
    lr,lm=fractional_topk(left.absolute,10) if np.isfinite(left.absolute).all() else (np.full(len(feature_ids),np.nan),None)
    rr,rm=fractional_topk(right.absolute,10) if np.isfinite(right.absolute).all() else (np.full(len(feature_ids),np.nan),None)
    return pd.DataFrame({'feature_id':feature_ids,'mean_abs_difference':delta,'abs_difference_ci_low':low,'abs_difference_ci_high':high,
                         'mean_signed_difference':signed,'signed_difference_ci_low':slow,'signed_difference_ci_high':shigh,
                         'interval_status':status,'valid_resamples':int(good.sum()),'left_rows':left.rows,'right_rows':right.rows,
                         'left_prompt_groups':left.prompts,'right_prompt_groups':right.prompts,'point_rank_difference':lr-rr})


def rank_similarity(left,right,top_k=10):
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return {'rank_correlation':None,'fractional_topk_jaccard':None}
    lr,lm=fractional_topk(left,top_k);rr,rm=fractional_topk(right,top_k)
    correlation=float(np.corrcoef(lr,rr)[0,1]) if np.std(lr)>0 and np.std(rr)>0 else None
    den=np.maximum(lm,rm).sum()
    return {'rank_correlation':correlation,
            'fractional_topk_jaccard':float(np.minimum(lm,rm).sum()/den) if den>0 else None}


def standardization_plan(corpus, mask, strata, ai_source, *, min_cell_rows=5,min_cell_prompts=5):
    if min(min_cell_rows,min_cell_prompts)<1:
        raise ArtifactError('Matching cell support thresholds must be positive')
    if not strata or len(set(strata))!=len(strata) or not set(strata)<=set(corpus.taxonomy.features):
        raise ArtifactError('Matching strata require distinct known scalar taxonomy features')
    if ai_source not in ('pooled_ai',*SOURCES[1:]):
        raise ArtifactError('Standardization compares humans with pooled AI or a named AI source')
    eligible=np.asarray(mask,dtype=bool).copy();keys=[]
    for fid in strata:
        if corpus.taxonomy.features[fid].definition['type']=='multi_select':
            raise ArtifactError('Multi-select matching strata are not supported; choose scalar features')
        view=corpus.view(fid);eligible &= view.eligible
        keys.append(view.codes)
    raw=corpus.raw;human=mask&raw.source.eq('human').to_numpy()
    ai=mask&(raw.source.ne('human').to_numpy() if ai_source=='pooled_ai' else raw.source.eq(ai_source).to_numpy())
    selected=np.flatnonzero(eligible&(human|ai));matrix=np.column_stack(keys)
    unique=np.unique(matrix[selected],axis=0) if len(selected) else np.empty((0,len(strata)),int)
    cells=[];records=[]
    for cell_id,key in enumerate(unique):
        in_cell=eligible&np.all(matrix==key,axis=1)
        h=np.flatnonzero(in_cell&human);a=np.flatnonzero(in_cell&ai)
        hp=int(raw.prompt_id.iloc[h].nunique());ap=int(raw.prompt_id.iloc[a].nunique())
        retained=min(len(h),len(a))>=min_cell_rows and min(hp,ap)>=min_cell_prompts
        labels={fid:corpus.view(fid).labels[int(code)] for fid,code in zip(strata,key)}
        records.append({'stratum':cell_id,'labels':json.dumps(labels,sort_keys=True),'human_rows':len(h),'ai_rows':len(a),
                        'human_prompt_groups':hp,'ai_prompt_groups':ap,'retained':retained,
                        'reason':'retained' if retained else 'insufficient_rows_or_prompt_groups'})
        if retained:cells.append((cell_id,h,a))
    hrows=np.concatenate([h for _,h,a in cells]) if cells else np.array([],int)
    arows=np.concatenate([a for _,h,a in cells]) if cells else np.array([],int)
    normalized=np.concatenate([np.full(len(a),len(h)/len(hrows)/len(a)) for _,h,a in cells]) if cells else np.array([])
    info={'ai_source':ai_source,'strata':list(strata),'status':'common_support' if cells else 'no_common_support',
          'candidate_human_rows':int(human.sum()),'candidate_ai_rows':int(ai.sum()),
          'strata_eligible_human_rows':int((human&eligible).sum()),'strata_eligible_ai_rows':int((ai&eligible).sum()),
          'retained_human_rows':len(hrows),'retained_ai_rows':len(arows),'retained_strata':len(cells),
          'retained_human_prompt_groups':int(raw.prompt_id.iloc[hrows].nunique()),
          'retained_ai_prompt_groups':int(raw.prompt_id.iloc[arows].nunique()),
          'human_coverage':float(len(hrows)/human.sum()) if human.any() else None,
          'ai_coverage':float(len(arows)/ai.sum()) if ai.any() else None,
          'ai_weight_effective_rows':float(1/(normalized@normalized)) if len(normalized) else None,
          'max_normalized_ai_row_weight':float(normalized.max()) if len(normalized) else None,
          'max_ai_weight_vs_uniform':float(normalized.max()*len(normalized)) if len(normalized) else None}
    weights=[]
    for cell_id,h,a in cells:
        weights += [{'row':int(i),'population':'human','stratum':cell_id,'point_weight':1/len(hrows)} for i in h]
        weights += [{'row':int(i),'population':ai_source,'stratum':cell_id,'point_weight':len(h)/len(hrows)/len(a)} for i in a]
    return cells,info,pd.DataFrame(records),pd.DataFrame(weights)


def estimate_standardized(values,cells,group_index,weights):
    """Fixed observed support; re-estimate human cell masses in every draw.

    An AI-empty cell with positive human draw mass invalidates the whole draw.
    A zero-human-mass cell contributes zero. No support reselection/imputation.
    """
    if not cells:
        raise ArtifactError('Cannot estimate a standardization without common support')
    p=values.shape[1];both=np.concatenate([np.abs(values),values],axis=1)
    hs=[];ais=[]
    for _,h,a in cells:
        hs.append(draw_sums(both,h,group_index,weights))
        ais.append(draw_sums(both,a,group_index,weights))
    hrows=np.concatenate([h for _,h,a in cells]);arows=np.concatenate([a for _,h,a in cells])
    human=estimate_rows(values,hrows,group_index,weights)
    raw_ai=estimate_rows(values,arows,group_index,weights)
    point=np.zeros(2*p);draws=np.zeros((len(weights),2*p));valid=np.ones(len(weights),bool)
    htotal=sum(item[2] for item in hs)
    valid &= htotal>0
    for (_,h,a),human_cell,ai_cell in zip(cells,hs,ais):
        point += len(h)/len(hrows)*ai_cell[0]/len(a)
        hmass=human_cell[2]
        valid &= ~((hmass>0)&(ai_cell[2]==0))
        with np.errstate(divide='ignore',invalid='ignore'):
            cell_mean=np.divide(ai_cell[1],ai_cell[2][:,None],out=np.zeros_like(ai_cell[1]),where=ai_cell[2][:,None]>0)
            mass=np.divide(hmass,htotal,out=np.zeros_like(hmass),where=htotal>0)
        draws += mass[:,None]*cell_mean
    draws[~valid]=np.nan
    standardized=ImportanceEstimate(point[:p],point[p:],draws[:,:p],draws[:,p:],len(arows),raw_ai.prompts,
                                     min(human.prompts,raw_ai.prompts))
    return human,raw_ai,standardized,{'defined_resamples':int(valid.sum()),'undefined_resamples':int((~valid).sum())}
