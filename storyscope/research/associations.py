"""Typed, descriptive feature associations, separate from classifier encoding."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse

from storyscope.research.artifacts import ArtifactError, SOURCES
from storyscope.research.inference import intervals
from storyscope.research.statistical_normalization import QUALITY_STATUSES


@dataclass
class Component:
    feature: str
    selection: str | None
    kind: str
    labels: tuple[str, ...]
    codes: np.ndarray
    offset: int


def build_components(corpus, feature_ids):
    """Scalar categories stay intact; multi-select options become 0/1 variables."""
    if len(set(feature_ids)) != len(feature_ids) or not set(feature_ids) <= set(corpus.taxonomy.features):
        raise ArtifactError("Require distinct, known taxonomy features")
    components, offset = [],0
    for fid in feature_ids:
        view=corpus.view(fid)
        kind=corpus.taxonomy.features[fid].definition['type']
        for j in range(len(view.labels) if kind=='multi_select' else 1):
            codes=view.values[:,j].astype(np.int16) if kind=='multi_select' else view.codes.copy()
            codes[~view.eligible]=-1
            labels=('absent','present') if kind=='multi_select' else view.labels
            components.append(Component(fid,view.labels[j] if kind=='multi_select' else None,
                                        'binary' if kind=='multi_select' else kind,tuple(labels),codes,offset))
            offset+=len(labels)
    return components


def association_metric(left, right):
    if left.kind==right.kind=='binary':
        return 'phi'
    if left.kind in {'binary','ordinal','scale'} and right.kind in {'binary','ordinal','scale'}:
        return 'spearman_rho'
    return 'cramers_v_corrected'


def table_statistics(tables, metric):
    """Vectorized coefficients, including bootstrap stacks with fixed label axes.

    Zero marginal levels are excluded from Cramer's degrees of freedom, not
    encoded as numerical observations. Spearman uses joint-sample midranks.
    """
    x=np.asarray(tables,dtype=float)
    if x.ndim<2 or not np.isfinite(x).all() or (x<0).any():
        raise ArtifactError('Contingency tables must be finite, nonnegative matrices')
    n=x.sum(axis=(-2,-1)); row=x.sum(axis=-1); col=x.sum(axis=-2)
    r=(row>0).sum(axis=-1); c=(col>0).sum(axis=-1)
    defined=(n>1)&(r>1)&(c>1)
    with np.errstate(divide='ignore',invalid='ignore'):
        if metric=='phi':
            if x.shape[-2:]!=(2,2):
                raise ArtifactError('Phi requires two binary variables')
            denominator=np.sqrt(row[...,0]*row[...,1]*col[...,0]*col[...,1])
            value=(x[...,0,0]*x[...,1,1]-x[...,0,1]*x[...,1,0])/denominator
        elif metric=='spearman_rho':
            rx=np.cumsum(row,axis=-1)-row/2-n[...,None]/2
            ry=np.cumsum(col,axis=-1)-col/2-n[...,None]/2
            covariance=(x*rx[..., :,None]*ry[...,None,:]).sum(axis=(-2,-1))
            denominator=np.sqrt((row*rx**2).sum(axis=-1)*(col*ry**2).sum(axis=-1))
            value=covariance/denominator
        elif metric=='cramers_v_corrected':
            products=row[..., :,None]*col[...,None,:]
            phi2=np.maximum(0,np.divide(x*x,products,out=np.zeros_like(x),where=products>0).sum(axis=(-2,-1))-1)
            corrected=np.maximum(0,phi2-(r-1)*(c-1)/(n-1))
            denominator=np.minimum(r-1-(r-1)**2/(n-1),c-1-(c-1)**2/(n-1))
            value=np.sqrt(corrected/denominator)
            defined &= denominator>0
        else:
            raise ArtifactError('Unknown association metric')
        expected=row[..., :,None]*col[...,None,:]/n[...,None,None]
    value=np.where(defined,np.clip(value,-1,1),np.nan)
    support=(row[..., :,None]>0)&(col[...,None,:]>0)
    sparse_cells=((expected<5)&support).sum(axis=(-2,-1))
    min_marginal=np.minimum(np.where(row>0,row,np.inf).min(axis=-1),np.where(col>0,col,np.inf).min(axis=-1))
    return {'estimate':value,'joint_rows':n,'observed_left_levels':r,'observed_right_levels':c,
            'min_observed_marginal':np.where(n>0,min_marginal,0),
            'expected_cells_under_5':sparse_cells,
            'expected_cell_count':support.sum(axis=(-2,-1)),
            'left_to_right_deterministic':((x>0).sum(axis=-1)<=1).all(axis=-1)&(n>0),
            'right_to_left_deterministic':((x>0).sum(axis=-2)<=1).all(axis=-1)&(n>0)}


def cross_counts(components, indices):
    """Exact integer counts via one-hot cross-products (not numeric categories).

    float32 additions of binary products are exact for these bounded row counts.
    Larger custom cohorts use float64. No category integer is correlated here.
    """
    width=sum(len(item.labels) for item in components)
    dtype=np.float32 if len(indices)<2**24 else np.float64
    indicators=np.zeros((len(indices),width),dtype=dtype)
    for item in components:
        codes=item.codes[indices];valid=codes>=0
        indicators[np.flatnonzero(valid),item.offset+codes[valid]]=1
    return np.rint(indicators.T@indicators).astype(np.int64)


def cohort_indices(raw, mask=None):
    mask=np.ones(len(raw),dtype=bool) if mask is None else np.asarray(mask,dtype=bool)
    if mask.shape!=(len(raw),):
        raise ArtifactError('Cohort mask must align with reference rows')
    result={'all_selected':np.flatnonzero(mask),'pooled_ai':np.flatnonzero(mask&raw.source.ne('human').to_numpy())}
    result.update({source:np.flatnonzero(mask&raw.source.eq(source).to_numpy()) for source in SOURCES})
    return result


def prompt_support(corpus, feature_ids, indices):
    """Count prompts with at least one SAME STORY eligible for each feature pair."""
    raw=corpus.raw.iloc[indices]
    prompts,inverse=np.unique(raw.prompt_id.to_numpy(),return_inverse=True)
    bits=np.zeros((len(feature_ids),len(prompts)),dtype=np.uint8)
    for bit,source in enumerate(SOURCES):
        selected=np.flatnonzero(raw.source.eq(source).to_numpy())
        for j,fid in enumerate(feature_ids):
            bits[j,inverse[selected]] |= corpus.view(fid).eligible[indices[selected]].astype(np.uint8)*(1<<bit)
    count=np.zeros((len(feature_ids),len(feature_ids)),dtype=np.int32)
    for i in range(len(feature_ids)):
        for j in range(i,len(feature_ids)):
            count[i,j]=count[j,i]=np.count_nonzero(bits[i]&bits[j])
    return count


def association_inventory(corpus, feature_ids, *, mask=None, within_multi=True,
                          min_rows=200, min_prompts=100, min_level=5, progress=None):
    components=build_components(corpus,feature_ids)
    cohorts=cohort_indices(corpus.raw,mask)
    planned=[(i,j) for i,j in combinations(range(len(components)),2)
             if within_multi or components[i].feature!=components[j].feature]
    if not planned:
        raise ArtifactError('No component pairs to compare')
    batches={}
    for i,j in planned:
        a,b=components[i],components[j]
        batches.setdefault((len(a.labels),len(b.labels),association_metric(a,b)),[]).append((i,j))
    per_source={}
    for source in SOURCES:
        if progress:
            progress(f'Counting joint categories: {source} ({len(cohorts[source]):,} rows)')
        per_source[source]=cross_counts(components,cohorts[source])
    width=sum(len(item.labels) for item in components)
    feature_index={fid:i for i,fid in enumerate(feature_ids)}
    frames,quality=[],[]
    for cohort,indices in cohorts.items():
        if not len(indices):
            continue
        if progress:
            progress(f'Typed associations: {cohort}')
        table=per_source[cohort] if cohort in per_source else sum(
            (per_source[source] for source in SOURCES if cohort=='all_selected' or source!='human'),
            np.zeros((width,width),dtype=np.int64))
        prompt_counts=prompt_support(corpus,feature_ids,indices)
        eligible={}
        for fid in feature_ids:
            view=corpus.view(fid);eligible[fid]=int(view.eligible[indices].sum())
            quality.append({'cohort':cohort,'feature_id':fid,'selected_rows':len(indices),
                            'eligible_rows':eligible[fid],
                            **{status:int((view.statuses[indices]==i).sum()) for i,status in enumerate(QUALITY_STATUSES)}})
        for (k,l,metric),pairs in batches.items():
            a=[components[i] for i,j in pairs];b=[components[j] for i,j in pairs]
            oa=np.array([item.offset for item in a]);ob=np.array([item.offset for item in b])
            joint=table[oa[:,None,None]+np.arange(k)[None,:,None],ob[:,None,None]+np.arange(l)[None,None,:]]
            stats=table_statistics(joint,metric)
            ng=np.array([prompt_counts[feature_index[x.feature],feature_index[y.feature]] for x,y in zip(a,b)])
            left=np.array([eligible[item.feature] for item in a]);right=np.array([eligible[item.feature] for item in b])
            n=stats.pop('joint_rows').astype(np.int64)
            eligibility=np.stack([len(indices)-left-right+n,right-n,left-n,n],axis=-1).reshape(-1,2,2)
            coeligibility=table_statistics(eligibility,'phi')['estimate']
            supported=np.isfinite(stats['estimate'])&(n>=min_rows)&(ng>=min_prompts)&(stats['min_observed_marginal']>=min_level)
            frame=pd.DataFrame({'cohort':cohort,'left_component':[i for i,j in pairs], 'right_component':[j for i,j in pairs],
                                'left_feature':[item.feature for item in a],'right_feature':[item.feature for item in b],
                                'left_selection':[item.selection for item in a],'right_selection':[item.selection for item in b],
                                'metric':metric,'pair_structure':['within_multi' if x.feature==y.feature else
                                  ('multi_multi' if x.selection is not None and y.selection is not None else
                                   'multi_single' if x.selection is not None or y.selection is not None else 'single_single') for x,y in zip(a,b)],
                                'selected_rows':len(indices),'left_eligible_rows':left,'right_eligible_rows':right,
                                'joint_rows':n,'joint_prompt_groups':ng,'left_only_rows':left-n,'right_only_rows':right-n,
                                'neither_eligible_rows':len(indices)-left-right+n,'coeligibility_phi':coeligibility,
                                **stats,'rank_eligible':supported})
            frame['strength']=np.abs(frame.estimate)
            frame['status']=np.where(~np.isfinite(frame.estimate),'undefined_constant_or_insufficient',
                                     np.where(supported,'descriptive_supported','limited_support_descriptive'))
            frames.append(frame)
    return pd.concat(frames,ignore_index=True),pd.DataFrame(quality),components


def feature_edges(inventory):
    """Strongest supported option is a screen, not whole-set association."""
    keys=['cohort','left_feature','right_feature','metric','pair_structure']
    valid=inventory.loc[inventory.pair_structure.ne('within_multi')]
    summaries=valid.groupby(keys,sort=False,dropna=False).agg(
        component_pairs=('strength','size'),defined_component_pairs=('strength','count'),
        supported_component_pairs=('rank_eligible','sum'),maximum_observed_component_strength=('strength','max')).reset_index()
    supported=valid.loc[valid.rank_eligible].sort_values('strength',ascending=False,kind='stable').drop_duplicates(keys)
    selected=supported[keys+['left_component','right_component','left_selection','right_selection','estimate','strength','joint_rows','joint_prompt_groups']]
    selected=selected.rename(columns={'strength':'maximum_supported_component_strength','estimate':'strongest_supported_estimate'})
    return summaries.merge(selected,on=keys,how='left',validate='one_to_one')


def mixture_screens(inventory):
    keys=['left_component','right_component']
    base=inventory.loc[inventory.cohort.eq('all_selected')&inventory.rank_eligible,
                       keys+['left_feature','right_feature','left_selection','right_selection','metric','estimate']].copy()
    within=inventory.loc[inventory.cohort.isin(SOURCES)&inventory.rank_eligible,keys+['cohort','estimate']]
    pivot=within.pivot(index=keys,columns='cohort',values='estimate').reindex(columns=SOURCES)
    pivot.columns=['within_'+source for source in SOURCES]
    base=base.merge(pivot.reset_index(),on=keys,how='left',validate='one_to_one')
    columns=['within_'+source for source in SOURCES]
    v=base[columns].to_numpy()
    signed=base.metric.isin(['phi','spearman_rho']).to_numpy()
    opposite=(v*np.sign(base.estimate.to_numpy()[:,None])<=-.1).sum(axis=1)
    base['supported_sources']=np.isfinite(v).sum(axis=1)
    base['opposite_signed_sources']=opposite
    base['signed_reversal_screen']=signed&(np.abs(base.estimate)>=.3)&(opposite>=2)
    max_within=np.where(np.isfinite(v),np.abs(v),-np.inf).max(axis=1)
    base['pooled_only_strength_screen']=(np.abs(base.estimate)>=.5)&(max_within<.2)&(base.supported_sources>=2)
    return base.loc[base.signed_reversal_screen|base.pooled_only_strength_screen].reset_index(drop=True)


def pair_intervals(corpus, components, inventory, bootstrap, *, mask=None):
    """Pointwise prompt-cluster CIs for explicitly requested feature pairs only."""
    cohorts=cohort_indices(corpus.raw,mask)
    results=[]
    for row in inventory.itertuples(index=False):
        a,b=components[row.left_component],components[row.right_component]
        indices=cohorts[row.cohort]
        prompts,inverse=np.unique(corpus.raw.prompt_id.to_numpy()[indices],return_inverse=True)
        x,y=a.codes[indices],b.codes[indices];valid=(x>=0)&(y>=0)
        flat=x[valid]*len(b.labels)+y[valid]
        counts=sparse.coo_matrix((np.ones(valid.sum()),(inverse[valid],flat)),shape=(len(prompts),len(a.labels)*len(b.labels))).tocsr()
        table=np.asarray(counts.sum(axis=0)).reshape(len(a.labels),len(b.labels)).astype(int)
        ci={'status':'insufficient_prompt_groups_or_undefined','low':None,'high':None}
        if row.joint_prompt_groups>=30 and np.isfinite(row.estimate):
            draws=np.asarray(counts.T@bootstrap.weights(prompts).T).T.reshape(bootstrap.resamples,len(a.labels),len(b.labels))
            ci=intervals(table_statistics(draws,row.metric)['estimate'],row.estimate)
        results.append({'cohort':row.cohort,'left_component':int(row.left_component),'right_component':int(row.right_component),
                        'left_feature':a.feature,'right_feature':b.feature,'left_selection':a.selection,'right_selection':b.selection,
                        'metric':row.metric,'estimate':float(row.estimate) if np.isfinite(row.estimate) else None,
                        'joint_rows':int(row.joint_rows),'joint_prompt_groups':int(row.joint_prompt_groups),
                        'resampling_universe_prompt_groups':len(prompts),'left_labels':list(a.labels),'right_labels':list(b.labels),
                        'counts':table.tolist(),'ci':ci})
    return results
