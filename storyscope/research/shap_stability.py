"""Uncertainty and cohort sensitivity of recorded fixed-model SHAP importance."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, SOURCES, fingerprint, load_taxonomy
from storyscope.research.classification import csv_bytes, parquet_bytes, verify_classifier_baseline
from storyscope.research.classifiers import MODEL_IDS, default_model_paths
from storyscope.research.importance_uncertainty import (
    DEFAULT_COHORTS, cohort_masks, source_masks, estimate_rows, summarize_importance,
    estimate_contrast, rank_similarity, standardization_plan, estimate_standardized,
)
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.run_manifest import start_run, finish_run
from storyscope.research.shap_cache import load_shap_cache


OUTPUTS=('importance.parquet','cohort_contrasts.parquet','matched_importance.parquet','matched_contrasts.parquet',
         'cohort_memberships.parquet','strata_support.parquet','matching_weights.parquet','bootstrap_weights.parquet','rank_similarity.csv')


def records(frame):
    return frame.astype(object).where(pd.notna(frame),None).to_dict('records')


def render_report(report):
    lines=['# Fixed-model SHAP uncertainty and cohort sensitivity','',f"Run: `{report['run_id']}`.",'',
           f"Cache: `{report['source_cache']['run_id']}`; {report['rows']:,} stories / {report['prompt_groups']:,} prompt groups. "
           f"Bootstrap: {report['resamples']} shared whole-prompt draws, seed {report['seed']}.",'',
           'Cache archive hashes, raw cohort identities, encoded-input hashes, class units and native margins are checked. '
           'Contributions are reused without refitting weights, extracting text, recomputing SHAP, or changing its path-dependent background.','',
           '## Meaning of uncertainty','',
           'Pointwise intervals describe empirical reference-prompt resampling with fixed weights and assigned features. '
           'They do not cover training uncertainty, extraction errors, repeated authors, unseen manuscripts or authorship shares. '
           'Rank ranges and top-k frequencies measure bootstrap perturbation, not significance or probability that a feature is truly important. '
           'Ties receive midranks and fractional membership at positive top-k boundaries; zero-importance features do not enter top-k.','',
           '## Human-target importance on all selected sources','',
           '| Model | Feature | Mean absolute contribution | Pointwise 95% interval | Rank range | Top-k frequency |',
           '|---|---|---:|---|---|---:|']
    for row in report['top_features']:
        ci=f"[{row['abs_ci_low']:.4f}, {row['abs_ci_high']:.4f}]" if row['abs_ci_low'] is not None else row['abs_interval_status']
        rank=f"[{row['rank_perturbation_p025']:.1f}, {row['rank_perturbation_p975']:.1f}]" if row['rank_perturbation_p025'] is not None else 'suppressed'
        frequency=f"{row['positive_top_k_frequency']:.3f}" if row['positive_top_k_frequency'] is not None else 'undefined'
        lines.append(f"| {row['model']} | {row['feature_id']} - {row['name']} | {row['mean_abs_contribution']:.4f} | {ci} | {rank} | {frequency} |")
    lines+=['','Model/target units stay separate: binary human log-odds, six-way class logits, or pairwise human/source log-odds. '
            'Absolute importance is a magnitude; signed means are exported separately. No value is a percentage-point probability effect.','',
            '## Genre/POV reference standardization','',
            'AI strata are weighted to the human distribution on fixed observed common support. Strata must meet row and '
            'distinct-prompt thresholds on both sides. Human stratum masses and within-stratum means are recomputed in each '
            'shared bootstrap draw; an AI-empty cell with positive human mass invalidates that draw. Support is not reselected.','',
            '| Cohort | AI population | Retained human rows | Human coverage | Retained AI rows | AI effective rows | Status |',
            '|---|---|---:|---:|---:|---:|---|']
    for plan in report['matching_plans']:
        coverage=f"{plan['human_coverage']:.3f}" if plan['human_coverage'] is not None else 'undefined'
        ess=f"{plan['ai_weight_effective_rows']:.1f}" if plan['ai_weight_effective_rows'] is not None else 'undefined'
        lines.append(f"| {plan['cohort']} | {plan['ai_source']} | {plan['retained_human_rows']} | {coverage} | "
                     f"{plan['retained_ai_rows']} | {ess} | {plan['status']} |")
    lines+=['','This is overlap-restricted descriptive standardization, not matched revisions, causal adjustment, '
            'or a genre/POV-independent test of authorship. Pooled AI retains its within-stratum source mixture. '
            'Inspect dropped strata, coverage, weights and effective rows before generalizing.','',
            '## Outputs and limitations','',
            'The exports preserve every feature estimate, cohort/subset-minus-reference contrast, matched human/AI '
            'summary and contrast, exact cohort memberships, stratum support, point weights and prompt multiplicities. '
            'All cohorts share the same prompt draws, retaining covariance for overlapping subsets and comparisons. '
            'Small prompt groups suppress intervals and rank perturbation summaries; unavailable common support is explicit.','',
            'These intervals are pointwise, not simultaneous. There are no hypothesis tests, FDR discoveries, model selection '
            'or automatic revision recommendations. Training membership remains unknown, and the upstream evaluation '
            'discrepancy remains unresolved. Sampling uncertainty is conditional on the recorded cache; no finite-population '
            'correction or independent resampling of extraction/training is performed.','']
    return '\n'.join(lines)


def main(argv=None):
    defaults=ArtifactPaths();parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shap-manifest',type=Path,required=True)
    parser.add_argument('--taxonomy',type=Path,default=defaults.taxonomy)
    parser.add_argument('--corpus',type=Path,default=defaults.corpus)
    parser.add_argument('--models-dir',type=Path,default=REPO_ROOT/'data/models')
    parser.add_argument('--models',nargs='+',choices=MODEL_IDS)
    parser.add_argument('--targets',nargs='+',default=['human'],help='human by default; all selects every cached target')
    parser.add_argument('--cohorts',type=Path,help='JSON array with name and filters per cohort; must include unfiltered all_selected')
    parser.add_argument('--strata',nargs='+',default=['SIT_GEN_001','PER_POV_001'])
    parser.add_argument('--match-cohorts',nargs='+',default=['all_selected'])
    parser.add_argument('--min-cell-rows',type=int,default=5)
    parser.add_argument('--min-cell-prompts',type=int,default=5)
    parser.add_argument('--min-prompts',type=int,default=30)
    parser.add_argument('--top-k',type=int,default=10)
    parser.add_argument('--resamples',type=int,default=399)
    parser.add_argument('--seed',type=int,default=1729)
    parser.add_argument('--baseline',choices=['released','custom'],default='released')
    parser.add_argument('--output',type=Path,default=Path('outputs/research/shap_stability.json'))
    args=parser.parse_args(argv)
    if min(args.min_cell_rows,args.min_cell_prompts,args.min_prompts,args.top_k)<1 or args.resamples<99 or args.seed<0:
        parser.error('Require positive support/top-k settings, >=99 draws, nonnegative seed')
    if len(set(args.targets))!=len(args.targets) or ('all' in args.targets and len(args.targets)!=1):
        parser.error('Use distinct targets or all alone')
    output=args.output
    if output.suffix.lower()!='.json' or any(output.resolve().is_relative_to(REPO_ROOT/folder) for folder in ('storyscope','data')):
        parser.error('Use a .json output outside original code/data directories')
    inputs={'taxonomy':args.taxonomy,'corpus':args.corpus,'provided_cache_manifest':args.shap_manifest}
    if args.cohorts:inputs['cohort_definitions']=args.cohorts
    destinations={output.resolve(),output.with_suffix('.md').resolve(),output.with_name(output.stem+'.manifest.json').resolve()}
    destinations.update(output.with_name(output.stem+'.'+name).resolve() for name in OUTPUTS)
    if destinations&{p.resolve() for p in inputs.values()}:parser.error('Outputs must not overwrite inputs')
    config={key:str(value.resolve()) if isinstance(value,Path) else value for key,value in vars(args).items()}
    context=start_run('shap_stability',config,
        invocation=['python','-m','storyscope.research.shap_stability',*(sys.argv[1:] if argv is None else argv)],
        randomness_used=True,seeds={'prompt_bootstrap':args.seed})
    baseline={'requested':args.baseline,'status':'unavailable'};attachments={}
    try:
        taxonomy=load_taxonomy(args.taxonomy);corpus=ReferenceCorpus(pd.read_parquet(args.corpus),taxonomy)
        paths=default_model_paths(args.models_dir)
        raw,positions,values,cache,validation,bindings=load_shap_cache(args.shap_manifest,corpus,paths)
        inputs.update(bindings)
        inputs.update({model:paths[model] for model in cache['models']})
        if destinations&{p.resolve() for p in inputs.values()}:raise ArtifactError('Output collides with a bound cache/input artifact')
        baseline=verify_classifier_baseline(args.taxonomy,args.corpus,{model:paths[model] for model in cache['models']},args.baseline)
        if args.baseline=='released' and baseline['status']!='matched':raise ArtifactError('Released baseline mismatch')
        artifacts={name:fingerprint(p) for name,p in inputs.items()}
        for name in ('taxonomy','corpus'):
            if artifacts[name]['sha256']!=cache['artifacts'][name]['sha256']:
                raise ArtifactError(f'Current {name} is not the cache-bound artifact')
        definitions=json.loads(args.cohorts.read_text(encoding='utf-8')) if args.cohorts else DEFAULT_COHORTS
        if not isinstance(definitions,list):raise ArtifactError('Cohort JSON must be an array')
        selected=ReferenceCorpus(raw,taxonomy)
        masks=cohort_masks(selected,definitions);sources=source_masks(raw)
        if not set(args.match_cohorts)<=set(masks):raise ArtifactError('Unknown matching cohort')
        models=args.models or list(cache['models'])
        if len(set(models))!=len(models) or not set(models)<=set(cache['models']):raise ArtifactError('Requested models absent or duplicated in cache')
        available={target for model in models for target in cache['models'][model]['targets']}
        if args.targets!=['all'] and not set(args.targets)<=available:raise ArtifactError('Requested targets absent from selected cached models')
        universe,group_index=np.unique(raw.prompt_id.to_numpy(),return_inverse=True)
        weights=ClusterBootstrap(args.resamples,args.seed).weights(universe)
        membership=[];plans=[];plan_info=[];support_frames=[];point_weight_frames=[]
        for name,mask in masks.items():
            for source,smask in sources.items():
                indices=np.flatnonzero(mask&smask)
                membership.extend({'cohort':name,'source_group':source,'row':int(i),'corpus_row':int(positions[i]),
                                   'prompt_id':int(raw.iloc[i].prompt_id),'source':raw.iloc[i].source} for i in indices)
        for name in args.match_cohorts:
            for source in ['pooled_ai',*SOURCES[1:]]:
                cells,info,support,row_weights=standardization_plan(selected,masks[name],args.strata,source,
                    min_cell_rows=args.min_cell_rows,min_cell_prompts=args.min_cell_prompts)
                info['cohort']=name;plan_info.append(info);plans.append((name,source,cells))
                if len(support):support_frames.append(support.assign(cohort=name,ai_source=source))
                if len(row_weights):point_weight_frames.append(row_weights.assign(cohort=name,ai_source=source))
        importance=[];contrasts=[];matched=[];matched_contrasts=[];similarities=[];top=[];matching_draws=[];analyzed_targets={}
        for model in models:
            info=cache['models'][model];fids=info['feature_ids']
            targets=list(info['targets']) if args.targets==['all'] else [t for t in args.targets if t in info['targets']]
            analyzed_targets[model]=targets
            for target in targets:
                print(f'Prompt bootstrap: {model} / {target}',flush=True)
                part=values.loc[values.model.eq(model)&values.target.eq(target)]
                v=part[fids].to_numpy(dtype=float);units=info['targets'][target]['units'];estimates={}
                for name,mask in masks.items():
                    for source,smask in sources.items():
                        estimate=estimate_rows(v,np.flatnonzero(mask&smask),group_index,weights)
                        estimates[(name,source)]=estimate
                        table=summarize_importance(estimate,fids,top_k=args.top_k,min_prompts=args.min_prompts)
                        table=table.assign(model=model,target=target,units=units,cohort=name,source_group=source)
                        table['name']=[taxonomy.features[fid].definition['name'] for fid in fids]
                        importance.append(table)
                        if name=='all_selected' and source=='all_sources' and target=='human':
                            top.extend(records(table.sort_values('mean_abs_contribution',ascending=False).head(5)))
                        if name!='all_selected':
                            reference=estimates[('all_selected',source)]
                            contrast=estimate_contrast(estimate,reference,fids,min_prompts=args.min_prompts)
                            contrasts.append(contrast.assign(model=model,target=target,units=units,cohort=name,source_group=source,
                                                             contrast='subset_minus_all_selected_same_source'))
                            similarities.append({'model':model,'target':target,'units':units,'cohort':name,'source_group':source,
                                                  'comparison':'subset_vs_all_selected_same_source',
                                                  'rows':estimate.rows,'prompt_groups':estimate.prompts,
                                                  **rank_similarity(estimate.absolute,reference.absolute,args.top_k)})
                for name,source,cells in plans:
                    if not cells:continue
                    h,a,std,draw_status=estimate_standardized(v,cells,group_index,weights)
                    matching_draws.append({'model':model,'target':target,'cohort':name,'ai_source':source,**draw_status})
                    for population,estimate in [('human_overlap',h),('ai_raw_overlap',a),('ai_standardized',std)]:
                        table=summarize_importance(estimate,fids,top_k=args.top_k,min_prompts=args.min_prompts)
                        matched.append(table.assign(model=model,target=target,units=units,cohort=name,ai_source=source,population=population))
                    for label,left,right in [('standardized_ai_minus_human',std,h),('raw_overlap_ai_minus_human',a,h),('standardized_ai_minus_raw_overlap_ai',std,a)]:
                        table=estimate_contrast(left,right,fids,min_prompts=args.min_prompts)
                        matched_contrasts.append(table.assign(model=model,target=target,units=units,cohort=name,ai_source=source,contrast=label))
                    similarities.append({'model':model,'target':target,'units':units,'cohort':name,'source_group':source,
                                          'comparison':'standardized_ai_vs_raw_overlap_ai','rows':std.rows,'prompt_groups':std.prompts,
                                          **rank_similarity(std.absolute,a.absolute,args.top_k)})
        if not importance:raise ArtifactError('No model/target analyses selected')
        def concat(frames,columns):return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=columns)
        for name,frame in [
            ('importance.parquet',pd.concat(importance,ignore_index=True)),
            ('cohort_contrasts.parquet',concat(contrasts,['feature_id','model','target','cohort','source_group'])),
            ('matched_importance.parquet',concat(matched,['feature_id','model','target','cohort','ai_source','population'])),
            ('matched_contrasts.parquet',concat(matched_contrasts,['feature_id','model','target','cohort','ai_source','contrast'])),
            ('cohort_memberships.parquet',pd.DataFrame(membership)),
            ('strata_support.parquet',concat(support_frames,['cohort','ai_source','stratum','retained'])),
            ('matching_weights.parquet',concat(point_weight_frames,['cohort','ai_source','row','population','stratum','point_weight'])),
            ('bootstrap_weights.parquet',pd.DataFrame({'draw':np.repeat(np.arange(args.resamples),len(universe)),
                 'prompt_id':np.tile(universe,args.resamples),'multiplicity':weights.ravel().astype(np.uint32)}))]:
            attachments[name]=parquet_bytes(frame)
        attachments['rank_similarity.csv']=csv_bytes(pd.DataFrame(similarities))
        report={'schema_version':1,'compatible':True,'operation':'shap_stability','run_id':context.run_id,'baseline':baseline,'artifacts':artifacts,
                'source_cache':{'run_id':cache['run_id'],'cohort':cache['cohort'],'validation':validation},
                'rows':len(raw),'prompt_groups':len(universe),'resamples':args.resamples,'seed':args.seed,'top_k':args.top_k,
                'cohorts':[{'name':name,'rows':int(mask.sum()),'prompt_groups':int(raw.loc[mask,'prompt_id'].nunique()),
                            'source_rows':raw.loc[mask,'source'].value_counts().astype(int).to_dict()} for name,mask in masks.items()],
                'cohort_definitions':definitions,'models':models,'targets_requested':args.targets,
                'analyzed_targets':analyzed_targets,
                'matching_plans':plan_info,'matching_draws':matching_draws,'top_features':top,
                'support':{'min_prompts':args.min_prompts,'min_cell_rows':args.min_cell_rows,'min_cell_prompts':args.min_cell_prompts},
                'method':{'bootstrap':'one common selected-prompt universe; whole prompts with multiplicity for all cohorts and contrasts',
                          'ranking':'midranks; fractional membership among tied positive top-k features; zero importance excluded',
                          'intervals':'pointwise empirical percentile; >=90% and >=50 defined draws; no simultaneous/significance claims',
                          'standardization':'human stratum masses on fixed observed common support; masses and means recomputed each draw',
                          'local_shap':'unchanged cache; no new background or SHAP recomputation'},
                'training_performed':False,'llm_calls':False,'verified_held_out_evaluation':False}
        json.dumps(report,allow_nan=False);attachments['summary.md']=render_report(report).encode('utf-8')
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        report={'schema_version':1,'compatible':False,'operation':'shap_stability','run_id':context.run_id,'baseline':baseline,'error':str(error)}
        attachments={}
    run=finish_run(context,report,output,baseline=baseline,inputs=inputs,
        policy={'id':'fixed-shap-uncertainty-v1','training':'not_run','extraction':'not_run','shap_background':'unchanged cached path-dependent policy',
                'inference':'pointwise prompt bootstrap conditional on fixed weights/assignments; no significance claims',
                'matching':'fixed common support; resampled human target distribution; no imputation'},attachments=attachments)
    if not report['compatible']:
        print(f"SHAP stability failed: {report['error']}\nManifest: {run['manifest_path']}");return 2
    for name,content in attachments.items():
        path=output.with_suffix('.md') if name=='summary.md' else output.with_name(output.stem+'.'+name)
        path.write_bytes(content)
    print(f"Completed fixed-SHAP uncertainty on {len(raw):,} stories.\nReport: {output.resolve()}\nManifest: {run['manifest_path']}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
