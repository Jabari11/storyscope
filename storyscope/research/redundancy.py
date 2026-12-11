"""Reference correlation/redundancy inventory and explicit pair investigations."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, SOURCES, fingerprint, load_taxonomy
from storyscope.research.associations import association_inventory, feature_edges, mixture_screens, pair_intervals
from storyscope.research.baseline import verify_baseline
from storyscope.research.classification import csv_bytes, parquet_bytes
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.run_manifest import finish_run, start_run
from storyscope.research.statistics import parse_filters


OUTPUTS=('components.parquet','associations.parquet','feature_edges.parquet','quality.csv','mixture_screens.parquet','cohort.parquet')


def records(frame):
    return frame.astype(object).where(pd.notna(frame),None).to_dict('records')


def top_rankings(edges, top_k=5):
    supported=edges.loc[edges.maximum_supported_component_strength.notna()]
    result=[]
    for (cohort,metric,structure),group in supported.groupby(['cohort','metric','pair_structure'],sort=True):
        chosen=group.sort_values('maximum_supported_component_strength',ascending=False,kind='stable').head(top_k)
        result.extend(records(chosen))
    return result


def render_report(report):
    lines=['# Reference feature associations and redundancy screens','',f"Run: `{report['run_id']}`.",'',
           f"Selected {report['selected_rows']:,} stories; {report['features']} taxonomy features expanded to {report['components']} components.",
           '',"This analysis uses strict statistical decoding, not classifier encoding. It does not change inputs, "
           "weights, feature selection or SHAP values. Association is not evidence that removing a feature preserves "
           "predictions, and no result establishes editorial weakness, causation, or assignment truth.",'',
           '## Measures and denominators','',
           'Binary/binary uses signed phi. Ordered/binary or ordered/ordered uses Spearman midrank correlation. '
           "Pairs involving nominal categories use bias-corrected Cramer's V; nominal codes are never correlated as numbers. "
           'Multi-selects are analyzed option by option, with absence/presence explicit. Partial/unrecognized/missing/n/a '
           'answers are excluded from primary associations, with separate quality counts and co-eligibility phi.','',
           'All-selected and pooled-AI coefficients are accompanied by each source separately. Joint prompt counts require '
           'both answers in the same story. Sources are not independent replicates within a shared prompt.','',
           f"Ranking support: >= {report['support']['min_rows']} jointly eligible stories, >= {report['support']['min_prompts']} "
           f"prompt groups, and >= {report['support']['min_level']} observations in every observed marginal level. "
           'Rare and constant results remain in the complete inventory.','',
           '## Strongest supported scalar pairs on all selected stories','',
           '| Metric | Left | Right | Estimate | Joint stories | Joint prompts |','|---|---|---|---:|---:|---:|']
    for row in report['top_rankings']:
        if row['cohort']=='all_selected' and row['pair_structure']=='single_single':
            lines.append(f"| {row['metric']} | {row['left_feature']} | {row['right_feature']} | "
                         f"{row['strongest_supported_estimate']:+.4f} | {int(row['joint_rows']):,} | {int(row['joint_prompt_groups']):,} |")
    lines+=['','Ranking families are separate for each metric and scalar/multi-select structure. A multi-select '
            'maximum is a component screen with multiple opportunities to be large, not a whole-set effect size '
            'or a comparable scalar redundancy score. Within-feature option relationships are separate from feature edges.','',
            '## Source-mixture screens','',
            f"Flagged {report['mixture_screen_rows']:,} component pairs for the declared exploratory mixture screens. "
            'These are coefficient patterns, not significance tests or proof of confounding. Inspect the full per-source '
            'coefficients and support counts before interpreting any flag.','',
            '## Uncertainty and interpretation','',
            'The inventory is descriptive: it reports no p-values, FDR discoveries, or significance claims. '
            'The explicit pair command additionally reports pointwise prompt-cluster bootstrap intervals and complete '
            'contingency tables. Intervals are not simultaneous or adjusted for choosing a pair after seeing the inventory. '
            'They condition on assigned features and do not cover extraction errors or author-level dependence.']
    if report.get('pair_results'):
        lines+=['','Explicit pair estimates:','','| Cohort | Metric | Left option | Right option | Estimate | 95% interval |',
                '|---|---|---|---|---:|---|']
        for row in report['pair_results']:
            estimate=f"{row['estimate']:+.4f}" if row['estimate'] is not None else 'undefined'
            ci=row['ci'];interval=f"[{ci['low']:+.4f}, {ci['high']:+.4f}]" if ci.get('low') is not None else ci['status']
            lines.append(f"| {row['cohort']} | {row['metric']} | {row['left_selection'] or '(scalar)'} | "
                         f"{row['right_selection'] or '(scalar)'} | {estimate} | {interval} |")
    lines+=['','Correlation can help interpret shared model attribution but does not apportion SHAP credit or '
            'justify automatic feature removal. Held-out model membership remains unresolved; manuscript analysis and '
            'text-evidence auditing remain later phases. No training, LLM calls, LDA or GUI is introduced.','']
    return '\n'.join(lines)


def main(argv=None):
    defaults=ArtifactPaths()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inventory','pair'))
    parser.add_argument('--taxonomy',type=Path,default=defaults.taxonomy)
    parser.add_argument('--corpus',type=Path,default=defaults.corpus)
    parser.add_argument('--baseline',choices=('released','custom'),default='released')
    parser.add_argument('--features',nargs='+')
    parser.add_argument('--sources',nargs='+',choices=SOURCES)
    parser.add_argument('--where',action='append',default=[])
    parser.add_argument('--filters',type=Path)
    parser.add_argument('--lengths',type=Path)
    parser.add_argument('--min-words',type=float)
    parser.add_argument('--max-words',type=float)
    parser.add_argument('--min-rows',type=int,default=200)
    parser.add_argument('--min-prompts',type=int,default=100)
    parser.add_argument('--min-level',type=int,default=5)
    parser.add_argument('--resamples',type=int,default=199)
    parser.add_argument('--seed',type=int,default=1729)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    if min(args.min_rows,args.min_prompts,args.min_level)<1 or args.resamples<99 or args.seed<0:
        parser.error('Require positive support thresholds, >=99 resamples and a nonnegative seed')
    if args.command=='pair' and (args.features is None or len(args.features)!=2):
        parser.error('pair requires exactly two distinct --features')
    if args.features is not None and len(set(args.features))!=len(args.features):
        parser.error('Feature IDs must be distinct')
    if (args.min_words is not None or args.max_words is not None) and not args.lengths:
        parser.error('Length filters require reliable source-specific --lengths metadata')
    if any(value is not None and (not np.isfinite(value) or value<0) for value in (args.min_words,args.max_words)) or (
        args.min_words is not None and args.max_words is not None and args.min_words>args.max_words):
        parser.error('Require finite nonnegative, correctly ordered word limits')
    output=args.output or Path(f'outputs/research/redundancy_{args.command}.json')
    if output.suffix.lower()!='.json' or any(output.resolve().is_relative_to(REPO_ROOT/folder) for folder in ('storyscope','data')):
        parser.error('Use a .json output outside original code/data directories')
    inputs={'taxonomy':args.taxonomy,'corpus':args.corpus}
    for name in ('filters','lengths'):
        if getattr(args,name):inputs[name]=getattr(args,name)
    destinations={output.resolve(),output.with_suffix('.md').resolve(),output.with_name(output.stem+'.manifest.json').resolve()}
    destinations.update(output.with_name(output.stem+'.'+name).resolve() for name in OUTPUTS)
    if destinations&{path.resolve() for path in inputs.values()}:
        parser.error('Outputs must not overwrite inputs')
    config={key:str(value.resolve()) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config['resolved_output']=str(output.resolve())
    context=start_run('redundancy_'+args.command,config,
                      invocation=['python','-m','storyscope.research.redundancy',*(sys.argv[1:] if argv is None else argv)],
                      randomness_used=args.command=='pair',seeds={'prompt_bootstrap':args.seed} if args.command=='pair' else {})
    baseline={'requested':args.baseline,'status':'unavailable'};attachments={}
    try:
        baseline=verify_baseline(ArtifactPaths(taxonomy=args.taxonomy,corpus=args.corpus),choice=args.baseline)
        if args.baseline=='released' and baseline['status']!='matched':
            raise ArtifactError('Released baseline mismatch; separate experiments require --baseline custom')
        artifacts={name:fingerprint(path) for name,path in inputs.items()}
        corpus=ReferenceCorpus(pd.read_parquet(args.corpus),load_taxonomy(args.taxonomy),policy='strict')
        features=args.features or list(corpus.taxonomy.features)
        if not set(features)<=set(corpus.taxonomy.features):
            raise ArtifactError('Unknown taxonomy feature ID')
        if args.lengths:corpus.attach_lengths(pd.read_parquet(args.lengths))
        filters=parse_filters(args.where,args.filters)
        mask=corpus.select(filters,min_words=args.min_words,max_words=args.max_words)
        if args.sources:mask &= corpus.raw.source.isin(args.sources).to_numpy()
        if not mask.any():raise ArtifactError('Empty analysis cohort')
        inventory,quality,components=association_inventory(corpus,features,mask=mask,within_multi=args.command=='inventory',
            min_rows=args.min_rows,min_prompts=args.min_prompts,min_level=args.min_level,
            progress=lambda message:print(message,flush=True))
        edges=feature_edges(inventory);screens=mixture_screens(inventory)
        pair_results=pair_intervals(corpus,components,inventory,ClusterBootstrap(args.resamples,args.seed),mask=mask) if args.command=='pair' else []
        definitions=[{'component':i,'feature_id':item.feature,'name':corpus.taxonomy.features[item.feature].definition['name'],
                      'selection':item.selection,'kind':item.kind,'labels':list(item.labels),'offset':item.offset,
                      'positive_direction':item.labels[1] if item.kind=='binary' else
                        'higher declared category order' if item.kind in {'ordinal','scale'} else 'unsigned nominal association'}
                     for i,item in enumerate(components)]
        cohort=corpus.raw.loc[mask,['prompt_id','source','story_title']].copy()
        cohort.insert(0,'corpus_row',np.flatnonzero(mask))
        attachments={
            'components.parquet':parquet_bytes(pd.DataFrame(definitions)),
            'associations.parquet':parquet_bytes(inventory),
            'feature_edges.parquet':parquet_bytes(edges),
            'quality.csv':csv_bytes(quality),
            'mixture_screens.parquet':parquet_bytes(screens),
            'cohort.parquet':parquet_bytes(cohort)}
        report={'schema_version':1,'compatible':True,'operation':'redundancy_'+args.command,'run_id':context.run_id,
                'baseline':baseline,'artifacts':artifacts,'selected_rows':len(cohort),'selected_prompt_groups':int(cohort.prompt_id.nunique()),
                'source_rows':cohort.source.value_counts().astype(int).to_dict(),'features':len(features),'feature_ids':features,
                'components':len(components),'component_definitions':definitions,'association_rows':len(inventory),'feature_edge_rows':len(edges),
                'mixture_screen_rows':len(screens),'cohorts':inventory.groupby('cohort').size().astype(int).to_dict(),
                'support':{'min_rows':args.min_rows,'min_prompts':args.min_prompts,'min_level':args.min_level},
                'filters':filters,'length_coverage':corpus.length_provenance,'length_limits':{'min':args.min_words,'max':args.max_words},
                'top_rankings':top_rankings(edges),'pair_results':pair_results,
                'method':{'decoding':'strict statistical; original classifier encoder unused',
                          'binary':'phi; scalar positive label is second declared category',
                          'ordered':'Spearman joint-sample midranks; binary can be one side',
                          'nominal':"Bergsma bias-corrected Cramer V; observed marginal levels only",
                          'multi_select':'option-level comparisons; entire partial answer excluded from primary analysis',
                          'coeligibility_phi':'valid-or-normalized vs all other response statuses; not raw missingness alone',
                          'inference':'no hypothesis tests or FDR claims; explicit-pair pointwise prompt-cluster intervals only',
                          'screen_thresholds':{'signed_reversal':'abs(all)>=0.3 and >=2 supported sources with opposite signed magnitude >=0.1',
                                               'pooled_only_strength':'abs(all)>=0.5 and all defined supported within-source abs<0.2; >=2 supported sources'},
                          'feature_edges':'strongest supported component by metric/structure; not whole-set redundancy'},
                'training_performed':False,'classifier_changes':False}
        json.dumps(report,allow_nan=False)
        attachments['summary.md']=render_report(report).encode('utf-8')
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        report={'schema_version':1,'compatible':False,'operation':'redundancy_'+args.command,'run_id':context.run_id,
                'baseline':baseline,'error':str(error)}
        attachments={}
    run=finish_run(context,report,output,baseline=baseline,inputs=inputs,
                   policy={'id':'typed-associations-v1','normalization':'strict statistical','classifier_encoding':'not_used',
                           'training':'not_run','feature_removal':'not_run','significance_claims':'none',
                           'intervals':'explicit pair only; pointwise prompt-cluster percentile'},attachments=attachments)
    if not report['compatible']:
        print(f"Association analysis failed: {report['error']}\nManifest: {run['manifest_path']}");return 2
    for name,content in attachments.items():
        target=output.with_suffix('.md') if name=='summary.md' else output.with_name(output.stem+'.'+name)
        target.write_bytes(content)
    print(f"Completed {args.command}: {len(inventory):,} component/cohort associations.\nReport: {output.resolve()}\nManifest: {run['manifest_path']}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
