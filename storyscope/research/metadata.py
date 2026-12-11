"""Import published prompt metadata and source-specific lengths without model changes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, SOURCES, fingerprint, load_taxonomy
from storyscope.research.baseline import verify_baseline
from storyscope.research.classification import csv_bytes, parquet_bytes
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.run_manifest import start_run, finish_run


PROMPT_COLUMNS=('prompt_id','split','title','human_author','human_anthology','human_word_count')
AI_COLUMNS={source:'story_'+source for source in SOURCES[1:]}
OUTPUTS=('prompts.parquet','story_metadata.parquet','source_lengths.parquet','lengths.parquet','coverage.csv')


def read_story_metadata(paths, *, include_ai_lengths=True, progress=None):
    prompts=[];lengths=[];files=[]
    for path in paths:
        path=Path(path);parquet=pq.ParquetFile(path)
        columns=list(PROMPT_COLUMNS)+(list(AI_COLUMNS.values()) if include_ai_lengths else [])
        if not set(columns)<=set(parquet.schema_arrow.names):
            raise ArtifactError(f'Story metadata columns missing in {path.name}')
        if progress:progress(f'Reading metadata/lengths: {path.name} ({parquet.metadata.num_rows:,} prompts)')
        files.append({'file':path.name,'rows':parquet.metadata.num_rows,'columns':parquet.schema_arrow.names})
        for batch in parquet.iter_batches(batch_size=128,columns=columns,use_threads=False):
            data=batch.to_pydict()
            for i in range(batch.num_rows):
                pid=data['prompt_id'][i]
                if not isinstance(pid,int) or isinstance(pid,bool) or pid<0:raise ArtifactError('Invalid published prompt ID')
                split=data['split'][i];normalized='val' if split=='validation' else split
                if normalized not in ('train','val','test','dev'):raise ArtifactError('Unrecognized published split')
                title=data['title'][i]
                if not isinstance(title,str) or not title:raise ArtifactError('Published title must be a nonempty string')
                author=data['human_author'][i];anthology=data['human_anthology'][i]
                if any(value is not None and not isinstance(value,str) for value in (author,anthology)):
                    raise ArtifactError('Human author/anthology metadata must be strings or nulls')
                count=data['human_word_count'][i]
                if count is not None and (isinstance(count,bool) or not np.isfinite(float(count)) or float(count)<=0):
                    raise ArtifactError('Published human word counts must be positive finite numbers or null')
                prompts.append({'prompt_id':pid,'published_split':normalized,'published_split_raw':split,'title':title,
                                'human_author':author,'human_anthology':anthology,'human_word_count':count,'story_file':path.name})
                if count is not None:
                    lengths.append({'prompt_id':pid,'source':'human','word_count':float(count),
                                    'measurement':'published_human_word_count','story_file':path.name,'text_sha256':None})
                if include_ai_lengths:
                    for source,column in AI_COLUMNS.items():
                        text=data[column][i]
                        if text is None:continue
                        if not isinstance(text,str):raise ArtifactError('AI story text must be a string or null')
                        words=len(text.split())
                        if not words:continue
                        lengths.append({'prompt_id':pid,'source':source,'word_count':float(words),
                                        'measurement':'source_text_whitespace_tokens','story_file':path.name,
                                        'text_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest()})
    if not prompts:raise ArtifactError('No published metadata rows')
    prompts=pd.DataFrame(prompts)
    if prompts.prompt_id.duplicated().any():raise ArtifactError('Duplicate published prompt IDs across source files')
    return prompts,pd.DataFrame(lengths,columns=['prompt_id','source','word_count','measurement','story_file','text_sha256']),files


def enrich_reference(corpus,prompts,lengths):
    raw=corpus.raw[['prompt_id','source','story_title']]
    joined=raw.merge(prompts,on='prompt_id',how='left',validate='many_to_one',indicator=True)
    known=joined['_merge'].eq('both')
    if joined.loc[known,'story_title'].ne(joined.loc[known,'title']).any():
        raise ArtifactError('Published prompt IDs map to different reference titles; no fuzzy title repair is allowed')
    covered=int(known.sum());joined=joined.drop(columns=['_merge','title'])
    joined=joined.rename(columns={'human_author':'prompt_origin_human_author','human_anthology':'prompt_origin_human_anthology',
                                  'human_word_count':'prompt_origin_human_word_count'})
    joined['verified_model_membership']='unknown'
    length_join=raw.merge(lengths,on=['prompt_id','source'],how='left',validate='one_to_one')
    matched=length_join.loc[length_join.word_count.notna(),lengths.columns].reset_index(drop=True)
    if len(matched):corpus.attach_lengths(matched)
    coverage=[]
    for source in SOURCES:
        mask=raw.source.eq(source);n=int(mask.sum());part=joined.loc[mask];counts=length_join.loc[mask,'word_count']
        author=part.prompt_origin_human_author.map(lambda value:isinstance(value,str) and bool(value.strip()))
        anthology=part.prompt_origin_human_anthology.map(lambda value:isinstance(value,str) and bool(value.strip()))
        coverage.append({'source':source,'reference_rows':n,'published_metadata_rows':int(part.published_split.notna().sum()),
                         'length_rows':int(counts.notna().sum()),'missing_length_rows':int(counts.isna().sum()),
                         'prompt_origin_author_rows':int(author.to_numpy(dtype=bool).sum()),
                         'prompt_origin_anthology_rows':int(anthology.to_numpy(dtype=bool).sum()),
                         'min_word_count':float(counts.min()) if counts.notna().any() else None,
                         'median_word_count':float(counts.median()) if counts.notna().any() else None,
                         'max_word_count':float(counts.max()) if counts.notna().any() else None})
    metadata_ids=set(prompts.prompt_id);reference_ids=set(raw.prompt_id)
    summary={'reference_rows':len(raw),'reference_prompts':len(reference_ids),'published_prompts':len(prompts),
             'metadata_covered_rows':covered,'metadata_covered_prompts':len(metadata_ids&reference_ids),
             'published_prompts_outside_reference':len(metadata_ids-reference_ids),
             'source_length_rows':len(lengths),'reference_length_rows':len(matched),
             'source_length_rows_outside_reference':len(lengths)-len(matched),
             'published_split_prompts':prompts.published_split.value_counts().astype(int).to_dict(),
             'recorded_human_author_labels':int(prompts.human_author.dropna().loc[lambda s:s.str.strip().ne('')].nunique()),
             'recorded_human_anthology_labels':int(prompts.human_anthology.dropna().loc[lambda s:s.str.strip().ne('')].nunique()),
             'verified_held_out_rows':0}
    return joined,matched,pd.DataFrame(coverage),summary


def render_report(report):
    s=report['summary']
    lines=['# Published reference metadata and source-specific lengths','',f"Run: `{report['run_id']}`.",'',
           f"Joined metadata to {s['metadata_covered_rows']:,}/{s['reference_rows']:,} reference stories and "
           f"{s['metadata_covered_prompts']:,}/{s['reference_prompts']:,} prompt IDs. "
           f"Measured lengths cover {s['reference_length_rows']:,} reference rows.",'',
           'Human lengths are published metadata; AI lengths are whitespace-token counts of the corresponding AI story. '
           'No human length is copied to an AI row. These measurement methods differ and are retained explicitly.','',
           '| Source | Reference rows | Metadata | Lengths | Missing lengths |','|---|---:|---:|---:|---:|']
    for row in report['coverage']:
        lines.append(f"| {row['source']} | {row['reference_rows']:,} | {row['published_metadata_rows']:,} | {row['length_rows']:,} | {row['missing_length_rows']:,} |")
    lines+=['','Published partition counts: '+str(s['published_split_prompts'])+'.','',
            f"Preserved {s['recorded_human_author_labels']:,} distinct recorded human-author labels and "
            f"{s['recorded_human_anthology_labels']:,} anthology labels. They are not independently disambiguated identities. "
            'On AI rows these fields describe the human prompt origin, not an AI author.','',
            'Original paper splits do not establish membership of the retrained supplied weights. Every enriched row '
            'retains verified_model_membership=unknown. No held-out model validation is claimed.','',
            'Full metadata availability does not retroactively make earlier studies length-adjusted or author-clustered. '
            'Length-adjusted research and author-aware sensitivity need separately specified analyses. '
            'Published human count provenance does not establish equivalence to the AI whitespace-token convention.','',
            'The importer does not change the original feature table, taxonomy, extraction code or classifiers. '
            'No LLM calls, training or manuscript processing occur. Raw downloaded split files and their hashes remain '
            'separate research inputs outside shipped data.','']
    return '\n'.join(lines)


def main(argv=None):
    defaults=ArtifactPaths();parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stories',nargs='+',type=Path,required=True)
    parser.add_argument('--source-profile',type=Path)
    parser.add_argument('--require-complete',action='store_true')
    parser.add_argument('--metadata-only',action='store_true')
    parser.add_argument('--taxonomy',type=Path,default=defaults.taxonomy)
    parser.add_argument('--corpus',type=Path,default=defaults.corpus)
    parser.add_argument('--baseline',choices=['released','custom'],default='released')
    parser.add_argument('--output',type=Path,default=Path('outputs/research/reference_metadata.json'))
    args=parser.parse_args(argv);output=args.output
    if args.require_complete and not args.source_profile:parser.error('--require-complete requires --source-profile')
    if output.suffix.lower()!='.json' or any(output.resolve().is_relative_to(REPO_ROOT/folder) for folder in ('storyscope','data')):
        parser.error('Use a .json output outside original code/data directories')
    inputs={'taxonomy':args.taxonomy,'corpus':args.corpus,**{f'story_file_{i}':path for i,path in enumerate(args.stories)}}
    if args.source_profile:inputs['source_profile']=args.source_profile
    destinations={output.resolve(),output.with_suffix('.md').resolve(),output.with_name(output.stem+'.manifest.json').resolve()}
    destinations.update(output.with_name(output.stem+'.'+name).resolve() for name in OUTPUTS)
    if destinations&{p.resolve() for p in inputs.values()}:parser.error('Outputs must not overwrite inputs')
    config={k:[str(p.resolve()) for p in v] if k=='stories' else str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()}
    context=start_run('published_reference_metadata',config,
        invocation=['python','-m','storyscope.research.metadata',*(sys.argv[1:] if argv is None else argv)])
    baseline={'requested':args.baseline,'status':'unavailable'};attachments={}
    try:
        baseline=verify_baseline(ArtifactPaths(taxonomy=args.taxonomy,corpus=args.corpus),choice=args.baseline)
        if args.baseline=='released' and baseline['status']!='matched':raise ArtifactError('Released baseline mismatch')
        artifacts={name:fingerprint(p) for name,p in inputs.items()}
        source_status='unprofiled_local_files';profile=None
        if args.source_profile:
            profile=json.loads(args.source_profile.read_text(encoding='utf-8'))
            if profile.get('schema_version')!=1 or profile['reference_features_sha256']!=artifacts['corpus']['sha256']:
                raise ArtifactError('Source profile does not bind the current reference feature table')
            names=[path.name for path in args.stories]
            if len(set(names))!=len(names):raise ArtifactError('Duplicate source filenames')
            if args.require_complete and set(names)!=set(profile['files']):raise ArtifactError('Not all pinned story splits were supplied')
            for i,path in enumerate(args.stories):
                expected=profile['files'].get(path.name)
                actual=artifacts[f'story_file_{i}']
                if expected is None or any(actual[key]!=expected[key] for key in ('sha256','size_bytes')):
                    raise ArtifactError(f'Story file does not match pinned source profile: {path.name}')
            source_status='matched_pinned_profile'
        corpus=ReferenceCorpus(pd.read_parquet(args.corpus),load_taxonomy(args.taxonomy))
        prompts,lengths,file_schema=read_story_metadata(args.stories,include_ai_lengths=not args.metadata_only,
                                                      progress=lambda message:print(message,flush=True))
        if profile:
            for path in args.stories:
                expected_split=profile['files'][path.name]['split']
                if not prompts.loc[prompts.story_file.eq(path.name),'published_split'].eq(expected_split).all():
                    raise ArtifactError('Published split labels differ from pinned source profile')
        enriched,matched,coverage,summary=enrich_reference(corpus,prompts,lengths)
        attachments={'prompts.parquet':parquet_bytes(prompts),'story_metadata.parquet':parquet_bytes(enriched),
                     'source_lengths.parquet':parquet_bytes(lengths),'lengths.parquet':parquet_bytes(matched),'coverage.csv':csv_bytes(coverage)}
        report={'schema_version':1,'compatible':True,'operation':'published_reference_metadata','run_id':context.run_id,
                'baseline':baseline,'artifacts':artifacts,'source_status':source_status,'source_profile':profile,
                'summary':summary,'coverage':coverage.astype(object).where(pd.notna(coverage),None).to_dict('records'),
                'source_schemas':file_schema,'human_text_imported':False,'ai_text_exported':False,
                'classifier_changes':False,'llm_calls':False,'membership':'unknown for all supplied weights'}
        attachments['summary.md']=render_report(report).encode('utf-8')
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        report={'schema_version':1,'compatible':False,'operation':'published_reference_metadata','run_id':context.run_id,
                'baseline':baseline,'error':str(error)};attachments={}
    run=finish_run(context,report,output,baseline=baseline,inputs=inputs,
        policy={'id':'published-metadata-v1','human_lengths':'published metadata; measurement method unverified',
                'ai_lengths':'corresponding source text whitespace tokens; UTF-8 text hash',
                'author_labels':'raw prompt-origin human metadata; no entity disambiguation',
                'published_splits':'original paper only; not evidence of retrained model membership','classifier_changes':'none'},attachments=attachments)
    if not report['compatible']:
        print(f"Metadata import failed: {report['error']}\nManifest: {run['manifest_path']}");return 2
    for name,data in attachments.items():
        dest=output.with_suffix('.md') if name=='summary.md' else output.with_name(output.stem+'.'+name)
        dest.write_bytes(data)
    print(f"Imported metadata; lengths cover {summary['reference_length_rows']:,} reference rows.\nManifest: {run['manifest_path']}")
    return 0


if __name__=='__main__':raise SystemExit(main())
