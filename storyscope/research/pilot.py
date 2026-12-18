"""Prepare a blinded public-reference extraction pilot and rendered-prompt costs offline."""

import argparse
import math
from pathlib import Path
import re

import pandas as pd
import pyarrow.parquet as pq

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, fingerprint, load_taxonomy
from storyscope.research.extraction import plan_extraction
from storyscope.research.manuscript import canonical, immutable, ingest, read_json, sha
from storyscope.research.normalization import json_value
from storyscope.research.run_manifest import start_run, finish_run


PROFILE=REPO_ROOT/'storyscope/research/reference_sources/hf_storyscope_befcb672.json'
CONFIGS=REPO_ROOT/'storyscope/research/extraction_configs'


def prepare_pilot(stories, output, *, profile_path=PROFILE):
    """Dev subset, two explicit POV strata; original prose and exact released row.

    Selection and reference assignments stay in controller/evaluation sidecars.
    Provider request material contains only original rendered prompts and schemas.
    Deterministic sample selection is not representative corpus inference.
    """
    stories,output=Path(stories),Path(output)
    if output.exists() and any(output.iterdir()):
        raise ArtifactError('Use an empty pilot directory so sample selection cannot overwrite prior runs')
    profile=read_json(profile_path)
    story_fp=fingerprint(stories)
    expected=profile['files'].get(stories.name)
    if not expected or expected['split']!='dev' or any(story_fp[k]!=expected[k] for k in ('sha256','size_bytes')):
        raise ArtifactError('Pilot preparation requires the pinned, hash-verified public dev file')
    corpus_fp=fingerprint(ArtifactPaths().corpus)
    if corpus_fp['sha256']!=profile['reference_features_sha256']:
        raise ArtifactError('Released reference feature hash mismatch')
    taxonomy=load_taxonomy(ArtifactPaths().taxonomy)
    corpus=pd.read_parquet(ArtifactPaths().corpus)
    public=pq.read_table(stories).to_pylist()
    by_identity={}
    for row in public:
        for source in ('claude','deepseek','gemini','gpt','kimi'):
            text=row.get('story_'+source)
            if isinstance(text,str) and text.strip():
                by_identity[(int(row['prompt_id']),source)]=(row['title'],text)
    candidates=[]
    for index,row in corpus.iterrows():
        identity=(int(row['prompt_id']),row['source'])
        if identity not in by_identity:
            continue
        title,text=by_identity[identity]
        if title!=row.story_title:
            raise ArtifactError('Reference prose/title mismatch')
        candidates.append(dict(corpus_row=int(index),prompt_id=identity[0],source=identity[1],
                               title=title,text=text,characters=len(text),words=len(text.split()),
                               pov=str(row['PER_POV_001']),selection_key=sha(f'{identity[0]}:{identity[1]}'.encode())))
    if len({(c['prompt_id'],c['source']) for c in candidates})!=len(candidates):
        raise ArtifactError('Duplicate reference story identity')
    selected=[]
    for label in ('first','third'):
        choices=[c for c in candidates if label in c['pov'].casefold() and
                 1600<=c['words']<=10000 and c['characters']<=280000 and
                 all(c['source']!=s['source'] and c['prompt_id']!=s['prompt_id'] for s in selected)]
        if not choices:
            raise ArtifactError(f'No adequate {label}-person pilot sample')
        selected.append(min(choices,key=lambda c:c['selection_key']))
    output.mkdir(parents=True,exist_ok=True)
    configs={name:read_json(CONFIGS/(name+'.json')) for name in ('gemini-free','codex-subscription','claude-subscription')}
    sample_rows=[]; costs=[]
    for n,sample in enumerate(selected,1):
        sid=f'sample-{n:02}'
        # Do not embed source/title/original prompt in prose filenames or prompts.
        prose=output/'controller'/f'{sid}.txt'
        immutable(prose,sample['text'].encode('utf-8'))
        units=[dict(unit_id='whole',start=0,end=len(sample['text']),kind='story',completeness='complete')]
        words=list(re.finditer(r'\S+',sample['text']))
        for count in (800,1600):
            for position,first in [('start',0),('middle',(len(words)-count)//2)]:
                units.append(dict(unit_id=f'excerpt-{position}-{count}',start=words[first].start(),
                                  end=words[first+count-1].end(),kind='excerpt',completeness='incomplete'))
        document=ingest(prose,output/'controller',sid,units)
        ref={fid:json_value(corpus.iloc[sample['corpus_row']][fid]) for fid in taxonomy.features}
        immutable(output/'evaluation'/f'{sid}.released-vector.json',canonical(ref))
        plans={}
        for name,config in configs.items():
            plan=plan_extraction(document,'whole',config)
            immutable(output/'controller'/f'{sid}.{name}.plan.json',canonical(plan))
            plans[name]=plan['plan_id']
            # Whitelist only provider input into a separate review/export area.
            for request in plan['requests']:
                immutable(output/'request-material'/sid/name/f'{request["dimension"]}.prompt.txt',request['prompt'].encode('utf-8'))
                immutable(output/'request-material'/sid/name/f'{request["dimension"]}.schema.json',canonical(request['schema']))
            if name=='gemini-free':
                costs.append(dict(sample_id=sid,characters=sample['characters'],words=sample['words'],
                                  input_tokens_estimate=plan['input_token_estimate'],
                                  input_tokens_low=sum(r['input_token_estimate_range'][0] for r in plan['requests']),
                                  input_tokens_high=sum(r['input_token_estimate_range'][1] for r in plan['requests']),
                                  output_token_cap_per_request=config['max_output_tokens'],
                                  paid_api_output_cap_scenario_usd=plan['paid_api_estimate_usd']))
        sample_rows.append({k:v for k,v in sample.items() if k not in {'text','selection_key'}}|dict(sample_id=sid,
                            document=str(document.resolve()),text_sha256=sha(sample['text'].encode('utf-8')),plans=plans,
                            granularity_units=units,complete_story_status='assumed from released story provenance; manual confirmation pending'))
    # Representative prompt sizes from source-specific empirical 10th/50th/90th length percentiles.
    representative=[]
    original=__import__('importlib').import_module('storyscope.5_feature_application.apply_features')
    original_taxonomy=original.Taxonomy.from_json(str(ArtifactPaths().taxonomy))
    for source in ('claude','deepseek','gemini','gpt','kimi'):
        group=sorted([c for c in candidates if c['source']==source],key=lambda c:(c['characters'],c['selection_key']))
        for q in (.1,.5,.9):
            c=group[round((len(group)-1)*q)]
            prompts=[original.build_dimension_prompt(d,c['text']) for d in original_taxonomy.dimensions]
            estimated=sum(math.ceil(len(p)/4) for p in prompts)
            ref={fid:json_value(corpus.iloc[c['corpus_row']][fid]) for fid in taxonomy.features}
            output_json_chars=sum(len(canonical({f.id:ref[f.id] for f in d.features}).decode('utf-8')) for d in original_taxonomy.dimensions)
            output_proxy=math.ceil(output_json_chars/4)
            representative.append(dict(source=source,source_candidates=len(group),length_quantile=q,
                prompt_id=c['prompt_id'],story_characters=c['characters'],story_words=c['words'],
                rendered_prompt_characters=sum(map(len,prompts)),input_tokens_estimate=estimated,
                output_tokens_released_json_proxy=output_proxy,
                paid_api_visible_json_scenario_usd=(estimated*.5+output_proxy*3)/1e6,
                paid_api_8192_output_cap_scenario_usd=(estimated*.5+10*8192*3)/1e6,
                paid_api_original_65536_output_cap_scenario_usd=(estimated*.5+10*65536*3)/1e6))
    report=dict(schema_version=1,compatible=True,operation='offline_extraction_pilot',live_approved=False,provider_calls=0,
                public_revision=profile['revision'],candidate_count=len(candidates),samples=sample_rows,
                cost_estimates=costs,representative_costs=representative,
                pricing=dict(as_of='2026-12-11',model='gemini-3-flash-preview',input_usd_per_million=.5,
                             output_including_thinking_usd_per_million=3.,free_tier_usd_if_eligible=0,
                             url='https://aistudio.google.com/docs/pricing#gemini-3-flash-preview'),
                estimate_method='Exact upstream-rendered prompts; approximate chars/4 token conversion, not countTokens or measured bills.',
                human_text_status='Not present in released public parquet; two permitted human samples and reviewers still required',
                selection='Pinned dev file, exact identity/title match, first/third released POV strata, distinct prompts/sources, 1600–10000 words; SHA-order tie break',
                disclosure='POV labels used only for controller sampling. Extraction receives prose and one dimension prompt, never evaluation sidecars.')
    immutable(output/'evaluation'/'sample-map.json',canonical(sample_rows))
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stories',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args(argv)
    context=start_run('offline_extraction_pilot',{'stories':str(args.stories.resolve()),'output_dir':str(args.output_dir.resolve())})
    try:
        report=prepare_pilot(args.stories,args.output_dir)
        report['run_id']=context.run_id
        # Flatten archived attachment names: preserving nested content-addressed
        # paths under runs/<id>/attachments can exceed Windows MAX_PATH.
        attachments={};index=[]
        for n,path in enumerate(sorted(p for p in args.output_dir.rglob('*') if p.is_file())):
            data=path.read_bytes();name=f'artifact-{n:04d}{path.suffix}'
            attachments[name]=data
            index.append(dict(prepared_path=path.relative_to(args.output_dir).as_posix(),
                              archive_attachment=name,sha256=sha(data),size_bytes=len(data)))
        report['prepared_artifacts']=index
        finish_run(context,report,args.output_dir/'pilot.json',inputs={'public_stories':args.stories,
                   'source_profile':PROFILE,'reference_vectors':ArtifactPaths().corpus,
                   **{name:CONFIGS/(name+'.json') for name in ('gemini-free','codex-subscription','claude-subscription')}},
                   baseline={'id':'original-ten-dimension-prompts; experimental provider configurations'},
                   policy={'id':'offline-pilot-v1','live_calls':0},
                   attachments=attachments)
        for name,data in attachments.items():
            (args.output_dir/('pilot.'+name)).write_bytes(data)
        print(f"Prepared {len(report['samples'])} samples offline; 0 provider calls. {args.output_dir/'pilot.json'}")
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        p.error(str(error))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
