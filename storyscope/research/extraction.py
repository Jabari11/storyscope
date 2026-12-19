"""Offline ten-dimension plans, manual/mock execution, immutable cache and resume ledger."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import time

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, fingerprint, load_taxonomy
from storyscope.research.extraction_providers import DeferredRequest, execute_live, parse_recording, prepare_transport, validate_config
from storyscope.research.manuscript import canonical, immutable, load_unit, read_json, safe_id, sha
from storyscope.research.statistical_normalization import decode


LIMIT = 280000
POLICY = 'upstream-ten-dimensions-v1'


def _shape(definition):
    scalar = {'type':['string','number','null']}
    return {'anyOf':[scalar,{'type':'array','items':{'type':['string','number']}}]} if definition['type']=='multi_select' else scalar


def plan_extraction(document, unit_id, config, taxonomy_path=ArtifactPaths().taxonomy):
    config = validate_config(config)
    binding, text = load_unit(document, unit_id)
    taxonomy = load_taxonomy(taxonomy_path)
    from storyscope.research.baseline import verify_baseline
    baseline = verify_baseline(ArtifactPaths(taxonomy=Path(taxonomy_path)),choice='released')
    if baseline['status']!='matched':
        raise ArtifactError('Original baseline mismatch; experimental prompt policies need separate configurations')
    original = importlib.import_module('storyscope.5_feature_application.apply_features')
    original_taxonomy = original.Taxonomy.from_json(str(taxonomy_path))
    requests = []
    for dimension in original_taxonomy.dimensions:
        prompt = original.build_dimension_prompt(dimension, text)
        ids = [f.id for f in dimension.features]
        schema = {'type':'object', 'properties':{fid:_shape(taxonomy.features[fid].definition) for fid in ids},
                  'required':ids, 'additionalProperties':False}
        # Google's documented ~4 chars/token, with a 3–5 chars/token sensitivity.
        # This is NOT countTokens, a tokenizer result or a billing measurement.
        proxy = math.ceil(len(prompt)/4)
        requests.append(dict(dimension=dimension.key, feature_ids=ids, prompt=prompt,
            prompt_sha256=sha(prompt.encode('utf-8')), schema=schema,
            prompt_characters=len(prompt), prompt_utf8_bytes=len(prompt.encode('utf-8')),
            input_token_estimate=proxy, input_token_estimate_range=[math.ceil(len(prompt)/5),math.ceil(len(prompt)/3)],
            maximum_output_tokens_requested=config['max_output_tokens'],
            paid_api_estimate_usd=(proxy*config.get('input_usd_per_million',0)+
                                  config['max_output_tokens']*config.get('output_usd_per_million',0))/1e6,
            transport=prepare_transport(config,schema)))
    sources = {'taxonomy':fingerprint(taxonomy_path),'upstream_extractor':fingerprint(Path(original.__file__)),
               'wrapper':fingerprint(Path(__file__)),
               'provider_adapter':fingerprint(Path(importlib.import_module('storyscope.research.extraction_providers').__file__))}
    for name in ('manuscript','statistical_normalization','normalization','artifacts'):
        sources[name]=fingerprint(Path(importlib.import_module('storyscope.research.'+name).__file__))
    sources['original_encoder']=fingerprint(Path(importlib.import_module('storyscope.utils.feature_encoder').__file__))
    if config['provider']=='codex_cli':
        for name in ('codex_pilot','codex_subscription'):
            sources[name]=fingerprint(Path(__file__).with_name(name+'.py'))
    plan = dict(schema_version=1, binding=binding, configuration=config, sources=sources,
        character_limit=LIMIT, original_characters=len(text), transmitted_story_characters=min(len(text),LIMIT),
        truncated=len(text)>LIMIT, discarded_characters=max(0,len(text)-LIMIT),
        truncation_marker='\n\n[... story truncated ...]' if len(text)>LIMIT else None,
        transmitted_text_sha256=sha(text[:LIMIT].encode('utf-8')),
        live_execution_enabled=False, provider_calls=0, requests=requests,
        input_token_estimation='rendered prompt characters / 4; sensitivity 3–5; exact countTokens deferred until approved',
        input_token_estimate=sum(r['input_token_estimate'] for r in requests),
        paid_api_estimate_usd=sum(r['paid_api_estimate_usd'] for r in requests),
        scope_caveat='Narrative completeness is user-declared; a scene is not assumed to be a whole story.')
    plan['plan_id'] = sha(canonical(plan))
    return plan


def verify_plan(plan):
    copy = {k:v for k,v in plan.items() if k!='plan_id'}
    if sha(canonical(copy)) != plan.get('plan_id'):
        raise ArtifactError('Extraction plan identity changed')
    validate_config(plan['configuration'])
    for request in plan['requests']:
        if sha(request['prompt'].encode('utf-8')) != request['prompt_sha256']:
            raise ArtifactError('Prompt hash mismatch')
    for source in plan['sources'].values():
        if fingerprint(Path(source['path']))['sha256'] != source['sha256']:
            raise ArtifactError('Extraction code/taxonomy changed; prepare a new plan')


def parse_assignments(text, request, taxonomy):
    def pairs(items):
        result = {}
        for key,value in items:
            if key in result:
                raise ArtifactError('Duplicate response key')
            result[key] = value
        return result
    def bad_constant(value):
        raise ArtifactError(f'Non-JSON numerical constant: {value}')
    value = json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)
    if not isinstance(value,dict) or set(value)!=set(request['feature_ids']):
        raise ArtifactError('Response requires exactly the requested dimension feature IDs')
    diagnostics = {}
    for fid,answer in value.items():
        definition = taxonomy.features[fid].definition
        if type(answer) not in (str,int,float,list,type(None)):
            raise ArtifactError(f'Wrong response shape: {fid}')
        if isinstance(answer,list) and (definition['type']!='multi_select' or any(type(v) not in (str,int,float) for v in answer)):
            raise ArtifactError(f'Wrong response list shape: {fid}')
        diagnostics[fid] = asdict(decode(answer,definition))
    return value, diagnostics


def _cache_identity(plan, request, repeat):
    # Request-level scope and source identities exclude mutable ledger timestamps.
    value = dict(binding=plan['binding'], sources=plan['sources'], configuration=plan['configuration'],
                 prompt_sha256=request['prompt_sha256'], schema=request['schema'],
                 independent_repeat=repeat)
    return sha(canonical(value))


def _load_cached(folder, key):
    result = read_json(folder/'result.json')
    if result.get('cache_key') != key:
        raise ArtifactError('Cache identity mismatch')
    for name, digest in result['attachments'].items():
        if Path(name).name != name or sha((folder/name).read_bytes()) != digest:
            raise ArtifactError('Cache attachment integrity failure')
    return result


def _save_ledger(path, value):
    # Single writer protected by an exclusive run lock. Atomic resume state.
    temp = path.with_suffix('.tmp')
    temp.write_bytes(canonical(value)); temp.replace(path)


def run_offline(plan, store, *, repeat='cached', manual_dir=None, max_requests=10, max_estimated_usd=0.,
                max_attempts=3, min_interval_seconds=0, retry_failed=False, response_provider=None, clock=time.time):
    """No model calls. Manual files are recorded responses, not extraction gold.

    A new repeat ID bypasses previous repetitions' caches; the same ID resumes
    that independent run. Budgets include failures/retries, persist across resume,
    and pause rather than sleeping on rate limits. Unknown inflight work is never
    silently repeated. An injected provider is only for offline software tests.
    """
    verify_plan(plan)
    provider = plan['configuration']['provider']
    if provider not in {'mock','manual'}:
        execute_live()
    if type(max_requests) is not int or max_requests < 0 or max_estimated_usd < 0 or not math.isfinite(max_estimated_usd):
        raise ArtifactError('Budgets must be nonnegative and finite')
    if type(max_attempts) is not int or max_attempts < 1 or not math.isfinite(min_interval_seconds) or min_interval_seconds < 0:
        raise ArtifactError('Invalid retry/pacing limits')
    safe_id(repeat)
    store = Path(store)
    folder = store/'runs'/plan['plan_id']/repeat
    folder.mkdir(parents=True, exist_ok=True)
    lock_path = folder/'run.lock'
    try:
        lock = lock_path.open('x')
    except FileExistsError:
        raise ArtifactError('Run is locked; inspect interrupted work before removing a stale lock')
    try:
        immutable(folder/'plan.json', canonical(plan))
        ledger_path = folder/'ledger.json'
        ledger = read_json(ledger_path) if ledger_path.exists() else dict(schema_version=1,plan_id=plan['plan_id'],
            repeat=repeat, requests_spent=0, estimated_usd_reserved=0., entries={}, last_request_time=None)
        if ledger['plan_id']!=plan['plan_id'] or ledger['repeat']!=repeat:
            raise ArtifactError('Ledger plan/repetition identity mismatch')
        ledger.setdefault('execution_history',[]).append(dict(at=clock(),max_requests=max_requests,
                     max_estimated_usd=max_estimated_usd,max_attempts=max_attempts,
                     min_interval_seconds=min_interval_seconds,retry_failed=retry_failed))
        if ledger.get('provider_retry_at',0)>clock():
            _save_ledger(ledger_path,ledger)
            return ledger_path
        taxonomy = load_taxonomy(Path(plan['sources']['taxonomy']['path']))
        for request in plan['requests']:
            dimension = request['dimension']
            entry = ledger['entries'].setdefault(dimension,{'status':'pending','attempts':0})
            key = _cache_identity(plan,request,repeat)
            cache = store/'cache'/key
            if entry['status']=='inflight' or (entry['status']=='failed' and not retry_failed):
                continue
            if (cache/'result.json').exists():
                _load_cached(cache,key)
                entry.update(status='succeeded',cache_key=key,cache_hit=True)
                continue
            if entry['status']=='succeeded':
                raise ArtifactError('Successful ledger entry has lost its cache')
            if entry.get('retry_at',0)>clock():
                continue
            if entry['attempts']>=max_attempts:
                entry['status']='failed'; continue
            charge = 0. # These two providers cannot generate API charges.
            if ledger['requests_spent']>=max_requests or ledger['estimated_usd_reserved']+charge>max_estimated_usd:
                entry['status']='budget_paused'; break
            if ledger['last_request_time'] is not None and clock()-ledger['last_request_time']<min_interval_seconds:
                entry.update(status='rate_paused', retry_at=ledger['last_request_time']+min_interval_seconds); break
            if provider=='manual' and (manual_dir is None or not (Path(manual_dir)/(dimension+'.json')).is_file()):
                entry['status']='awaiting_manual_response'; continue
            entry.update(status='inflight', attempts=entry['attempts']+1)
            ledger['requests_spent']+=1; ledger['estimated_usd_reserved']+=charge
            ledger['last_request_time']=clock()
            _save_ledger(ledger_path,ledger)
            attempt = folder/dimension/str(entry['attempts'])
            immutable(attempt/'prompt.txt',request['prompt'].encode('utf-8'))
            immutable(attempt/'execution.json',canonical(dict(transport=request['transport'],
                      recorded_at=datetime.now(timezone.utc).isoformat(), fixture=provider=='mock')))
            try:
                if response_provider:
                    raw = response_provider(request)
                elif provider=='manual':
                    raw = (Path(manual_dir)/(dimension+'.json')).read_bytes()
                else:
                    values = {}
                    for fid in request['feature_ids']:
                        d=taxonomy.features[fid].definition; v=d['values'][0]
                        values[fid]=[v] if d['type']=='multi_select' else v
                    raw=canonical(values)
                immutable(attempt/'response.raw',raw)
                response=parse_recording(provider,raw)
                immutable(attempt/'response.metadata.json',canonical(response.metadata))
                assignments, diagnostics = parse_assignments(response.text,request,taxonomy)
                original = importlib.import_module('storyscope.5_feature_application.apply_features')
                normalized = original.normalize_features(assignments,original.Taxonomy.from_json(plan['sources']['taxonomy']['path']))
                artifacts={'response.raw':raw,'response.metadata.json':canonical(response.metadata),
                           'assignments.parsed.json':canonical(assignments),'values.baseline_normalized.json':canonical(normalized),
                           'annotations.statistical.json':canonical(diagnostics)}
                for name,data in artifacts.items():
                    immutable(cache/name,data)
                result=dict(schema_version=1,cache_key=key, fixture=provider=='mock',
                            assignment_validity='unreviewed',attachments={n:sha(d) for n,d in artifacts.items()})
                immutable(cache/'result.json',canonical(result))
                entry.update(status='succeeded',cache_key=key,cache_hit=False)
            except DeferredRequest as error:
                entry.update(status='retry_wait', retry_at=clock()+max(error.retry_after,2**entry['attempts']), error=str(error))
                ledger['provider_retry_at']=entry['retry_at']
                immutable(attempt/'failure.json',canonical({'error':str(error),'retry_at':entry['retry_at']}))
                _save_ledger(ledger_path,ledger); break
            except (ArtifactError,ValueError,KeyError,TypeError,OSError) as error:
                entry.update(status='failed',error=str(error))
                immutable(attempt/'failure.json',canonical({'error':str(error),'raw_preserved':(attempt/'response.raw').exists()}))
            _save_ledger(ledger_path,ledger)
        _save_ledger(ledger_path,ledger)
        return ledger_path
    finally:
        lock.close(); lock_path.unlink()


def collect_vector(plan, ledger_path, store):
    verify_plan(plan)
    ledger=read_json(ledger_path)
    if ledger['plan_id']!=plan['plan_id']:
        raise ArtifactError('Ledger/plan mismatch')
    vector={}
    for request in plan['requests']:
        entry=ledger['entries'].get(request['dimension'],{})
        if entry.get('status')!='succeeded':
            raise ArtifactError('All ten dimensions must succeed before attaching a complete vector')
        key=_cache_identity(plan,request,ledger['repeat'])
        if entry.get('cache_key')!=key:
            raise ArtifactError('Ledger cache binding mismatch')
        folder=Path(store)/'cache'/key
        _load_cached(folder,key)
        assignments=read_json(folder/'assignments.parsed.json')
        parse_assignments(json.dumps(assignments),request,load_taxonomy(Path(plan['sources']['taxonomy']['path'])))
        vector.update(assignments)
    return vector


def cache_recorded_response(plan,request,repeat,store,raw,metadata=None):
    """Validate/preserve a recorded response without invoking any provider."""
    verify_plan(plan)
    taxonomy=load_taxonomy(Path(plan['sources']['taxonomy']['path']))
    response=parse_recording(plan['configuration']['provider'],raw)
    assignments,diagnostics=parse_assignments(response.text,request,taxonomy)
    original=importlib.import_module('storyscope.5_feature_application.apply_features')
    normalized=original.normalize_features(assignments,original.Taxonomy.from_json(plan['sources']['taxonomy']['path']))
    key=_cache_identity(plan,request,repeat);folder=Path(store)/'cache'/key
    artifacts={'response.raw':raw,'response.metadata.json':canonical({**response.metadata,**(metadata or {})}),
               'assignments.parsed.json':canonical(assignments),'values.baseline_normalized.json':canonical(normalized),
               'annotations.statistical.json':canonical(diagnostics)}
    for name,data in artifacts.items():immutable(folder/name,data)
    immutable(folder/'result.json',canonical(dict(schema_version=1,cache_key=key,fixture=False,
              assignment_validity='unreviewed',attachments={name:sha(data) for name,data in artifacts.items()})))
    return key


def attach_completed_run(document, unit_id, plan, ledger_path, extraction_store, manuscript_store):
    from storyscope.research.manuscript import attach_vector
    binding,_=load_unit(document,unit_id)
    if binding!=plan['binding']:
        raise ArtifactError('Extraction plan refers to different text or scope')
    assignments=collect_vector(plan,ledger_path,extraction_store)
    ledger=read_json(ledger_path)
    responses={}
    metadata={}
    for request in plan['requests']:
        key=ledger['entries'][request['dimension']]['cache_key']
        cache=Path(extraction_store)/'cache'/key
        responses[request['dimension']]=(cache/'response.raw').read_bytes()
        metadata[request['dimension']]=read_json(cache/'response.metadata.json')
    configuration=dict(extraction=plan['configuration'],plan_id=plan['plan_id'],independent_repeat=ledger['repeat'],
                       ledger=fingerprint(ledger_path),provider_observations=metadata)
    return attach_vector(document,unit_id,assignments,manuscript_store,
                         origin=({'mock':'fixture','manual':'manual_recording'}.get(plan['configuration']['provider'],'provider_extraction')),
                         configuration=configuration,source_text_sha256=binding['text_sha256'],
                         taxonomy_path=Path(plan['sources']['taxonomy']['path']),extraction_responses=responses)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('plan'); a.add_argument('document',type=Path); a.add_argument('unit_id'); a.add_argument('--config',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('run'); a.add_argument('plan',type=Path); a.add_argument('--store',type=Path,default=Path('outputs/research/extractions'))
    a.add_argument('--repeat',default='cached'); a.add_argument('--manual-dir',type=Path); a.add_argument('--max-requests',type=int,default=10)
    a.add_argument('--max-estimated-usd',type=float,default=0); a.add_argument('--min-interval-seconds',type=float,default=0)
    a.add_argument('--retry-failed',action='store_true',help='Explicitly reattempt failed offline responses within the same attempt/request budgets')
    a=sub.add_parser('collect'); a.add_argument('plan',type=Path); a.add_argument('ledger',type=Path); a.add_argument('--store',type=Path,default=Path('outputs/research/extractions')); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('attach-run'); a.add_argument('document',type=Path); a.add_argument('unit_id'); a.add_argument('plan',type=Path); a.add_argument('ledger',type=Path)
    a.add_argument('--extraction-store',type=Path,default=Path('outputs/research/extractions'))
    a.add_argument('--manuscript-store',type=Path,default=Path('outputs/research/manuscripts'))
    args=p.parse_args(argv)
    try:
        if args.command=='plan':
            plan=plan_extraction(args.document,args.unit_id,read_json(args.config)); immutable(args.output,canonical(plan))
            print(f"{args.output}: 10 requests; truncation={plan['truncated']}; live execution disabled")
        elif args.command=='run':
            print(run_offline(read_json(args.plan),args.store,repeat=args.repeat,manual_dir=args.manual_dir,
                             max_requests=args.max_requests,max_estimated_usd=args.max_estimated_usd,min_interval_seconds=args.min_interval_seconds,
                             retry_failed=args.retry_failed))
        elif args.command=='collect':
            immutable(args.output,canonical(collect_vector(read_json(args.plan),args.ledger,args.store))); print(args.output)
        else:
            print(attach_completed_run(args.document,args.unit_id,read_json(args.plan),args.ledger,args.extraction_store,args.manuscript_store))
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        p.error(str(error))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
