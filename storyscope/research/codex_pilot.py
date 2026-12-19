"""Bounded, resumable Codex Plus pilot using official noninteractive codex exec.

Only the explicitly selected public reference text is sent. Each dimension is
an independent request, with no repository, tools, memories or prior turns.
Account checks use the official read-only app-server metadata interface.
"""

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Thread
import time

from storyscope.research.artifacts import ArtifactError,fingerprint
from storyscope.research.codex_subscription import native_cli,preflight,allowance_gate
from storyscope.research.extraction import plan_extraction,verify_plan,cache_recorded_response,_save_ledger
from storyscope.research.extraction_providers import subscription_environment,parse_recording
from storyscope.research.manuscript import canonical,immutable,read_json,sha
from storyscope.research.artifacts import REPO_ROOT


CLI_VERSION='codex-cli 0.177.4'
DISABLED_FEATURES=('apps','browser_annotation_api','browser_use','browser_use_external','browser_use_full_cdp_access',
                   'code_mode','code_mode_host','enable_mcp_apps','hooks','image_generation','in_app_browser','memories',
                   'multi_agent','multi_agent_v2','plugins','remote_plugin','shell_tool','skill_mcp_dependency_install',
                   'view_image','fast_mode','ultrafast_mode')
NEUTRAL_INSTRUCTIONS='You are a literary analyst. Follow the user extraction prompt. Return the requested JSON object. Do not call tools.'


def verify_public_reference(reference,sample,expected_text_hash):
    """Bind the pilot to actual published generated prose, never a detector label."""
    from storyscope.research.pilot import PROFILE
    import pyarrow.parquet as pq
    profile=read_json(PROFILE)
    if reference.get('public_revision')!=profile['revision'] or sample.get('source') not in {'claude','deepseek','gemini','gpt','kimi'}:
        raise ArtifactError('The first pilot requires published AI generation provenance')
    path=REPO_ROOT/'outputs/research/reference_downloads'/profile['revision']/'stories_dev.parquet'
    bound=fingerprint(path);expected=profile['files']['stories_dev.parquet']
    if any(bound[key]!=expected[key] for key in ('sha256','size_bytes')):
        raise ArtifactError('Public dev prose file hash mismatch')
    column='story_'+sample['source']
    table=pq.read_table(path,columns=['prompt_id','title',column]).to_pylist()
    rows=[row for row in table if row['prompt_id']==sample['prompt_id']]
    if len(rows)!=1 or rows[0]['title']!=sample['title'] or sha(rows[0][column].encode('utf-8'))!=expected_text_hash:
        raise ArtifactError('Selected text does not match the recorded public generated story')
    return {'public_revision':profile['revision'],'story_file':bound,'generation_record_verified':True}


def child_environment(environment):
    result=subscription_environment('codex_cli',environment)
    # Session identifiers are never carried into new independent extraction runs.
    for name in ('CODEX_THREAD_ID','CODEX_SESSION_ID','CODEX_TURN_ID'):result.pop(name,None)
    return result


def command(executable,config,scratch):
    scratch=Path(scratch)
    argv=[str(executable),'exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check',
          '--strict-config','--sandbox','read-only','--json','--color','never','--model',config['model'],
          '--output-schema',str(scratch/'response.schema.json'),'--output-last-message',str(scratch/'response.json')]
    for feature in DISABLED_FEATURES:argv.extend(['--disable',feature])
    argv.extend(['--enable','skip_host_skill_discovery'])
    for setting in ('forced_login_method="chatgpt"','model_provider="openai"','approval_policy="never"',
                    'web_search="disabled"','tools.web_search=false','mcp_servers={}',
                    'skills.include_instructions=false','memories.generate_memories=false','memories.use_memories=false',
                    'project_doc_max_bytes=0','service_tier="default"','analytics.enabled=false',
                    'developer_instructions=""','personality="none"',
                    'model_reasoning_effort="'+config['reasoning']+'"',
                    'model_instructions_file='+json.dumps(str(scratch/'instructions.txt'))):
        argv.extend(['-c',setting])
    return argv+['-']


def prepare(reference_pilot,folder,*,executable=None,max_invocations=30,minimum_remaining_percent=30,
            max_allowance_drop=10,supersedes=None,revision_reason=None):
    if type(max_invocations) is not int or not 1<=max_invocations<=30:
        raise ArtifactError('The initial pilot permits at most 30 dimension invocations, including failures')
    if not 0<max_allowance_drop<=10:raise ArtifactError('The initial pilot permits at most ten percentage points of observed allowance reduction')
    prior=None;baseline=None
    if supersedes is not None:
        if not revision_reason:raise ArtifactError('A superseding configuration requires an explicit reviewed reason')
        previous=Path(supersedes);old_protocol=read_json(previous/'protocol.json');old_ledger=read_json(previous/'ledger.json')
        if sha(canonical({k:v for k,v in old_protocol.items() if k!='protocol_id'}))!=old_protocol['protocol_id'] or old_ledger['protocol_id']!=old_protocol['protocol_id']:
            raise ArtifactError('Superseded protocol/ledger integrity mismatch')
        if any(e['status']!='failed' for e in old_ledger['entries'].values()):
            raise ArtifactError('This revision path only handles reviewed failures before any accepted assignments')
        max_invocations=min(max_invocations,old_protocol['max_invocations']-old_ledger['invocations'])
        if max_invocations<1:raise ArtifactError('The original invocation budget is exhausted')
        minimum_remaining_percent=max(minimum_remaining_percent,old_protocol['minimum_remaining_percent'])
        max_allowance_drop=min(max_allowance_drop,old_protocol['max_observed_allowance_drop_percentage_points'])
        prior={'protocol':fingerprint(previous/'protocol.json'),'ledger':fingerprint(previous/'ledger.json'),
               'invocations':old_ledger['invocations']+old_protocol.get('prior_failed_invocations',0),'reason':revision_reason}
        baseline=old_ledger.get('baseline_preflight')
    folder=Path(folder)
    if folder.exists():raise ArtifactError('Pilot preparation requires a new directory')
    reference=read_json(reference_pilot);sample=reference['samples'][0]
    executable=native_cli(executable)
    config={'id':'experimental-codex-plus-low-v2','provider':'codex_cli','model':'gpt-6.2-sol',
            'auth_mode':'chatgpt_subscription','prompt_policy':'upstream-ten-dimensions-v1',
            'max_output_tokens':8192,'reasoning':'low','provider_version':CLI_VERSION}
    plan=plan_extraction(sample['document'],'whole',config)
    if plan['binding']['text_sha256']!=sample['text_sha256'] or plan['truncated']:
        raise ArtifactError('Reference text binding mismatch or unexpected truncation')
    public_source=verify_public_reference(reference,sample,plan['binding']['text_sha256'])
    if prior and (old_protocol['text_sha256']!=sample['text_sha256'] or old_protocol['model']!=config['model'] or old_protocol['reasoning']!=config['reasoning']):
        raise ArtifactError('A software-error retry must keep the same public text, model and reasoning')
    folder.mkdir(parents=True)
    immutable(folder/'plan.json',canonical(plan))
    snapshots={}
    for label,bound in plan['sources'].items():
        data=Path(bound['path']).read_bytes()
        if sha(data)!=bound['sha256']:raise ArtifactError('Extraction source changed during preparation')
        name=label+'__'+Path(bound['path']).name
        immutable(folder/'source-snapshots'/name,data);snapshots[name]=bound['sha256']
    schedule=[{'repeat':f'repeat-{repeat:02d}','dimension':request['dimension']} for repeat in (1,2,3) for request in plan['requests']]
    protocol={'schema_version':1,'approval_basis':'User requested proceeding with the public-reference Codex pilot within Plus included usage on 2026-12-19',
              'approved_scope':'One existing public reference story; original ten-dimension prompts; no private manuscript',
              'model':config['model'],'reasoning':config['reasoning'],'cli_version':CLI_VERSION,
              'executable':fingerprint(executable),'plan_id':plan['plan_id'],'text_sha256':sample['text_sha256'],
              'max_invocations':max_invocations,'minimum_remaining_percent':minimum_remaining_percent,
              'max_observed_allowance_drop_percentage_points':max_allowance_drop,'incremental_api_budget_usd':0,
              'paid_credit_fallback_permitted':False,'automatic_retry':False,'request_timeout_seconds':180,
              'maximum_prompt_characters':40000,'neutral_instructions_sha256':sha(NEUTRAL_INSTRUCTIONS.encode()),
              'disabled_features':DISABLED_FEATURES,'schedule':schedule,
              'public_source':public_source,
              'source_snapshots':snapshots,
              'prior_failed_invocations':prior['invocations'] if prior else 0,'supersedes':prior,
              'initial_allowance_sha256':sha(canonical(baseline)) if baseline else None,
              'control_limitations':['No hard output-token limit is exposed by codex exec.',
                                    'Internal CLI retries may consume additional allowance.',
                                    'Usage snapshots are not reservations; other chats share limits.',
                                    'One request can cross an observed-usage threshold before the following check.']}
    protocol['protocol_id']=sha(canonical(protocol))
    immutable(folder/'protocol.json',canonical(protocol))
    if baseline:immutable(folder/'initial-allowance.json',canonical(baseline))
    # Evaluation metadata stays with the controller and never enters scratch cwd.
    immutable(folder/'evaluation.json',canonical({'reference_pilot':fingerprint(reference_pilot),
                  'sample_id':sample['sample_id'],'document':sample['document'],
                  'released_vector':str(Path(reference_pilot).parent/'evaluation'/(sample['sample_id']+'.released-vector.json'))}))
    return folder/'protocol.json'


def check_protocol(folder):
    folder=Path(folder);protocol=read_json(folder/'protocol.json');plan=read_json(folder/'plan.json')
    if sha(canonical({k:v for k,v in protocol.items() if k!='protocol_id'}))!=protocol['protocol_id']:
        raise ArtifactError('Pilot protocol was altered')
    verify_plan(plan)
    if plan['plan_id']!=protocol['plan_id'] or protocol['cli_version']!=CLI_VERSION:
        raise ArtifactError('Protocol/plan/CLI version mismatch')
    if protocol['neutral_instructions_sha256']!=sha(NEUTRAL_INSTRUCTIONS.encode()):
        raise ArtifactError('Neutral instruction configuration changed')
    if fingerprint(Path(protocol['executable']['path']))!=protocol['executable']:
        raise ArtifactError('Codex executable changed; a new reviewed configuration is required')
    return protocol,plan


def allowance_change(baseline,current):
    """Compare the same quota windows; resets do not erase pilot budget history."""
    before={(w['bucket'],w['window']):w for w in baseline['gate']['windows']}
    changes=[]
    for window in current['gate']['windows']:
        original=before.get((window['bucket'],window['window']))
        if not original or original.get('resetsAt')!=window.get('resetsAt'):
            raise ArtifactError('Allowance windows changed/reset; review a new session budget before continuing')
        changes.append(max(0,window['usedPercent']-original['usedPercent']))
    if len(changes)!=len(before):raise ArtifactError('Allowance window coverage changed')
    return max(changes,default=0)


def _stop(process):
    if process.poll() is None:
        if os.name=='nt':
            # Only the process tree created for this invocation is terminated.
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
        else:process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)


def invoke(executable,config,request,attempt,*,timeout=180,env=None):
    """One isolated official CLI process; never resume, use a shell, or fall back."""
    attempt=Path(attempt);attempt.mkdir(parents=True,exist_ok=False)
    immutable(attempt/'prompt.txt',request['prompt'].encode('utf-8'))
    child_env=child_environment(os.environ if env is None else env)
    with tempfile.TemporaryDirectory(prefix='storyscope-extract-') as temporary:
        scratch=Path(temporary)
        if any(scratch.iterdir()):raise ArtifactError('Extraction scratch directory must start empty')
        (scratch/'instructions.txt').write_text(NEUTRAL_INSTRUCTIONS,encoding='utf-8')
        (scratch/'response.schema.json').write_bytes(canonical(request['schema']))
        argv=command(executable,config,scratch)
        execution={'argv':argv,'cwd':str(scratch),'environment_policy':'reject API/provider overrides; drop inherited thread/session IDs',
                   'stdin_sha256':request['prompt_sha256'],'schema_sha256':sha(canonical(request['schema'])),
                   'started_at_utc':datetime.now(timezone.utc).isoformat(),'timeout_seconds':timeout,
                   'auth_mode_requested':'chatgpt_subscription','fixture':False}
        immutable(attempt/'execution.json',canonical(execution))
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        with (attempt/'response.raw').open('wb') as stdout,(attempt/'stderr.txt').open('wb') as stderr:
            process=subprocess.Popen(argv,cwd=scratch,env=child_env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                     stderr=stderr,creationflags=flags)
            contaminated=[]
            def consume():
                for line in process.stdout:
                    stdout.write(line);stdout.flush()
                    try:event=json.loads(line)
                    except ValueError:continue
                    item=event.get('item',{})
                    if item and item.get('type') not in {'agent_message','reasoning','error'}:
                        contaminated.append(item.get('type'));_stop(process);break
            reader=Thread(target=consume,daemon=True);reader.start()
            try:
                process.stdin.write(request['prompt'].encode('utf-8'));process.stdin.close()
                process.wait(timeout=timeout)
            except BaseException:
                _stop(process);raise
            finally:
                reader.join(timeout=10)
                if process.stdout:process.stdout.close()
            if reader.is_alive():raise ArtifactError('Extraction output stream did not close')
        if (scratch/'response.json').is_file():
            immutable(attempt/'response.final.json',(scratch/'response.json').read_bytes())
        raw=(attempt/'response.raw').read_bytes()
        if contaminated:raise ArtifactError('Extraction attempted a tool/context operation; response is contaminated')
        if process.returncode:raise ArtifactError(f'Codex exited with code {process.returncode}; no automatic retry/fallback')
        response=parse_recording('codex_cli',raw)
        if not (attempt/'response.final.json').is_file() or (attempt/'response.final.json').read_text(encoding='utf-8').strip()!=response.text.strip():
            raise ArtifactError('Final message file and JSONL final answer do not match')
        return raw


def run(folder,*,jobs=1,probe=preflight,invoker=invoke):
    folder=Path(folder)
    if type(jobs) is not int or not 1<=jobs<=30:raise ArtifactError('Choose one to thirty new invocations')
    protocol,plan=check_protocol(folder)
    lock_path=folder/'run.lock'
    try:lock=lock_path.open('x')
    except FileExistsError:raise ArtifactError('Pilot locked; inspect interrupted work before removing a stale lock')
    try:
        path=folder/'ledger.json'
        ledger=read_json(path) if path.exists() else {'schema_version':1,'protocol_id':protocol['protocol_id'],'invocations':0,'entries':{},'status':'prepared'}
        if protocol.get('initial_allowance_sha256') and 'baseline_preflight' not in ledger:
            baseline=read_json(folder/'initial-allowance.json')
            if sha(canonical(baseline))!=protocol['initial_allowance_sha256']:raise ArtifactError('Carried allowance baseline changed')
            ledger['baseline_preflight']=baseline
        if ledger['protocol_id']!=protocol['protocol_id']:raise ArtifactError('Ledger/protocol mismatch')
        if any(e['status'] in {'inflight','failed','completed_unchecked'} for e in ledger['entries'].values()):
            raise ArtifactError('An earlier invocation needs review; no automatic repeat or continuation')
        requests={r['dimension']:r for r in plan['requests']}
        executed=0
        for job in protocol['schedule']:
            identity=job['repeat']+'/'+job['dimension']
            if ledger['entries'].get(identity,{}).get('status')=='succeeded':continue
            if executed>=jobs or ledger['invocations']>=protocol['max_invocations']:break
            before=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=protocol['minimum_remaining_percent'],env=child_environment(os.environ))
            preflight_name=f'preflight-{ledger["invocations"]:02d}-before.json'
            # Timestamped reads can recur after a quota pause without overwrite.
            preflight_name=preflight_name.replace('.json','-'+sha(canonical(before))[:12]+'.json')
            immutable(folder/preflight_name,canonical(before))
            if not before['gate']['eligible']:
                ledger.update(status='allowance_paused',pause_reasons=before['gate']['reasons']);_save_ledger(path,ledger);break
            if before['cli_version']!=protocol['cli_version']:raise ArtifactError('CLI version changed')
            if 'baseline_preflight' not in ledger:
                ledger['baseline_preflight']=before
            drop=allowance_change(ledger['baseline_preflight'],before)
            if drop>=protocol['max_observed_allowance_drop_percentage_points']:
                ledger.update(status='allowance_budget_paused',observed_allowance_drop=drop);_save_ledger(path,ledger);break
            request=requests[job['dimension']]
            if len(request['prompt'])>protocol['maximum_prompt_characters']:raise ArtifactError('Prompt exceeds the approved pilot input bound')
            entry={'status':'inflight','invocation':ledger['invocations']+1,'before_preflight':preflight_name}
            ledger['entries'][identity]=entry;ledger['invocations']+=1;executed+=1;ledger['status']='running'
            _save_ledger(path,ledger)
            attempt=folder/'attempts'/job['repeat']/job['dimension']
            try:
                raw=invoker(protocol['executable']['path'],plan['configuration'],request,attempt,
                            timeout=protocol['request_timeout_seconds'],env=child_environment(os.environ))
                # Preserve the raw response before any parsing/normalization.
                immutable(attempt/'response.raw',raw)
                metadata={'auth_mode_observed':'chatgpt_subscription','billing_mode_observed':'Plus included usage preflight; no paid credits reported',
                          'cli_version_observed':before['cli_version'],'model_requested':protocol['model'],
                          'model_version_observed':None,'reasoning_requested':protocol['reasoning'],
                          'before_preflight':preflight_name,'independent_repeat':job['repeat']}
                key=cache_recorded_response(plan,request,job['repeat'],folder/'extractions',raw,metadata)
                entry.update(status='completed_unchecked',cache_key=key)
                _save_ledger(path,ledger)
                after=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=protocol['minimum_remaining_percent'],env=child_environment(os.environ))
                after_name=f'preflight-{ledger["invocations"]:02d}-after.json'
                immutable(folder/after_name,canonical(after))
                entry.update(status='succeeded',after_preflight=after_name)
                drop=allowance_change(ledger['baseline_preflight'],after)
                ledger['observed_allowance_drop']=drop
                # Export ordinary extraction ledgers so existing collection,
                # vector attachment, inference and SHAP tools work unchanged.
                repeat_entries={name.split('/',1)[1]:dict(status=e['status'],cache_key=e.get('cache_key'))
                                for name,e in ledger['entries'].items() if name.startswith(job['repeat']+'/')}
                _save_ledger(folder/(job['repeat']+'.ledger.json'),{'plan_id':plan['plan_id'],'repeat':job['repeat'],'entries':repeat_entries})
                if not after['gate']['eligible'] or drop>=protocol['max_observed_allowance_drop_percentage_points']:
                    ledger.update(status='allowance_paused',pause_reasons=after['gate']['reasons']);_save_ledger(path,ledger);break
                ledger['status']='paused_after_batch';_save_ledger(path,ledger)
            except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
                entry.update(status='failed',error=str(error));ledger['status']='needs_review'
                try:
                    after=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=protocol['minimum_remaining_percent'],env=child_environment(os.environ))
                    after_name=f'preflight-{ledger["invocations"]:02d}-after-failure.json'
                    immutable(folder/after_name,canonical(after));entry['after_preflight']=after_name
                    ledger['observed_allowance_drop']=allowance_change(ledger['baseline_preflight'],after)
                except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as post_error:
                    entry['post_call_check_error']=str(post_error)
                _save_ledger(path,ledger);break
        if len([e for e in ledger['entries'].values() if e['status']=='succeeded'])==len(protocol['schedule']):
            ledger['status']='completed';_save_ledger(path,ledger)
        return path
    finally:lock.close();lock_path.unlink()


def adopt_recording(folder,source,repeat,dimension,*,review_note):
    """Explicit offline recovery of a completed response rejected by an old parser.

    No new generation and no hidden retry. Bind every original request/response
    artifact and retain prior invocation/allowance accounting in the new protocol.
    """
    if not review_note:raise ArtifactError('An offline response audit needs a review note')
    folder,source=Path(folder),Path(source)
    protocol,plan=check_protocol(folder)
    prior=protocol.get('supersedes') or {}
    if Path(prior.get('protocol',{}).get('path','')).resolve()!=(source/'protocol.json').resolve():
        raise ArtifactError('Only the explicitly superseded response can be recovered')
    if fingerprint(source/'protocol.json')!=prior['protocol'] or fingerprint(source/'ledger.json')!=prior['ledger']:
        raise ArtifactError('Superseded evidence changed')
    if {'repeat':repeat,'dimension':dimension} not in protocol['schedule']:
        raise ArtifactError('Unknown repetition/dimension')
    original_plan=read_json(source/'plan.json')
    if sha(canonical({k:v for k,v in original_plan.items() if k!='plan_id'}))!=original_plan['plan_id']:
        raise ArtifactError('Original plan identity changed')
    old_request=next(r for r in original_plan['requests'] if r['dimension']==dimension)
    request=next(r for r in plan['requests'] if r['dimension']==dimension)
    if old_request['prompt_sha256']!=request['prompt_sha256'] or old_request['schema']!=request['schema'] or original_plan['configuration']!=plan['configuration']:
        raise ArtifactError('Offline recovery cannot change the extraction text, schema or model configuration')
    attempt=source/'attempts'/repeat/dimension
    execution=read_json(attempt/'execution.json')
    if command(protocol['executable']['path'],plan['configuration'],Path(execution['cwd']))!=execution['argv']:
        raise ArtifactError('The recorded execution used a different isolation configuration')
    if sha((attempt/'prompt.txt').read_bytes())!=request['prompt_sha256'] or execution['stdin_sha256']!=request['prompt_sha256']:
        raise ArtifactError('Recorded prompt identity mismatch')
    raw=(attempt/'response.raw').read_bytes();response=parse_recording('codex_cli',raw)
    if response.text.strip()!=(attempt/'response.final.json').read_text(encoding='utf-8').strip():
        raise ArtifactError('Recorded final answer file differs from completed JSONL answer')
    original_ledger=read_json(source/'ledger.json');entry=original_ledger['entries'][repeat+'/'+dimension]
    before=read_json(source/entry['before_preflight'])
    if not before['gate']['eligible']:raise ArtifactError('The original account/allowance preflight was not eligible')
    evidence={name:fingerprint(attempt/name) for name in ('execution.json','prompt.txt','response.raw','response.final.json','stderr.txt')}
    review={'operation':'offline_codex_response_audit','source_plan_id':original_plan['plan_id'],'review_note':review_note,
            'mechanical_validation':'completed answer, same prompt/schema/configuration, matching final file, no tool events',
            'literary_assignment_validity':'unreviewed','model_calls':0,'evidence':evidence}
    immutable(folder/f'{repeat}.{dimension}.offline-audit.json',canonical(review))
    metadata={'auth_mode_observed':'chatgpt_subscription','billing_mode_observed':'Plus included usage preflight; no paid credits reported',
              'cli_version_observed':before['cli_version'],'model_requested':protocol['model'],'model_version_observed':None,
              'reasoning_requested':protocol['reasoning'],'independent_repeat':repeat,'offline_recovery':review}
    key=cache_recorded_response(plan,request,repeat,folder/'extractions',raw,metadata)
    path=folder/'ledger.json'
    ledger=read_json(path) if path.exists() else {'schema_version':1,'protocol_id':protocol['protocol_id'],'invocations':0,'entries':{},'status':'prepared'}
    identity=repeat+'/'+dimension
    if identity in ledger['entries']:raise ArtifactError('The target job is already recorded')
    ledger['entries'][identity]={'status':'succeeded','cache_key':key,'offline_recovery':True,
                                'original_invocation':entry['invocation'],'source':str(source.resolve())}
    ledger['baseline_preflight']=read_json(folder/'initial-allowance.json')
    _save_ledger(path,ledger)
    _save_ledger(folder/(repeat+'.ledger.json'),{'plan_id':plan['plan_id'],'repeat':repeat,
                 'entries':{dimension:{'status':'succeeded','cache_key':key}}})
    return path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--reference-pilot',type=Path,required=True);a.add_argument('--output-dir',type=Path,required=True)
    a.add_argument('--executable',type=Path)
    a.add_argument('--supersedes',type=Path);a.add_argument('--revision-reason')
    a=sub.add_parser('run');a.add_argument('pilot',type=Path);a.add_argument('--jobs',type=int,default=1)
    a.add_argument('--execute',action='store_true',help='Explicitly launch the reviewed public-reference pilot on Plus included usage')
    a=sub.add_parser('adopt-recording');a.add_argument('pilot',type=Path);a.add_argument('--source',type=Path,required=True)
    a.add_argument('--repeat',required=True);a.add_argument('--dimension',required=True);a.add_argument('--review-note',required=True)
    args=p.parse_args(argv)
    try:
        if args.command=='prepare':
            print(prepare(args.reference_pilot,args.output_dir,executable=args.executable,supersedes=args.supersedes,revision_reason=args.revision_reason));return 0
        if args.command=='adopt-recording':
            print(adopt_recording(args.pilot,args.source,args.repeat,args.dimension,review_note=args.review_note));return 0
        if not args.execute:p.error('Live execution requires --execute and the recorded reviewed protocol')
        path=run(args.pilot,jobs=args.jobs);ledger=read_json(path)
        print(json.dumps({'ledger':str(path),'status':ledger['status'],'invocations':ledger['invocations'],'observed_allowance_drop':ledger.get('observed_allowance_drop')},indent=2))
        return 0 if ledger['status'] in {'completed','paused_after_batch'} else 2
    except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as error:p.error(str(error))


if __name__=='__main__':raise SystemExit(main())
