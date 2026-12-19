"""Today-only included-usage continuation of the preserved three-repeat pilot.

Changes controller budgets only. Original prompts, isolation configuration,
provider/model, response parsing and cached assignments remain unchanged.
"""

import argparse
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from storyscope.research.artifacts import ArtifactError,fingerprint
from storyscope.research.codex_pilot import check_protocol,child_environment,invoke
from storyscope.research.codex_subscription import preflight,allowance_gate
from storyscope.research.extraction import cache_recorded_response,_save_ledger
from storyscope.research.manuscript import canonical,immutable,read_json,sha


def included_gate(snapshot):
    # The old guard is retained for all authentication, credit, model, unknown
    # state and provider-enforced-limit checks. Remove only our voluntary reserve.
    gate=allowance_gate(snapshot,model=snapshot.get('model','gpt-6.2-sol'),minimum_remaining_percent=.000001)
    gate['reasons']=[r for r in gate['reasons'] if not r.startswith('Allowance reserve reached in ')]
    gate.update(eligible=not gate['reasons'],minimum_remaining_percent=0,voluntary_usage_cap=False)
    return gate


def quota_reset(snapshot,now):
    """Use service timestamps, not a guessed or rumored reset."""
    if snapshot['account'].get('type')!='chatgpt' or snapshot['account'].get('planType')!='plus':return None
    gate=included_gate(snapshot)
    if any(not (r.startswith('A usage/spending limit is active in ') or r.startswith('The service has not explicitly confirmed ordinary included usage')) for r in gate['reasons']):
        return None
    if snapshot['limits'].get('ordinaryUsageAllowed') is not False and not any(r.startswith('A usage/spending limit is active in ') for r in gate['reasons']):return None
    windows=gate['windows']
    exhausted=[w['resetsAt'] for w in windows if w['usedPercent']>=100 and type(w.get('resetsAt')) is int and w['resetsAt']>now]
    return max(exhausted) if exhausted else None


def amend(base,folder):
    base,folder=Path(base).resolve(),Path(folder).resolve()
    protocol,plan=check_protocol(base);ledger=read_json(base/'ledger.json')
    if ledger['protocol_id']!=protocol['protocol_id'] or any(e['status']!='succeeded' for e in ledger['entries'].values()):
        raise ArtifactError('Only resolved successful assignments can enter this continuation')
    folder.mkdir(parents=True,exist_ok=False)
    local=datetime.now(ZoneInfo('America/New_York'))
    expiry=(local+timedelta(days=1)).replace(hour=0,minute=0,second=0,microsecond=0).astimezone(timezone.utc)
    policy={'schema_version':1,'base':str(base),'base_protocol':fingerprint(base/'protocol.json'),
            'initial_ledger':fingerprint(base/'ledger.json'),'controller':fingerprint(Path(__file__)),
            'approved_on':local.date().isoformat(),'expires_at_utc':expiry.isoformat(),
            'authorization':'User explicitly requested continuing today without voluntary five-hour/weekly reserves, and waiting for enforced limits to reset.',
            'target_completed_dimensions':len(protocol['schedule']),'max_total_cli_invocations':40,
            'prior_cli_invocations':protocol.get('prior_failed_invocations',0)+ledger['invocations'],
            'minimum_remaining_percent':0,'observed_usage_drop_cap':None,'incremental_api_budget_usd':0,
            'paid_credit_fallback_permitted':False,'only_confirmed_quota_denials_may_retry':True,
            'billing_scope':'ChatGPT Plus included usage only; never API keys, bought credits or consumed reset credits'}
    policy['policy_id']=sha(canonical(policy))
    immutable(folder/'policy.json',canonical(policy));immutable(folder/'controller.py',Path(__file__).read_bytes())
    immutable(folder/'initial-ledger.json',canonical(ledger))
    ledger=deepcopy(ledger);ledger.update(policy_id=policy['policy_id'],new_invocations=0,status='prepared')
    _save_ledger(folder/'ledger.json',ledger)
    return folder/'policy.json'


def validate(folder):
    folder=Path(folder);policy=read_json(folder/'policy.json')
    if sha(canonical({k:v for k,v in policy.items() if k!='policy_id'}))!=policy['policy_id']:
        raise ArtifactError('Continuation policy changed')
    if fingerprint(Path(__file__))!=policy['controller']:raise ArtifactError('Continuation controller source changed')
    base=Path(policy['base'])
    if fingerprint(base/'protocol.json')!=policy['base_protocol']:raise ArtifactError('Base protocol changed')
    protocol,plan=check_protocol(base)
    return policy,protocol,plan


def quota_denial(raw,after):
    events=[]
    try:events=[json.loads(line) for line in raw.splitlines() if line.strip()]
    except ValueError:return False
    if any(e.get('type')=='turn.completed' for e in events):return False
    serialized=json.dumps(events).lower()
    reported=any(s in serialized for s in ('usage_limit_reached','rate_limit_exceeded',"you've hit your usage limit",'usage limit has been reached'))
    return reported and quota_reset(after,time.time()) is not None


def export_ledgers(folder,plan,ledger):
    for repeat in sorted({key.split('/')[0] for key in ledger['entries']}):
        entries={name.split('/',1)[1]:{'status':e['status'],'cache_key':e.get('cache_key')}
                 for name,e in ledger['entries'].items() if name.startswith(repeat+'/')}
        _save_ledger(Path(folder)/(repeat+'.ledger.json'),{'plan_id':plan['plan_id'],'repeat':repeat,'entries':entries})


def run(folder,*,jobs=30,wait_for_quota=False,probe=preflight,invoker=invoke,sleep=time.sleep,now=time.time):
    folder=Path(folder);policy,protocol,plan=validate(folder);base=Path(policy['base'])
    if type(jobs) is not int or not 1<=jobs<=40:raise ArtifactError('Choose one to forty new invocations')
    expiry=datetime.fromisoformat(policy['expires_at_utc']).timestamp()
    path=folder/'ledger.json';lock_path=folder/'run.lock'
    try:lock=lock_path.open('x')
    except FileExistsError:raise ArtifactError('Continuation is already running')
    try:
        ledger=read_json(path)
        if ledger['policy_id']!=policy['policy_id']:raise ArtifactError('Continuation ledger identity mismatch')
        if any(e['status'] in {'failed','inflight','completed_unchecked'} for e in ledger['entries'].values()):
            raise ArtifactError('Unresolved invocation requires review; no automatic replay')
        requests={r['dimension']:r for r in plan['requests']};executed=0
        while True:
            pending=next((j for j in protocol['schedule'] if ledger['entries'].get(j['repeat']+'/'+j['dimension'],{}).get('status')!='succeeded'),None)
            if pending is None:ledger['status']='completed';break
            if now()>=expiry:ledger['status']='day_authorization_expired';break
            if (folder/'STOP').exists():ledger['status']='operator_paused';break
            total=policy['prior_cli_invocations']+ledger['new_invocations']
            if total>=policy['max_total_cli_invocations']:ledger['status']='invocation_budget_exhausted';break
            if executed>=jobs:ledger['status']='paused_after_batch';break
            before=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=.000001,env=child_environment(os.environ))
            before['gate']=included_gate(before)
            prefix=f'check-{total:02d}-{sha(canonical(before))[:12]}'
            immutable(folder/(prefix+'.before.json'),canonical(before))
            if before['cli_version']!=protocol['cli_version']:raise ArtifactError('CLI version changed')
            if not before['gate']['eligible']:
                reset=quota_reset(before,now())
                ledger.update(status='quota_wait' if reset else 'preflight_blocked',pause_reasons=before['gate']['reasons'],resume_not_before=reset)
                _save_ledger(path,ledger)
                print(json.dumps({'status':ledger['status'],'completed':sum(e['status']=='succeeded' for e in ledger['entries'].values()),'resume_not_before':reset}),flush=True)
                if not wait_for_quota or reset is None or reset>=expiry:break
                while now()<reset+5 and now()<expiry and not (folder/'STOP').exists():sleep(min(60,max(1,reset+5-now())))
                continue
            identity=pending['repeat']+'/'+pending['dimension'];request=requests[pending['dimension']]
            if len(request['prompt'])>protocol['maximum_prompt_characters']:raise ArtifactError('Prompt exceeds the approved bound')
            if ledger['entries'].get(identity,{}).get('status')=='quota_wait':
                ledger.setdefault('quota_attempt_history',[]).append({'identity':identity,**ledger['entries'][identity]})
            entry={'status':'inflight','invocation':total+1,'before_preflight':prefix+'.before.json'}
            ledger['entries'][identity]=entry;ledger['new_invocations']+=1;executed+=1;ledger['status']='running'
            _save_ledger(path,ledger)
            attempt=folder/'attempts'/pending['repeat']/pending['dimension']/f'attempt-{total+1:02d}'
            try:
                raw=invoker(protocol['executable']['path'],plan['configuration'],request,attempt,
                            timeout=protocol['request_timeout_seconds'],env=child_environment(os.environ))
                immutable(attempt/'response.raw',raw)
                metadata={'auth_mode_observed':'chatgpt_subscription','billing_mode_observed':'Plus included usage; no paid credits available at preflight',
                          'cli_version_observed':before['cli_version'],'model_requested':protocol['model'],'model_version_observed':None,
                          'reasoning_requested':protocol['reasoning'],'independent_repeat':pending['repeat'],
                          'continuation_policy_id':policy['policy_id'],'before_preflight':fingerprint(folder/(prefix+'.before.json'))}
                key=cache_recorded_response(plan,request,pending['repeat'],base/'extractions',raw,metadata)
                entry.update(status='completed_unchecked',cache_key=key);_save_ledger(path,ledger)
                after=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=.000001,env=child_environment(os.environ))
                after['gate']=included_gate(after)
                immutable(folder/(prefix+'.after.json'),canonical(after))
                entry.update(status='succeeded',after_preflight=prefix+'.after.json')
                export_ledgers(folder,plan,ledger);_save_ledger(path,ledger)
                print(json.dumps({'status':'dimension_completed','repeat':pending['repeat'],'dimension':pending['dimension'],
                                  'completed':sum(e['status']=='succeeded' for e in ledger['entries'].values()),'total_cli_invocations':total+1}),flush=True)
            except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as error:
                entry.update(status='failed',error=str(error));ledger['status']='needs_review'
                try:
                    after=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=.000001,env=child_environment(os.environ))
                    after['gate']=included_gate(after);immutable(folder/(prefix+'.after-failure.json'),canonical(after))
                    if (attempt/'response.raw').is_file() and quota_denial((attempt/'response.raw').read_bytes(),after):
                        entry['status']='quota_wait';ledger['status']='quota_wait'
                except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as post_error:entry['post_check_error']=str(post_error)
                _save_ledger(path,ledger)
                if entry['status']!='quota_wait' or not wait_for_quota:break
        _save_ledger(path,ledger)
        return path
    finally:lock.close();lock_path.unlink()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('amend');a.add_argument('base',type=Path);a.add_argument('--output-dir',type=Path,required=True)
    a=sub.add_parser('run');a.add_argument('continuation',type=Path);a.add_argument('--jobs',type=int,default=30)
    a.add_argument('--execute',action='store_true');a.add_argument('--wait-for-quota',action='store_true')
    args=p.parse_args(argv)
    try:
        if args.command=='amend':print(amend(args.base,args.output_dir));return 0
        if not args.execute:p.error('Use --execute for the authorized included-usage continuation')
        path=run(args.continuation,jobs=args.jobs,wait_for_quota=args.wait_for_quota)
        print(json.dumps({'ledger':str(path),'status':read_json(path)['status']}));return 0
    except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as error:p.error(str(error))


if __name__=='__main__':raise SystemExit(main())
