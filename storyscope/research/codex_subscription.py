"""Read-only Codex account preflight and conservative Plus allowance checks.

Uses the installed official CLI over stdio. Never reads credentials, starts a
login, buys credits, consumes resets, sends messages or starts model turns.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import tempfile
from threading import Thread
import time

from storyscope.research.artifacts import ArtifactError, fingerprint
from storyscope.research.manuscript import canonical, immutable


READ_METHODS = {'initialize','account/read','account/rateLimits/read','model/list','configRequirements/read'}


def native_cli(path=None):
    if path:
        found=Path(path).resolve()
    else:
        location=shutil.which('codex.exe') or shutil.which('codex') or shutil.which('codex.cmd')
        if not location:raise ArtifactError('Codex CLI is not installed/on PATH')
        found=Path(location).resolve()
        if os.name=='nt' and found.suffix.lower() in {'.cmd','.ps1','.js'}:
            found=found.parent/'node_modules/@openai/codex/node_modules/@openai/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe'
    if not found.is_file() or (os.name=='nt' and found.suffix.lower()!='.exe'):
        raise ArtifactError('Provide the native codex executable; shell launchers are not used')
    return found


class ReadOnlyControl:
    def __init__(self, executable, cwd, *, timeout=30, env=None):
        self.timeout=timeout;self.counter=0;self.messages=Queue()
        flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        # No model thread is created. Disable optional integrations for these
        # account metadata reads; no user configuration is serialized to disk.
        argv=[str(executable),'app-server','--listen','stdio://','-c','features.apps=false',
              '-c','features.remote_plugin=false','-c','memories.generate_memories=false',
              '-c','memories.use_memories=false','-c','analytics.enabled=false']
        self.process=subprocess.Popen(argv,cwd=cwd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL,text=True,encoding='utf-8',creationflags=flags)
        self.reader=Thread(target=self._read,daemon=True);self.reader.start()
        try:
            self.request('initialize',{'clientInfo':{'name':'storyscope_research','version':'0.1.0'},
                                       'capabilities':{'experimentalApi':True}})
            self.process.stdin.write(json.dumps({'method':'initialized'})+'\n');self.process.stdin.flush()
        except BaseException:
            self.close();raise

    def _read(self):
        try:
            for line in self.process.stdout:
                try:self.messages.put(json.loads(line))
                except ValueError:self.messages.put({'protocol_error':True})
        finally:self.messages.put(None)

    def request(self,method,params=None):
        if method not in READ_METHODS:raise ArtifactError('This control client only permits read-only metadata methods')
        self.counter+=1;request={'id':self.counter,'method':method}
        if params is not None:request['params']=params
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()
        deadline=time.monotonic()+self.timeout
        while True:
            if time.monotonic()>=deadline:raise ArtifactError('Codex metadata request timed out')
            try:message=self.messages.get(timeout=max(.001,deadline-time.monotonic()))
            except Empty:raise ArtifactError('Codex metadata request timed out')
            if message is None or message.get('protocol_error'):raise ArtifactError('Codex metadata connection closed or returned invalid JSON')
            if 'method' in message and 'id' in message:
                raise ArtifactError('Unexpected server request during read-only account preflight')
            if message.get('id')!=self.counter:continue
            if 'error' in message:raise ArtifactError(f'Codex metadata method {method} failed (code {message["error"].get("code")})')
            return message['result']

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.poll() is None:
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=3)
        self.reader.join(timeout=1)
        if self.process.stdout:self.process.stdout.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def redact_snapshot(account_result,limit_result,models_result=None,requirements_result=None):
    account=account_result.get('account') or {}
    account_summary={key:account.get(key) for key in ('type','planType')}
    def bucket(value):
        if not isinstance(value,dict):return None
        result={key:value.get(key) for key in ('limitId','planType','rateLimitReachedType','spendControlReached','normalModelSlug')}
        for key in ('primary','secondary'):
            window=value.get(key)
            result[key]={field:window.get(field) for field in ('usedPercent','windowDurationMins','resetsAt')} if isinstance(window,dict) else None
        credit=value.get('credits')
        result['credits']={key:credit.get(key) for key in ('hasCredits','unlimited','balance')} if isinstance(credit,dict) else None
        return result
    limits={'ordinaryUsageAllowed':limit_result.get('ordinaryUsageAllowed'),
            'rateLimits':bucket(limit_result.get('rateLimits')),
            'rateLimitsByLimitId':{key:bucket(value) for key,value in (limit_result.get('rateLimitsByLimitId') or {}).items()}}
    models=[]
    for model in (models_result or {}).get('data',[]):
        models.append({key:model.get(key) for key in ('id','model','displayName','hidden','isDefault','supportedReasoningEfforts')})
    requirements=(requirements_result or {}).get('requirements') or {}
    # Managed instructions remain enforced. Their content is neither logged nor
    # ignored; their presence can block an isolated extraction configuration.
    managed={'additional_instructions_present':bool(requirements.get('additionalDeveloperInstructions') or requirements.get('additional_developer_instructions')),
             'requirements_present':bool(requirements)}
    return {'account':account_summary,'limits':limits,'models':models,'managed':managed}


def allowance_gate(snapshot,*,model='gpt-6.2-sol',minimum_remaining_percent=30):
    if not math.isfinite(minimum_remaining_percent) or not 0<minimum_remaining_percent<100:
        raise ArtifactError('Allowance reserve must be between zero and 100 percent')
    reasons=[];windows=[];credits=[]
    account=snapshot['account']
    if account.get('type')!='chatgpt':reasons.append('ChatGPT subscription authentication is not established')
    if account.get('planType')!='plus':reasons.append('The active account has not been verified as Plus')
    limits=snapshot['limits']
    if limits.get('ordinaryUsageAllowed') is not True:reasons.append('The service has not explicitly confirmed ordinary included usage is allowed')
    buckets=limits.get('rateLimitsByLimitId') or {'default':limits.get('rateLimits')}
    for name,bucket in buckets.items():
        if not bucket:continue
        if bucket.get('rateLimitReachedType') or bucket.get('spendControlReached') is True:
            reasons.append(f'A usage/spending limit is active in {name}')
        if bucket.get('planType') not in (None,'plus'):
            reasons.append(f'Unexpected plan type in usage bucket {name}')
        credit=bucket.get('credits')
        if credit is not None:credits.append(credit)
        for key in ('primary','secondary'):
            value=bucket.get(key)
            if value is None:continue
            percent=value.get('usedPercent')
            if type(percent) not in (int,float) or not math.isfinite(percent) or not 0<=percent<=100:
                reasons.append(f'Unknown allowance percentage in {name}/{key}');continue
            remaining=100-percent
            windows.append(dict(bucket=name,window=key,remaining_percent=remaining,**value))
            if remaining<=minimum_remaining_percent:reasons.append(f'Allowance reserve reached in {name}/{key}')
    if not windows:reasons.append('No included-allowance windows were returned')
    if not credits or any(c.get('hasCredits') is not False or c.get('unlimited') is not False for c in credits):
        reasons.append('Cannot rule out available paid-credit or unlimited-credit fallback')
    if snapshot.get('managed',{}).get('requirements_present') or snapshot.get('managed',{}).get('additional_instructions_present'):
        reasons.append('Managed requirements/instructions require isolation review')
    selected=[m for m in snapshot.get('models',[]) if m.get('model')==model and not m.get('hidden')]
    if not selected:
        reasons.append('The configured model is not in the available model list')
    elif not any(value.get('reasoningEffort')=='low' for value in (selected[0].get('supportedReasoningEfforts') or [])):
        reasons.append('Low reasoning effort is not advertised for the configured model')
    return dict(eligible=not reasons,reasons=reasons,windows=windows,minimum_remaining_percent=minimum_remaining_percent,
                incremental_api_budget_usd=0,paid_credit_fallback_permitted=False,
                caveat='A preflight is a snapshot, not a provider-side reservation or hard per-turn usage cap. Other chats can consume the same allowance.')


def preflight(executable=None,*,model='gpt-6.2-sol',minimum_remaining_percent=30,timeout=30,env=None):
    executable=native_cli(executable)
    version=subprocess.run([str(executable),'--version'],capture_output=True,text=True,timeout=10,check=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix='storyscope-account-') as cwd:
        with ReadOnlyControl(executable,cwd,timeout=timeout,env=env) as client:
            account=client.request('account/read',{'refreshToken':False})
            if (account.get('account') or {}).get('type')!='chatgpt':
                snapshot=redact_snapshot(account,{})
            else:
                limits=client.request('account/rateLimits/read')
                models=client.request('model/list',{'limit':100,'includeHidden':False})
                requirements=client.request('configRequirements/read')
                snapshot=redact_snapshot(account,limits,models,requirements)
    return dict(schema_version=1,operation='codex_subscription_preflight',observed_at_utc=datetime.now(timezone.utc).isoformat(),
                executable=fingerprint(executable),cli_version=version,model=model,model_calls=0,
                **snapshot,gate=allowance_gate(snapshot,model=model,minimum_remaining_percent=minimum_remaining_percent))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--executable',type=Path);p.add_argument('--model',default='gpt-6.2-sol')
    p.add_argument('--minimum-remaining-percent',type=float,default=30);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    try:
        report=preflight(args.executable,model=args.model,minimum_remaining_percent=args.minimum_remaining_percent)
        immutable(args.output,canonical(report))
        print(json.dumps({'cli_version':report['cli_version'],'account':report['account'],'gate':report['gate'],'output':str(args.output)},indent=2))
        return 0 if report['gate']['eligible'] else 2
    except (ArtifactError,OSError,ValueError,KeyError,subprocess.SubprocessError) as error:p.error(str(error))


if __name__=='__main__':raise SystemExit(main())
