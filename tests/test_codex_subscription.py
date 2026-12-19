"""Allowance/account protections and resumable pilot behavior without model calls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from storyscope.research.artifacts import ArtifactError,ArtifactPaths,load_taxonomy
from storyscope.research.codex_subscription import redact_snapshot,allowance_gate,ReadOnlyControl
from storyscope.research.codex_pilot import prepare,run,child_environment,command,check_protocol,allowance_change,adopt_recording,CLI_VERSION
from storyscope.research.manuscript import canonical,ingest,read_json,load_unit
from storyscope.research.extraction_providers import parse_recording


def account_snapshot(used=20):
    bucket={'limitId':'codex','planType':'plus','credits':{'hasCredits':False,'unlimited':False,'balance':'0'},
            'primary':{'usedPercent':used,'windowDurationMins':300,'resetsAt':2000000000},
            'secondary':{'usedPercent':10,'windowDurationMins':10080,'resetsAt':2000100000}}
    value=redact_snapshot({'account':{'type':'chatgpt','planType':'plus','email':'private@example.test','token':'secret'}},
                          {'ordinaryUsageAllowed':True,'rateLimits':bucket,'rateLimitsByLimitId':{'codex':bucket},'accountId':'private-id'},
                          {'data':[{'model':'gpt-6.2-sol','id':'model1','hidden':False,
                                    'supportedReasoningEfforts':[{'reasoningEffort':'low'}]}]})
    value.update(cli_version=CLI_VERSION)
    value['gate']=allowance_gate(value)
    return value


class AllowanceTests(unittest.TestCase):
    def test_redaction_and_read_only_method_allowlist(self):
        report=account_snapshot()
        serialized=json.dumps(report)
        for forbidden in ('private@example.test','private-id','secret'):self.assertNotIn(forbidden,serialized)
        client=ReadOnlyControl.__new__(ReadOnlyControl)
        for method in ('thread/start','turn/start','account/login/start','account/rateLimitResetCredit/consume','account/sendAddCreditsNudgeEmail'):
            with self.assertRaises(ArtifactError):client.request(method)

    def test_plus_usage_known_no_credits_and_reserve(self):
        report=account_snapshot();self.assertTrue(report['gate']['eligible'])
        self.assertFalse(account_snapshot(70)['gate']['eligible'])
        self.assertFalse(account_snapshot(95)['gate']['eligible'])
        for credit in (None,{'hasCredits':True,'unlimited':False},{'hasCredits':False,'unlimited':True}):
            altered=deepcopy(report)
            altered['limits']['rateLimitsByLimitId']['codex']['credits']=credit
            self.assertFalse(allowance_gate(altered)['eligible'])
        for field,value in [('type','apiKey'),('planType','pro'),('planType',None)]:
            altered=deepcopy(report);altered['account'][field]=value
            self.assertFalse(allowance_gate(altered)['eligible'])

    def test_explicit_service_denial_missing_usage_model_and_bad_percent(self):
        report=account_snapshot()
        altered=deepcopy(report);altered['limits']['ordinaryUsageAllowed']=False
        self.assertFalse(allowance_gate(altered)['eligible'])
        altered=deepcopy(report);altered['limits']['ordinaryUsageAllowed']=None
        self.assertFalse(allowance_gate(altered)['eligible'])
        altered=deepcopy(report);altered['models']=[]
        self.assertFalse(allowance_gate(altered)['eligible'])
        altered=deepcopy(report);altered['limits']['rateLimitsByLimitId']['codex']['primary']['usedPercent']=float('nan')
        self.assertFalse(allowance_gate(altered)['eligible'])
        altered=deepcopy(report);altered['managed']['additional_instructions_present']=True
        self.assertFalse(allowance_gate(altered)['eligible'])

    def test_usage_deltas_do_not_silently_rebase_after_reset(self):
        first=account_snapshot(20);second=account_snapshot(24)
        self.assertEqual(allowance_change(first,second),4)
        second['gate']['windows'][0]['resetsAt']+=300
        with self.assertRaises(ArtifactError):allowance_change(first,second)

    def test_known_startup_notices_are_not_tool_operations_but_unknown_errors_fail(self):
        notice='Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`.'
        events=[{'type':'item.completed','item':{'type':'error','message':notice}},
                {'type':'item.completed','item':{'type':'agent_message','text':'{}'}},
                {'type':'turn.completed','usage':{'input_tokens':1,'output_tokens':1}}]
        response=parse_recording('codex_cli','\n'.join(json.dumps(e) for e in events).encode())
        self.assertEqual(response.metadata['expected_startup_notices'],1)
        events[0]['item']['message']='Unexpected failure'
        with self.assertRaises(ArtifactError):parse_recording('codex_cli','\n'.join(json.dumps(e) for e in events).encode())

    def test_child_has_no_parent_thread_context_or_api_fallback(self):
        clean={'PATH':'example','CODEX_THREAD_ID':'parent-thread','CODEX_SESSION_ID':'parent-session','CODEX_SANDBOX_NETWORK_DISABLED':'1'}
        child=child_environment(clean)
        self.assertNotIn('CODEX_THREAD_ID',child);self.assertNotIn('CODEX_SESSION_ID',child)
        self.assertEqual(child['CODEX_SANDBOX_NETWORK_DISABLED'],'1')
        for key in ('OPENAI_API_KEY','OPENAI_BASE_URL','ANTHROPIC_API_KEY'):
            with self.assertRaises(ArtifactError):child_environment({**clean,key:'never-log-me'})
        argv=command('codex.exe',{'model':'gpt-6.2-sol','reasoning':'low'},Path('scratch'))
        for flag in ('--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check','--output-schema'):
            self.assertIn(flag,argv)
        for forbidden in ('resume','--trust','--remote','--dangerously-bypass-approvals-and-sandbox'):self.assertNotIn(forbidden,argv)
        self.assertIn('forced_login_method="chatgpt"',argv)
        self.assertIn('memories.use_memories=false',argv)
        self.assertIn('skills.include_instructions=false',argv)


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.taxonomy=load_taxonomy(ArtifactPaths().taxonomy)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        text='A software fixture. '*80
        prose=self.root/'prose.txt';prose.write_text(text,encoding='utf-8')
        self.document=ingest(prose,self.root/'documents','fixture',[{'unit_id':'whole','start':0,'end':len(text),'kind':'story','completeness':'complete'}])
        binding,_=load_unit(self.document,'whole')
        self.reference=self.root/'reference.json'
        self.reference.write_bytes(canonical({'samples':[{'document':str(self.document),'text_sha256':binding['text_sha256'],
                                                        'sample_id':'fixture'}]}))
        self.binary=self.root/'codex.exe';self.binary.write_bytes(b'NOT AN EXECUTABLE; OFFLINE TEST FIXTURE')
        self.folder=self.root/'pilot'
        with patch('storyscope.research.codex_pilot.verify_public_reference',return_value={'unit_test_fixture':True}):
            prepare(self.reference,self.folder,executable=self.binary)
        self.calls=[]

    def recorded_response(self,executable,config,request,attempt,**kwargs):
        self.calls.append(request['dimension'])
        assignments={fid:([f.definition['values'][0]] if f.definition['type']=='multi_select' else f.definition['values'][0])
                     for fid in request['feature_ids'] for f in [self.taxonomy.features[fid]]}
        events=[{'type':'thread.started','thread_id':'fixture-independent'},
                {'type':'item.completed','item':{'type':'agent_message','text':json.dumps(assignments)}},
                {'type':'turn.completed','usage':{'input_tokens':100,'cached_input_tokens':0,'output_tokens':50}}]
        return '\n'.join(json.dumps(e) for e in events).encode()

    def execute(self,**kwargs):
        with patch.dict(os.environ,{'PATH':'fixture'},clear=True):
            return run(self.folder,invoker=self.recorded_response,**kwargs)

    def test_preflight_block_makes_zero_calls(self):
        path=self.execute(jobs=10,probe=lambda *a,**k:account_snapshot(90))
        self.assertEqual(self.calls,[]);self.assertEqual(read_json(path)['invocations'],0)
        self.assertEqual(read_json(path)['status'],'allowance_paused')

    def test_explicit_batches_resume_and_keep_repeat_caches_separate(self):
        path=self.execute(jobs=2,probe=lambda *a,**k:account_snapshot())
        self.assertEqual(len(self.calls),2)
        self.execute(jobs=9,probe=lambda *a,**k:account_snapshot())
        ledger=read_json(path)
        self.assertEqual(ledger['invocations'],11)
        self.assertTrue((self.folder/'repeat-01.ledger.json').is_file())
        keys=[entry['cache_key'] for entry in ledger['entries'].values()]
        self.assertEqual(len(set(keys)),11)

    def test_post_call_allowance_stop_and_failure_no_automatic_retry(self):
        snapshots=iter([account_snapshot(20),account_snapshot(31)])
        path=self.execute(jobs=10,probe=lambda *a,**k:next(snapshots))
        self.assertEqual(len(self.calls),1);self.assertEqual(read_json(path)['observed_allowance_drop'],11)
        self.assertEqual(read_json(path)['status'],'allowance_paused')

    def test_model_failure_retains_raw_and_stops_resume(self):
        def malformed(*args,**kwargs):
            self.calls.append('malformed')
            return b'{"type":"turn.failed","error":{"message":"quota"}}\n'
        with patch.dict(os.environ,{'PATH':'fixture'},clear=True):
            path=run(self.folder,jobs=10,probe=lambda *a,**k:account_snapshot(),invoker=malformed)
        self.assertEqual(read_json(path)['invocations'],1)
        self.assertEqual(read_json(path)['status'],'needs_review')
        self.assertTrue(list((self.folder/'attempts').rglob('response.raw')))
        with self.assertRaises(ArtifactError):self.execute(jobs=10,probe=lambda *a,**k:account_snapshot())

    def test_hard_invocation_limit_and_immutable_protocol(self):
        protocol=read_json(self.folder/'protocol.json')
        self.assertEqual(protocol['max_invocations'],30)
        with self.assertRaises(ArtifactError):self.execute(jobs=31,probe=lambda *a,**k:account_snapshot())
        self.execute(jobs=30,probe=lambda *a,**k:account_snapshot())
        self.execute(jobs=30,probe=lambda *a,**k:account_snapshot())
        self.assertEqual(len(self.calls),30)
        self.binary.write_bytes(b'CHANGED')
        with self.assertRaises(ArtifactError):check_protocol(self.folder)

    def test_reviewed_software_revision_keeps_failed_call_and_allowance_budgets(self):
        def error_response(*a,**k):return b'{"type":"turn.failed"}\n'
        with patch.dict(os.environ,{'PATH':'fixture'},clear=True):
            run(self.folder,jobs=1,probe=lambda *a,**k:account_snapshot(),invoker=error_response)
        revised=self.root/'revised'
        with patch('storyscope.research.codex_pilot.verify_public_reference',return_value={'unit_test_fixture':True}):
            prepare(self.reference,revised,executable=self.binary,supersedes=self.folder,revision_reason='Reviewed software fixture failure')
        protocol=read_json(revised/'protocol.json')
        self.assertEqual(protocol['max_invocations'],29)
        self.assertEqual(protocol['prior_failed_invocations'],1)
        self.assertTrue((revised/'initial-allowance.json').is_file())

    def test_completed_recording_can_be_audited_offline_without_regenerating(self):
        def rejected_by_old_parser(executable,config,request,attempt,**kwargs):
            attempt=Path(attempt);attempt.mkdir(parents=True)
            scratch=self.root/'old-isolated-cwd'
            raw=self.recorded_response(executable,config,request,attempt,**kwargs)
            answer=json.loads(raw.decode().splitlines()[1])['item']['text']
            (attempt/'prompt.txt').write_bytes(request['prompt'].encode())
            (attempt/'execution.json').write_bytes(canonical({'cwd':str(scratch),'argv':command(executable,config,scratch),'stdin_sha256':request['prompt_sha256']}))
            (attempt/'response.raw').write_bytes(raw)
            (attempt/'response.final.json').write_text(answer,encoding='utf-8')
            (attempt/'stderr.txt').write_bytes(b'')
            raise ArtifactError('Old parser rejected a completed response')
        with patch.dict(os.environ,{'PATH':'fixture'},clear=True):
            run(self.folder,jobs=1,probe=lambda *a,**k:account_snapshot(),invoker=rejected_by_old_parser)
        revised=self.root/'recovery'
        with patch('storyscope.research.codex_pilot.verify_public_reference',return_value={'unit_test_fixture':True}):
            prepare(self.reference,revised,executable=self.binary,supersedes=self.folder,revision_reason='Reviewed parser handling')
        dimension=read_json(revised/'protocol.json')['schedule'][0]['dimension']
        path=adopt_recording(revised,self.folder,'repeat-01',dimension,review_note='Audited identical recorded request and completed response')
        self.assertEqual(len(self.calls),1)
        ledger=read_json(path)
        self.assertEqual(ledger['invocations'],0)
        self.assertTrue(ledger['entries']['repeat-01/'+dimension]['offline_recovery'])
        self.assertTrue((revised/'source-snapshots').is_dir())


if __name__=='__main__':unittest.main()
