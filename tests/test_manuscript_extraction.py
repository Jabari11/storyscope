"""Offline text/evidence/cache contracts; these tests must never call an LLM."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from storyscope.research.artifacts import ArtifactError,ArtifactPaths,load_taxonomy
from storyscope.research.manuscript import (ingest,load_unit,read_json,canonical,attach_vector,
                                          verify_vector,analyze_vector,assessability)
from storyscope.research.evidence import validate_review,save_review
from storyscope.research.extraction import plan_extraction,run_offline,collect_vector,parse_assignments,verify_plan,attach_completed_run
from storyscope.research.extraction_providers import (validate_config,prepare_transport,parse_recording,DeferredRequest,
                                                    subscription_environment,observe_subscription_auth)
from storyscope.research.extraction_comparison import compare_assignments,compare_analyses


CONFIG={'id':'fixture-only-v1','provider':'mock','model':'fixture','auth_mode':'offline',
        'prompt_policy':'upstream-ten-dimensions-v1','max_output_tokens':8192}


class ManuscriptExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy=load_taxonomy(ArtifactPaths().taxonomy)
        cls.vector={fid:([f.definition['values'][0]] if f.definition['type']=='multi_select' else f.definition['values'][0])
                    for fid,f in cls.taxonomy.features.items()}

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.store=self.root/'store'
        self.text='Mara’s hands shook.\r\nShe watched the bus leave.\n'
        self.source=self.root/'fiction.md';self.source.write_bytes(self.text.encode('utf-8'))
        self.document=ingest(self.source,self.store,'manuscript',[dict(unit_id='scene-1',start=0,end=len(self.text),kind='scene',completeness='incomplete')])
        self.binding,_=load_unit(self.document,'scene-1')

    def attach(self,vector=None,representation='extractor_raw'):
        return attach_vector(self.document,'scene-1',self.vector if vector is None else vector,self.store,
                             origin='fixture',configuration=CONFIG,source_text_sha256=self.binding['text_sha256'],representation=representation)

    def test_exact_bytes_offsets_versions_and_explicit_completeness(self):
        binding,text=load_unit(self.document,'scene-1')
        self.assertEqual(text,self.text);self.assertIn('\r\n',text)
        self.assertEqual(read_json(self.document)['units'][0]['document_byte_end'],len(text.encode('utf-8')))
        self.source.write_bytes(b'Edited text')
        second=ingest(self.source,self.store,'manuscript')
        self.assertNotEqual(second,self.document)
        self.assertEqual(load_unit(self.document,'scene-1')[1],self.text)
        self.assertEqual(load_unit(second,'document')[0]['completeness'],'unknown')
        with self.assertRaises(ArtifactError):
            attach_vector(second,'document',self.vector,self.store,origin='fixture',configuration=CONFIG,
                          source_text_sha256=binding['text_sha256'])
        self.source.write_bytes(self.text.encode('utf-8'))
        new_view=ingest(self.source,self.store,'manuscript',[dict(unit_id='scene-1',start=0,end=len(self.text),kind='scene',completeness='unknown')])
        self.assertNotEqual(new_view,self.document)
        self.assertEqual(load_unit(new_view,'scene-1')[0]['version_sha256'],binding['version_sha256'])

    def test_invalid_boundaries_and_tampered_unit(self):
        for invalid in ('CON','foo.','COM1.txt'):
            with self.assertRaises(ArtifactError):ingest(self.source,self.store,invalid)
        with self.assertRaises(ArtifactError):
            ingest(self.source,self.store,'bad',[dict(unit_id='a',start=True,end=2,kind='scene',completeness='complete')])
        (self.document.parent/'original.utf8').write_bytes(b'altered')
        with self.assertRaises(ArtifactError):load_unit(self.document,'scene-1')

    def test_separate_layers_raw_nulls_normalization_and_integrity(self):
        vector=deepcopy(self.vector);vector['AGENT_EMO_009']=None
        path=self.attach(vector)
        self.assertEqual(self.attach(vector),path)
        self.assertIsNone(read_json(path.parent/'assignments.original.json')['AGENT_EMO_009'])
        self.assertEqual(read_json(path.parent/'values.baseline_normalized.json')['AGENT_EMO_009'],'n/a')
        self.assertEqual(read_json(path.parent/'annotations.statistical.json')['AGENT_EMO_009']['status'],'missing')
        record=verify_vector(self.document,'scene-1',path)
        self.assertTrue(record['fixture']);self.assertEqual(record['assignment_validity'],'unreviewed')
        import numpy as np
        self.assertEqual(np.load(path.parent/'encoded.full.npy').shape,(1,462))
        (path.parent/'annotations.statistical.json').write_bytes(b'{}')
        with self.assertRaises(ArtifactError):verify_vector(self.document,'scene-1',path)

    def test_complete_vectors_and_released_normalization_distinct(self):
        with self.assertRaises(ArtifactError):self.attach({'AGENT_EMO_009':'n/a'})
        raw=self.attach();released=self.attach(representation='released_normalized')
        self.assertNotEqual(raw,released)
        annotations=assessability(self.taxonomy)
        self.assertEqual(len(annotations),304)
        self.assertEqual(annotations['PLT_THM_004']['scope'],'whole_work_dependent')
        self.assertEqual(annotations['AGENT_EMO_009']['scope'],'context_dependent')
        self.assertEqual(annotations['STY_CPX_003']['scope'],'locally_assessable')

    def test_evidence_competing_readings_exact_quotes_and_stale_binding(self):
        path=self.attach()
        review=dict(binding=self.binding,vector_id=read_json(path)['vector_id'],feature_id='AGENT_EMO_009',
                    status='ambiguous',reviewer_kind='human',reviewer_id='reviewer-1',reviewed_at='2026-12-11',
                    spans=[dict(start=0,end=18,quote=self.text[:18])],rationale='Behavior and somatic experience may have competing readings',
                    alternative_values=['alternative reading'])
        result=validate_review(self.document,'scene-1',path,review)
        self.assertTrue(result['human_reviewed'])
        self.assertEqual(result['mechanical_validation'],'exact_spans_passed')
        first=save_review(self.document,'scene-1',path,review,self.store)
        second=save_review(self.document,'scene-1',path,{**review,'status':'unsupported'},self.store)
        self.assertNotEqual(first,second)
        bad=deepcopy(review);bad['spans'][0]['quote']='wrong'
        with self.assertRaises(ArtifactError):validate_review(self.document,'scene-1',path,bad)
        bad=deepcopy(review);bad['binding']['text_sha256']='stale'
        with self.assertRaises(ArtifactError):validate_review(self.document,'scene-1',path,bad)
        model={**review,'reviewer_kind':'experimental_model','review_configuration':{'id':'experimental'}}
        self.assertFalse(validate_review(self.document,'scene-1',path,model)['human_reviewed'])

    def test_original_prompt_identity_and_280000_character_boundary(self):
        import importlib
        upstream=importlib.import_module('storyscope.5_feature_application.apply_features')
        tax=upstream.Taxonomy.from_json(str(ArtifactPaths().taxonomy))
        plan=plan_extraction(self.document,'scene-1',CONFIG)
        self.assertFalse(plan['truncated']);self.assertEqual(len(plan['requests']),10)
        for request,dimension in zip(plan['requests'],tax.dimensions):
            self.assertEqual(request['prompt'],upstream.build_dimension_prompt(dimension,self.text))
            self.assertNotIn('scene-1',request['prompt'])
        for length,truncated in [(280000,False),(280001,True)]:
            self.source.write_bytes(('é'*length).encode())
            doc=ingest(self.source,self.store,'long')
            result=plan_extraction(doc,'document',CONFIG)
            self.assertEqual(result['truncated'],truncated)
            self.assertEqual(result['transmitted_story_characters'],280000)
            self.assertEqual(result['discarded_characters'],length-280000)

    def test_cache_resume_request_budget_and_independent_repeats(self):
        plan=plan_extraction(self.document,'scene-1',CONFIG)
        ledger=run_offline(plan,self.store,max_requests=2)
        self.assertEqual(read_json(ledger)['requests_spent'],2)
        with self.assertRaises(ArtifactError):collect_vector(plan,ledger,self.store)
        ledger=run_offline(plan,self.store,max_requests=10)
        vector=collect_vector(plan,ledger,self.store)
        self.assertEqual(vector,self.vector)
        attached=attach_completed_run(self.document,'scene-1',plan,ledger,self.store,self.store)
        record=verify_vector(self.document,'scene-1',attached)
        self.assertEqual(record['raw_response_availability'],'preserved')
        self.assertEqual(len(record['raw_response_hashes']),10)
        ledger=run_offline(plan,self.store,max_requests=10)
        self.assertEqual(read_json(ledger)['requests_spent'],10)
        repeat=run_offline(plan,self.store,repeat='independent-2',max_requests=10)
        self.assertEqual(read_json(repeat)['requests_spent'],10)
        first_keys={v['cache_key'] for v in read_json(ledger)['entries'].values()}
        second_keys={v['cache_key'] for v in read_json(repeat)['entries'].values()}
        self.assertFalse(first_keys & second_keys)
        config={**CONFIG,'id':'different-configuration'}
        self.assertNotEqual(plan_extraction(self.document,'scene-1',config)['plan_id'],plan['plan_id'])

    def test_manual_missing_responses_and_malformed_raw_preservation(self):
        config={**CONFIG,'provider':'manual'}
        plan=plan_extraction(self.document,'scene-1',config)
        ledger=run_offline(plan,self.store)
        self.assertEqual(read_json(ledger)['requests_spent'],0)
        manual=self.root/'manual';manual.mkdir()
        dimension=plan['requests'][0]['dimension'];(manual/(dimension+'.json')).write_bytes(b'not JSON')
        ledger=run_offline(plan,self.store,manual_dir=manual)
        entry=read_json(ledger)['entries'][dimension]
        self.assertEqual(entry['status'],'failed')
        self.assertEqual((ledger.parent/dimension/'1'/'response.raw').read_bytes(),b'not JSON')

    def test_rate_limit_resume_and_inflight_not_silently_replayed(self):
        plan=plan_extraction(self.document,'scene-1',CONFIG);now=[100.]
        def limited(request):raise DeferredRequest('quota',retry_after=30)
        ledger=run_offline(plan,self.store,response_provider=limited,clock=lambda:now[0])
        self.assertEqual(read_json(ledger)['requests_spent'],1)
        # No further requests before the provider's global retry time.
        state=read_json(ledger);dim=plan['requests'][0]['dimension']
        self.assertEqual(state['entries'][dim]['retry_at'],130.)
        run_offline(plan,self.store,clock=lambda:now[0])
        self.assertEqual(read_json(ledger)['requests_spent'],1)
        now[0]=131.
        ledger=run_offline(plan,self.store,max_requests=20,clock=lambda:now[0])
        self.assertEqual(len(collect_vector(plan,ledger,self.store)),304)
        state=read_json(ledger);state['entries'][dim]['status']='inflight';ledger.write_bytes(canonical(state))
        before=state['requests_spent'];run_offline(plan,self.store,clock=lambda:now[0])
        self.assertEqual(read_json(ledger)['requests_spent'],before)

    def test_shape_validation_duplicate_keys_and_unknowns(self):
        plan=plan_extraction(self.document,'scene-1',CONFIG);request=plan['requests'][0]
        for text in ('[]','{}','{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises((ArtifactError,ValueError)):parse_assignments(text,request,self.taxonomy)
        raw={fid:self.vector[fid] for fid in request['feature_ids']};raw[request['feature_ids'][0]]='unknown-value'
        parsed,diagnostics=parse_assignments(json.dumps(raw),request,self.taxonomy)
        self.assertEqual(parsed,raw)
        self.assertEqual(diagnostics[request['feature_ids'][0]]['status'],'unrecognized')

    def test_all_live_providers_blocked_and_auth_fallback_rejected(self):
        for provider,auth in [('gemini_api','free_tier'),('codex_cli','chatgpt_subscription'),('claude_cli','claude_subscription')]:
            config={**CONFIG,'provider':provider,'auth_mode':auth}
            plan=plan_extraction(self.document,'scene-1',config)
            with self.assertRaises(ArtifactError):run_offline(plan,self.store)
            self.assertFalse(plan['requests'][0]['transport']['automatic_fallback'])
        with self.assertRaises(ArtifactError):validate_config({**CONFIG,'provider':'codex_cli','auth_mode':'paid_api'})
        with self.assertRaises(ArtifactError):validate_config({**CONFIG,'provider':'codex_cli','auth_mode':'chatgpt_subscription','seed':1})
        with self.assertRaises(ArtifactError):validate_config({**CONFIG,'endpoint':'https://unofficial.example'})

    def test_subscription_preflight_rejects_api_routes_and_redacts_auth_observations(self):
        clean={'PATH':'example','SystemRoot':'C:/Windows'}
        self.assertEqual(subscription_environment('codex_cli',clean),clean)
        for key in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','ANTHROPIC_BASE_URL','CLAUDE_CODE_USE_BEDROCK','CLAUDE_CODE_OAUTH_TOKEN'):
            with self.assertRaises(ArtifactError) as error:
                subscription_environment('claude_cli',{**clean,key:'a-secret-value'})
            self.assertNotIn('a-secret-value',str(error.exception))
        auth=observe_subscription_auth('claude_cli',{'loggedIn':True,'authMethod':'claude.ai','email':'private@example.test'})
        self.assertNotIn('email',auth)
        self.assertEqual(observe_subscription_auth('codex_cli','Logged in using ChatGPT')['auth_mode_observed'],'chatgpt_subscription')
        with self.assertRaises(ArtifactError):observe_subscription_auth('codex_cli','Logged in using an API key')
        with self.assertRaises(ArtifactError):observe_subscription_auth('claude_cli',{'loggedIn':True,'authMethod':'api_key'})

    def test_provider_envelopes_usage_failures_and_tool_contamination(self):
        response=parse_recording('gemini_api',canonical({'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'{}'}]}}],
                                                        'usageMetadata':{'promptTokenCount':12},'modelVersion':'version'}))
        self.assertEqual(response.metadata['token_usage_observed']['promptTokenCount'],12)
        self.assertEqual(response.metadata['model_version_observed'],'version')
        events=[{'type':'item.completed','item':{'type':'agent_message','text':'{}'}},
                {'type':'turn.completed','usage':{'input_tokens':13}}]
        raw='\n'.join(json.dumps(e) for e in events).encode()
        self.assertEqual(parse_recording('codex_cli',raw).text,'{}')
        events.insert(0,{'type':'item.completed','item':{'type':'command_execution','command':'read labels'}})
        with self.assertRaises(ArtifactError):parse_recording('codex_cli','\n'.join(json.dumps(e) for e in events).encode())
        response=parse_recording('claude_cli',canonical({'subtype':'success','num_turns':1,'structured_output':{'a':1},'usage':{'input_tokens':14},'total_cost_usd':.1}))
        self.assertEqual(json.loads(response.text),{'a':1})
        self.assertEqual(response.metadata['billing_mode_observed'],'unknown_recording')

    def test_fixed_model_inference_shap_fixture_and_comparison(self):
        path=self.attach()
        report=analyze_vector(self.document,'scene-1',path)
        self.assertTrue(report['fixture'])
        self.assertFalse(report['original_extraction_truncated'])
        self.assertEqual(report['original_extractor_limit']['original_characters'],len(self.text))
        for variant,count in [('full',304),('narrative',265)]:
            result=report['models'][variant]
            self.assertEqual(len(result['contributions']),count)
            self.assertAlmostEqual(sum(result['contributions'].values())+result['shap_base'],result['margin'],places=4)
            self.assertTrue(0<=result['human_class_score']<=1)
        comparison=compare_analyses(report,report)
        self.assertEqual(comparison['models']['full']['shap_l1_difference'],0)
        changed=deepcopy(report);changed['binding']['completeness']='complete'
        with self.assertRaises(ArtifactError):compare_analyses(report,changed)
        agreement=compare_assignments(self.vector,self.vector,self.taxonomy)
        self.assertEqual(agreement['canonical_agreement'],1.)
        self.assertEqual(agreement['eligible_features'],304)

    def test_pilot_cli_archives_and_convenience_copies_verify(self):
        from storyscope.research.pilot import main as pilot_main
        from storyscope.research.verify_run import verify_archive
        from contextlib import redirect_stdout
        import io
        output=self.root/'pilot'
        def prepared(stories,folder):
            path=Path(folder)/'controller'/'nested'/'payload.txt'
            path.parent.mkdir(parents=True);path.write_bytes(b'fixture prose')
            return {'schema_version':1,'compatible':True,'samples':[{'fixture':True}],'provider_calls':0}
        with patch('storyscope.research.pilot.prepare_pilot',side_effect=prepared),redirect_stdout(io.StringIO()):
            self.assertEqual(pilot_main(['--stories',str(self.source),'--output-dir',str(output)]),0)
        result=verify_archive(output/'pilot.manifest.json',check_inputs=True)
        self.assertTrue(result['eligible_record_for_reuse'])
        self.assertEqual(read_json(output/'pilot.json')['prepared_artifacts'][0]['prepared_path'],'controller/nested/payload.txt')


if __name__=='__main__':unittest.main()
