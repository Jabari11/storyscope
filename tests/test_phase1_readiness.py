"""Archive verification and source-specific reference metadata contracts."""

from contextlib import redirect_stdout,redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, Feature, Taxonomy, REPO_ROOT, fingerprint
from storyscope.research.metadata import read_story_metadata,enrich_reference,main as metadata_main
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.run_manifest import start_run,finish_run
from storyscope.research.verify_run import verify_archive,main as verify_main
from storyscope.research.extraction_contract import inspect_extraction,main as contract_main,FIXTURE


class ArchiveVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        for name,content in [('requirements.txt','example==1'),('requirements-research-windows-py313.txt','example==1'),
                             ('storyscope/research/example.py','original=True'),('input.txt','data')]:
            p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
        self.output=self.root/'outputs/example.json'
        self.context=start_run('fixture',{},root=self.root)
        report={'compatible':True,'run_id':self.context.run_id,'artifacts':{'data':fingerprint(self.root/'input.txt')}}
        self.run=finish_run(self.context,report,self.output,baseline={'id':'fixture'},inputs={'data':self.root/'input.txt'},
                            policy={'id':'fixture'},attachments={'summary.md':b'summary','table.csv':b'a,b\n1,2\n'})
        self.output.with_suffix('.md').write_bytes(b'summary')
        self.output.with_name('example.table.csv').write_bytes(b'a,b\n1,2\n')
        self.manifest=self.output.with_name('example.manifest.json')

    def test_archive_and_convenience_integrity_optional_inputs(self):
        result=verify_archive(self.manifest,check_inputs=True)
        self.assertTrue(result['eligible_record_for_reuse']);self.assertTrue(result['current_inputs_match'])
        self.assertTrue(verify_archive(self.run['manifest_path'])['eligible_record_for_reuse'])
        self.assertIn('requirements-research-windows-py313.txt',self.context.sources)

    def test_current_sources_can_change_without_invalidating_historical_archive(self):
        (self.root/'storyscope/research/example.py').write_text('new=True')
        self.assertTrue(verify_archive(self.manifest)['eligible_record_for_reuse'])

    def test_snapshot_and_convenience_tampering_rejected(self):
        snapshot=self.run['directory']/'attachments/table.csv';snapshot.write_bytes(b'tampered')
        result=verify_archive(self.manifest)
        self.assertFalse(result['archive_integrity']);self.assertFalse(result['eligible_record_for_reuse'])
        snapshot.write_bytes(b'a,b\n1,2\n');self.output.with_suffix('.md').write_text('stale')
        self.assertFalse(verify_archive(self.manifest)['eligible_record_for_reuse'])
        self.assertTrue(verify_archive(self.run['manifest_path'])['eligible_record_for_reuse'])

    def test_missing_or_changed_current_input_is_distinct_from_archive_integrity(self):
        (self.root/'input.txt').write_text('different')
        result=verify_archive(self.manifest,check_inputs=True)
        self.assertTrue(result['archive_integrity']);self.assertFalse(result['current_inputs_match'])
        self.assertFalse(result['eligible_record_for_reuse'])
        self.assertTrue(verify_archive(self.manifest)['eligible_record_for_reuse'])

    def test_failed_analysis_can_have_intact_archive_but_not_be_reusable_success(self):
        context=start_run('failed',{},root=self.root);output=self.root/'outputs/failed.json'
        run=finish_run(context,{'compatible':False},output,baseline={},inputs={},policy={})
        result=verify_archive(run['manifest_path'])
        self.assertTrue(result['archive_integrity']);self.assertFalse(result['eligible_record_for_reuse'])

    def test_path_escape_and_manifest_mismatch_rejected(self):
        manifest=json.loads(self.manifest.read_text());manifest['output']['report']['snapshot']='../../escape.json'
        self.manifest.write_text(json.dumps(manifest));self.run['manifest_path'].write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ArtifactError,'escapes'):verify_archive(self.manifest)

    def test_cli_records_verification_and_protects_bound_report(self):
        output=self.root/'verification.json'
        with redirect_stdout(io.StringIO()):code=verify_main([str(self.manifest),'--check-inputs','--output',str(output)])
        self.assertEqual(code,0)
        self.assertTrue(json.loads(output.read_text())['compatible'])
        before=(self.run['directory']/'report.json').read_bytes()
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            verify_main([str(self.run['manifest_path']),'--output',str(self.run['directory']/'report.json')])
        self.assertEqual(before,(self.run['directory']/'report.json').read_bytes())

    def test_cli_preserves_passive_evidence_receipts(self):
        evidence=self.root/'receipt.json';evidence.write_text('{"fixture": true}')
        output=self.root/'verification.json'
        with redirect_stdout(io.StringIO()):
            code=verify_main([str(self.manifest),'--evidence',str(evidence),'--output',str(output)])
        self.assertEqual(code,0)
        self.assertEqual(output.with_name('verification.evidence_0.json').read_bytes(),evidence.read_bytes())
        self.assertTrue(verify_archive(output.with_name('verification.manifest.json'),check_inputs=True)['eligible_record_for_reuse'])
        preserved=output.with_name('verification.evidence_0.json');before=preserved.read_bytes()
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            verify_main([str(self.manifest),'--evidence',str(preserved),'--output',str(output)])
        self.assertEqual(preserved.read_bytes(),before)


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.frame=pd.DataFrame([
            {'prompt_id':1,'split':'train','title':'One','human_author':'Author A','human_anthology':'Book A','human_word_count':1000.,
             'story_gpt':'one two\nthree','story_claude':'x','story_deepseek':None,'story_gemini':None,'story_kimi':None},
            {'prompt_id':2,'split':'validation','title':'Two','human_author':'Author B','human_anthology':'Book B','human_word_count':2000.,
             'story_gpt':'four five','story_claude':None,'story_deepseek':None,'story_gemini':None,'story_kimi':None}])
        self.file=self.root/'stories.parquet';self.frame.to_parquet(self.file,index=False)
        taxonomy=Taxonomy({}, {}, {'F':Feature('test','test',{'name':'F','type':'binary','values':['no','yes']})})
        raw=pd.DataFrame([{'prompt_id':pid,'source':source,'story_title':title,'F':'yes'} for pid,title,sources in
                         [(1,'One',['human','gpt','claude']),(2,'Two',['human','gpt'])] for source in sources])
        self.corpus=ReferenceCorpus(raw,taxonomy)

    def test_source_lengths_authors_and_paper_splits_keep_correct_meanings(self):
        prompts,lengths,_=read_story_metadata([self.file])
        story,matched,coverage,summary=enrich_reference(self.corpus,prompts,lengths)
        self.assertEqual(summary['reference_length_rows'],5)
        self.assertEqual(summary['published_split_prompts'],{'train':1,'val':1})
        self.assertEqual(prompts.loc[prompts.prompt_id.eq(2),'published_split_raw'].iloc[0],'validation')
        table=matched.set_index(['prompt_id','source'])
        self.assertEqual(table.loc[(1,'human'),'word_count'],1000)
        self.assertEqual(table.loc[(1,'gpt'),'word_count'],3)
        self.assertEqual(table.loc[(2,'gpt'),'word_count'],2)
        self.assertEqual(table.loc[(1,'human'),'measurement'],'published_human_word_count')
        self.assertEqual(table.loc[(1,'gpt'),'measurement'],'source_text_whitespace_tokens')
        self.assertTrue(story.verified_model_membership.eq('unknown').all())
        self.assertEqual(story.loc[story.source.eq('gpt'),'prompt_origin_human_author'].iloc[0],'Author A')
        self.assertNotIn('human_author',story)

    def test_missing_ai_text_not_filled_from_human_count(self):
        self.frame.loc[0,'story_gpt']='  ';self.frame.to_parquet(self.file,index=False)
        prompts,lengths,_=read_story_metadata([self.file]);_,matched,coverage,_=enrich_reference(self.corpus,prompts,lengths)
        self.assertFalse(((matched.prompt_id==1)&(matched.source=='gpt')).any())
        self.assertEqual(coverage.loc[coverage.source.eq('gpt'),'missing_length_rows'].iloc[0],1)

    def test_duplicate_prompt_title_mismatch_and_invalid_counts_rejected(self):
        with self.assertRaisesRegex(ArtifactError,'Duplicate'):read_story_metadata([self.file,self.file])
        prompts,lengths,_=read_story_metadata([self.file]);prompts.loc[0,'title']='one'
        with self.assertRaisesRegex(ArtifactError,'different reference titles'):enrich_reference(self.corpus,prompts,lengths)
        self.frame.loc[0,'human_word_count']=0;self.frame.to_parquet(self.file,index=False)
        with self.assertRaisesRegex(ArtifactError,'positive finite'):read_story_metadata([self.file])

    def test_partial_metadata_and_metadata_only_remain_explicit(self):
        frame=self.frame.iloc[:1][['prompt_id','split','title','human_author','human_anthology','human_word_count']]
        frame.to_parquet(self.file,index=False)
        prompts,lengths,_=read_story_metadata([self.file],include_ai_lengths=False)
        _,matched,coverage,summary=enrich_reference(self.corpus,prompts,lengths)
        self.assertEqual(summary['metadata_covered_rows'],3);self.assertEqual(summary['reference_length_rows'],1)
        self.assertEqual(len(matched),1)

    def test_prompt_metadata_without_reference_rows_not_silently_lost(self):
        prompts,lengths,_=read_story_metadata([self.file])
        small=ReferenceCorpus(self.corpus.raw.loc[self.corpus.raw.prompt_id.eq(1)],self.corpus.taxonomy)
        _,matched,_,summary=enrich_reference(small,prompts,lengths)
        self.assertEqual(summary['published_prompts_outside_reference'],1)
        self.assertEqual(summary['source_length_rows_outside_reference'],2)

    def test_cli_pinned_dev_subset_and_complete_requirement(self):
        output=self.root/'metadata.json';profile=REPO_ROOT/'storyscope/research/reference_sources/hf_storyscope_befcb672.json'
        with redirect_stdout(io.StringIO()):
            code=metadata_main(['--stories',str(REPO_ROOT/'data/stories_dev.parquet'),'--source-profile',str(profile),'--output',str(output)])
        self.assertEqual(code,0)
        report=json.loads(output.read_text());self.assertEqual(report['source_status'],'matched_pinned_profile')
        self.assertEqual(report['summary']['metadata_covered_prompts'],100)
        self.assertTrue(verify_archive(output.with_name('metadata.manifest.json'),check_inputs=True)['eligible_record_for_reuse'])
        with redirect_stdout(io.StringIO()):
            code=metadata_main(['--stories',str(REPO_ROOT/'data/stories_dev.parquet'),'--source-profile',str(profile),
                                '--require-complete','--output',str(self.root/'incomplete.json')])
        self.assertEqual(code,2)


class ExtractionContractTests(unittest.TestCase):
    def test_original_prompt_contract_rendered_without_provider_calls(self):
        with patch('storyscope.providers.get_provider',side_effect=AssertionError('Provider called')):
            summary,features,prompts=inspect_extraction(REPO_ROOT/'data/taxonomy.json')
        self.assertEqual(summary['features'],304);self.assertEqual(summary['dimensions'],10)
        self.assertEqual(summary['literal_binary_rule_mismatches'],17)
        self.assertEqual(summary['features_with_omitted_choices'],3)
        self.assertEqual(summary['detection_guidance_fields_not_transmitted'],304)
        self.assertEqual(summary['none_normalizes_to'],'n/a');self.assertEqual(summary['provider_calls'],0)
        self.assertTrue(all(FIXTURE.encode() in data for data in prompts.values()))
        self.assertTrue(all(len(row['shown_labels'])<=10 for row in features))

    def test_contract_cli_preserves_reviewable_prompt_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'contract.json'
            with redirect_stdout(io.StringIO()):code=contract_main(['--output',str(output)])
            self.assertEqual(code,0)
            self.assertTrue(verify_archive(output.with_name('contract.manifest.json'),check_inputs=True)['eligible_record_for_reuse'])
            self.assertEqual(len(list(Path(folder).glob('contract.prompt_*.txt'))),10)


if __name__=='__main__':unittest.main()
