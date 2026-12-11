"""Fixed-SHAP prompt uncertainty, common support, rank ties and cache integrity."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, Feature, REPO_ROOT, Taxonomy, load_taxonomy
from storyscope.research.classifiers import default_model_paths
from storyscope.research.explain import main as explain_main
from storyscope.research.importance_uncertainty import (
    cohort_masks, fractional_topk, estimate_rows, summarize_importance, estimate_contrast,
    rank_similarity, standardization_plan, estimate_standardized,
)
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.shap_cache import load_shap_cache
from storyscope.research.shap_stability import main


def population_fixture():
    taxonomy=Taxonomy({}, {}, {
        'G':Feature('test','test',{'name':'Genre','type':'categorical','values':['A','B']}),
        'P':Feature('test','test',{'name':'POV','type':'categorical','values':['first','third']})})
    rows=[];values=[]
    for source in ('human','gpt'):
        for i in range(100):
            genre='A' if i<(80 if source=='human' else 20) else 'B'
            rows.append({'prompt_id':i,'source':source,'story_title':str(i),'G':genre,'P':'first'})
            x=1 if genre=='A' else 3;values.append([x,-x,0])
    corpus=ReferenceCorpus(pd.DataFrame(rows),taxonomy)
    prompts,groups=np.unique(corpus.raw.prompt_id,return_inverse=True)
    return corpus,np.asarray(values,dtype=float),groups,ClusterBootstrap(99,19).weights(prompts)


class UncertaintyTests(unittest.TestCase):
    def test_cluster_multiplicity_keeps_story_weighting_and_signed_values(self):
        values=np.array([[1.,-1],[3,-3],[9,-9]])
        result=estimate_rows(values,np.arange(3),np.array([0,0,1]),np.array([[2.,0],[0,2],[1,1]]))
        np.testing.assert_allclose(result.absolute,[13/3,13/3])
        np.testing.assert_allclose(result.absolute_draws,[[2,2],[9,9],[13/3,13/3]])
        np.testing.assert_allclose(result.signed_draws[:,1],-result.absolute_draws[:,1])

    def test_tied_topk_fractional_membership_zero_importance_and_midrank(self):
        ranks,membership=fractional_topk(np.array([2.,2.,0]),1)
        np.testing.assert_array_equal(ranks,[1.5,1.5,3])
        np.testing.assert_array_equal(membership,[.5,.5,0])
        corpus,values,groups,w=population_fixture()
        table=summarize_importance(estimate_rows(values,np.arange(len(values)),groups,w),['one','two','zero'],top_k=1)
        np.testing.assert_array_equal(table.positive_top_k_frequency,[.5,.5,0])
        self.assertEqual(table.loc[2,'abs_interval_status'],'degenerate_empirical_interval')
        self.assertEqual(table.loc[2,'abs_ci_high'],0)

    def test_shared_draws_make_identical_cohort_contrast_exactly_zero(self):
        _,values,groups,w=population_fixture()
        result=estimate_rows(values,np.arange(len(values)),groups,w)
        contrast=estimate_contrast(result,result,['one','two','zero'])
        np.testing.assert_array_equal(contrast.mean_abs_difference,0)
        np.testing.assert_array_equal(contrast.abs_difference_ci_low,0)
        np.testing.assert_array_equal(contrast.abs_difference_ci_high,0)

    def test_small_empty_cohorts_suppress_intervals_not_fake_zero_means(self):
        _,values,groups,w=population_fixture()
        small=estimate_rows(values,np.arange(5),groups,w)
        table=summarize_importance(small,['a','b','c'],min_prompts=30)
        self.assertTrue(table.abs_ci_low.isna().all());self.assertTrue(table.positive_top_k_frequency.isna().all())
        self.assertTrue(table.point_rank_midrank.notna().all())
        empty=summarize_importance(estimate_rows(values,np.array([],int),groups,w),['a','b','c'])
        self.assertTrue(empty.mean_abs_contribution.isna().all())
        self.assertTrue(empty.point_rank_midrank.isna().all())
        self.assertEqual(rank_similarity(np.zeros(3),np.zeros(3))['rank_correlation'],None)

    def test_source_composition_difference_removed_with_dynamic_human_masses(self):
        corpus,values,groups,w=population_fixture()
        cells,info,support,row_weights=standardization_plan(corpus,np.ones(200,bool),['G','P'],'gpt')
        h,a,std,status=estimate_standardized(values,cells,groups,w)
        self.assertAlmostEqual(h.absolute[0],1.4)
        self.assertAlmostEqual(a.absolute[0],2.6)
        self.assertAlmostEqual(std.absolute[0],1.4)
        np.testing.assert_allclose(std.absolute_draws,h.absolute_draws,atol=1e-14)
        np.testing.assert_allclose(std.signed_draws,h.signed_draws,atol=1e-14)
        self.assertGreater(np.ptp(std.absolute_draws[:,0]),0) # Human target masses actually vary.
        np.testing.assert_allclose(row_weights.groupby('population').point_weight.sum(),1)
        self.assertAlmostEqual(info['ai_weight_effective_rows'],1/.0325)
        self.assertEqual(info['max_ai_weight_vs_uniform'],4)
        self.assertEqual(status['undefined_resamples'],0)
        np.testing.assert_allclose(estimate_contrast(std,h,['a','b','c']).abs_difference_ci_high,0,atol=1e-14)

    def test_no_common_support_and_strata_missingness_remain_explicit(self):
        corpus,_,_,_=population_fixture()
        cells,info,support,_=standardization_plan(corpus,np.ones(200,bool),['G'],'gpt',min_cell_rows=25)
        self.assertEqual(cells,[]);self.assertEqual(info['status'],'no_common_support')
        self.assertFalse(support.retained.any())
        corpus=ReferenceCorpus(corpus.raw.copy(),corpus.taxonomy);corpus.raw.loc[0,'G']=None
        cells,info,_,_=standardization_plan(corpus,np.ones(200,bool),['G'],'gpt')
        self.assertEqual(info['candidate_human_rows'],100)
        self.assertEqual(info['strata_eligible_human_rows'],99)
        self.assertEqual(info['retained_human_rows'],99)

    def test_empty_ai_cell_invalidates_positive_human_mass_only(self):
        values=np.array([[1.],[3.],[1.],[3.]])
        cells=[(0,np.array([0]),np.array([2])),(1,np.array([1]),np.array([3]))]
        w=np.array([[1.,1,0,2],[0,2,0,2]])
        _,_,std,status=estimate_standardized(values,cells,np.arange(4),w)
        self.assertTrue(np.isnan(std.absolute_draws[0]).all())
        np.testing.assert_array_equal(std.absolute_draws[1],[3])
        self.assertEqual(status,{'defined_resamples':1,'undefined_resamples':1})

    def test_pooled_ai_cell_needs_distinct_prompts_not_only_story_count(self):
        corpus,_,_,_=population_fixture()
        human=corpus.raw.loc[corpus.raw.source.eq('human')].iloc[:5].copy();human['G']='A'
        ai=pd.concat([human.iloc[:1].assign(source=source) for source in ('gpt','claude','deepseek','gemini','kimi')])
        small=ReferenceCorpus(pd.concat([human,ai],ignore_index=True),corpus.taxonomy)
        cells,info,support,_=standardization_plan(small,np.ones(10,bool),['G'],'pooled_ai',min_cell_rows=5,min_cell_prompts=5)
        self.assertEqual(cells,[])
        self.assertEqual(support.iloc[0].ai_rows,5);self.assertEqual(support.iloc[0].ai_prompt_groups,1)

    def test_standardized_ai_uncertainty_requires_human_reference_support(self):
        values=np.ones((60,1));values[5:10]=3;values[35:]=3
        cells=[(0,np.arange(5),np.arange(10,35)),(1,np.arange(5,10),np.arange(35,60))]
        weights=ClusterBootstrap(99,12).weights(np.arange(60))
        _,_,std,_=estimate_standardized(values,cells,np.arange(60),weights)
        table=summarize_importance(std,['feature'],min_prompts=30)
        self.assertEqual(std.prompts,50)
        self.assertTrue(table.abs_ci_low.isna().all())
        self.assertEqual(table.loc[0,'uncertainty_prompt_groups'],10)

    def test_custom_cohorts_can_list_reference_last_and_reject_bad_definitions(self):
        corpus,_,_,_=population_fixture()
        masks=cohort_masks(corpus,[{'name':'A','filters':[{'feature':'G','values':['A']}]},{'name':'all_selected'}])
        self.assertEqual(next(iter(masks)),'all_selected');self.assertEqual(masks['A'].sum(),100)
        for defs in (['bad'],[{'name':'all_selected','filters':[{'feature':'G','values':['A']}]}]):
            with self.assertRaises(ArtifactError):cohort_masks(corpus,defs)


class CacheAndCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.folder=Path(cls.temp.name)
        original=pd.read_parquet(REPO_ROOT/'data/storyscope_features.parquet')
        cls.raw=original.loc[original.prompt_id.isin(original.prompt_id.unique()[:35])].reset_index(drop=True)
        cls.data=cls.folder/'reference.parquet';cls.raw.to_parquet(cls.data,index=False)
        cls.output=cls.folder/'cache.json'
        with redirect_stdout(io.StringIO()):
            code=explain_main(['--baseline','custom','--corpus',str(cls.data),'--models','binary_full','multiclass_narrative',
                              '--max-prompts','0','--top-k','2','--output',str(cls.output)])
        if code:raise AssertionError('Could not create fixed-SHAP test cache')
        cls.manifest=cls.folder/'cache.manifest.json'
        cls.corpus=ReferenceCorpus(cls.raw,load_taxonomy(REPO_ROOT/'data/taxonomy.json'))

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_cache_validates_archive_raw_binding_schema_and_native_margins(self):
        raw,positions,values,report,checks,bindings=load_shap_cache(self.manifest,self.corpus,default_model_paths())
        pd.testing.assert_frame_equal(raw,self.raw)
        self.assertEqual(set(checks),{'binary_full','multiclass_narrative'})
        self.assertTrue(all(x['status']=='passed' for x in checks.values()))
        wrong=self.raw.copy();wrong.loc[0,'story_title']='changed'
        # Both source rows at this prompt need a consistent title for ReferenceCorpus.
        wrong.loc[wrong.prompt_id.eq(wrong.iloc[0].prompt_id),'story_title']='changed'
        with self.assertRaises(ArtifactError):
            load_shap_cache(self.manifest,ReferenceCorpus(wrong,self.corpus.taxonomy),default_model_paths())

    def test_corrupt_cache_attachment_rejected_before_use(self):
        m=json.loads(self.manifest.read_text());path=self.folder/'runs'/m['run_id']/m['attachments']['feature_shap.parquet']['snapshot']
        before=path.read_bytes()
        try:
            path.write_bytes(before+b'tampered')
            with self.assertRaises(ArtifactError):load_shap_cache(self.manifest,self.corpus,default_model_paths())
        finally:path.write_bytes(before)

    def test_cli_exports_weights_cohort_counts_and_reproducible_results(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);spec=folder/'cohorts.json'
            spec.write_text(json.dumps([{'name':'all_selected'},{'name':'first','filters':[{'feature':'PER_POV_001','values':['first_person']}]}]))
            reports=[];manifests=[]
            for i in range(2):
                output=folder/f'stability{i}.json'
                with redirect_stdout(io.StringIO()):
                    code=main(['--shap-manifest',str(self.manifest),'--corpus',str(self.data),'--baseline','custom','--cohorts',str(spec),
                               '--resamples','99','--min-cell-rows','1','--min-cell-prompts','1','--min-prompts','2','--output',str(output)])
                self.assertEqual(code,0)
                r=json.loads(output.read_text());m=json.loads(output.with_name(output.stem+'.manifest.json').read_text())
                self.assertEqual(m['status'],'completed');self.assertEqual(m['reproduction_status'],'recorded')
                self.assertEqual(m['randomness']['seeds'],{'prompt_bootstrap':1729})
                self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(),m['output']['report']['sha256'])
                archive=folder/'runs'/r['run_id']
                for name,entry in m['attachments'].items():
                    latest=output.with_suffix('.md') if name=='summary.md' else output.with_name(output.stem+'.'+name)
                    self.assertEqual(hashlib.sha256(latest.read_bytes()).hexdigest(),entry['sha256'])
                    self.assertEqual(latest.read_bytes(),(archive/entry['snapshot']).read_bytes())
                w=pd.read_parquet(output.with_name(output.stem+'.bootstrap_weights.parquet'))
                self.assertTrue(w.groupby('draw').multiplicity.sum().eq(r['prompt_groups']).all())
                weights=pd.read_parquet(output.with_name(output.stem+'.matching_weights.parquet'))
                if len(weights):np.testing.assert_allclose(weights.groupby(['cohort','ai_source','population']).point_weight.sum(),1)
                r.pop('run_id');reports.append(r);manifests.append(m)
            self.assertEqual(reports[0],reports[1])
            for name,entry in manifests[0]['attachments'].items():
                if name!='summary.md':self.assertEqual(entry['sha256'],manifests[1]['attachments'][name]['sha256'])

    def test_cli_records_failure_for_unknown_target(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'failed.json'
            with redirect_stdout(io.StringIO()):
                code=main(['--shap-manifest',str(self.manifest),'--corpus',str(self.data),'--baseline','custom',
                           '--targets','not_a_target','--output',str(output)])
            self.assertEqual(code,2)
            m=json.loads(output.with_name(output.stem+'.manifest.json').read_text())
            self.assertEqual(m['status'],'failed');self.assertEqual(m['attachments'],{})

    def test_pairwise_target_preserves_log_odds_units(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);output=folder/'contrast.json';spec=folder/'cohorts.json'
            spec.write_text(json.dumps([{'name':'all_selected'}]))
            with redirect_stdout(io.StringIO()):
                code=main(['--shap-manifest',str(self.manifest),'--corpus',str(self.data),'--baseline','custom',
                           '--models','multiclass_narrative','--targets','human_vs_gpt','--cohorts',str(spec),
                           '--resamples','99','--output',str(output)])
            self.assertEqual(code,0)
            values=pd.read_parquet(folder/'contrast.importance.parquet')
            self.assertEqual(set(values.units),{'pairwise_human_source_log_odds'})
            self.assertEqual(set(values.target),{'human_vs_gpt'})


if __name__=='__main__':unittest.main()
