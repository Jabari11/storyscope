"""Fixed-weight SHAP additivity, aggregation, direction, diagnostics and exports."""

from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, log_softmax

from storyscope.research.artifacts import ArtifactError, Feature, REPO_ROOT, Taxonomy, load_taxonomy
from storyscope.research.classifiers import EncodedVectors, FixedClassifier, default_model_paths, encode_raw_vectors
from storyscope.research.explain import main, select_cohort
from storyscope.research.explanations import (
    aggregate_columns, assignment_diagnostics, check_additivity, explain_encoded, global_importance, top_drivers,
)
from storyscope.research.reference import ReferenceCorpus


class FixedSHAPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy = load_taxonomy(REPO_ROOT/'data/taxonomy.json')
        cls.raw = pd.read_parquet(REPO_ROOT/'data/storyscope_features.parquet').groupby('source',sort=False).head(1).reset_index(drop=True)
        cls.models = {name:FixedClassifier(name,path,cls.taxonomy) for name,path in default_model_paths().items()}
        cls.encoded = {v:encode_raw_vectors(cls.raw,cls.taxonomy,v) for v in ('full','narrative')}
        cls.explanations = {name:explain_encoded(m,cls.encoded[m.variant],2) for name,m in cls.models.items()}

    def test_exact_additivity_and_signed_taxonomy_aggregation_all_models_classes(self):
        for name,model in self.models.items():
            with self.subTest(model=name):
                e = self.explanations[name]; encoded = self.encoded[model.variant]
                self.assertEqual(e.values.shape,(len(self.raw),1 if model.task=='binary' else 6,len(model.columns)))
                self.assertEqual(e.validation['status'],'passed')
                self.assertLess(e.validation['max_absolute_residual'],1e-4)
                aggregated,mass = aggregate_columns(e.values,encoded)
                self.assertEqual(aggregated.shape[-1],304 if model.variant=='full' else 265)
                self.assertTrue(np.all(mass+1e-12>=np.abs(aggregated)))
                self.assertEqual(check_additivity(aggregated,e.base_values,e.prediction.margins)['status'],'passed')
                np.testing.assert_allclose(expit(e.prediction.margins[:,0]),e.prediction.probabilities[:,1],atol=2e-6) if model.task=='binary' else None

    def test_human_class_direction_and_pairwise_contrasts(self):
        for name,model in self.models.items():
            e = self.explanations[name]; targets = e.targets(model,all_classes=True)
            if model.task == 'binary':
                self.assertEqual(len(targets),1)
                self.assertEqual(targets[0].units,'binary_human_log_odds')
                np.testing.assert_array_equal(targets[0].values,e.values[:,0])
            else:
                self.assertEqual(len(targets),11)
                human = next(t for t in targets if t.name=='human')
                self.assertEqual(human.units,'class_logit')
                np.testing.assert_array_equal(human.values,e.values[:,4])
                log_scores = log_softmax(e.prediction.margins.astype(float),axis=1)
                for target in [t for t in targets if t.name.startswith('human_vs_')]:
                    j = model.classes.index(target.name.removeprefix('human_vs_'))
                    np.testing.assert_allclose(target.margins,log_scores[:,4]-log_scores[:,j],atol=1e-12)
                    self.assertEqual(check_additivity(target.values,target.base_values,target.margins)['status'],'passed')
                    self.assertEqual(target.units,'pairwise_human_source_log_odds')
                self.assertEqual(len(e.targets(model,contrasts=False)),1)

    def test_local_explanation_invariant_to_batch_cohort_and_order(self):
        for name,model in self.models.items():
            with self.subTest(model=name):
                e = self.explanations[name]
                single = explain_encoded(model,encode_raw_vectors(self.raw.iloc[:1],self.taxonomy,model.variant),1)
                reverse = explain_encoded(model,encode_raw_vectors(self.raw.iloc[::-1],self.taxonomy,model.variant),99)
                np.testing.assert_allclose(e.values[:1],single.values,atol=1e-7,rtol=0)
                np.testing.assert_allclose(e.values,reverse.values[::-1],atol=1e-7,rtol=0)
                np.testing.assert_allclose(e.base_values[:1],single.base_values,atol=1e-7,rtol=0)

    def test_parity_with_explicit_shap_treeexplainer(self):
        # Native XGBoost is the production backend. Independently check its
        # axis conventions, base and values against the installed SHAP wrapper.
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{'MPLCONFIGDIR':folder}):
            import shap
            for name in ('binary_full','multiclass_narrative'):
                with self.subTest(model=name):
                    model = self.models[name]; e = self.explanations[name]
                    x = self.encoded[model.variant].values[:1]
                    explainer = shap.TreeExplainer(model.booster,feature_perturbation='tree_path_dependent',model_output='raw')
                    values = explainer.shap_values(x,check_additivity=True,approximate=False)
                    if isinstance(values,list):
                        expected = np.stack(values,axis=1)
                    elif values.ndim == 3:
                        expected = np.transpose(values,(0,2,1))
                    else:
                        expected = values[:,None,:]
                    np.testing.assert_allclose(e.values[:1],expected,atol=1e-7,rtol=0)
                    np.testing.assert_allclose(e.base_values[0],np.atleast_1d(explainer.expected_value),atol=1e-7,rtol=0)

    def test_shap_uses_fixed_weights_and_no_statistical_decoder_or_training(self):
        model = self.models['binary_full']; before = self.raw.copy(deep=True)
        with patch('storyscope.research.statistical_normalization.decode',side_effect=AssertionError('decoder used')), \
             patch('xgboost.train',side_effect=AssertionError('training used')):
            e = explain_encoded(model,self.encoded['full'])
        self.assertEqual(e.validation['status'],'passed')
        pd.testing.assert_frame_equal(before,self.raw)

    def test_schema_structural_map_and_bad_shap_shapes_fail_closed(self):
        model = self.models['binary_full']; encoded = self.encoded['full']
        for invalid in (replace(encoded,variant='narrative'),replace(encoded,columns=encoded.columns[::-1]),
                        replace(encoded,column_feature_ids=encoded.column_feature_ids[::-1])):
            with self.subTest(invalid=invalid.variant),self.assertRaises(ArtifactError):
                explain_encoded(model,invalid)
        original = model.booster.predict
        def bad(matrix,**kwargs):
            if kwargs.get('pred_contribs'):
                return np.zeros((len(self.raw),len(model.columns)+1))
            return original(matrix,**kwargs)
        with patch.object(model.booster,'predict',side_effect=bad),self.assertRaises(ArtifactError):
            explain_encoded(model,encoded)
        empty = encode_raw_vectors(self.raw.iloc[:0],self.taxonomy,'full')
        with self.assertRaises(ArtifactError):
            explain_encoded(model,empty)

    def test_additivity_corruption_not_redistributed_or_hidden(self):
        e = self.explanations['binary_full']
        changed = e.values.copy();changed[0,0,0] += .01
        with self.assertRaises(ArtifactError):
            check_additivity(changed,e.base_values,e.prediction.margins)
        with self.assertRaises(ArtifactError):
            check_additivity(np.full((1,2),np.nan),np.zeros(1),np.zeros(1))

    def test_missing_na_unknown_partial_annotated_without_changing_inputs(self):
        raw = self.raw.copy()
        scalar = next(fid for fid,f in self.taxonomy.features.items() if f.definition['type']=='categorical')
        multi = next(fid for fid,f in self.taxonomy.features.items() if f.definition['type']=='multi_select')
        raw.loc[0,scalar]=None; raw.loc[1,scalar]='n/a'; raw.loc[2,scalar]='zzzzunknownzzzz'
        raw.loc[0,multi]='zzzzunknownzzzz'
        raw.loc[1,multi]=str(self.taxonomy.features[multi].definition['values'][0])+'|zzzzunknownzzzz'
        encoded = encode_raw_vectors(raw,self.taxonomy,'full'); before=encoded.values.copy()
        diagnostics = assignment_diagnostics(raw,self.taxonomy,encoded)
        def cell(i,fid):
            return diagnostics.loc[diagnostics.prompt_id.eq(raw.iloc[i].prompt_id)&diagnostics.source.eq(raw.iloc[i].source)&diagnostics.feature_id.eq(fid)].iloc[0]
        self.assertEqual(cell(0,scalar).statistical_status,'missing')
        self.assertEqual(cell(1,scalar).statistical_status,'not_applicable')
        self.assertEqual(cell(2,scalar).statistical_status,'unrecognized')
        self.assertTrue(cell(0,multi).nonempty_multiselect_all_zero)
        self.assertEqual(cell(1,multi).statistical_status,'partially_recognized')
        self.assertTrue(cell(1,multi).input_review_flag)
        explain_encoded(self.models['binary_full'],encoded)
        np.testing.assert_array_equal(before,encoded.values)

    def test_cli_exports_reconstruct_grouped_and_encoded_margins_and_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder); data=folder/'raw.parquet';self.raw.to_parquet(data,index=False)
            output=folder/'explain.json'
            args=['--corpus',str(data),'--baseline','custom','--models','binary_full','multiclass_narrative',
                  '--max-prompts','0','--all-classes','--top-k','3','--output',str(output)]
            with redirect_stdout(io.StringIO()):
                code=main(args)
            self.assertEqual(code,0)
            r=json.loads(output.read_text());m=json.loads((folder/'explain.manifest.json').read_text())
            self.assertEqual(m['status'],'completed');self.assertEqual(m['reproduction_status'],'recorded')
            self.assertFalse(m['randomness']['used']);self.assertFalse(r['verified_held_out_evaluation'])
            archive=folder/'runs'/r['run_id']
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(),m['output']['report']['sha256'])
            for name,entry in m['attachments'].items():
                self.assertEqual(hashlib.sha256((archive/entry['snapshot']).read_bytes()).hexdigest(),entry['sha256'])
                latest=output.with_suffix('.md') if name=='summary.md' else folder/('explain.'+name)
                self.assertEqual(latest.read_bytes(),(archive/entry['snapshot']).read_bytes())
            features=pd.read_parquet(folder/'explain.feature_shap.parquet')
            columns=pd.read_parquet(folder/'explain.encoded_shap.parquet')
            self.assertEqual(len(features),len(self.raw)*12)
            self.assertFalse(features.duplicated(['prompt_id','source','model','target']).any())
            for name,info in r['models'].items():
                f=features.loc[features.model.eq(name)];c=columns.loc[columns.model.eq(name)]
                np.testing.assert_allclose(f[list(info['feature_ids'])].sum(axis=1)+f.base_value,f.raw_margin,atol=2e-4)
                np.testing.assert_allclose(c[list(info['encoded_columns'])].sum(axis=1)+c.base_value,c.raw_margin,atol=2e-4)
            rankings=pd.read_csv(folder/'explain.global_importance.csv')
            self.assertEqual(set(rankings.cohort),{'all_selected',*self.raw.source.unique()})
            drivers=pd.read_parquet(folder/'explain.top_drivers.parquet')
            self.assertEqual(len(drivers),len(features)*3)
            self.assertIn('input_review_flag',drivers)

    def test_failed_explanation_records_error_and_no_partial_attachments(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder); data=folder/'raw.parquet';self.raw.to_parquet(data,index=False)
            output=folder/'failed.json'
            with redirect_stdout(io.StringIO()):
                code=main(['--corpus',str(data),'--baseline','custom','--models','binary_full',
                           '--prompt-ids','99999999','--output',str(output)])
            self.assertEqual(code,2)
            r=json.loads(output.read_text());m=json.loads((folder/'failed.manifest.json').read_text())
            self.assertFalse(r['compatible']);self.assertEqual(m['status'],'failed')
            self.assertIn('prompt IDs',r['error']);self.assertEqual(m['attachments'],{})

    def test_default_limit_without_actual_sampling_records_no_randomness(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);data=folder/'raw.parquet';self.raw.iloc[:1].to_parquet(data,index=False)
            output=folder/'single.json'
            with redirect_stdout(io.StringIO()):
                code=main(['--corpus',str(data),'--baseline','custom','--models','binary_full','--output',str(output)])
            self.assertEqual(code,0)
            r=json.loads(output.read_text());m=json.loads((folder/'single.manifest.json').read_text())
            self.assertFalse(r['cohort']['sampled']);self.assertEqual(m['randomness'],{'used':False,'seeds':{}})


class AggregationAndCohortTests(unittest.TestCase):
    def test_hand_computed_signed_sum_cancellation_ranking_and_input_review(self):
        a=Feature('agents','x',{'name':'Selections','type':'multi_select','values':['one','two']})
        b=Feature('perspective','x',{'name':'Category','type':'categorical','values':['low','high']})
        taxonomy=Taxonomy({}, {}, {'A':a,'B':b})
        raw=pd.DataFrame({'prompt_id':[1,1],'source':['human','gpt'],'A':['one','bogus'],'B':['low','high']})
        encoded=EncodedVectors('full',np.array([[1,0,0],[0,0,1]],dtype=float),('A__one','A__two','B'),('A','B'),('A','A','B'),pd.DataFrame())
        values=np.array([[2,-3,4],[-1,3,-4]])
        signed,mass=aggregate_columns(values,encoded)
        np.testing.assert_array_equal(signed,[[-1,4],[2,-4]])
        np.testing.assert_array_equal(mass,[[5,4],[4,4]])
        assignments=assignment_diagnostics(raw,taxonomy,encoded)
        table=global_importance(signed,mass,raw,encoded,taxonomy,assignments)
        pooled=table.loc[table.cohort.eq('all_selected')].set_index('feature_id')
        self.assertEqual(pooled.loc['A','mean_abs_contribution'],1.5)
        self.assertEqual(pooled.loc['A','mean_absolute_encoded_column_mass'],4.5)
        self.assertEqual(pooled.loc['A','mean_signed_contribution'],.5)
        self.assertEqual(pooled.loc['A','mean_abs_review_flagged'],2)
        self.assertEqual(pooled.loc['A','mean_abs_unflagged'],1)
        self.assertEqual(pooled.loc['B','rank'],1)
        drivers=top_drivers(signed,raw,encoded,taxonomy,assignments,1)
        self.assertEqual(drivers.feature_id.tolist(),['B','B'])
        self.assertEqual(drivers.contribution.tolist(),[4,-4])
        invalid=replace(encoded,column_feature_ids=('A','B','C'))
        with self.assertRaises(ArtifactError):
            aggregate_columns(values,invalid)

    def test_uniform_prompt_selection_keeps_incomplete_groups_and_is_reproducible(self):
        taxonomy=load_taxonomy(REPO_ROOT/'data/taxonomy.json')
        raw=pd.read_parquet(REPO_ROOT/'data/storyscope_features.parquet')
        raw=raw.loc[raw.prompt_id.isin(sorted(raw.prompt_id.unique())[:12])].reset_index(drop=True)
        raw=raw.drop(raw.index[0]).reset_index(drop=True)
        corpus=ReferenceCorpus(raw,taxonomy)
        first,positions,c=select_cohort(corpus,max_prompts=5,seed=42)
        second,_,d=select_cohort(corpus,max_prompts=5,seed=42)
        pd.testing.assert_frame_equal(first,second);self.assertEqual(c,d)
        self.assertTrue(c['sampled']);self.assertEqual(c['selected_prompt_groups'],5)
        pd.testing.assert_frame_equal(first,raw.iloc[positions].reset_index(drop=True))
        for prompt in first.prompt_id.unique():
            self.assertEqual(first.prompt_id.eq(prompt).sum(),raw.prompt_id.eq(prompt).sum())
        complete,_,desc=select_cohort(corpus,max_prompts=0)
        self.assertEqual(len(complete),len(raw));self.assertFalse(desc['sampled'])
        selected,_,_=select_cohort(corpus,sources=['human'],max_prompts=0)
        self.assertTrue(selected.source.eq('human').all())
        with self.assertRaises(ArtifactError):
            select_cohort(corpus,prompt_ids=[9999999])
        with self.assertRaises(ArtifactError):
            select_cohort(corpus,filters=[{'feature':'SIT_GEN_001','values':['not_a_genre']}])


if __name__=='__main__':
    unittest.main()
