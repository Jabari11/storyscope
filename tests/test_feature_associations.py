"""Hand statistics, nominal invariance, shared prompts and source-mixture fixtures."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from storyscope.research.artifacts import ArtifactError, Feature, REPO_ROOT, Taxonomy, load_taxonomy
from storyscope.research.associations import (
    association_inventory, association_metric, build_components, cross_counts, feature_edges,
    mixture_screens, pair_intervals, prompt_support, table_statistics,
)
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.redundancy import main
from storyscope.research.reference import ReferenceCorpus


def fixture(n=120):
    definitions={'B':{'name':'Unusual binary','type':'binary','values':['yes','no']},
                 'C':{'name':'Category','type':'categorical','values':['red','green','blue']},
                 'O':{'name':'Order','type':'ordinal','values':['low','middle','high']},
                 'S':{'name':'Scale','type':'scale','values':['1_low','5_middle','10_high']},
                 'M':{'name':'Selections','type':'multi_select','values':['alpha','beta']}}
    taxonomy=Taxonomy({}, {}, {fid:Feature('test','test',definition) for fid,definition in definitions.items()})
    rows=[]
    for i in range(n):
        for j,source in enumerate(('human','gpt')):
            rows.append({'prompt_id':i,'story_title':f'Title{i}','source':source,
                         'B':definitions['B']['values'][(i+j)%2],
                         'C':definitions['C']['values'][(i+2*j)%3],
                         'O':definitions['O']['values'][(i//3+j)%3],
                         'S':definitions['S']['values'][(i//2+j)%3],
                         'M':('alpha' if i%2 else 'beta') if i%4 else 'alpha|beta'})
    return ReferenceCorpus(pd.DataFrame(rows),taxonomy)


class CoefficientTests(unittest.TestCase):
    def test_phi_hand_calculation_and_binary_direction(self):
        table=np.array([[30,10],[10,50]])
        self.assertAlmostEqual(float(table_statistics(table,'phi')['estimate']),7/12)
        self.assertAlmostEqual(float(table_statistics(table[::-1],'phi')['estimate']),-7/12)
        self.assertAlmostEqual(float(table_statistics(table.T,'phi')['estimate']),7/12)
        with self.assertRaises(ArtifactError):table_statistics(np.ones((2,3)),'phi')

    def test_spearman_matches_independently_expanded_tied_observations(self):
        table=np.array([[6,0,1,3],[1,4,0,0],[0,1,3,5]])
        pairs=np.repeat(np.array(list(np.ndindex(table.shape))),table.ravel(),axis=0)
        reference=spearmanr(pairs[:,0],pairs[:,1]).statistic
        actual=table_statistics(table,'spearman_rho')['estimate']
        self.assertAlmostEqual(float(actual),reference,places=13)
        padded=np.pad(table,((1,0),(0,1)))
        self.assertAlmostEqual(float(table_statistics(padded,'spearman_rho')['estimate']),reference,places=13)

    def test_corrected_cramers_v_reference_and_nominal_permutation(self):
        table=np.array([[18,5,1],[3,22,4],[2,6,17]])
        n=table.sum();r,c=table.shape
        phi2=chi2_contingency(table,correction=False).statistic/n
        expected=np.sqrt(max(0,phi2-(r-1)*(c-1)/(n-1))/min(r-1-(r-1)**2/(n-1),c-1-(c-1)**2/(n-1)))
        self.assertAlmostEqual(float(table_statistics(table,'cramers_v_corrected')['estimate']),expected)
        self.assertAlmostEqual(float(table_statistics(table[[2,0,1]][:,[1,2,0]],'cramers_v_corrected')['estimate']),expected)
        self.assertAlmostEqual(float(table_statistics(np.diag([10,20,30]),'cramers_v_corrected')['estimate']),1)

    def test_independence_constants_empty_and_invalid_tables(self):
        for metric in ('phi','spearman_rho','cramers_v_corrected'):
            self.assertAlmostEqual(float(table_statistics(np.ones((2,2))*20,metric)['estimate']),0)
            for table in (np.zeros((2,2)),np.array([[10,0],[10,0]])):
                self.assertTrue(np.isnan(table_statistics(table,metric)['estimate']))
        with self.assertRaises(ArtifactError):table_statistics([[-1,1],[1,1]],'phi')
        with self.assertRaises(ArtifactError):table_statistics([[np.nan,1],[1,1]],'phi')

    def test_routing_nominal_never_treated_as_ordered(self):
        corpus=fixture();components=build_components(corpus,list(corpus.taxonomy.features))
        by={c.feature:c for c in components}
        self.assertEqual(association_metric(by['C'],by['S']),'cramers_v_corrected')
        self.assertEqual(association_metric(by['B'],by['S']),'spearman_rho')
        self.assertEqual(association_metric(by['B'],by['M']),'phi')
        self.assertEqual(association_metric(by['M'],by['O']),'spearman_rho')
        self.assertEqual(by['B'].labels,('yes','no'))


class InventoryTests(unittest.TestCase):
    def test_all_response_types_cross_counts_match_direct_joint_tables(self):
        corpus=fixture();components=build_components(corpus,list(corpus.taxonomy.features))
        indices=np.arange(len(corpus.raw));matrix=cross_counts(components,indices)
        for a in components:
            for b in components:
                valid=(a.codes>=0)&(b.codes>=0)
                expected=np.bincount(a.codes[valid]*len(b.labels)+b.codes[valid],minlength=len(a.labels)*len(b.labels)).reshape(len(a.labels),len(b.labels))
                actual=matrix[a.offset:a.offset+len(a.labels),b.offset:b.offset+len(b.labels)]
                np.testing.assert_array_equal(actual,expected)

    def test_partial_unknown_na_missing_are_excluded_without_changing_raw(self):
        corpus=fixture();corpus.raw.loc[0,'M']='alpha|unknown';corpus.raw.loc[1,'M']=None
        corpus.raw.loc[2,'M']='n/a';corpus.raw.loc[3,'M']='unknown'
        before=corpus.raw.copy(deep=True)
        inventory,quality,components=association_inventory(corpus,['B','M'],min_rows=5,min_prompts=5,min_level=1)
        for item in components:
            if item.feature=='M':np.testing.assert_array_equal(item.codes[:4],[-1,-1,-1,-1])
        row=quality.loc[quality.cohort.eq('all_selected')&quality.feature_id.eq('M')].iloc[0]
        self.assertEqual(row.eligible_rows,len(corpus.raw)-4)
        for status in ('partially_recognized','missing','not_applicable','unrecognized'):self.assertEqual(row[status],1)
        primary=inventory.loc[inventory.cohort.eq('all_selected')&inventory.left_feature.eq('B')&inventory.right_feature.eq('M')]
        self.assertTrue(primary.joint_rows.eq(len(corpus.raw)-4).all())
        pd.testing.assert_frame_equal(before,corpus.raw)

    def test_prompt_support_requires_same_story_and_counts_once_per_prompt(self):
        corpus=fixture(2)
        # Prompt zero has B only in human and C only in GPT: no coeligible story.
        corpus.raw.loc[0,'C']=None;corpus.raw.loc[1,'B']=None
        support=prompt_support(corpus,['B','C'],np.arange(4))
        self.assertEqual(support[0,1],1)
        self.assertEqual(support[0,0],2)
        inventory,_,_=association_inventory(corpus,['B','C'],min_rows=1,min_prompts=1,min_level=1)
        row=inventory.loc[inventory.cohort.eq('all_selected')].iloc[0]
        self.assertEqual(row.joint_rows,2);self.assertEqual(row.joint_prompt_groups,1)
        self.assertEqual(row.left_only_rows,1);self.assertEqual(row.right_only_rows,1)

    def test_within_multi_kept_separate_and_rank_support_not_significance(self):
        corpus=fixture()
        inventory,_,_=association_inventory(corpus,list(corpus.taxonomy.features),min_rows=5,min_prompts=5,min_level=1)
        self.assertIn('within_multi',set(inventory.pair_structure))
        edges=feature_edges(inventory)
        self.assertFalse(edges.left_feature.eq(edges.right_feature).any())
        self.assertEqual(set(inventory.cohort),{'all_selected','pooled_ai','human','gpt'})
        self.assertNotIn('p',inventory);self.assertNotIn('q',inventory)
        sparse,_,_=association_inventory(corpus,['B','C'],min_rows=999,min_prompts=999,min_level=1)
        self.assertFalse(sparse.rank_eligible.any())
        self.assertTrue(sparse.estimate.notna().all())

    def test_edge_selects_supported_component_and_reports_larger_rare_maximum(self):
        rows=[]
        for j,(strength,supported) in enumerate(((1.,False),(.5,True))):
            rows.append({'cohort':'all_selected','left_feature':'M','right_feature':'B','metric':'phi','pair_structure':'multi_single',
                         'left_component':j,'right_component':2,'left_selection':str(j),'right_selection':None,
                         'estimate':strength,'strength':strength,'rank_eligible':supported,'joint_rows':100,'joint_prompt_groups':100})
        row=feature_edges(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(row.maximum_observed_component_strength,1)
        self.assertEqual(row.maximum_supported_component_strength,.5)
        self.assertEqual(row.component_pairs,2);self.assertEqual(row.supported_component_pairs,1)

    def test_pair_bootstrap_reproducibility_counts_and_prompt_multiplicity(self):
        corpus=fixture(60)
        inventory,_,components=association_inventory(corpus,['B','O'],within_multi=False,min_rows=5,min_prompts=5,min_level=1)
        first=pair_intervals(corpus,components,inventory,ClusterBootstrap(99,19))
        second=pair_intervals(corpus,components,inventory,ClusterBootstrap(99,19))
        self.assertEqual(first,second)
        pooled=next(r for r in first if r['cohort']=='all_selected')
        self.assertEqual(sum(map(sum,pooled['counts'])),120)
        self.assertEqual(pooled['joint_prompt_groups'],60)
        self.assertEqual(pooled['resampling_universe_prompt_groups'],60)
        self.assertIsNotNone(pooled['ci']['low'])

    def test_source_mixture_sign_reversal_fixture(self):
        corpus=fixture(100);rows=[]
        for source,table in [('human',[[80,10],[10,0]]),('gpt',[[0,10],[10,80]])]:
            prompt=0
            for (i,j),count in np.ndenumerate(np.array(table)):
                for _ in range(count):
                    rows.append({'prompt_id':prompt,'source':source,'story_title':str(prompt),'B':['yes','no'][i],'C':['red','green'][j]});prompt+=1
        taxonomy=Taxonomy({}, {}, {'B':corpus.taxonomy.features['B'],
                                  'C':Feature('test','test',{'name':'Second binary','type':'binary','values':['red','green']})})
        synthetic=ReferenceCorpus(pd.DataFrame(rows),taxonomy)
        inventory,_,_=association_inventory(synthetic,['B','C'],min_rows=30,min_prompts=30,min_level=1)
        screen=mixture_screens(inventory).iloc[0]
        self.assertAlmostEqual(screen.estimate,.6)
        self.assertLess(screen.within_human,-.1);self.assertLess(screen.within_gpt,-.1)
        self.assertTrue(screen.signed_reversal_screen)
        self.assertEqual(screen.opposite_signed_sources,2)


class CLITests(unittest.TestCase):
    def test_pair_cli_preserves_outputs_hashes_and_config(self):
        taxonomy=load_taxonomy(REPO_ROOT/'data/taxonomy.json')
        original=pd.read_parquet(REPO_ROOT/'data/storyscope_features.parquet')
        raw=original.loc[original.prompt_id.isin(original.prompt_id.unique()[:35])]
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);data=folder/'data.parquet';raw.to_parquet(data,index=False);output=folder/'pair.json'
            with redirect_stdout(io.StringIO()):
                code=main(['pair','--corpus',str(data),'--baseline','custom','--features','AGENT_EMO_009','PER_POV_001',
                           '--resamples','99','--min-rows','5','--min-prompts','5','--min-level','1','--output',str(output)])
            self.assertEqual(code,0)
            report=json.loads(output.read_text());manifest=json.loads((folder/'pair.manifest.json').read_text())
            self.assertEqual(manifest['status'],'completed');self.assertEqual(manifest['reproduction_status'],'recorded')
            self.assertEqual(manifest['randomness']['seeds'],{'prompt_bootstrap':1729})
            self.assertEqual(len(report['pair_results']),8)
            archive=folder/'runs'/report['run_id']
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(),manifest['output']['report']['sha256'])
            for name,entry in manifest['attachments'].items():
                self.assertEqual(hashlib.sha256((archive/entry['snapshot']).read_bytes()).hexdigest(),entry['sha256'])
                latest=output.with_suffix('.md') if name=='summary.md' else folder/('pair.'+name)
                self.assertEqual(latest.read_bytes(),(archive/entry['snapshot']).read_bytes())
            saved=pd.read_parquet(folder/'pair.associations.parquet')
            self.assertEqual(len(saved),8)
            self.assertFalse(report['training_performed']);self.assertFalse(report['classifier_changes'])

    def test_inventory_no_randomness_and_failed_unknown_feature_recorded(self):
        original=pd.read_parquet(REPO_ROOT/'data/storyscope_features.parquet').iloc[:30]
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);data=folder/'data.parquet';original.to_parquet(data,index=False)
            for feature,expected in [('PER_POV_001',0),('NOT_REAL',2)]:
                output=folder/(feature+'.json')
                with redirect_stdout(io.StringIO()):
                    code=main(['inventory','--features',feature,'AGENT_EMO_009','--corpus',str(data),'--baseline','custom','--output',str(output)])
                self.assertEqual(code,expected)
                manifest=json.loads(output.with_name(output.stem+'.manifest.json').read_text())
                self.assertFalse(manifest['randomness']['used'])
                self.assertEqual(manifest['status'],'completed' if expected==0 else 'failed')


if __name__=='__main__':
    unittest.main()
