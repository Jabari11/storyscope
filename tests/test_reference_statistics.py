"""Statistical contracts with known answers, paired exclusions, and confounding."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from storyscope.research.adjusted import standardized_comparison
from storyscope.research.artifacts import ArtifactError, SOURCES, load_taxonomy
from storyscope.research.comparisons import compare_feature
from storyscope.research.inference import ClusterBootstrap, adjust_pvalues, apply_fdr, component_interval, js_divergence, reported_p
from storyscope.research.quality import binary_roundtrips, quality_report
from storyscope.research.reference import ReferenceCorpus, development_lengths
from storyscope.research.statistical_normalization import decode
from storyscope.research.statistics import main, parse_filters


def definition(fid,kind,values):
    return {"id":fid,"name":fid,"question":"What is observed?","type":kind,"values":values,
            "detection_method":"Read the text."}


def taxonomy_file(root,definitions):
    types={}
    for item in definitions:
        types[item['type']]=types.get(item['type'],0)+1
    document={"taxonomy_metadata":{"total_features":len(definitions),"dimension_coverage":{"agents":len(definitions)},
                                  "feature_type_counts":types},
              "feature_taxonomy":{"agents":{"aspects":{"example":{"features":definitions}}}}}
    path=root/'taxonomy.json'
    path.write_text(json.dumps(document),encoding='utf-8')
    return path


class DecodingTests(unittest.TestCase):
    def test_deterministic_numeric_and_formatting_are_not_fuzzy(self):
        feature=definition('S','scale',['1_minimal','2_sparse','3_rich'])
        self.assertEqual(decode('2',feature).methods,('numeric_shorthand',))
        self.assertEqual(decode('2.0',feature).values,('2_sparse',))
        self.assertEqual(decode(' 2_SPARSE ',feature).methods,('format_equivalent',))
        self.assertEqual(decode('2',feature).status,'normalized')

    def test_numeric_alias_with_multiple_candidates_rejected(self):
        feature=definition('S','scale',['1_low','1_minimal','2_high'])
        result=decode('1',feature)
        self.assertFalse(result.eligible)
        self.assertTrue(result.proposals)
        self.assertIn('ambiguous_fuzzy_rejected',result.methods)

    def test_prefix_guess_is_explicit_opt_in(self):
        feature=definition('C','categorical',['first_person','third_person'])
        strict=decode('first',feature)
        legacy=decode('first',feature,'legacy')
        self.assertFalse(strict.eligible)
        self.assertEqual(strict.proposals,('first_person',))
        self.assertTrue(legacy.eligible)
        self.assertIn('ambiguous_fuzzy',legacy.methods)

    def test_partial_selection_is_not_a_confirmed_negative(self):
        feature=definition('M','multi_select',['body','action'])
        result=decode('body|unlisted',feature)
        self.assertEqual(result.status,'partially_recognized')
        self.assertFalse(result.eligible)
        self.assertEqual(result.values,('body',))
        self.assertEqual(result.unknown,('unlisted',))
        self.assertTrue(decode('',feature).eligible)

    def test_missing_na_and_invalid_stay_distinct(self):
        feature=definition('B','binary',['yes','no'])
        self.assertEqual(decode(None,feature).status,'missing')
        self.assertEqual(decode('n/a',feature).status,'not_applicable')
        self.assertEqual(decode('',feature).status,'invalid')
        self.assertEqual(decode({'answer':'yes'},feature).status,'invalid')


class ResamplingTests(unittest.TestCase):
    def test_cluster_weights_preserve_multiplicity_and_are_reproducible(self):
        ids=np.arange(40)
        sampler=ClusterBootstrap(99,42)
        weights=sampler.weights(ids)
        np.testing.assert_array_equal(weights.sum(axis=1),np.full(99,40))
        self.assertTrue((weights>1).any())
        np.testing.assert_array_equal(weights,ClusterBootstrap(99,42).weights(ids))
        self.assertFalse(np.array_equal(weights,ClusterBootstrap(99,43).weights(ids)))

    def test_fdr_known_example_and_missing_tests(self):
        values=[.01,.04,.03,None]
        np.testing.assert_allclose(adjust_pvalues(values,'bh')[:3],[.03,.04,.04])
        np.testing.assert_allclose(adjust_pvalues(values,'by')[:3],np.array([.03,.04,.04])*(1+1/2+1/3))
        self.assertIsNone(adjust_pvalues(values)[3])
        self.assertEqual(adjust_pvalues([None,None]),[None,None])

    def test_nominal_distribution_distance_ignores_label_order(self):
        h=np.array([.7,.2,.1]);a=np.array([.1,.4,.5])
        self.assertAlmostEqual(float(js_divergence(h,a)),float(js_divergence(h[::-1],a[::-1])))
        self.assertAlmostEqual(float(js_divergence(h,h)),0)

    def test_degenerate_component_and_underflow_are_explicit(self):
        result=component_interval({'low':[0,-1],'high':[0,1],'status':'estimated'},0)
        self.assertEqual(result['status'],'degenerate_empirical_interval')
        self.assertEqual(reported_p(0),1e-300)


class CorpusStatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        definitions=[definition('CAT','categorical',['body','behavior','labels']),
                     definition('ORD','ordinal',['low','medium','high']),
                     definition('SCALE','scale',['1_minimal','3_moderate','7_rich']),
                     definition('BIN','binary',['yes','no']),definition('ALT','binary',['present','absent']),
                     definition('MULTI','multi_select',['body','behavior','words']),
                     definition('CONTEXT','categorical',['first','third'])]
        cls.tax_path=taxonomy_file(cls.root,definitions)
        cls.taxonomy=load_taxonomy(cls.tax_path)
        rows=[]
        for pid in range(80):
            for source in SOURCES:
                human=source=='human'
                rows.append({'prompt_id':pid,'story_title':f'Story {pid}','source':source,
                             'CAT':'labels' if human else ('body' if pid%2 else 'behavior'),
                             'ORD':'low' if human else 'high','SCALE':'1_minimal' if human else '7_rich',
                             'BIN':'yes' if human else 'no','ALT':'present' if human else 'absent',
                             'MULTI':'behavior|words' if human else 'body|behavior',
                             'CONTEXT':'first' if pid%2 else 'third'})
        cls.raw=pd.DataFrame(rows)
        cls.corpus=ReferenceCorpus(cls.raw,cls.taxonomy)
        cls.bootstrap=ClusterBootstrap(99,19)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_response_types_have_explicit_denominators(self):
        for fid in ('CAT','ORD','SCALE','BIN','MULTI'):
            with self.subTest(fid=fid):
                row=compare_feature(self.corpus,fid,'pooled',self.bootstrap)
                self.assertEqual(row['human']['eligible_rows'],80)
                self.assertEqual(row['ai']['eligible_rows'],400)
                self.assertTrue(row['categories'])
                for category in row['categories']:
                    self.assertEqual(category['human_denominator'],80)
                    self.assertEqual(category['ai_denominator'],400)
        self.assertNotIn('mean',compare_feature(self.corpus,'CAT','gpt',self.bootstrap)['human'])

    def test_scale_units_are_decoded_not_model_indices(self):
        row=compare_feature(self.corpus,'SCALE','gpt',self.bootstrap,matched=True)
        self.assertEqual(row['ordered_effect']['estimate'],6)
        self.assertEqual(row['paired_differences']['histogram'],[{'difference':6.0,'count':80}])
        self.assertEqual(row['human']['mean'],1)
        self.assertEqual(row['ai']['mean'],7)

    def test_ordinal_net_direction_and_transitions(self):
        row=compare_feature(self.corpus,'ORD','gpt',self.bootstrap,matched=True)
        self.assertEqual(row['ordered_effect']['estimate'],1)
        self.assertEqual(row['paired_differences']['histogram'],[{'difference':2.0,'count':80}])
        self.assertTrue(row['paired_differences']['ordinal_spacing_caveat'])
        self.assertEqual(row['transitions']['counts'][0][2],80)

    def test_multi_select_additions_removals_and_cooccurrence(self):
        row=compare_feature(self.corpus,'MULTI','gpt',self.bootstrap,matched=True)
        transitions={item['label']:item for item in row['transitions']}
        self.assertEqual(transitions['body']['added_in_ai'],80)
        self.assertEqual(transitions['words']['removed_in_ai'],80)
        self.assertEqual(transitions['behavior']['both_present'],80)

    def test_partial_missing_na_exclusions_are_reported(self):
        raw=self.raw.copy()
        indices=raw.index[raw.source.eq('gpt')][:3]
        raw.loc[indices,'MULTI']=['body|unlisted',None,'n/a']
        corpus=ReferenceCorpus(raw,self.taxonomy)
        row=compare_feature(corpus,'MULTI','gpt',self.bootstrap,matched=True)
        self.assertEqual(row['pair_coverage']['eligible_pairs'],77)
        self.assertEqual(row['ai']['status_counts']['partially_recognized'],1)
        self.assertEqual(row['ai']['status_counts']['missing'],1)
        self.assertEqual(row['ai']['status_counts']['not_applicable'],1)
        self.assertEqual(raw.loc[indices[0],'MULTI'],'body|unlisted')

    def test_repeated_pair_rows_do_not_hide_small_cluster_count(self):
        raw=self.raw.copy()
        raw.loc[raw.prompt_id.ge(16),'CAT']=None
        corpus=ReferenceCorpus(raw,self.taxonomy)
        row=compare_feature(corpus,'CAT','pooled',self.bootstrap,matched=True)
        self.assertEqual(row['pair_coverage']['eligible_pairs'],80)
        self.assertEqual(row['prompt_clusters'],16)
        self.assertEqual(row['status'],'small_sample_descriptive')
        self.assertIsNone(row['omnibus']['p'])

    def test_incomplete_groups_and_available_pair_estimands(self):
        raw=self.raw.loc[~((self.raw.prompt_id.eq(0)&self.raw.source.eq('claude'))|
                          (self.raw.prompt_id.eq(1)&self.raw.source.eq('human')))].copy()
        corpus=ReferenceCorpus(raw,self.taxonomy)
        relationships=corpus.prompt_relationships()
        self.assertEqual(relationships['complete_groups'],78)
        self.assertEqual(relationships['pair_counts']['gpt']['paired'],79)
        available=compare_feature(corpus,'CAT','gpt',self.bootstrap,matched=True)
        complete=compare_feature(corpus,'CAT','gpt',self.bootstrap,matched=True,completeness='complete')
        self.assertEqual(available['pair_coverage']['eligible_pairs'],79)
        self.assertEqual(complete['pair_coverage']['eligible_pairs'],78)

    def test_both_side_and_human_anchor_filters_are_distinct(self):
        raw=self.raw.copy()
        raw.loc[raw.source.eq('gpt'),'CONTEXT']='third'
        corpus=ReferenceCorpus(raw,self.taxonomy)
        filters=[{'feature':'CONTEXT','values':['first']}]
        both=compare_feature(corpus,'CAT','gpt',self.bootstrap,matched=True,filters=filters)
        anchor=compare_feature(corpus,'CAT','gpt',self.bootstrap,matched=True,filters=filters,matched_filter='human_anchor')
        self.assertEqual(both['pair_coverage']['eligible_pairs'],0)
        self.assertEqual(anchor['pair_coverage']['eligible_pairs'],40)

    def test_arbitrary_filters_and_multi_select_contains_all(self):
        mask=self.corpus.select([{'feature':'CONTEXT','values':['first']},
                                 {'feature':'MULTI','op':'contains_all','values':['body','behavior']}])
        self.assertEqual(int(mask.sum()),200)
        mask=self.corpus.select([{'feature':'SCALE','op':'between','min':2,'max':8}])
        self.assertEqual(int(mask.sum()),400)
        with self.assertRaises(ArtifactError):
            self.corpus.select([{'feature':'CAT','op':'between','min':0,'max':2}])

    def test_binary_roundtrip_respects_opposite_meanings_of_zero(self):
        result=binary_roundtrips(self.corpus)
        self.assertEqual(len(result),2)
        self.assertTrue(all(item['synthetic_roundtrip_passed'] for item in result))
        first=result[0]['observed_values'][0]
        self.assertEqual(first['classifier_code'],0)
        self.assertEqual(first['classifier_decoded'],'yes')
        self.assertFalse(result[1]['positive_label_assumed'])

    def test_quality_census_by_source_preserves_totals(self):
        result=quality_report(self.corpus,self.bootstrap,features=['MULTI'])
        feature=result['features']['MULTI']
        for source,counts in feature['statistical_status_counts_by_source'].items():
            self.assertEqual(sum(counts.values()),80)
        self.assertEqual(feature['value_catalog'][0]['count']+feature['value_catalog'][1]['count'],480)
        self.assertEqual(len(result['authorship_associations']),6)

    def test_length_provenance_and_missing_coverage(self):
        corpus=ReferenceCorpus(self.raw,self.taxonomy)
        with self.assertRaises(ArtifactError):
            corpus.select(min_words=100)
        lengths=pd.DataFrame([{'prompt_id':0,'source':'human','word_count':1000,'measurement':'published_human_word_count'},
                              {'prompt_id':0,'source':'gpt','word_count':2000,'measurement':'source_text_whitespace_tokens'}])
        coverage=corpus.attach_lengths(lengths)
        self.assertEqual(coverage['covered_rows'],2)
        self.assertEqual(int(corpus.select(min_words=1500).sum()),1)
        bad=lengths.copy();bad.loc[1,'measurement']='published_human_word_count'
        with self.assertRaisesRegex(ArtifactError,'human reference length'):
            corpus.attach_lengths(bad)

    def test_development_lengths_are_source_specific(self):
        dev=pd.DataFrame([{'prompt_id':1,'human_word_count':900,'story_gpt':'one two three','story_claude':'one two'}])
        lengths=development_lengths(dev).set_index('source')
        self.assertEqual(lengths.loc['human','word_count'],900)
        self.assertEqual(lengths.loc['gpt','word_count'],3)
        self.assertEqual(lengths.loc['claude','word_count'],2)

    def test_cli_generates_manifest_summary_and_rankings(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            vectors=root/'vectors.parquet';self.raw.to_parquet(vectors,index=False)
            out=root/'comparison.json'
            with redirect_stdout(io.StringIO()):
                status=main(['compare','--baseline','custom','--taxonomy',str(self.tax_path),'--corpus',str(vectors),
                             '--features','CAT','MULTI','--source','gpt','--resamples','99','--output',str(out)])
            self.assertEqual(status,0)
            report=json.loads(out.read_text())
            self.assertEqual(len(report['analysis']['comparisons']),2)
            manifest=json.loads(out.with_name('comparison.manifest.json').read_text())
            self.assertEqual(manifest['randomness']['seeds'],{'prompt_bootstrap':1729})
            self.assertIn('summary.md',manifest['attachments'])
            self.assertTrue(out.with_name('comparison.rankings.csv').exists())
            self.assertTrue(out.with_suffix('.md').exists())

    def test_cli_rejects_restrictions_it_cannot_honor(self):
        for args in (["emotion-study","--features","CAT"],["quality","--source","gpt"],
                     ["compare","--matched-filter","human_anchor"]):
            with self.subTest(args=args),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(args)

    def test_quality_cli_handles_absent_sources_without_dividing_by_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            tax=taxonomy_file(root,[definition('PLT_THM_004','multi_select',['theme_a','theme_b'])])
            raw=pd.DataFrame([{'prompt_id':pid,'story_title':f'Story {pid}','source':source,'PLT_THM_004':'theme_a'}
                              for pid in range(5) for source in ['human','gpt']])
            vectors=root/'vectors.parquet';raw.to_parquet(vectors,index=False)
            out=root/'quality.json'
            with redirect_stdout(io.StringIO()):
                status=main(['quality','--baseline','custom','--taxonomy',str(tax),'--corpus',str(vectors),
                             '--resamples','99','--output',str(out)])
            self.assertEqual(status,0)
            self.assertIn('unavailable',out.with_suffix('.md').read_text())


class StandardizationTests(unittest.TestCase):
    def test_simpson_association_removed_when_context_rates_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            path=taxonomy_file(root,[definition('EMO','categorical',['body','labels']),
                                      definition('CTX','categorical',['A','B'])])
            rows=[]
            for pid in range(100):
                for source,threshold in [('human',80),('gpt',20)]:
                    context='A' if pid<threshold else 'B'
                    body=pid%5 < (4 if context=='A' else 1)
                    rows.append({'prompt_id':pid,'story_title':f'Story {pid}','source':source,
                                 'EMO':'body' if body else 'labels','CTX':context})
            corpus=ReferenceCorpus(pd.DataFrame(rows),load_taxonomy(path))
            bootstrap=ClusterBootstrap(199,7)
            raw=compare_feature(corpus,'EMO','gpt',bootstrap)
            adjusted=standardized_comparison(corpus,'EMO','gpt',['CTX'],bootstrap,min_cell=20)
            self.assertAlmostEqual(raw['categories'][0]['ai_minus_human'],-.36)
            self.assertAlmostEqual(adjusted['categories'][0]['ai_minus_human'],0,places=12)
            self.assertAlmostEqual(adjusted['categories'][0]['human_proportion'],.5)
            self.assertEqual(adjusted['strata_retained'],2)
            self.assertLess(adjusted['categories'][0]['ci']['low'],0)
            self.assertGreater(adjusted['categories'][0]['ci']['high'],0)
            unsupported=standardized_comparison(corpus,'EMO','gpt',['CTX'],bootstrap,min_cell=21)
            self.assertEqual(unsupported['status'],'insufficient_common_support')


if __name__=='__main__':
    unittest.main()
