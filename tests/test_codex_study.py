"""Provider-free evaluation preserves partial-run and score-unit boundaries."""

from pathlib import Path
import unittest
from unittest.mock import patch

from storyscope.research.codex_study import score_ranges, study
from storyscope.research.manuscript import canonical, read_json
from storyscope.research.verify_run import verify_archive
from tests import test_codex_continue as fixtures
from tests.test_codex_subscription import account_snapshot


class StudyTests(unittest.TestCase):
    def test_score_ranges_use_only_complete_runs_without_reference(self):
        self.assertEqual(score_ranges({}), {})
        analyses = {'a': {'models': {'full': {'human_class_score': .2},
                                     'narrative': {'human_class_score': .8}}},
                    'b': {'models': {'full': {'human_class_score': .4},
                                     'narrative': {'human_class_score': .8}}}}
        result = score_ranges(analyses)
        self.assertAlmostEqual(result['full']['range'], .2)
        self.assertEqual(result['narrative']['range'], 0)
        self.assertEqual(result['full']['complete_repeats'], 2)

    def test_partial_run_cannot_trigger_inference_and_complete_run_is_verified(self):
        fixtures.ContinuationTests.setUpClass()
        fixture = fixtures.ContinuationTests(methodName='test_low_remaining_allowance_runs_and_resume_skips_completed')
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        base = fixture.fixture.folder
        evaluation = read_json(base/'evaluation.json')
        released = Path(evaluation['released_vector'])
        released.parent.mkdir(parents=True, exist_ok=True)
        vector = {fid: ([f.definition['values'][0]] if f.definition['type'] == 'multi_select'
                        else f.definition['values'][0])
                  for fid, f in fixture.fixture.taxonomy.features.items()}
        released.write_bytes(canonical(vector))
        fixture.execute(jobs=1, probe=lambda *a, **k: account_snapshot(95))
        output = fixture.fixture.root/'results/partial.json'
        with patch('storyscope.research.codex_study.analyze_vector', side_effect=AssertionError('partial inference')):
            partial, _ = study(fixture.folder, output)
        self.assertEqual(partial['complete_repeats'], 0)
        self.assertEqual(partial['completed_dimensions'], 1)
        self.assertEqual(partial['analyses'], {})
        self.assertTrue(verify_archive(output.with_name('partial.manifest.json'), check_inputs=True)['eligible_record_for_reuse'])
        fixture.execute(jobs=9, probe=lambda *a, **k: account_snapshot(95))
        output = output.with_name('complete.json')
        complete, _ = study(fixture.folder, output)
        self.assertEqual(complete['complete_repeats'], 1)
        self.assertEqual(complete['repeats']['repeat-01']['against_released']['feature_count'], 304)
        self.assertEqual(complete['score_ranges']['full']['range'], 0)
        self.assertEqual(complete['analyses']['repeat-01']['models']['full']['shap_units'], 'binary_human_log_odds')
        self.assertEqual(complete['api_key_billed_calls'], 0)
        self.assertTrue(verify_archive(output.with_name('complete.manifest.json'), check_inputs=True)['eligible_record_for_reuse'])


if __name__ == '__main__':
    unittest.main()
