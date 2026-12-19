"""The long-running wrapper never renews or hides a stopped pilot."""

from pathlib import Path
import unittest
from unittest.mock import patch

from tools import run_codex_pilot_day as worker


class WorkerTests(unittest.TestCase):
    def execute(self, controller_status, error=None):
        self.saved = []
        with patch.object(worker.sys, 'argv', ['worker', 'continuation', '--output', 'report.json', '--execute']), \
             patch.object(worker, 'run', return_value=Path('ledger.json'), side_effect=error) as run, \
             patch.object(worker, 'read_json', return_value={'status': controller_status}), \
             patch.object(worker, 'study', return_value=({'complete_repeats': 1}, {})) as study, \
             patch.object(worker, 'verify', return_value=0), \
             patch.object(worker, '_save_ledger', side_effect=lambda p, value: self.saved.append(dict(value))):
            result = worker.main()
            run.assert_called_once_with(Path('continuation'), jobs=40, wait_for_quota=True)
            study.assert_called_once()
        return result

    def test_provider_failure_still_preserves_an_offline_evaluation(self):
        self.assertEqual(self.execute('needs_review', ValueError('fixture failure')), 1)
        self.assertEqual(self.saved[-1]['status'], 'needs_review')
        self.assertTrue(self.saved[-1]['verification_passed'])

    def test_paused_controller_is_not_reported_complete(self):
        self.assertEqual(self.execute('day_authorization_expired'), 0)
        self.assertEqual(self.saved[-1]['status'], 'paused')

    def test_completed_controller_finishes(self):
        self.assertEqual(self.execute('completed'), 0)
        self.assertEqual(self.saved[-1]['status'], 'completed')


if __name__ == '__main__':
    unittest.main()
