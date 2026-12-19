"""Natural quota resets renew only the expired window, never the call budget."""

from copy import deepcopy
import unittest

from storyscope.research.artifacts import ArtifactError
from storyscope.research.codex_budget_resume import renewed_baseline
from tests.test_codex_subscription import account_snapshot


class BudgetResumeTests(unittest.TestCase):
    def test_only_naturally_reset_window_gets_a_new_baseline(self):
        old=account_snapshot(20);current=account_snapshot(2)
        now=2000000001
        current['gate']['windows'][0]['resetsAt']=2000018000
        current['gate']['windows'][1]['usedPercent']=14
        baseline=renewed_baseline(old,current,maximum_drop=10,now=now)
        self.assertEqual(baseline['gate']['windows'][0]['usedPercent'],2)
        self.assertEqual(baseline['gate']['windows'][1]['usedPercent'],10)
        self.assertEqual(baseline['derived_from']['renewed_windows'],['codex/primary'])

    def test_clock_alone_no_reset_unknown_state_or_weekly_budget_blocks(self):
        old=account_snapshot();current=account_snapshot()
        with self.assertRaises(ArtifactError):renewed_baseline(old,current,maximum_drop=10,now=2000000001)
        current['gate']['windows'][0]['resetsAt']=2000018000
        with self.assertRaises(ArtifactError):renewed_baseline(old,current,maximum_drop=10,now=1999999999)
        current['gate']['eligible']=False
        with self.assertRaises(ArtifactError):renewed_baseline(old,current,maximum_drop=10,now=2000000001)
        current['gate']['eligible']=True;current['gate']['windows'][1]['usedPercent']=20
        with self.assertRaises(ArtifactError):renewed_baseline(old,current,maximum_drop=10,now=2000000001)


if __name__=='__main__':unittest.main()
