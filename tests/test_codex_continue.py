"""User-authorized reserve removal preserves hard account/billing constraints."""

import os
import unittest
from unittest.mock import patch

from storyscope.research.codex_continue import included_gate,quota_reset,quota_denial,amend,run
from storyscope.research.artifacts import ArtifactError
from storyscope.research.manuscript import read_json,canonical
from tests import test_codex_subscription as fixtures
from tests.test_codex_subscription import account_snapshot


class GateTests(unittest.TestCase):
    def test_only_voluntary_reserve_is_removed(self):
        snapshot=account_snapshot(95)
        self.assertFalse(snapshot['gate']['eligible']);self.assertTrue(included_gate(snapshot)['eligible'])
        snapshot=account_snapshot(100)
        self.assertTrue(included_gate(snapshot)['eligible'])
        snapshot['limits']['ordinaryUsageAllowed']=False
        self.assertFalse(included_gate(snapshot)['eligible'])
        self.assertEqual(quota_reset(snapshot,1999999990),2000000000)
        snapshot['limits']['rateLimitsByLimitId']['codex']['credits']['hasCredits']=True
        self.assertIsNone(quota_reset(snapshot,1999999990))
        self.assertFalse(included_gate(snapshot)['eligible'])

    def test_no_rumored_reset_or_unknown_auth_fallback(self):
        snapshot=account_snapshot(100);snapshot['limits']['ordinaryUsageAllowed']=False
        self.assertIsNone(quota_reset(snapshot,2000000001))
        snapshot=account_snapshot(30);snapshot['limits']['ordinaryUsageAllowed']=None
        self.assertIsNone(quota_reset(snapshot,1999999990))
        self.assertFalse(included_gate(snapshot)['eligible'])

    def test_completed_turn_is_never_a_retryable_quota_denial(self):
        snapshot=account_snapshot(100);snapshot['limits']['ordinaryUsageAllowed']=False
        self.assertTrue(quota_denial(b'{"type":"turn.failed","error":{"code":"usage_limit_reached"}}',snapshot))
        self.assertFalse(quota_denial(b'{"type":"turn.completed"}\n{"type":"error","message":"usage_limit_reached"}',snapshot))
        self.assertFalse(quota_denial(b'{"type":"turn.failed","error":{"code":"unknown"}}',snapshot))


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixtures.PilotTests.setUpClass()

    def setUp(self):
        self.fixture=fixtures.PilotTests(methodName='test_preflight_block_makes_zero_calls')
        self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.folder=self.fixture.root/'continuation'
        (self.fixture.folder/'ledger.json').write_bytes(canonical({'schema_version':1,
            'protocol_id':read_json(self.fixture.folder/'protocol.json')['protocol_id'],'invocations':0,'entries':{},'status':'prepared'}))
        amend(self.fixture.folder,self.folder)

    def execute(self,**kwargs):
        with patch.dict(os.environ,{'PATH':'fixture'},clear=True):
            return run(self.folder,invoker=self.fixture.recorded_response,**kwargs)

    def test_low_remaining_allowance_runs_and_resume_skips_completed(self):
        path=self.execute(jobs=1,probe=lambda *a,**k:account_snapshot(95))
        self.assertEqual(len(self.fixture.calls),1)
        self.assertEqual(read_json(path)['new_invocations'],1)
        self.execute(jobs=1,probe=lambda *a,**k:account_snapshot(96))
        self.assertEqual(len(self.fixture.calls),2)
        self.assertEqual(read_json(path)['new_invocations'],2)

    def test_service_enforced_quota_pauses_without_request(self):
        snapshot=account_snapshot(100);snapshot['limits']['ordinaryUsageAllowed']=False
        path=self.execute(jobs=5,probe=lambda *a,**k:snapshot)
        self.assertEqual(self.fixture.calls,[])
        self.assertEqual(read_json(path)['status'],'quota_wait')

    def test_verified_reset_resumes_without_buying_or_consuming_reset(self):
        blocked=account_snapshot(100);blocked['limits']['ordinaryUsageAllowed']=False
        current=[0.]
        def clock():return current[0]
        def sleep(seconds):current[0]+=seconds
        # The simulated reset must fit inside the explicit authorized day.
        policy=read_json(self.folder/'policy.json')
        from datetime import datetime
        start=datetime.fromisoformat(policy['expires_at_utc']).timestamp()-100
        blocked['limits']['rateLimitsByLimitId']['codex']['primary']['resetsAt']=int(start)+10
        current[0]=start
        def actual_probe(*a,**k):return blocked if current[0]<start+15 else account_snapshot(2)
        path=self.execute(jobs=1,probe=actual_probe,now=clock,sleep=sleep,wait_for_quota=True)
        self.assertEqual(len(self.fixture.calls),1)
        self.assertEqual(read_json(path)['new_invocations'],1)

    def test_expired_day_and_stop_file_prevent_generation(self):
        (self.folder/'STOP').write_text('pause')
        path=self.execute(jobs=5,probe=lambda *a,**k:account_snapshot(2))
        self.assertEqual(read_json(path)['status'],'operator_paused');self.assertEqual(self.fixture.calls,[])
        (self.folder/'STOP').unlink()
        from datetime import datetime
        expiry=datetime.fromisoformat(read_json(self.folder/'policy.json')['expires_at_utc']).timestamp()
        path=self.execute(jobs=5,probe=lambda *a,**k:account_snapshot(2),now=lambda:expiry+1)
        self.assertEqual(read_json(path)['status'],'day_authorization_expired');self.assertEqual(self.fixture.calls,[])

    def test_invocation_cap_and_unknown_failure_do_not_replay(self):
        path=self.folder/'ledger.json';ledger=read_json(path);ledger['new_invocations']=39
        path.write_bytes(canonical(ledger))
        self.execute(jobs=5,probe=lambda *a,**k:account_snapshot(95))
        self.assertEqual(read_json(path)['status'],'invocation_budget_exhausted')
        self.assertEqual(len(self.fixture.calls),1)

    def test_unchecked_failure_stops_without_automatic_retry(self):
        def failed(*a,**k):return b'{"type":"turn.failed","error":{"code":"unknown"}}'
        with patch.dict(os.environ,{'PATH':'fixture'},clear=True):
            path=run(self.folder,jobs=10,probe=lambda *a,**k:account_snapshot(95),invoker=failed)
        self.assertEqual(read_json(path)['new_invocations'],1)
        self.assertEqual(read_json(path)['status'],'needs_review')
        with self.assertRaises(ArtifactError):self.execute(jobs=10,probe=lambda *a,**k:account_snapshot(95))
