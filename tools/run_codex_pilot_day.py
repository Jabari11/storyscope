"""Run the already-approved today-only pilot, then evaluate it entirely offline.

Use the desktop account's Python and existing subscription login. This wrapper
does not prepare or renew authorization, change budgets, or resolve failures.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storyscope.research.codex_continue import run
from storyscope.research.codex_study import study
from storyscope.research.extraction import _save_ledger
from storyscope.research.manuscript import read_json
from storyscope.research.verify_run import main as verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('continuation', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('--execute is required for subscription extraction')
    state = args.continuation/'worker.json'
    receipt = {'pid': os.getpid(), 'status': 'running',
               'started_at_utc': datetime.now(timezone.utc).isoformat(),
               'api_budget_usd': 0, 'output': str(args.output.resolve())}
    _save_ledger(state, receipt)
    failed = False
    try:
        ledger = run(args.continuation, jobs=40, wait_for_quota=True)
        receipt['controller_status'] = read_json(ledger)['status']
        failed |= receipt['controller_status'] == 'needs_review'
    except Exception as error:
        failed = True
        receipt['error'] = str(error)
        print(json.dumps({'status': 'worker_error', 'error': str(error)}), flush=True)
    try:
        report, _ = study(args.continuation, args.output)
        receipt['complete_repeats'] = report['complete_repeats']
        result = verify([str(args.output.with_name(args.output.stem+'.manifest.json')),
                         '--check-inputs', '--output',
                         str(args.output.with_name(args.output.stem+'-verification.json'))])
        receipt['verification_passed'] = result == 0
        failed |= result != 0
    except Exception as error:
        failed = True
        receipt['evaluation_error'] = str(error)
        print(json.dumps({'status': 'evaluation_error', 'error': str(error)}), flush=True)
    receipt.update(status=('needs_review' if failed else
                           'completed' if receipt.get('controller_status') == 'completed' else 'paused'),
                   finished_at_utc=datetime.now(timezone.utc).isoformat())
    _save_ledger(state, receipt)
    print(json.dumps(receipt), flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
