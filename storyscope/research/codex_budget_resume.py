"""Explicit read-only-account quota reset review; preserves all invocation counts.

This controller command never generates text. It permits renewed included
allowance after an observed natural reset, while retaining unchanged-window
budgets, recorded responses and the original maximum invocation envelope.
"""

import argparse
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import time

from storyscope.research.artifacts import ArtifactError,fingerprint
from storyscope.research.codex_pilot import check_protocol,child_environment,allowance_change
from storyscope.research.codex_subscription import preflight
from storyscope.research.extraction import _save_ledger
from storyscope.research.manuscript import canonical,immutable,read_json,sha
import os


def renewed_baseline(previous,current,*,maximum_drop,now):
    if not current['gate']['eligible']:raise ArtifactError('Current account/allowance preflight is not eligible')
    old={(w['bucket'],w['window']):w for w in previous['gate']['windows']}
    revised=deepcopy(current);windows=[];reset=[]
    for window in current['gate']['windows']:
        key=(window['bucket'],window['window']);prior=old.pop(key,None)
        if prior is None:raise ArtifactError('Allowance bucket/window coverage changed')
        if window['resetsAt']==prior['resetsAt']:
            windows.append(deepcopy(prior))
        else:
            if type(prior['resetsAt']) is not int or type(window['resetsAt']) is not int or not prior['resetsAt']<=now<window['resetsAt']:
                raise ArtifactError('A natural quota-window reset has not been established')
            windows.append(deepcopy(window));reset.append('/'.join(key))
    if old or not reset:raise ArtifactError('No matching naturally reset allowance window to renew')
    revised['operation']='derived_per_window_budget_baseline'
    revised['gate']['windows']=windows
    revised['derived_from']={'previous_baseline_sha256':sha(canonical(previous)),
                            'current_observation_sha256':sha(canonical(current)),'renewed_windows':reset}
    if allowance_change(revised,current)>=maximum_drop:
        raise ArtifactError('An unchanged allowance window still exhausts the original pilot usage budget')
    return revised


def resume(folder,*,probe=preflight):
    folder=Path(folder);protocol,_=check_protocol(folder)
    lock_path=folder/'run.lock'
    try:lock=lock_path.open('x')
    except FileExistsError:raise ArtifactError('Pilot is locked; do not rebase an active extraction')
    try:
        path=folder/'ledger.json';ledger=read_json(path)
        if ledger['protocol_id']!=protocol['protocol_id'] or any(e['status'] in {'inflight','failed','completed_unchecked'} for e in ledger['entries'].values()):
            raise ArtifactError('Unresolved invocation state must be reviewed first')
        observed=probe(protocol['executable']['path'],model=protocol['model'],minimum_remaining_percent=protocol['minimum_remaining_percent'],env=child_environment(os.environ))
        revised=renewed_baseline(ledger['baseline_preflight'],observed,
                                maximum_drop=protocol['max_observed_allowance_drop_percentage_points'],now=time.time())
        if observed['cli_version']!=protocol['cli_version']:raise ArtifactError('The CLI changed; this is not a quota-only resume')
        audit=folder/'allowance-resumes'/sha(canonical(observed))[:20]
        immutable(audit/'ledger.before.json',canonical(ledger))
        immutable(audit/'observation.json',canonical(observed))
        immutable(audit/'baseline.derived.json',canonical(revised))
        record={'operation':'explicit_quota_reset_review','at_utc':datetime.now(timezone.utc).isoformat(),
                'model_calls':0,'invocations_unchanged':ledger['invocations'],'max_invocations_unchanged':protocol['max_invocations'],
                'source':fingerprint(Path(__file__)),'observed':fingerprint(audit/'observation.json'),
                'old_ledger':fingerprint(audit/'ledger.before.json'),'derived_baseline':fingerprint(audit/'baseline.derived.json')}
        immutable(audit/'review.json',canonical(record))
        ledger.setdefault('allowance_rebases',[]).append(record)
        ledger['baseline_preflight']=revised;ledger['status']='prepared';ledger.pop('pause_reasons',None)
        _save_ledger(path,ledger)
        return audit/'review.json'
    finally:lock.close();lock_path.unlink()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pilot',type=Path)
    p.add_argument('--apply',action='store_true',help='Explicitly record a verified natural quota reset; no generation')
    args=p.parse_args(argv)
    if not args.apply:p.error('Use --apply to record a reviewed quota reset')
    try:print(resume(args.pilot));return 0
    except (ArtifactError,OSError,ValueError,KeyError) as error:p.error(str(error))


if __name__=='__main__':raise SystemExit(main())
