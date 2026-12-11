"""Verify preserved research archives and, optionally, currently available inputs."""

import argparse
import json
from pathlib import Path
import re
import sys

from storyscope.research.artifacts import ArtifactError, REPO_ROOT, fingerprint
from storyscope.research.run_manifest import start_run, finish_run


def _check(path, entry, label):
    if not isinstance(entry,dict) or not re.fullmatch('[0-9a-f]{64}',str(entry.get('sha256',''))):
        raise ArtifactError(f'Invalid fingerprint for {label}')
    path=Path(path)
    try:
        actual=fingerprint(path)
        matched=actual['sha256']==entry['sha256'] and ('size_bytes' not in entry or actual['size_bytes']==entry['size_bytes'])
        return {'item':label,'path':str(path.resolve()),'status':'matched' if matched else 'mismatch',
                'expected_sha256':entry['sha256'],'actual_sha256':actual['sha256'],'actual_size_bytes':actual['size_bytes']}
    except OSError as error:
        return {'item':label,'path':str(path.resolve()),'status':'unavailable','error':str(error)}


def verify_archive(manifest_path, *, check_inputs=False):
    manifest_path=Path(manifest_path).resolve();checks=[]
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    run_id=manifest.get('run_id','')
    if manifest.get('schema_version')!=1 or not re.fullmatch(r'\d{8}T\d{12}Z-[0-9a-f]{12}',run_id):
        raise ArtifactError('Unsupported manifest schema or invalid run ID')
    archived=manifest_path.name=='manifest.json' and manifest_path.parent.name==run_id
    archive=manifest_path.parent if archived else manifest_path.parent/'runs'/run_id
    if not archived and json.loads((archive/'manifest.json').read_text(encoding='utf-8'))!=manifest:
        raise ArtifactError('Convenience manifest differs from authoritative archive')
    def snapshot(entry,label):
        path=(archive/entry['snapshot']).resolve()
        if not path.is_relative_to(archive.resolve()):raise ArtifactError('Snapshot escapes archive')
        checks.append(_check(path,entry,label));return path
    report_path=snapshot(manifest['output']['report'],'report')
    for name,entry in manifest.get('attachments',{}).items():snapshot(entry,'attachment:'+name)
    for name,entry in manifest['execution_sources']['files'].items():snapshot(entry,'source:'+name)
    if manifest.get('working_tree_patch'):snapshot(manifest['working_tree_patch'],'working_tree_patch')
    report=json.loads(report_path.read_text(encoding='utf-8'))
    # Some early successful audit reports predate a run_id field. If present,
    # it must agree. Exact report bytes are always covered by the manifest.
    if report.get('run_id',run_id)!=run_id:raise ArtifactError('Report/manifest run ID mismatch')
    if not archived:
        if not manifest_path.name.endswith('.manifest.json'):raise ArtifactError('Expected a .manifest.json convenience file')
        stem=manifest_path.name[:-len('.manifest.json')]
        checks.append(_check(manifest_path.with_name(stem+'.json'),manifest['output']['report'],'convenience:report'))
        for name,entry in manifest.get('attachments',{}).items():
            filename=stem+'.md' if name=='summary.md' else stem+'.'+name
            checks.append(_check(manifest_path.with_name(filename),entry,'convenience:'+name))
    input_checks=[]
    if check_inputs:
        for name,entry in manifest.get('input_artifacts',{}).items():
            if entry.get('status')=='available':input_checks.append(_check(Path(entry['path']),entry,'input:'+name))
            else:input_checks.append({'item':'input:'+name,'status':'recorded_unavailable','path':entry.get('path')})
    integrity=all(item['status']=='matched' for item in checks)
    inputs_ok=all(item['status']=='matched' for item in input_checks) if check_inputs else None
    stable=(manifest.get('reproduction_status')=='recorded'
            and not manifest['execution_sources'].get('changed_during_run') and not manifest.get('inputs_changed_after_loading'))
    reusable=integrity and stable and manifest.get('status')=='completed' and report.get('compatible',False) and inputs_ok is not False
    return {'run_id':run_id,'operation':manifest['operation'],'manifest_path':str(manifest_path),
            'archive_path':str(archive.resolve()),'archive_integrity':integrity,
            'analysis_status':manifest.get('status'),'reproduction_status':manifest.get('reproduction_status'),
            'inputs_checked':check_inputs,'current_inputs_match':inputs_ok,'eligible_record_for_reuse':reusable,
            'checks':checks,'input_checks':input_checks,
            'interpretation':'Hash consistency and recorded run status only; no claim of scientific validity, authorship accuracy, or trusted third-party attestation'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifests',nargs='+',type=Path)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--evidence',nargs='+',type=Path,default=[],help='Preserve small JSON/text receipts or public-source evidence')
    parser.add_argument('--output',type=Path,default=Path('outputs/research/run_verification.json'))
    args=parser.parse_args(argv);output=args.output
    if output.suffix.lower()!='.json' or any(output.resolve().is_relative_to(REPO_ROOT/folder) for folder in ('storyscope','data')):
        parser.error('Use a .json output outside original code/data directories')
    destinations={output.resolve(),output.with_name(output.stem+'.manifest.json').resolve()}
    destinations.update(output.with_name(output.stem+f'.evidence_{i}'+path.suffix.lower()).resolve()
                        for i,path in enumerate(args.evidence))
    if destinations&{p.resolve() for p in [*args.manifests,*args.evidence]}:parser.error('Output must not overwrite an input')
    inputs={f'target_manifest_{i}':p for i,p in enumerate(args.manifests)}
    for i,path in enumerate(args.evidence):
        if path.suffix.lower() not in {'.json','.txt','.md'} or not path.is_file() or path.stat().st_size>5*1024*1024:
            parser.error('Evidence must be existing JSON/text files no larger than 5 MiB each')
        inputs[f'evidence_{i}']=path
    context=start_run('verify_research_runs',{'check_inputs':args.check_inputs,'manifests':[str(p.resolve()) for p in args.manifests],
                                           'evidence':[str(p.resolve()) for p in args.evidence]},
                      invocation=['python','-m','storyscope.research.verify_run',*(sys.argv[1:] if argv is None else argv)])
    results=[];artifacts={name:fingerprint(path) for name,path in inputs.items() if path.is_file()}
    seen={path.resolve() for path in inputs.values()}
    for path in args.manifests:
        try:
            result=verify_archive(path,check_inputs=args.check_inputs)
            for item in result['checks']+result['input_checks']:
                if item.get('status')=='matched' and Path(item['path']).resolve() not in seen:
                    key=f'verified_file_{len(inputs)}';inputs[key]=Path(item['path']);seen.add(inputs[key].resolve())
                    artifacts[key]={'path':item['path'],'sha256':item['actual_sha256'],'size_bytes':item['actual_size_bytes']}
            if destinations&seen:parser.error('Output collides with a verified file')
            results.append(result)
        except (OSError,ValueError,KeyError,TypeError) as error:
            results.append({'manifest_path':str(path.resolve()),'eligible_record_for_reuse':False,'error':str(error)})
    report={'schema_version':1,'compatible':all(r['eligible_record_for_reuse'] for r in results),'run_id':context.run_id,
            'operation':'verify_research_runs','results':results,'artifacts':artifacts,
            'recorded_evidence':[{'input':f'evidence_{i}','path':str(path.resolve()),'meaning':'Preserved receipt/source bytes; not independent attestation'}
                                 for i,path in enumerate(args.evidence)]}
    attachments={f'evidence_{i}{path.suffix.lower()}':path.read_bytes() for i,path in enumerate(args.evidence)}
    baseline={'id':'verification_of_recorded_runs','status':'not_recomputed'}
    run=finish_run(context,report,output,baseline=baseline,inputs=inputs,
                   policy={'id':'archive-verification-v1','scope':'hashes, convenience copies, recorded success/stability; optional bound input hashes',
                           'historical_sources':'verify saved bytes; do not require current checkout to equal historical code'},attachments=attachments)
    for name,data in attachments.items():output.with_name(output.stem+'.'+name).write_bytes(data)
    for result in results:
        print(f"{result.get('run_id',result['manifest_path'])}: {'verified' if result['eligible_record_for_reuse'] else 'not eligible'}")
    print(f"Verification manifest: {run['manifest_path']}")
    return 0 if report['compatible'] else 2


if __name__=='__main__':raise SystemExit(main())
