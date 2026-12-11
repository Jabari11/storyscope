"""Render and inspect baseline extraction prompts offline; never call a provider."""

import argparse
import hashlib
import importlib
from pathlib import Path
import re
import sys

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, fingerprint, load_taxonomy
from storyscope.research.baseline import verify_baseline
from storyscope.research.run_manifest import start_run,finish_run


FIXTURE='Mara set the cold cup beside the window. She watched the last bus leave and decided to walk home.'
EXTRACTOR=REPO_ROOT/'storyscope/5_feature_application/apply_features.py'


def inspect_extraction(taxonomy_path):
    taxonomy=load_taxonomy(taxonomy_path)
    upstream=importlib.import_module('storyscope.5_feature_application.apply_features')
    model=upstream.Taxonomy.from_json(str(taxonomy_path))
    prompts={};features=[]
    for dimension in model.dimensions:
        if not re.fullmatch('[a-z][a-z0-9_]*',dimension.key):raise ArtifactError('Unsafe dimension key for prompt artifact')
        prompts[f'prompt_{dimension.key}.txt']=upstream.build_dimension_prompt(dimension,FIXTURE).encode('utf-8')
        for feature in dimension.features:
            definition=taxonomy.features[feature.id].definition
            labels=[str(v) for v in feature.values]
            features.append({'feature_id':feature.id,'name':feature.name,'dimension':dimension.key,'type':feature.type,
                             'allowed_labels':labels,'shown_labels':labels[:10],'omitted_labels':labels[10:],
                             'binary_literal_rule_mismatch':feature.type=='binary' and set(labels)!={'yes','no'},
                             'detection_guidance_field_transmitted':hasattr(feature,'detection_method'),
                             'has_taxonomy_detection_guidance':bool(definition['detection_method']),
                             'conditional':bool(feature.condition)})
    scalar=next(feature for dim in model.dimensions for feature in dim.features if feature.type!='multi_select')
    null_result=upstream.normalize_features({scalar.id:None},model)[scalar.id]
    # These observations are implementation-contract checks, not an assignment
    # validity verdict and not a modified/executed extraction configuration.
    summary={'dimensions':len(model.dimensions),'features':len(features),
             'literal_binary_rule_mismatches':sum(item['binary_literal_rule_mismatch'] for item in features),
             'features_with_omitted_choices':sum(bool(item['omitted_labels']) for item in features),
             'detection_guidance_fields_not_transmitted':sum(item['has_taxonomy_detection_guidance'] and not item['detection_guidance_field_transmitted'] for item in features),
             'none_normalizes_to':null_result,'story_character_limit':280000,
             'fixture_sha256':hashlib.sha256(FIXTURE.encode('utf-8')).hexdigest(),
             'provider_calls':0,'assignment_accuracy':'not_assessed'}
    return summary,features,prompts


def render_report(report):
    s=report['summary']
    lines=['# Offline baseline extraction contract','',f"Run: `{report['run_id']}`.",'',
           f"Rendered {s['dimensions']} baseline prompts for {s['features']} taxonomy features using a short synthetic fixture. "
           'No provider was instantiated or called; no feature assignments were generated.','',
           f"- {s['literal_binary_rule_mismatches']} binary definitions conflict with the literal yes/no response rule.",
           f"- {s['features_with_omitted_choices']} feature choice lists are truncated to ten visible options.",
           f"- Detection guidance is not passed as a feature field for {s['detection_guidance_fields_not_transmitted']} definitions.",
           f"- A raw null normalizes to {s['none_normalizes_to']!r}; this loses the distinction between missing output and inapplicability.",
           f"- Story text is truncated beyond {s['story_character_limit']:,} characters.",'',
           'These are reasons to preserve raw responses and audit assignments against source text. They do not prove '
           'that any particular corpus assignment is wrong, nor establish which exact configuration generated the '
           'released feature vectors. Rendered prompts and the extractor source are preserved for review.','',
           'Keep this baseline unchanged. A later experimental extraction policy can explicitly include full choices, '
           'taxonomy-specific labels, detection guidance, evidence spans, and separate missing/applicability states. '
           'Its outputs must be named and compared separately, with a manually reviewed pilot before validity claims.','']
    return '\n'.join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--taxonomy',type=Path,default=ArtifactPaths().taxonomy)
    parser.add_argument('--baseline',choices=['released','custom'],default='released')
    parser.add_argument('--output',type=Path,default=Path('outputs/research/extraction_contract.json'))
    args=parser.parse_args(argv);output=args.output
    if output.suffix.lower()!='.json' or any(output.resolve().is_relative_to(REPO_ROOT/folder) for folder in ('storyscope','data')):
        parser.error('Use a .json output outside original code/data directories')
    if output.resolve() in {args.taxonomy.resolve(),EXTRACTOR.resolve()}:parser.error('Output must not overwrite an input')
    inputs={'taxonomy':args.taxonomy,'upstream_extractor':EXTRACTOR}
    context=start_run('offline_extraction_contract',{'taxonomy':str(args.taxonomy.resolve()),'baseline':args.baseline},
                      invocation=['python','-m','storyscope.research.extraction_contract',*(sys.argv[1:] if argv is None else argv)])
    baseline={'requested':args.baseline,'status':'unavailable'};attachments={}
    try:
        baseline=verify_baseline(ArtifactPaths(taxonomy=args.taxonomy),choice=args.baseline)
        if args.baseline=='released' and baseline['status']!='matched':raise ArtifactError('Released baseline mismatch')
        artifacts={name:fingerprint(path) for name,path in inputs.items()}
        summary,features,attachments=inspect_extraction(args.taxonomy)
        report={'schema_version':1,'compatible':True,'run_id':context.run_id,'operation':'offline_extraction_contract',
                'baseline':baseline,'artifacts':artifacts,'summary':summary,'features':features,'fixture_text':FIXTURE}
        attachments['upstream_extractor.py']=EXTRACTOR.read_bytes()
        attachments['summary.md']=render_report(report).encode('utf-8')
        destinations={output.resolve(),output.with_name(output.stem+'.manifest.json').resolve(),output.with_suffix('.md').resolve()}
        destinations.update(output.with_name(output.stem+'.'+name).resolve() for name in attachments if name!='summary.md')
        if destinations&{path.resolve() for path in inputs.values()}:parser.error('Output artifacts must not overwrite inputs')
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        report={'schema_version':1,'compatible':False,'run_id':context.run_id,'operation':'offline_extraction_contract',
                'baseline':baseline,'error':str(error)};attachments={}
    run=finish_run(context,report,output,baseline=baseline,inputs=inputs,
        policy={'id':'offline-extraction-contract-v1','provider_calls':'none','prompt_builder':'unchanged upstream',
                'fixture':'synthetic demonstration; not a feature extraction or gold annotation'},attachments=attachments)
    if not report['compatible']:
        print(f"Contract audit failed: {report['error']}\nManifest: {run['manifest_path']}");return 2
    for name,data in attachments.items():
        path=output.with_suffix('.md') if name=='summary.md' else output.with_name(output.stem+'.'+name)
        path.write_bytes(data)
    print(f"Rendered {summary['dimensions']} baseline prompts offline.\nManifest: {run['manifest_path']}")
    return 0


if __name__=='__main__':raise SystemExit(main())
