"""Audit completed pilot agreement/encoding and prepare unreviewed human tasks.

No extraction or model inference. The review packet withholds assignments and
classifier results; it is not a guarantee the reviewer is blind to text origin.
"""

import argparse
from collections import Counter
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from storyscope.research.artifacts import ArtifactPaths, load_taxonomy
from storyscope.research.manuscript import canonical, load_unit, read_json
from storyscope.research.run_manifest import start_run, finish_run
from storyscope.research.statistical_normalization import decode
from storyscope.research.verify_run import verify_archive


def agreement_groups(vectors, released, taxonomy):
    """Disjoint groups over jointly eligible canonical assignments only."""
    groups = {key: [] for key in ('stable_matches_released', 'stable_differs_from_released',
                                  'stable_reference_ineligible', 'unstable', 'not_jointly_eligible')}
    for fid, feature in taxonomy.features.items():
        values = [decode(vector[fid], feature.definition) for vector in vectors.values()]
        reference = decode(released[fid], feature.definition)
        if not all(value.eligible for value in values):
            category = 'not_jointly_eligible'
        elif len({value.values for value in values}) > 1:
            category = 'unstable'
        elif not reference.eligible:
            category = 'stable_reference_ineligible'
        elif values[0].values == reference.values:
            category = 'stable_matches_released'
        else:
            category = 'stable_differs_from_released'
        groups[category].append(fid)
    return groups


def audit(study_path, output):
    study_path, output = Path(study_path).resolve(), Path(output).resolve()
    manifest_path = study_path.with_name(study_path.stem+'.manifest.json')
    if not verify_archive(manifest_path, check_inputs=True)['eligible_record_for_reuse']:
        raise ValueError('The completed study must pass archive and input verification')
    study = read_json(study_path)
    if study['complete_repeats'] != 3 or study['controller_status'] != 'completed':
        raise ValueError('This closeout audit requires all three complete pilot repeats')
    context = start_run('codex_study_quality_audit', {'study': str(study_path),
                        'review_selection_seed': 42, 'review_status': 'unreviewed'},
                        randomness_used=True, seeds={'review_controls': 42})
    manifest = read_json(manifest_path)
    taxonomy = load_taxonomy(ArtifactPaths().taxonomy)
    vectors, qualities = {}, {}
    inputs = {'study': study_path, 'study_manifest': manifest_path,
              'audit_tool': Path(__file__), 'taxonomy': ArtifactPaths().taxonomy}
    for repeat, analysis in study['analyses'].items():
        vector = Path(manifest['input_artifacts'][f'vector-{repeat}-vector.json']['path'])
        vectors[repeat] = read_json(vector.parent/'assignments.original.json')
        normalized = read_json(vector.parent/'values.baseline_normalized.json')
        inputs[repeat] = vector
        inputs[repeat+'-raw'] = vector.parent/'assignments.original.json'
        inputs[repeat+'-normalized'] = vector.parent/'values.baseline_normalized.json'
        raw_counts, normalized_counts, exceptions = Counter(), Counter(), []
        for fid, feature in taxonomy.features.items():
            raw = decode(vectors[repeat][fid], feature.definition)
            norm = decode(normalized[fid], feature.definition)
            raw_counts[raw.status] += 1; normalized_counts[norm.status] += 1
            if raw.status in {'unrecognized', 'partially_recognized', 'invalid'}:
                exceptions.append({'feature_id': fid, 'type': feature.definition['type'],
                    'raw': vectors[repeat][fid], 'raw_status': raw.status,
                    'baseline_normalized': normalized[fid], 'normalized_status': norm.status,
                    'taxonomy_values': feature.definition['values'],
                    'interpretation': 'Baseline heuristic mapping is preserved; not confirmation of literary validity.'})
        missing = {}
        for model in ('full', 'narrative'):
            path = vector.parent/f'encoded.{model}.npy'
            schema_path = vector.parent/f'encoded.{model}.schema.json'
            encoded = np.load(path, allow_pickle=False)
            schema = read_json(schema_path)
            missing[model] = sorted({fid for fid, value in zip(schema['column_feature_ids'], encoded[0])
                                     if np.isnan(value)})
            inputs[repeat+'-'+model+'-encoded'] = path
            inputs[repeat+'-'+model+'-schema'] = schema_path
        qualities[repeat] = {'raw_status_counts': dict(raw_counts),
                            'normalized_status_counts': dict(normalized_counts),
                            'raw_nonconforming_assignments': exceptions,
                            'encoded_missing_feature_ids': missing}
    released_path = Path(manifest['input_artifacts']['released_vector']['path'])
    inputs['released'] = released_path
    released = read_json(released_path)
    groups = agreement_groups(vectors, released, taxonomy)
    # Keep selection reasons in evaluation output, away from the review packet.
    influential = [row['feature_id'] for row in study['review_candidates'][:10]]
    controls = random.Random(42).sample(groups['stable_matches_released'],
                                       min(5, len(groups['stable_matches_released'])))
    nonconforming = sorted({row['feature_id'] for item in qualities.values()
                            for row in item['raw_nonconforming_assignments']})
    selected = sorted(set(influential+controls+nonconforming[:5]))
    document = Path(manifest['input_artifacts']['document']['path'])
    unit = next(iter(study['analyses'].values()))['binding']['unit_id']
    binding, text = load_unit(document, unit)
    inputs['document'] = document
    inputs['prose'] = document.parent/'original.utf8'
    packet = {'schema_version': 1, 'kind': 'review_tasks_not_completed_reviews',
        'assignment_blinded': True, 'authorship_blinding_guaranteed': False,
        'human_reviews_completed': 0, 'binding': binding, 'text': text,
        'instructions': 'Assign features from the prose and full taxonomy guidance before consulting comparison results. '
                        'Record exact unit-relative quote spans, counterevidence, rationale and uncertainty. '
                        'These task templates are not validated review records.',
        'tasks': [{'task_id': f'review-{i+1:02d}', 'feature_id': fid,
                   'definition': taxonomy.features[fid].definition,
                   'response': {'proposed_assignment': None, 'status': 'unreviewed',
                                'spans': [], 'counterevidence': [], 'rationale': '',
                                'missing_context': '', 'reviewer_id': '', 'reviewer_kind': 'human',
                                'reviewed_at': None}}
                  for i, fid in enumerate(selected)]}
    report = {'schema_version': 1, 'compatible': True, 'run_id': context.run_id,
              'operation': context.operation, 'study_run_id': study['run_id'],
              'groups': groups, 'group_counts': {key: len(value) for key, value in groups.items()},
              'quality_by_repeat': qualities, 'review_task_count': len(selected),
              'review_selection': {'influential': influential, 'agreement_controls': controls,
                                   'raw_nonconforming': nonconforming[:5]},
              'human_reviews_completed': 0,
              'caveats': ['One story; three repeated assignments are not independent corpus observations.',
                          'Stable differences are not known errors. Fuzzy label mapping is not literary validation.',
                          'Review selection is diagnostic, not a representative accuracy sample.']}
    lines = ['# Codex extraction quality closeout', '',
             'All 30 dimensions completed; the study archive and inputs passed verification.', '',
             '## Three-run canonical assignment groups', '']
    lines += [f'- {key}: {len(value)} / 304.' for key, value in groups.items()]
    lines += ['', 'Only recognized/normalized canonical labels count as jointly eligible. '
              'Not-applicable and unrecognized cases remain separate.', '', '## Response quality', '',
              '| Run | Raw unrecognized | Normalized unrecognized | Encoded missing features (Full) |',
              '|---|---:|---:|---|']
    for repeat, item in qualities.items():
        lines.append(f"| {repeat} | {item['raw_status_counts'].get('unrecognized', 0)} | "
                     f"{item['normalized_status_counts'].get('unrecognized', 0)} | "
                     f"{', '.join(item['encoded_missing_feature_ids']['full']) or 'none'} |")
    lines += ['', 'Many raw exceptions are shortened labels accepted heuristically by the shipped '
              'normalizer. Preserve this baseline behavior, but do not conflate such repairs with '
              'strictly recognized extraction output. A residual unrecognized single-valued answer '
              'is encoded as missing by the original encoder.', '',
              f"Prepared {len(selected)} assignment-blinded review tasks with complete prose, full taxonomy "
              'guidance and evidence fields. Assignments, selection reasons and classifier outputs are '
              'withheld from that packet. The reviewer may still know the story origin. No human '
              'review has been completed.', '',
              'Next: adjudicate these tasks, obtain a documented human control, and compare full-story '
              'versus excerpt assignments under a separately identified experimental configuration. '
              'Do not silently repair the released prompts or reuse these descriptive figures as '
              'manuscript accuracy estimates.', '']
    attachments = {'summary.md': '\n'.join(lines).encode('utf-8'),
                   'review-tasks.json': canonical(packet), 'audit-tool.py': Path(__file__).read_bytes()}
    result = finish_run(context, report, output, baseline={'id': 'unchanged released models and encoding'},
        inputs=inputs, policy={'id': 'codex-quality-closeout-v1', 'external_calls': 0,
                              'assignment_validity': 'unreviewed'}, attachments=attachments)
    for name, data in attachments.items():
        path = output.with_suffix('.md') if name == 'summary.md' else output.with_name(output.stem+'.'+name)
        path.write_bytes(data)
    return report, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report, result = audit(args.study, args.output)
    print(report['group_counts'])
    print(result['manifest_path'])


if __name__ == '__main__':
    main()
