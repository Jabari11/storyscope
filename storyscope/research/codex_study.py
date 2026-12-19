"""Offline evaluation of completed dimensions and independent Codex pilot runs.

This module never invokes a provider. Partial runs are reported without
inventing missing assignments or attempting classifier inference.
"""

import argparse
from itertools import combinations
from pathlib import Path

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, Taxonomy, load_taxonomy
from storyscope.research.codex_continue import validate
from storyscope.research.extraction import attach_completed_run, collect_vector, _load_cached
from storyscope.research.extraction_comparison import compare_assignments, compare_analyses
from storyscope.research.manuscript import (
    analyze_vector, attach_vector, canonical, immutable, load_unit, read_json,
)
from storyscope.research.run_manifest import start_run, finish_run


def score_ranges(analyses):
    """Descriptive ranges, never confidence intervals for a one-story pilot."""
    return {
        model: {
            'minimum': min(a['models'][model]['human_class_score'] for a in analyses.values()),
            'maximum': max(a['models'][model]['human_class_score'] for a in analyses.values()),
            'range': max(a['models'][model]['human_class_score'] for a in analyses.values())
                     - min(a['models'][model]['human_class_score'] for a in analyses.values()),
            'complete_repeats': len(analyses),
        }
        for model in ('full', 'narrative')
    } if analyses else {}


def render(report):
    lines = ['# Codex public-reference extraction study', '',
             f"Status: {report['controller_status']}. {report['completed_dimensions']}/30 dimensions; "
             f"{report['complete_repeats']}/3 complete independent repeats.", '',
             'One public, known AI-generated short story, 2,144 whitespace words. '
             'Released assignments are comparators, not manually reviewed gold labels.', '',
             '## Assignment agreement', '',
             '| Run | Features | Eligible comparisons | Agreement with released assignments |',
             '|---|---:|---:|---:|']
    for repeat, item in report['repeats'].items():
        comparison = item['against_released']
        agreement = comparison['canonical_agreement']
        lines.append(f"| {repeat} | {comparison['feature_count']} | {comparison['eligible_features']} | "
                     f"{agreement:.1%} |" if agreement is not None else
                     f"| {repeat} | {comparison['feature_count']} | 0 | unavailable |")
    lines += ['', 'Eligibility and raw/normalized status counts are retained in JSON. '
              'Agreement excludes missing, not-applicable and unrecognized assignments; '
              'it does not measure literary accuracy.']
    if report['analyses']:
        lines += ['', '## Fixed-classifier results', '',
                  'Human-class scores are model outputs, not percentages of human authorship.', '',
                  '| Vector | Full human-class score | Narrative human-class score |',
                  '|---|---:|---:|']
        for name, analysis in {'released': report['released_analysis'], **report['analyses']}.items():
            lines.append(f"| {name} | {analysis['models']['full']['human_class_score']:.6g} | "
                         f"{analysis['models']['narrative']['human_class_score']:.6g} |")
        for model, item in report['score_ranges'].items():
            lines += ['', f"{model.capitalize()} score range across complete repeats: {item['range']:.6g} "
                      f"({item['minimum']:.6g}–{item['maximum']:.6g})."]
        lines += ['', '### Changes from the released vector', '',
                  '| Run / model | Score difference | Margin difference | SHAP L1 difference |',
                  '|---|---:|---:|---:|']
        for repeat, item in report['downstream_against_released'].items():
            for model, values in item['models'].items():
                lines.append(f"| {repeat} / {model} | {values['human_class_score_difference']:+.6g} | "
                             f"{values['margin_difference']:+.4f} | {values['shap_l1_difference']:.4f} |")
        lines += ['', 'A saturated class score can conceal substantial assignment and explanation changes. '
                  'Margins and SHAP differences are in human-class log-odds. '
                  'A positive margin difference moves toward the human class.']
        if report['pairwise']:
            lines += ['', '## Repeat stability', '',
                      '| Pair | Eligible feature agreement | Full score difference | Narrative score difference |',
                      '|---|---:|---:|---:|']
            for pair, item in report['pairwise'].items():
                a, models = item['assignments'], item['downstream']['models']
                agreement = f"{a['canonical_agreement']:.1%}" if a['canonical_agreement'] is not None else 'unavailable'
                lines.append(f"| {pair} | {agreement} ({a['eligible_features']}/304) | "
                             f"{models['full']['human_class_score_difference']:+.6g} | "
                             f"{models['narrative']['human_class_score_difference']:+.6g} |")
            lines += ['', 'Differences are right run minus left run. Full per-feature SHAP differences, '
                      'L1 distances and additivity checks are saved in JSON. SHAP units are human-class '
                      'log-odds, not probability points.']
    else:
        lines += ['', 'No complete vector is available. Classifier and SHAP comparisons require all ten dimensions.']
    if report.get('review_candidates'):
        lines += ['', '## Evidence review candidates', '',
                  'Disputed assignments ranked by maximum absolute SHAP change from the released vector. '
                  'This prioritizes influential disagreements; it does not identify which assignment is correct.', '',
                  '| Feature | Name | Maximum absolute SHAP change |', '|---|---|---:|']
        for row in report['review_candidates'][:10]:
            lines.append(f"| {row['feature_id']} | {row['name']} | {row['maximum_absolute_shap_change']:.4f} |")
    lines += ['', '## Interpretation and next review', '',
              'This is an extraction-path and repeatability pilot on one story. It cannot establish '
              'human/AI classification accuracy, cross-provider agreement, or validity for manuscripts '
              'and scenes. Repeated agreement can still reflect a shared assignment error. '
              'No manual literary reviews have been performed.', '',
              'Next: inspect disputed assignments against quoted prose, add ordinary human controls and '
              'a second public AI story, then run separately identified provider and granularity experiments. '
              'No private manuscript or other provider was included in this run.', '',
              f"CLI invocations including preserved earlier attempts: {report['total_cli_invocations']}. "
              'API-key billed calls: 0; no paid-credit fallback. Token totals, when reported, are retained '
              'per dimension and are not a dollar charge or a quota attribution.', '']
    return '\n'.join(lines)


def study(continuation, output):
    continuation, output = Path(continuation).resolve(), Path(output).resolve()
    policy, protocol, plan = validate(continuation)
    base = Path(policy['base'])
    evaluation = read_json(base/'evaluation.json')
    document, unit = Path(evaluation['document']), plan['binding']['unit_id']
    context = start_run('codex_reference_repeat_study', {'continuation': str(continuation),
                        'scope': 'offline single-story extraction agreement and fixed-model variation'})
    ledger = read_json(continuation/'ledger.json')
    taxonomy = load_taxonomy(ArtifactPaths().taxonomy)
    released = read_json(evaluation['released_vector'])
    # Freeze the mutable controller ledger before evaluating a potentially active run.
    snapshots = output.parent/'study-snapshots'/context.run_id
    immutable(snapshots/'ledger.json', canonical(ledger))
    inputs = {'ledger_snapshot': snapshots/'ledger.json', 'policy': continuation/'policy.json',
              'protocol': base/'protocol.json', 'plan': base/'plan.json',
              'document': document, 'released_vector': Path(evaluation['released_vector']),
              'taxonomy': ArtifactPaths().taxonomy,
              'full_model': ArtifactPaths().full_model, 'narrative_model': ArtifactPaths().narrative_model}
    attachments = {'ledger.json': canonical(ledger), 'policy.json': canonical(policy),
                   'protocol.json': canonical(protocol), 'plan.json': canonical(plan),
                   'released-vector.json': canonical(released)}
    # Retain exact input prose, unit definitions and native execution receipts,
    # including the original startup attempts counted in the total budget.
    for prefix, folder in [('document', document.parent), ('continuation', continuation),
                           ('base', base), ('initial', base.with_name('codex-plus-pilot-20261219')),
                           ('second', base.with_name('codex-plus-pilot-20261219-r2'))]:
        if not folder.is_dir():
            continue
        paths = sorted(p for p in folder.rglob('*') if p.is_file()
                       and p.name not in {'run.lock', 'ledger.json'}
                       and 'extractions' not in p.relative_to(folder).parts)
        for index, path in enumerate(paths):
            name = f'{prefix}-{index:04d}{path.suffix}'
            # Raw ongoing attempts may still be growing. Snapshot their bytes
            # and bind verification to that immutable snapshot, not the writer.
            data = path.read_bytes()
            immutable(snapshots/name, data)
            inputs[name] = snapshots/name
            attachments[name] = data
    repeats, vectors, analyses, against_released = {}, {}, {}, {}
    store = output.parent/'codex-study-vectors'
    for repeat in sorted({job['repeat'] for job in protocol['schedule']}):
        selected = {key.split('/', 1)[1]: entry for key, entry in ledger['entries'].items()
                    if key.startswith(repeat+'/') and entry['status'] == 'succeeded'}
        if not selected:
            continue
        assignments, usage = {}, {}
        for dimension, entry in selected.items():
            cache = base/'extractions/cache'/entry['cache_key']
            _load_cached(cache, entry['cache_key'])
            assignments.update(read_json(cache/'assignments.parsed.json'))
            usage[dimension] = read_json(cache/'response.metadata.json').get('token_usage_observed')
            for path in sorted(cache.iterdir()):
                if path.is_file():
                    name = f"cache-{repeat}-{dimension}-{path.name}"
                    inputs[name] = path
                    attachments[name] = path.read_bytes()
        subset = Taxonomy(taxonomy.document, taxonomy.dimensions,
                          {fid: taxonomy.features[fid] for fid in assignments})
        repeats[repeat] = {'dimensions': len(selected), 'token_usage_observed': usage,
                          'against_released': compare_assignments(
                              {fid: released[fid] for fid in assignments}, assignments, subset)}
        if len(selected) != len(plan['requests']):
            continue
        repeat_ledger = {'plan_id': plan['plan_id'], 'repeat': repeat,
                         'entries': {dim: {'status': 'succeeded', 'cache_key': e['cache_key']}
                                     for dim, e in selected.items()}}
        path = snapshots/(repeat+'.ledger.json')
        immutable(path, canonical(repeat_ledger)); inputs[repeat] = path
        vectors[repeat] = collect_vector(plan, path, base/'extractions')
        attached = attach_completed_run(document, unit, plan, path, base/'extractions', store)
        analyses[repeat] = analyze_vector(document, unit, attached)
        for item in sorted(attached.parent.iterdir()):
            inputs[f'vector-{repeat}-{item.name}'] = item
            attachments[f'vector-{repeat}-{item.name}'] = item.read_bytes()
    released_analysis = None
    if analyses:
        binding, _ = load_unit(document, unit)
        attached = attach_vector(document, unit, released, store, origin='released_reference',
                    configuration={'comparator': 'released StoryScope feature row',
                                   'public_reference': evaluation['sample_id']},
                    source_text_sha256=binding['text_sha256'], representation='released_normalized')
        released_analysis = analyze_vector(document, unit, attached)
        for item in sorted(attached.parent.iterdir()):
            inputs['vector-released-'+item.name] = item
            attachments['vector-released-'+item.name] = item.read_bytes()
        against_released = {name: compare_analyses(released_analysis, a) for name, a in analyses.items()}
    pairwise = {left+' / '+right: {'assignments': compare_assignments(vectors[left], vectors[right], taxonomy),
                                 'downstream': compare_analyses(analyses[left], analyses[right])}
                for left, right in combinations(vectors, 2)}
    disputed = {row['feature_id'] for item in repeats.values()
                for row in item['against_released']['features']
                if row['eligible'] and row['canonical_equal'] is False}
    candidates = []
    for fid in disputed:
        changes = {repeat: {model: item['contribution_differences'].get(fid, 0.)
                            for model, item in comparison['models'].items()}
                   for repeat, comparison in against_released.items()}
        if changes:
            candidates.append({'feature_id': fid, 'name': taxonomy.features[fid].definition['name'],
                'released_assignment': released[fid],
                'repeat_assignments': {repeat: vector[fid] for repeat, vector in vectors.items()},
                'shap_differences_from_released': changes,
                'maximum_absolute_shap_change': max(abs(v) for models in changes.values() for v in models.values())})
    candidates.sort(key=lambda row: (-row['maximum_absolute_shap_change'], row['feature_id']))
    report = {'schema_version': 1, 'compatible': True, 'operation': context.operation,
              'run_id': context.run_id, 'controller_status': ledger['status'],
              'completed_dimensions': sum(r['dimensions'] for r in repeats.values()),
              'complete_repeats': len(analyses), 'independent_texts': 1,
              'total_cli_invocations': policy['prior_cli_invocations']+ledger['new_invocations'],
              'api_key_billed_calls': 0, 'paid_credit_fallback_used': False,
              'manual_literary_reviews_performed': 0, 'repeats': repeats,
              'released_analysis': released_analysis, 'analyses': analyses,
              'score_ranges': score_ranges(analyses), 'downstream_against_released': against_released,
              'pairwise': pairwise, 'review_candidates': candidates, 'assignment_validity': 'unreviewed',
              'interpretation': 'One-story descriptive pilot. Agreement is not accuracy; scores are not authorship percentages.'}
    attachments['summary.md'] = render(report).encode('utf-8')
    result = finish_run(context, report, output,
        baseline=next(iter(analyses.values()))['baseline'] if analyses else {'id': 'released', 'status': 'no complete inference'},
        inputs=inputs, policy={'id': 'codex-reference-repeat-study-v1',
                              'provider_calls': 0, 'partial_vectors_scored': False,
                              'multiple_comparison_significance_claims': False}, attachments=attachments)
    for name, data in attachments.items():
        destination = output.with_suffix('.md') if name == 'summary.md' else output.with_name(output.stem+'.'+name)
        destination.write_bytes(data)
    return report, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('continuation', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report, result = study(args.continuation, args.output)
        print(f"{report['complete_repeats']} complete repeats; {report['completed_dimensions']} dimensions")
        print(result['manifest_path'])
        return 0
    except (ArtifactError, OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
