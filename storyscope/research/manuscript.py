"""Offline, immutable UTF-8 manuscript versions and explicitly bounded units."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, fingerprint, load_taxonomy


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+'\n').encode('utf-8')


def read_json(path):
    return json.loads(Path(path).read_bytes().decode('utf-8'))


def immutable(path, data):
    """Idempotent writes; edits require a new content-addressed record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ArtifactError(f'Refusing to overwrite immutable artifact: {path}')


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', value):
        raise ArtifactError('IDs must be 1–96 simple letters, digits, dots, underscores or hyphens')
    device=value.split('.')[0].upper()
    if value.endswith('.') or device in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}:
        raise ArtifactError('IDs cannot be Windows device names or end in a dot')
    return value


def ingest(path, store, document_id, units=None):
    path, store = Path(path), Path(store)
    if path.suffix.lower() not in {'.txt', '.md'}:
        raise ArtifactError('Only UTF-8 .txt and .md inputs are supported')
    raw = path.read_bytes()
    # Decode bytes directly: no newline conversion, stripping or Unicode normalization.
    text = raw.decode('utf-8', errors='strict')
    safe_id(document_id)
    version = sha(raw)
    specs = units if units is not None else [dict(unit_id='document', start=0, end=len(text),
                                                  kind='unspecified', completeness='unknown')]
    if not isinstance(specs, list) or not specs:
        raise ArtifactError('Supply a nonempty list of explicit units')
    seen, saved = set(), []
    for spec in specs:
        uid = safe_id(spec['unit_id'])
        start, end = spec['start'], spec['end']
        if uid in seen or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ArtifactError('Duplicate unit ID or invalid half-open Python character offsets')
        seen.add(uid)
        if spec.get('kind') not in {'story', 'novel', 'chapter', 'scene', 'excerpt', 'unspecified'}:
            raise ArtifactError('Unknown unit kind')
        if spec.get('completeness') not in {'complete', 'incomplete', 'unknown'}:
            raise ArtifactError('Declare narrative completeness separately from length')
        piece = text[start:end]
        saved.append({**spec, 'text_sha256': sha(piece.encode('utf-8')),
                      'character_count': len(piece), 'word_count_whitespace': len(piece.split()),
                      'document_byte_start': len(text[:start].encode('utf-8')),
                      'document_byte_end': len(text[:end].encode('utf-8'))})
    record = dict(schema_version=1, document_id=document_id, version_sha256=version,
                  original_bytes_sha256=version, original_size_bytes=len(raw), encoding='utf-8',
                  newline_policy='preserve', offset_convention='half-open Python Unicode code points',
                  units=saved)
    # Segmentation/completeness edits are new immutable views of the same bytes.
    record['unit_manifest_sha256'] = sha(canonical(saved))
    # Full hashes remain in records; abbreviated directory names stay usable on
    # Windows. Immutable content checks reject even a prefix-hash collision.
    folder = store/'documents'/document_id/version[:16]/record['unit_manifest_sha256'][:16]
    immutable(folder/'original.utf8', raw)
    immutable(folder/'document.json', canonical(record))
    return folder/'document.json'


def load_unit(document, unit_id):
    document = Path(document)
    record = read_json(document)
    if sha(canonical(record['units'])) != record['unit_manifest_sha256']:
        raise ArtifactError('Saved unit manifest hash mismatch')
    raw = (document.parent/'original.utf8').read_bytes()
    if sha(raw) != record['version_sha256'] or sha(raw) != record['original_bytes_sha256']:
        raise ArtifactError('Saved document bytes do not match their version')
    text = raw.decode('utf-8')
    matches = [u for u in record['units'] if u['unit_id'] == unit_id]
    if len(matches) != 1:
        raise ArtifactError('Unknown or duplicated unit ID')
    unit = matches[0]
    piece = text[unit['start']:unit['end']]
    if sha(piece.encode('utf-8')) != unit['text_sha256']:
        raise ArtifactError('Saved unit boundaries/text hash mismatch')
    binding = {key: record[key] for key in ('document_id', 'version_sha256')}
    binding.update({key: unit[key] for key in ('unit_id', 'text_sha256', 'kind', 'completeness', 'start', 'end')})
    return binding, piece


def assessability(taxonomy):
    """Conservative research annotations, not a validated taxonomy amendment.

    Even a locally observable cue does not establish the story's dominant mode.
    Unreviewed features default to context-dependent rather than assumed local.
    """
    local = {'STY_CPX_003'}
    whole = {'PLT_THM_004'}
    result = {}
    for fid, feature in taxonomy.features.items():
        question = feature.definition['question'].casefold()
        scope = 'context_dependent'
        reason = 'Conservative default; individual scope review required'
        if fid in local:
            scope, reason = 'locally_assessable', 'Sentence-fragment evidence can be assessed locally; aggregation still depends on sampling'
        if fid in whole or any(phrase in question for phrase in ('resolution', 'ending', 'overall plot', 'entire story', 'by the end')):
            scope, reason = 'whole_work_dependent', 'Theme, closure or whole-narrative judgment may require the complete work'
        result[fid] = dict(scope=scope, rationale=reason, review_status='provisional_not_manually_validated')
    return result


def attach_vector(document, unit_id, vector, store, *, origin, configuration, source_text_sha256,
                  taxonomy_path=ArtifactPaths().taxonomy, representation='extractor_raw', extraction_responses=None):
    """Keep assignments and all transformations independent; require all 304 keys."""
    from importlib import import_module
    from storyscope.research.statistical_normalization import decode
    from storyscope.research.classifiers import encode_raw_vectors
    import numpy as np
    import pandas as pd
    binding, text = load_unit(document, unit_id)
    if source_text_sha256 != binding['text_sha256']:
        raise ArtifactError('Vector belongs to different text; re-extraction/review required')
    if not origin or not isinstance(configuration, dict) or not configuration:
        raise ArtifactError('Vector origin and extraction configuration are required')
    taxonomy = load_taxonomy(taxonomy_path)
    if not isinstance(vector, dict) or set(vector) != set(taxonomy.features):
        raise ArtifactError('A complete vector must contain exactly the 304 taxonomy IDs')
    if representation not in {'extractor_raw', 'released_normalized'}:
        raise ArtifactError('Explicitly identify raw extraction versus released normalized values')
    for fid, value in vector.items():
        multi = taxonomy.features[fid].definition['type'] == 'multi_select'
        if type(value) not in (str, int, float, list, type(None)):
            raise ArtifactError(f'Invalid raw value shape: {fid}')
        if isinstance(value, list) and (not multi or any(type(v) not in (str, int, float) for v in value)):
            raise ArtifactError(f'Invalid multi-select shape: {fid}')
    original = import_module('storyscope.5_feature_application.apply_features')
    original_taxonomy = original.Taxonomy.from_json(str(taxonomy_path))
    normalized = original.normalize_features(vector, original_taxonomy) if representation == 'extractor_raw' else dict(vector)
    # Exactly the original pipeline's parquet representation, kept separately.
    classifier_values = {fid: '|'.join(map(str, v)) if isinstance(v, list) else v for fid, v in normalized.items()}
    strict = {fid: asdict(decode(vector[fid], f.definition)) for fid, f in taxonomy.features.items()}
    record = dict(schema_version=1, binding=binding, origin=origin, configuration=configuration,
                  representation=representation, taxonomy=fingerprint(taxonomy_path),
                  upstream_normalizer=fingerprint(Path(original.__file__)),
                  attachment_implementation=fingerprint(Path(__file__)),
                  raw_response_hashes={safe_id(dim):sha(raw) for dim,raw in (extraction_responses or {}).items()},
                  raw_response_availability='preserved' if extraction_responses else 'not_supplied',
                  assignment_validity='unreviewed', fixture=origin == 'fixture',
                  original_extraction_truncated=len(text)>280000,
                  original_extractor_limit=dict(character_limit=280000, original_characters=len(text),
                     transmitted_story_characters=min(len(text),280000),discarded_characters=max(0,len(text)-280000)))
    identity = sha(canonical({'record': record, 'vector': vector}))
    folder = Path(store)/'vectors'/identity
    immutable(folder/'assignments.original.json', canonical(vector))
    immutable(folder/'values.baseline_normalized.json', canonical(normalized))
    immutable(folder/'values.classifier.json', canonical(classifier_values))
    immutable(folder/'annotations.statistical.json', canonical(strict))
    immutable(folder/'annotations.scope.json', canonical(assessability(taxonomy)))
    for dimension,raw in (extraction_responses or {}).items():
        immutable(folder/f'response.{safe_id(dimension)}.raw',raw)
    attachments = {}
    for variant in ('full', 'narrative'):
        encoded = encode_raw_vectors(pd.DataFrame([classifier_values]), taxonomy, variant)
        import io
        stream = io.BytesIO(); np.save(stream, encoded.values, allow_pickle=False)
        immutable(folder/f'encoded.{variant}.npy', stream.getvalue())
        immutable(folder/f'encoded.{variant}.schema.json', canonical(dict(columns=encoded.columns,
                  feature_ids=encoded.feature_ids, column_feature_ids=encoded.column_feature_ids,
                  diagnostics=encoded.diagnostics.to_dict(orient='records'))))
    for file in sorted(folder.iterdir()):
        if file.name == 'vector.json':
            continue
        attachments[file.name] = {'sha256': sha(file.read_bytes()), 'size_bytes': file.stat().st_size}
    record.update(vector_id=identity, attachments=attachments)
    immutable(folder/'vector.json', canonical(record))
    return folder/'vector.json'


def verify_vector(document, unit_id, path):
    record = read_json(path)
    binding, _ = load_unit(document, unit_id)
    if binding != record['binding']:
        raise ArtifactError('Vector/document binding mismatch')
    for name, expected in record['attachments'].items():
        if Path(name).name != name:
            raise ArtifactError('Unsafe vector attachment path')
        data = (Path(path).parent/name).read_bytes()
        if sha(data) != expected['sha256'] or len(data) != expected['size_bytes']:
            raise ArtifactError('Vector attachment integrity failure')
    descriptor = {key:value for key,value in record.items() if key not in {'vector_id','attachments'}}
    raw = read_json(Path(path).parent/'assignments.original.json')
    if sha(canonical({'record':descriptor,'vector':raw})) != record['vector_id']:
        raise ArtifactError('Vector record identity mismatch')
    return record


def analyze_vector(document, unit_id, vector_path, taxonomy_path=ArtifactPaths().taxonomy):
    """Reuse fixed inference and native exact SHAP; no fit and no score optimization."""
    import pandas as pd
    from storyscope.research.baseline import verify_baseline
    from storyscope.research.classifiers import FixedClassifier, encode_raw_vectors
    from storyscope.research.explanations import explain_encoded, aggregate_columns
    record = verify_vector(document, unit_id, vector_path)
    taxonomy = load_taxonomy(taxonomy_path)
    if fingerprint(taxonomy_path)['sha256'] != record['taxonomy']['sha256']:
        raise ArtifactError('Vector taxonomy changed')
    baseline = verify_baseline(ArtifactPaths(taxonomy=Path(taxonomy_path)), choice='released')
    if baseline['status'] != 'matched':
        raise ArtifactError('Released baseline mismatch')
    raw = pd.DataFrame([read_json(Path(vector_path).parent/'values.classifier.json')])
    models = {}
    for variant in ('full', 'narrative'):
        model = FixedClassifier('binary_'+variant, REPO_ROOT/f'data/models/binary_{variant}.json', taxonomy)
        encoded = encode_raw_vectors(raw, taxonomy, variant)
        explanation = explain_encoded(model, encoded)
        signed, _ = aggregate_columns(explanation.values[:, 0], encoded)
        models[variant] = dict(model=model.fingerprint,
            human_class_score=float(explanation.prediction.probabilities[0, 1]),
            shap_units='binary_human_log_odds', shap_base=float(explanation.base_values[0, 0]),
            margin=float(explanation.prediction.margins[0, 0]), additivity=explanation.validation,
            contributions={fid: float(signed[0, j]) for j, fid in enumerate(encoded.feature_ids)})
    return dict(schema_version=1, compatible=True, baseline=baseline, binding=record['binding'], vector_id=record['vector_id'],
                fixture=record['fixture'], assignment_validity='unreviewed', models=models,
                original_extraction_truncated=record['original_extraction_truncated'],
                original_extractor_limit=record['original_extractor_limit'],
                caveats=['Class scores are not percentages of authorship.',
                         'Scenes, chapters, novels and collaborative fiction are outside the reference short-story domain.',
                         'Encoding validity and exact quotations do not establish literary assignment accuracy.'])


def render_analysis(report):
    lines=['# Offline narrative analysis','',f"Vector: `{report['vector_id']}`.", '',
           f"Fixture: {report['fixture']}. Assignment review: {report['assignment_validity']}.", '',
           f"Unit: {report['binding']['kind']}; narrative completeness: {report['binding']['completeness']}.", '',
           f"Original extractor truncation: {report['original_extraction_truncated']}; "
           f"{report['original_extractor_limit']['discarded_characters']:,} characters beyond its 280,000-character limit.", '',
           'Human-class scores describe fixed-model behavior, not authorship percentages.', '']
    for variant,result in report['models'].items():
        lines += [f"## {variant.title()} model",'',f"Human-class score: {result['human_class_score']:.4f}.", '',
                  'Largest signed drivers (human-versus-AI log-odds; relative to the SHAP base):','']
        for fid,value in sorted(result['contributions'].items(),key=lambda item:abs(item[1]),reverse=True)[:10]:
            lines.append(f'- {fid}: {value:+.4f}')
        lines.append('')
    lines += report['caveats']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('ingest'); p.add_argument('text', type=Path); p.add_argument('--document-id', required=True)
    p.add_argument('--units', type=Path); p.add_argument('--store', type=Path, default=Path('outputs/research/manuscripts'))
    p = commands.add_parser('attach'); p.add_argument('document', type=Path); p.add_argument('unit_id'); p.add_argument('vector', type=Path)
    p.add_argument('--origin', required=True); p.add_argument('--configuration', type=Path, required=True)
    p.add_argument('--source-text-sha256', required=True); p.add_argument('--representation', choices=['extractor_raw','released_normalized'], default='extractor_raw')
    p.add_argument('--store', type=Path, default=Path('outputs/research/manuscripts'))
    p = commands.add_parser('analyze'); p.add_argument('document', type=Path); p.add_argument('unit_id'); p.add_argument('vector', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'ingest':
            print(ingest(args.text, args.store, args.document_id, read_json(args.units) if args.units else None))
        elif args.command == 'attach':
            print(attach_vector(args.document,args.unit_id,read_json(args.vector),args.store,origin=args.origin,
                  configuration=read_json(args.configuration),source_text_sha256=args.source_text_sha256, representation=args.representation))
        else:
            from storyscope.research.run_manifest import start_run,finish_run
            inputs={'document':args.document,'prose':args.document.parent/'original.utf8','vector':args.vector}
            inputs.update(taxonomy=ArtifactPaths().taxonomy,full_model=ArtifactPaths().full_model,
                          narrative_model=ArtifactPaths().narrative_model)
            inputs.update({name:args.vector.parent/name for name in read_json(args.vector)['attachments']})
            destinations={args.output.resolve(),args.output.with_suffix('.md').resolve(),
                          args.output.with_name(args.output.stem+'.manifest.json').resolve()}
            if args.output.suffix.lower()!='.json' or destinations & {path.resolve() for path in inputs.values()} or any(
                target.is_relative_to(REPO_ROOT/folder) for target in destinations for folder in ('storyscope','data')):
                raise ArtifactError('Use a .json report outside code/data and input artifact paths')
            context=start_run('offline_manuscript_analysis',{'document':str(args.document.resolve()),'unit_id':args.unit_id,
                                                           'vector':str(args.vector.resolve())})
            report = analyze_vector(args.document, args.unit_id, args.vector)
            report['run_id']=context.run_id
            summary=render_analysis(report).encode('utf-8')
            finish_run(context,report,args.output,baseline=report['baseline'],inputs=inputs,
                       policy={'id':'offline-manuscript-fixed-model-v1','provider_calls':0},attachments={'summary.md':summary})
            args.output.with_suffix('.md').write_bytes(summary);print(args.output)
    except (ArtifactError, OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
