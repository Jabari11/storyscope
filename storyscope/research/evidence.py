"""Append-only literary review records, independent of baseline assignments."""

import argparse
from pathlib import Path

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, load_taxonomy
from storyscope.research.manuscript import canonical, immutable, load_unit, read_json, sha, verify_vector


STATUSES = {'unreviewed', 'supported', 'ambiguous', 'unsupported', 'unverifiable_missing_context'}


def validate_review(document, unit_id, vector_path, review, taxonomy_path=ArtifactPaths().taxonomy):
    vector = verify_vector(document, unit_id, vector_path)
    binding, text = load_unit(document, unit_id)
    taxonomy = load_taxonomy(taxonomy_path)
    if review.get('binding') != binding or review.get('vector_id') != vector['vector_id']:
        raise ArtifactError('Review refers to stale text or a different assignment vector')
    if review.get('feature_id') not in taxonomy.features or review.get('status') not in STATUSES:
        raise ArtifactError('Unknown feature/review status')
    if review.get('reviewer_kind') not in {'human', 'experimental_model'} or not review.get('reviewer_id') or not review.get('reviewed_at'):
        raise ArtifactError('Record reviewer identity, kind and review date')
    if review['reviewer_kind'] == 'experimental_model' and not review.get('review_configuration'):
        raise ArtifactError('Model reviews require a separately identified configuration')
    if review['status'] != 'unreviewed' and not review.get('rationale'):
        raise ArtifactError('A literary review requires a rationale')
    if review['status'] == 'supported' and not review.get('spans'):
        raise ArtifactError('Supported assignments require evidence spans as well as a rationale')
    if review['status'] == 'unverifiable_missing_context' and not review.get('missing_context'):
        raise ArtifactError('Describe the missing context')
    for name in ('spans', 'counterevidence'):
        spans = review.get(name, [])
        if not isinstance(spans, list):
            raise ArtifactError('Evidence spans must be lists')
        for span in spans:
            start, end = span.get('start'), span.get('end')
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ArtifactError('Invalid unit-relative evidence span')
            if text[start:end] != span.get('quote'):
                raise ArtifactError('Evidence quote does not exactly match saved text')
    return {**review, 'mechanical_validation':'exact_spans_passed',
            'literary_validity_basis': review['reviewer_kind'],
            'human_reviewed': review['reviewer_kind'] == 'human' and review['status'] != 'unreviewed'}


def save_review(document, unit_id, vector_path, review, store):
    validated = validate_review(document, unit_id, vector_path, review)
    data = canonical(validated)
    path = Path(store)/'reviews'/sha(data)/'review.json'
    immutable(path, data)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('document', type=Path); p.add_argument('unit_id'); p.add_argument('vector', type=Path)
    p.add_argument('review', type=Path); p.add_argument('--store', type=Path, default=Path('outputs/research/manuscripts'))
    args = p.parse_args(argv)
    try:
        print(save_review(args.document,args.unit_id,args.vector,read_json(args.review),args.store))
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        p.error(str(error))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
