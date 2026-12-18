"""Offline pairwise assignment agreement and downstream score/SHAP variation."""

import argparse
from collections import Counter
from pathlib import Path

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, load_taxonomy
from storyscope.research.manuscript import canonical, immutable, read_json
from storyscope.research.statistical_normalization import decode, numeric_value


def compare_assignments(left, right, taxonomy):
    if set(left)!=set(taxonomy.features) or set(right)!=set(taxonomy.features):
        raise ArtifactError('Agreement requires complete vectors with explicit missing values')
    rows=[]
    for fid,feature in taxonomy.features.items():
        definition=feature.definition
        a,b=decode(left[fid],definition),decode(right[fid],definition)
        row=dict(feature_id=fid,type=definition['type'],left_status=a.status,right_status=b.status,
                 left_values=a.values,right_values=b.values,eligible=a.eligible and b.eligible,
                 raw_equal=canonical(left[fid])==canonical(right[fid]),canonical_equal=None)
        if row['eligible']:
            row['canonical_equal']=a.values==b.values
            if definition['type']=='multi_select':
                s,t=set(a.values),set(b.values)
                row.update(jaccard=len(s&t)/len(s|t) if s|t else 1., additions=sorted(t-s),removals=sorted(s-t))
            elif definition['type']=='ordinal':
                allowed=list(map(str,definition['values']))
                row['ordered_step_difference']=allowed.index(b.values[0])-allowed.index(a.values[0])
            elif definition['type']=='scale':
                row['scale_difference']=numeric_value(b.values[0])-numeric_value(a.values[0])
        rows.append(row)
    eligible=[row for row in rows if row['eligible']]
    return dict(features=rows,feature_count=len(rows),eligible_features=len(eligible),
                canonical_agreement=sum(row['canonical_equal'] for row in eligible)/len(eligible) if eligible else None,
                left_status_counts=dict(Counter(row['left_status'] for row in rows)),
                right_status_counts=dict(Counter(row['right_status'] for row in rows)),
                interpretation='Agreement is not accuracy. Released vectors are comparator assignments, not gold labels.')


def compare_analyses(left, right):
    # Repeated/provider comparisons require identical text and declared scope.
    # Excerpt/full-story comparisons belong in separately labeled granularity results.
    if left['binding']!=right['binding']:
        raise ArtifactError('Repeated/provider comparison needs identical text/scope; separate granularity analysis required')
    result={}
    for model in ('full','narrative'):
        a,b=left['models'][model],right['models'][model]
        if a['model']['sha256']!=b['model']['sha256'] or a['shap_units']!=b['shap_units']:
            raise ArtifactError('Models or SHAP units differ')
        if set(a['contributions'])!=set(b['contributions']):
            raise ArtifactError('SHAP feature mappings differ')
        delta={fid:b['contributions'][fid]-value for fid,value in a['contributions'].items()}
        result[model]=dict(human_class_score_difference=b['human_class_score']-a['human_class_score'],
                           margin_difference=b['margin']-a['margin'],shap_units=a['shap_units'],
                           contribution_differences=delta,shap_l1_difference=sum(abs(d) for d in delta.values()),
                           largest_absolute_feature_difference=max(map(abs,delta.values())))
    return dict(models=result,fixture=left.get('fixture',False) or right.get('fixture',False))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('left',type=Path);p.add_argument('right',type=Path);p.add_argument('--analyses',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    try:
        left,right=read_json(args.left),read_json(args.right)
        result=compare_analyses(left,right) if args.analyses else compare_assignments(left,right,load_taxonomy(ArtifactPaths().taxonomy))
        immutable(args.output,canonical(result));print(args.output)
    except (ArtifactError,OSError,ValueError,KeyError,TypeError) as error:
        p.error(str(error))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
