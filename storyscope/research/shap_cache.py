"""Load a recorded fixed-model SHAP cache with artifact and native-margin checks."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from storyscope.research.artifacts import ArtifactError, fingerprint
from storyscope.research.classifiers import FixedClassifier, encode_raw_vectors
from storyscope.research.explanations import check_additivity


def _snapshot(archive, entry):
    path=(archive/entry['snapshot']).resolve()
    if not path.is_relative_to(archive.resolve()):
        raise ArtifactError('Cache snapshot escapes its archive')
    if fingerprint(path)['sha256']!=entry['sha256']:
        raise ArtifactError(f'Cache snapshot hash mismatch: {path.name}')
    return path


def load_shap_cache(manifest_path, corpus, model_paths):
    """Hashes establish recorded integrity, not an independent SHAP recomputation."""
    manifest_path=Path(manifest_path).resolve()
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    run_id=manifest.get('run_id','')
    if not re.fullmatch(r'\d{8}T\d{12}Z-[0-9a-f]{12}',run_id):
        raise ArtifactError('Invalid SHAP cache run ID')
    archive=manifest_path.parent if manifest_path.name=='manifest.json' and manifest_path.parent.name==run_id else manifest_path.parent/'runs'/run_id
    archived_manifest=archive/'manifest.json'
    if json.loads(archived_manifest.read_text(encoding='utf-8'))!=manifest:
        raise ArtifactError('Convenience cache manifest differs from archived manifest')
    if (manifest.get('operation')!='fixed_classifier_shap' or manifest.get('status')!='completed'
        or manifest.get('reproduction_status')!='recorded' or manifest.get('analysis_policy',{}).get('id')!='fixed-treeshap-v1'):
        raise ArtifactError('Require a successful, stable fixed-treeshap-v1 cache')
    report_path=_snapshot(archive,manifest['output']['report'])
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if not report.get('compatible') or report.get('run_id')!=run_id:
        raise ArtifactError('Cache report/run mismatch')
    # Verify every archived attachment and execution-source snapshot, even when
    # only cohort and feature vectors are needed for the new calculation.
    attachment_paths={name:_snapshot(archive,entry) for name,entry in manifest['attachments'].items()}
    for entry in manifest['execution_sources']['files'].values():
        _snapshot(archive,entry)
    if 'cohort.parquet' not in attachment_paths or 'feature_shap.parquet' not in attachment_paths:
        raise ArtifactError('SHAP cache lacks raw cohort or full taxonomy contributions')
    saved=pd.read_parquet(attachment_paths['cohort.parquet'])
    if 'corpus_row' not in saved or saved.corpus_row.duplicated().any() or not pd.api.types.is_integer_dtype(saved.corpus_row):
        raise ArtifactError('Cache cohort requires unique original integer row positions')
    positions=saved.corpus_row.to_numpy()
    if not len(saved) or (positions<0).any() or (positions>=len(corpus.raw)).any():
        raise ArtifactError('Cache cohort positions are empty or outside current corpus')
    raw=saved.drop(columns='corpus_row').reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(raw,corpus.raw.iloc[positions].reset_index(drop=True))
    except AssertionError as error:
        raise ArtifactError('Cache raw cohort does not match the bound reference rows') from error
    if (len(raw)!=report['cohort']['selected_rows']
        or raw.source.value_counts().astype(int).to_dict()!=report['cohort']['source_rows']
        or sorted(raw.prompt_id.unique().tolist())!=report['cohort']['selected_prompt_ids']):
        raise ArtifactError('Cache row count differs from report')
    values=pd.read_parquet(attachment_paths['feature_shap.parquet'])
    keys=['prompt_id','source','model','target']
    if not set(keys+['variant','units','base_value','raw_margin','human_class_score','predicted_class'])<=set(values):
        raise ArtifactError('Cache feature table lacks required identity, unit or prediction columns')
    if values.duplicated(keys).any() or set(values.model)!=set(report['models']):
        raise ArtifactError('Cache duplicate keys or model set mismatch')
    encoded_by_variant={}
    validation={}
    for model_id,info in report['models'].items():
        if model_id not in model_paths:
            raise ArtifactError(f'Missing bound model path {model_id}')
        path=model_paths[model_id]
        if fingerprint(path)['sha256']!=info['model_artifact']['sha256']:
            raise ArtifactError(f'Current weights differ from SHAP cache: {model_id}')
        model=FixedClassifier(model_id,path,corpus.taxonomy)
        if model.variant not in encoded_by_variant:
            encoded_by_variant[model.variant]=encode_raw_vectors(raw,corpus.taxonomy,model.variant)
        encoded=encoded_by_variant[model.variant]
        digest=hashlib.sha256(encoded.values.astype('<f4',copy=False).tobytes(order='C')).hexdigest()
        if (list(model.feature_ids)!=info['feature_ids'] or list(model.columns)!=info['encoded_columns']
            or list(encoded.column_feature_ids)!=info['column_feature_ids']
            or digest!=info['encoded_matrix_sha256_little_endian_float32']
            or list(model.classes)!=info['classes'] or model.human_index!=info['human_class_index']):
            raise ArtifactError('Cache input schema, encoding hash, or class semantics mismatch')
        prediction=model.predict_encoded(encoded)
        frame=values.loc[values.model.eq(model_id)]
        if set(frame.target)!=set(info['targets']):
            raise ArtifactError('Cache target set differs from report')
        residuals=[]
        for name,target in info['targets'].items():
            part=frame.loc[frame.target.eq(name)]
            if len(part)!=len(raw) or not np.array_equal(part[['prompt_id','source']].to_numpy(),raw[['prompt_id','source']].to_numpy()):
                raise ArtifactError('Cache targets are not aligned to all recorded cohort rows')
            if model.task=='binary' and name=='human':
                margin=prediction.margins[:,0];units='binary_human_log_odds'
            elif model.task=='multiclass' and name in model.classes:
                margin=prediction.margins[:,model.classes.index(name)];units='class_logit'
            elif model.task=='multiclass' and name.startswith('human_vs_') and name[9:] in model.classes and name[9:]!='human':
                margin=prediction.margins[:,model.human_index].astype(float)-prediction.margins[:,model.classes.index(name[9:])]
                units='pairwise_human_source_log_odds'
            else:
                raise ArtifactError(f'Unsupported cache target {name}')
            v=part[list(model.feature_ids)].to_numpy(dtype=float)
            if (not np.isfinite(v).all() or not part.units.eq(units).all() or target['units']!=units
                or not part.variant.eq(model.variant).all() or not np.allclose(part.raw_margin,margin,atol=2e-6,rtol=2e-6)
                or not np.allclose(part.human_class_score,prediction.probabilities[:,model.human_index],atol=2e-6,rtol=2e-6)
                or not np.array_equal(part.predicted_class,np.array(model.classes)[prediction.predicted_indices])
                or not np.allclose(part.base_value,target['base_value'],atol=1e-7,rtol=0)):
                raise ArtifactError('Cache contributions, target units, or native predictions are inconsistent')
            check=check_additivity(v,part.base_value.to_numpy(),margin)
            residuals.append(check['max_absolute_residual'])
        validation[model_id]={'status':'passed','targets':len(info['targets']),
                              'max_native_margin_residual':max(residuals),'encoded_matrix_sha256':digest}
    bindings={'cache_manifest':manifest_path,'cache_archive_manifest':archived_manifest,
              'cache_report':report_path,'cache_cohort':attachment_paths['cohort.parquet'],
              'cache_feature_shap':attachment_paths['feature_shap.parquet']}
    return raw,positions,values,report,validation,bindings
