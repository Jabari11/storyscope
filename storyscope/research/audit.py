"""Offline slice 1 audit. Run with ``python -m storyscope.research.audit``."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import xgboost as xgb

from storyscope import __version__
from storyscope.research.artifacts import (
    ArtifactBundle, ArtifactError, ArtifactPaths, SOURCES, fingerprint, load_artifacts,
)
from storyscope.research.normalization import STATUSES, normalize_assignment
from storyscope.research.baseline import verify_baseline
from storyscope.research.io import write_json as write_report
from storyscope.research.run_manifest import finish_run, start_run


def audit_bundle(bundle: ArtifactBundle, *, expected_features: int = 304,
                 expected_dimensions: int = 10) -> dict:
    """Census every raw cell through its distinct values; no sampling or scoring."""
    taxonomy = bundle.taxonomy
    if len(taxonomy.features) != expected_features or len(taxonomy.dimensions) != expected_dimensions:
        raise ArtifactError(
            f"Research profile expects {expected_features} features in {expected_dimensions} dimensions; "
            f"found {len(taxonomy.features)} in {len(taxonomy.dimensions)}")
    total_statuses = Counter({status: 0 for status in STATUSES})
    total_issues = Counter()
    feature_reports = {}
    for fid, feature in taxonomy.features.items():
        statuses = Counter({status: 0 for status in STATUSES})
        issues = Counter()
        catalog = []
        # The corpus has ~19M cells but only ~30K distinct (feature, raw value)
        # pairs. This preserves a full census without a huge long-form table.
        for raw, count in bundle.raw_vectors[fid].value_counts(dropna=False, sort=False).items():
            assignment = normalize_assignment(raw, feature.definition)
            count = int(count)
            statuses[assignment.status] += count
            for issue in assignment.issues:
                issues[issue] += count
            catalog.append({**assignment.to_dict(), "count": count})
        # Stable ordering independent of encounter order in the corpus.
        catalog.sort(key=lambda item: json.dumps(item["raw"], ensure_ascii=False, sort_keys=True))
        total_statuses.update(statuses)
        total_issues.update(issues)
        feature_reports[fid] = {
            "dimension": feature.dimension,
            "aspect": feature.aspect,
            "definition": feature.definition,
            "status_counts": dict(statuses),
            "issue_counts": dict(sorted(issues.items())),
            "value_catalog": catalog,
        }
    cell_count = len(bundle.raw_vectors) * len(taxonomy.features)
    if sum(total_statuses.values()) != cell_count:
        raise ArtifactError("Internal census error: feature status counts do not cover all cells")

    models = {}
    for variant, model in bundle.models.items():
        models[variant] = {
            "artifact": f"binary_{variant}",
            "objective": "binary:logistic",
            "feature_count": len(model.feature_ids),
            "encoded_column_count": len(model.encoded_columns),
            "schema_compatible": True,
            "feature_ids": list(model.feature_ids),
            "encoded_columns": list(model.encoded_columns),
            "column_feature_ids": list(model.column_feature_ids),
        }
    code_root = Path(__file__).resolve().parents[1]
    code_paths = {
        "encoder": code_root / "utils/feature_encoder.py",
        "normalization": Path(__file__).with_name("normalization.py"),
        "loader": Path(__file__).with_name("artifacts.py"),
        "audit": Path(__file__),
        "baseline": Path(__file__).with_name("baseline.py"),
        "run_manifest": Path(__file__).with_name("run_manifest.py"),
        "output_io": Path(__file__).with_name("io.py"),
    }
    warnings = []
    for status in ("normalized", "missing", "not_applicable", "unrecognized",
                   "partially_recognized", "invalid"):
        if total_statuses[status]:
            warnings.append({"code": status, "cell_count": total_statuses[status]})
    source_counts = {source: int(bundle.raw_vectors["source"].eq(source).sum()) for source in SOURCES}
    absent_sources = [source for source, count in source_counts.items() if not count]
    if absent_sources:
        warnings.append({"code": "absent_sources", "sources": absent_sources})
    binary_labels = [fid for fid, feature in taxonomy.features.items()
                     if feature.definition["type"] == "binary"
                     and set(map(str, feature.definition["values"])) != {"yes", "no"}]
    if binary_labels:
        warnings.append({"code": "binary_labels_not_literal_yes_no", "feature_ids": binary_labels})
    return {
        "schema_version": 1,
        "compatible": True,
        "artifacts": bundle.fingerprints,
        "provenance": {
            "storyscope_version": __version__,
            "python_version": platform.python_version(),
            "dependencies": {name: version(name) for name in ("numpy", "pandas", "pyarrow", "xgboost")},
            "code": {name: fingerprint(path) for name, path in code_paths.items()},
            "encoding_mode": "multi_hot",
            "declared_class_labels": {"0": "AI", "1": "human"},
            "class_label_source": "storyscope.utils.feature_encoder.make_binary_target; "
                                  "labels are not independently stored in the booster",
        },
        "normalization_policy": {
            "version": 1,
            "matcher": "storyscope.utils.feature_encoder._best_match",
            "raw_values": "retained unchanged in the corpus and each value_catalog entry",
            "multi_select": "canonical selections deduplicated and ordered by taxonomy",
            "unknown_values": "retained explicitly, including partially recognized selections",
            "not_applicable": "observed n/a marker; applicability has not been verified",
            "assignment_validity": "not assessed; this audit has no supporting story text",
            "encoding": "model schemas checked using the shipped encoder; no predictions made",
            "legacy_edge_cases": [
                "The shipped encoder guesses the first allowed value for blank scalar strings; "
                "this audit marks them invalid.",
                "The shipped encoder can encode unrecognized multi-select values as all zeros; "
                "this audit records unrecognized selections explicitly.",
            ],
        },
        "taxonomy": {
            "feature_count": len(taxonomy.features),
            "dimension_count": len(taxonomy.dimensions),
            "metadata": taxonomy.document["taxonomy_metadata"],
            "dimensions": [{"key": key, "name": data.get("dimension_name", key),
                            "description": data.get("dimension_description", ""),
                            "feature_count": sum(f.dimension == key for f in taxonomy.features.values())}
                           for key, data in taxonomy.dimensions.items()],
        },
        "corpus": {
            "row_count": len(bundle.raw_vectors),
            "column_count": len(bundle.raw_vectors.columns),
            "feature_cell_count": cell_count,
            "prompt_count": int(bundle.raw_vectors["prompt_id"].nunique()),
            "row_identity": ["prompt_id", "source"],
            "source_counts": source_counts,
            "status_counts": dict(total_statuses),
            "issue_counts": dict(sorted(total_issues.items())),
            "training_membership": "unknown; corpus contains no train/validation/test split column",
        },
        "models": models,
        "features": feature_reports,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    defaults = ArtifactPaths()
    parser = argparse.ArgumentParser(description="Audit local StoryScope research artifacts; no network calls")
    parser.add_argument("--taxonomy", type=Path, default=defaults.taxonomy)
    parser.add_argument("--corpus", type=Path, default=defaults.corpus)
    parser.add_argument("--full-model", type=Path, default=defaults.full_model)
    parser.add_argument("--narrative-model", type=Path, default=defaults.narrative_model)
    parser.add_argument("--output", type=Path, default=Path("outputs/research/artifact_audit.json"))
    parser.add_argument("--baseline", choices=("released", "custom"), default="released",
                        help="released: verify pinned upstream identity; custom: explicitly separate inputs/code")
    parser.add_argument("--expected-features", type=int, default=304)
    parser.add_argument("--expected-dimensions", type=int, default=10)
    args = parser.parse_args(argv)
    paths = ArtifactPaths(args.taxonomy, args.corpus, args.full_model, args.narrative_model)
    protected = {Path(path).resolve() for path in vars(paths).values()}
    code_root = Path(__file__).resolve().parents[1]
    outputs = (args.output.resolve(), args.output.with_name(f"{args.output.stem}.manifest.json").resolve())
    if any(path in protected or path.is_relative_to(code_root)
           or path.is_relative_to(code_root.parent / "data")
           or path == code_root.parent / "requirements.txt" for path in outputs):
        parser.error("--output must not overwrite an input artifact or audit/encoder source")
    if args.expected_features < 1 or args.expected_dimensions < 1:
        parser.error("expected feature and dimension counts must be positive")
    inputs = {"taxonomy": args.taxonomy, "corpus": args.corpus,
              "binary_full": args.full_model, "binary_narrative": args.narrative_model}
    configuration = {
        "inputs": {name: str(path.resolve()) for name, path in inputs.items()},
        "output": str(args.output.resolve()), "baseline": args.baseline,
        "expected_features": args.expected_features, "expected_dimensions": args.expected_dimensions,
        "encoding_mode": "multi_hot", "normalization_policy_version": 1,
    }
    context = start_run("artifact_audit", configuration,
                        invocation=["python", "-m", "storyscope.research.audit", *(sys.argv[1:] if argv is None else argv)])
    baseline = {"id": None, "requested": args.baseline, "status": "unavailable"}
    try:
        baseline = verify_baseline(paths, choice=args.baseline)
        if baseline["status"] == "mismatch":
            failures = sorted({check["reference"] for check in baseline["checks"] if check["status"] != "matched"})
            raise ArtifactError("Released baseline mismatch: " + ", ".join(failures)
                                + ". Use --baseline custom for a separate experiment.")
        bundle = load_artifacts(paths)
        report = audit_bundle(bundle, expected_features=args.expected_features,
                              expected_dimensions=args.expected_dimensions)
    except (ArtifactError, OSError, ValueError, xgb.core.XGBoostError) as error:
        report = {"schema_version": 1, "compatible": False, "error": str(error)}
    report.update(run_id=context.run_id, baseline=baseline)
    run = finish_run(context, report, args.output, baseline=baseline, inputs=inputs, policy={
        "id": "artifact-audit-v1", "normalization": report.get("normalization_policy"),
        "inference": "not_run", "evaluation": "not_run", "assignment_accuracy": "not_assessed",
        "projection": "not_run", "extraction": "not_run",
    })
    if not report["compatible"]:
        print(f"Artifact audit failed: {report['error']}\nReport: {args.output.resolve()}\nManifest: {run['manifest_path']}")
        return 2
    print(f"Compatible: {report['taxonomy']['feature_count']} features, "
          f"{report['taxonomy']['dimension_count']} dimensions, {report['corpus']['row_count']:,} vectors")
    for variant, model in report["models"].items():
        print(f"  {variant}: {model['feature_count']} features -> {model['encoded_column_count']} encoded columns")
    print("Cell statuses: " + ", ".join(f"{key}={value:,}" for key, value in report["corpus"]["status_counts"].items()))
    print(f"Report: {args.output.resolve()}")
    print(f"Baseline: {baseline['id']} ({baseline['status']})\nManifest: {run['manifest_path']}")
    if run["manifest"]["reproduction_status"] != "recorded":
        print("Run warning: inputs or execution sources changed during this run; inspect the manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
