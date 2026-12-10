"""Fixed-model reference inference and membership-qualified evaluation CLI."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, fingerprint, load_taxonomy
from storyscope.research.baseline import PROFILE_PATH, content_hash, verify_baseline
from storyscope.research.classifiers import MODEL_IDS, FixedClassifier, default_model_paths, encode_raw_vectors
from storyscope.research.classification_metrics import evaluate_scores
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.partitions import evaluation_cohorts, reconstruct_partitions
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.run_manifest import finish_run, start_run


def verify_classifier_baseline(taxonomy_path, corpus_path, paths, choice):
    basic = default_model_paths()
    basic.update(paths)
    result = verify_baseline(ArtifactPaths(taxonomy_path, corpus_path, basic["binary_full"], basic["binary_narrative"]), choice=choice)
    if choice == "released":
        profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        for model_id,path in paths.items():
            if not model_id.startswith("multiclass_"):
                continue
            name = f"data/models/{model_id}.json"
            reference = profile["reference_files"][name]
            check = {"scope":"selected_input", "reference":name, "path":str(path.resolve()),
                     "hash_mode":reference["hash_mode"], "expected_sha256":reference["sha256"]}
            try:
                actual = content_hash(path, reference["hash_mode"])
                check.update(actual_sha256=actual, status="matched" if actual == reference["sha256"] else "mismatch")
            except OSError as error:
                check.update(status="unavailable", error=str(error))
            result["checks"].append(check)
        if any(item["status"] != "matched" for item in result["checks"]):
            result["status"] = "mismatch"
    return result


def parquet_bytes(frame):
    stream = io.BytesIO()
    frame.to_parquet(stream, index=False)
    return stream.getvalue()


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


def score_summary(raw, probabilities, human_index):
    rows = []
    for source in sorted(raw.source.unique()):
        scores = probabilities[raw.source.eq(source).to_numpy(), human_index]
        rows.append({"source":source, "n":len(scores), "mean_human_class_score":float(scores.mean()),
                     "min":float(scores.min()), "p10":float(np.quantile(scores,.1)),
                     "median":float(np.median(scores)), "p90":float(np.quantile(scores,.9)), "max":float(scores.max())})
    return rows


def evaluate_classifier(model, raw, prediction, encoded, partitions, bootstrap=None):
    cohorts = evaluation_cohorts(partitions)
    missing = encoded.diagnostics.encoded_missing_columns.to_numpy() > 0
    zero = encoded.diagnostics.nonempty_multiselect_all_zero_features.to_numpy() > 0
    for name,mask in (("encoded_missing_input",missing), ("no_encoded_missing_input",~missing),
                       ("nonempty_multiselect_zero_input",zero), ("no_nonempty_multiselect_zero_input",~zero)):
        if mask.any():
            cohorts.append((name,mask,"mixed_or_unknown"))
    if model.task == "binary":
        y = raw.source.eq("human").to_numpy(dtype=int)
    else:
        y = raw.source.map({name:i for i,name in enumerate(model.classes)}).to_numpy(dtype=int)
    results = []
    for name,mask,evidence in cohorts:
        metrics = evaluate_scores(y[mask], prediction.probabilities[mask], model.classes, model.task,
                                  raw.prompt_id.to_numpy()[mask], bootstrap=bootstrap,
                                  predicted_indices=prediction.predicted_indices[mask])
        results.append({"cohort":name, "membership_evidence":evidence, "verified_held_out":False,
                        "interpretation":"descriptive scores; candidate labels do not establish saved-model membership",
                        **metrics})
    return results


def render_report(report):
    lines = ["# Fixed StoryScope classifier inference", "", f"Run: `{report['run_id']}`.", "",
             "No verified held-out evaluation is established by this run. Full-reference results mix unknown "
             "training and evaluation membership. Candidate train/test labels reconstruct the current trainer; "
             "they do not certify how the supplied weights were fitted.", "",
             "Human-class scores are model outputs, not percentages of human authorship. Scores are not "
             "recalibrated and thresholds are not tuned. This tool reads existing raw vectors; it does not "
             "extract manuscript features.", "", "## Models and interface checks", "",
             "| Model | Encoded columns | Human index | Interface checks |", "|---|---:|---:|---|"]
    for model_id,model in report["models"].items():
        lines.append(f"| {model_id} | {model['encoded_columns']} | {model['human_class_index']} | {model['interface_validation']['status']} |")
    lines += ["", "The binary models use human=1 and native logistic margins. Six-way models use human=4; "
              "their margins are class logits and their scores use softmax. A six-way human logit is not "
              "binary human-versus-AI log-odds. Input names/order, native/sklearn probabilities, default decisions, "
              "and batch/single-row parity are checked on a deterministic sample.", "",
              "## Reconstructed partition", "",
              "| Candidate partition | Rows |", "|---|---:|"]
    for name,n in report["partition_reconstruction"]["partition_counts"].items():
        lines.append(f"| {name} | {n:,} |")
    lines += ["", "The original title-based matching and first GroupKFold split are preserved for reconstruction. "
              "Shared titles can combine distinct prompt IDs; discovery examples are included. The exported "
              "membership table keeps those facts separate from verified model membership, which remains unknown.", ""]
    if report["operation"] == "evaluate":
        lines += ["## Descriptive evaluation", "",
                  "All rows below have unverified membership. Even candidate-test metrics must not be called "
                  "verified held-out performance. Macro-F1 uses all declared classes. Average precision is human "
                  "one-versus-rest; calibration diagnostics use the observed reference case mix.", "",
                  "| Model | Cohort | Rows | Macro-F1 | Human AP | Brier | ECE |", "|---|---|---:|---:|---:|---:|---:|"]
        for model_id,model in report["models"].items():
            for result in model.get("evaluation",[]):
                if result["cohort"] not in {"all_reference","candidate_train","candidate_test"}:
                    continue
                metrics = result["metrics"]
                ap = metrics["human_one_vs_rest_average_precision"]
                lines.append(f"| {model_id} | {result['cohort']} | {result['rows']:,} | {metrics['macro_f1']:.4f} | "
                             +(f"{ap:.4f}" if ap is not None else "undefined")
                             +f" | {metrics['brier']:.4f} | {result['reliability']['expected_calibration_error']:.4f} |")
        lines += ["", "Binary Brier is human squared error; six-way Brier sums errors across all six classes, "
                  "so the two Brier columns have different conventions. JSON includes confusion matrices, class "
                  "precision/recall, reliability bins, source score distributions, and prompt-cluster intervals. "
                  "AUROC and AP currently have point estimates only. Calibration is diagnosed, never refitted.", ""]
    lines += ["## Input quality and limits", "",
              "The shipped encoder receives the raw values, including missing, unknown, partial, and n/a answers. "
              "No statistical-policy filtering, canonicalization, imputation, or humanization precedes scoring. "
              "Each exported row flags missing encoded columns and nonempty multi-select answers encoded entirely "
              "as zero. Such zeros are not confirmed feature absence. Data-quality-based evaluation cohorts remain "
              "descriptive and are not causal explanations.", "",
              "The output contains scores for all selected models, their raw margins, declared class order, "
              "input/model hashes, and the candidate-membership table. Annotated class semantics derive from "
              "the upstream training code; matching the weights' schema alone cannot prove training membership "
              "or validate different categorical encodings.", "",
              "Novels, scenes, chapters, and human/AI collaborative fiction remain outside the reference domain. "
              "Reference-corpus score distributions do not establish real-world manuscript calibration. "
              "Bootstrap intervals do not account for assignment error, repeated authors, or training-data reuse.", "",
              "Next: fixed-model SHAP using these exact encoded inputs and model hashes. Verify binary margin "
              "additivity, distinguish class logits from log-odds in six-way explanations, and aggregate expanded "
              "columns by taxonomy ID. Keep missing-input drivers distinct from narrative-choice drivers.", ""]
    return "\n".join(lines)


def main(argv=None):
    defaults = ArtifactPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("predict","evaluate"))
    parser.add_argument("--taxonomy",type=Path,default=defaults.taxonomy)
    parser.add_argument("--corpus",type=Path,default=defaults.corpus)
    parser.add_argument("--models-dir",type=Path,default=REPO_ROOT/"data/models")
    parser.add_argument("--models",nargs="+",choices=MODEL_IDS,default=list(MODEL_IDS))
    parser.add_argument("--dev-metadata",type=Path)
    parser.add_argument("--baseline",choices=("released","custom"),default="released")
    parser.add_argument("--batch-size",type=int,default=4096)
    parser.add_argument("--resamples",type=int,default=199)
    parser.add_argument("--seed",type=int,default=1729)
    parser.add_argument("--no-ci",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.resamples < 99 or len(set(args.models)) != len(args.models):
        parser.error("Require a positive batch size, >=99 resamples, and unique model IDs")
    output = args.output or Path(f"outputs/research/classifier_{args.command}.json")
    if output.suffix.lower() != ".json" or output.resolve().is_relative_to(REPO_ROOT/"storyscope") or output.resolve().is_relative_to(REPO_ROOT/"data"):
        parser.error("Use a .json output outside original code/data directories")
    paths = {key:value for key,value in default_model_paths(args.models_dir).items() if key in args.models}
    dev_path = args.dev_metadata or (REPO_ROOT/"data/stories_dev.parquet" if args.baseline == "released" else None)
    inputs = {"taxonomy":args.taxonomy,"corpus":args.corpus,**paths}
    if dev_path is not None:
        inputs["development_metadata"] = dev_path
    destinations = {output.resolve(),output.with_suffix(".md").resolve(),
                    output.with_name(output.stem+".manifest.json").resolve()}
    for name in ("predictions.parquet","membership.parquet","human_scores.parquet","metrics.csv"):
        destinations.add(output.with_name(output.stem+"."+name).resolve())
    if destinations & {value.resolve() for value in inputs.values()}:
        parser.error("Outputs must not overwrite inputs")
    configuration = {key:str(value.resolve()) if isinstance(value,Path) else value for key,value in vars(args).items()}
    configuration.update(output=str(output.resolve()),models=list(paths),development_metadata=str(dev_path.resolve()) if dev_path else None,
                         classifier_encoding="shipped multi_hot",statistical_normalization="not_used")
    use_randomness = args.command == "evaluate" and not args.no_ci
    context = start_run("classifier_"+args.command,configuration,
                        invocation=["python","-m","storyscope.research.classification",*(sys.argv[1:] if argv is None else argv)],
                        randomness_used=use_randomness,seeds={"prompt_bootstrap":args.seed} if use_randomness else {})
    baseline = {"id":None,"requested":args.baseline,"status":"unavailable"}
    attachments = {}
    try:
        baseline = verify_classifier_baseline(args.taxonomy,args.corpus,paths,args.baseline)
        if baseline["status"] != "matched" and args.baseline == "released":
            raise ArtifactError("Released baseline mismatch; custom experiments must use --baseline custom")
        artifacts = {name:fingerprint(path) for name,path in inputs.items()}
        taxonomy = load_taxonomy(args.taxonomy)
        # Validation only. No view(), statistical decoding, or row selection is used.
        corpus = ReferenceCorpus(pd.read_parquet(args.corpus),taxonomy)
        raw = corpus.raw
        dev = pd.read_parquet(dev_path) if dev_path else None
        relationships = corpus.prompt_relationships(dev)
        partitions, reconstruction = reconstruct_partitions(raw,dev.prompt_id if dev is not None else ())
        bootstrap = ClusterBootstrap(args.resamples,args.seed) if use_randomness else None
        models, scored, metric_rows = {}, [], []
        headline = raw[["prompt_id","source","story_title"]].copy()
        sample_ids = sorted(set([0,len(raw)//2,len(raw)-1]+[int(raw.index[raw.source.eq(s)][0]) for s in raw.source.unique()]))
        model_objects = {name:FixedClassifier(name,path,taxonomy) for name,path in paths.items()}
        for variant in ("full","narrative"):
            selected = {name:model for name,model in model_objects.items() if model.variant == variant}
            if not selected:
                continue
            print(f"Encoding raw vectors: {variant}",flush=True)
            encoded = encode_raw_vectors(raw,taxonomy,variant)
            matrix_hash = hashlib.sha256(encoded.values.astype("<f4",copy=False).tobytes(order="C")).hexdigest()
            for model_id,model in selected.items():
                print(f"Scoring fixed model: {model_id}",flush=True)
                validation = model.verify_interfaces(raw.iloc[sample_ids],taxonomy)
                prediction = model.predict_encoded(encoded,args.batch_size)
                table = partitions.copy()
                table["model"] = model_id
                table["task"] = model.task
                table["variant"] = variant
                table["predicted_class_index"] = prediction.predicted_indices
                table["predicted_class"] = np.array(model.classes)[prediction.predicted_indices]
                table["human_class_score"] = prediction.probabilities[:,model.human_index]
                table["human_class_index"] = model.human_index
                for j,name in enumerate(model.classes):
                    table[f"score_{name}"] = prediction.probabilities[:,j]
                for j,name in enumerate(("human",) if model.task == "binary" else model.classes):
                    table[f"margin_{name}"] = prediction.margins[:,j]
                table["margin_units"] = "binary_human_log_odds" if model.task == "binary" else "class_logits"
                for name in encoded.diagnostics:
                    table[name] = encoded.diagnostics[name].to_numpy()
                scored.append(table)
                headline[f"{model_id}_human_class_score"] = prediction.probabilities[:,model.human_index]
                description = {
                    "task":model.task,"variant":variant,"classes":list(model.classes),"human_class_index":model.human_index,
                    "feature_count":len(model.feature_ids),"encoded_columns":len(model.columns),
                    "encoded_column_names":list(model.columns),"column_feature_ids":list(encoded.column_feature_ids),
                    "encoded_matrix_sha256_little_endian_float32":matrix_hash,"encoded_matrix_shape":list(encoded.values.shape),
                    "interface_validation":validation,"source_score_distributions":score_summary(raw,prediction.probabilities,model.human_index),
                    "input_quality_totals":{name:int(encoded.diagnostics[name].sum()) for name in encoded.diagnostics},
                    "model_artifact":model.fingerprint,
                }
                if args.command == "evaluate":
                    description["evaluation"] = evaluate_classifier(model,raw,prediction,encoded,partitions,bootstrap)
                    for result in description["evaluation"]:
                        metric_rows.append({"model":model_id,"cohort":result["cohort"],"rows":result["rows"],
                                            "membership_evidence":result["membership_evidence"],"verified_held_out":False,
                                            **{key:value for key,value in result["metrics"].items() if not isinstance(value,str)},
                                            "expected_calibration_error":result["reliability"]["expected_calibration_error"]})
                models[model_id] = description
        attachments["predictions.parquet"] = parquet_bytes(pd.concat(scored,ignore_index=True))
        attachments["membership.parquet"] = parquet_bytes(partitions)
        attachments["human_scores.parquet"] = parquet_bytes(headline)
        if metric_rows:
            attachments["metrics.csv"] = csv_bytes(pd.DataFrame(metric_rows))
        report = {"schema_version":1,"compatible":True,"operation":args.command,"run_id":context.run_id,
                  "baseline":baseline,"artifacts":artifacts,"rows":len(raw),"models":models,
                  "prompt_relationships":relationships,"partition_reconstruction":reconstruction,
                  "classifier_input_policy":"raw values through the unchanged shipped multi_hot encoder; statistical normalization not used",
                  "decision_policy":{"binary_human_threshold":.5,"binary_tie_class":"AI","multiclass":"native class-logit argmax in declared upstream order; not argmax of rounded softmax scores"},
                  "calibration_fitted":False,"training_performed":False,"verified_held_out_evaluation":False}
        attachments["summary.md"] = render_report(report).encode("utf-8")
    except (ArtifactError,OSError,ValueError,KeyError,xgb.core.XGBoostError) as error:
        report = {"schema_version":1,"compatible":False,"operation":args.command,"run_id":context.run_id,
                  "baseline":baseline,"error":str(error)}
    run = finish_run(context,report,output,baseline=baseline,inputs=inputs,
                     policy={"id":"fixed-classifier-v1","encoder":"unchanged shipped multi_hot","statistical_normalization":"not_used",
                             "membership":"unknown, with explicit candidate reconstruction","threshold_tuning":"not_run",
                             "calibration_fitting":"not_run","training":"not_run","shap":"not_run","lda":"not_run"},attachments=attachments)
    if not report["compatible"]:
        print(f"Inference failed: {report['error']}\nManifest: {run['manifest_path']}")
        return 2
    for name,content in attachments.items():
        target = output.with_suffix(".md") if name == "summary.md" else output.with_name(output.stem+"."+name)
        target.write_bytes(content)
    print(f"Completed {args.command} on {len(raw):,} vectors.\nReport: {output.resolve()}\nManifest: {run['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
