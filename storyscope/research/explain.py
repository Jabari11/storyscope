"""Explain supplied fixed classifiers on a recorded reference-vector cohort."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, SOURCES, fingerprint, load_taxonomy
from storyscope.research.classification import csv_bytes, parquet_bytes, verify_classifier_baseline
from storyscope.research.classifiers import MODEL_IDS, FixedClassifier, default_model_paths, encode_raw_vectors
from storyscope.research.explanations import (
    aggregate_columns, assignment_diagnostics, check_additivity, explain_encoded, global_importance, top_drivers,
)
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.run_manifest import finish_run, start_run
from storyscope.research.statistics import parse_filters


ATTACHMENTS = ("cohort.parquet", "encoded_inputs.parquet", "assignments.parquet", "feature_map.csv",
               "encoded_shap.parquet", "feature_shap.parquet", "top_drivers.parquet", "global_importance.csv")


def json_records(frame):
    """DataFrame nullable summary cells become JSON null, never NaN."""
    return frame.astype(object).where(pd.notna(frame),None).to_dict("records")


def select_cohort(corpus, *, sources=None, prompt_ids=None, filters=None, max_prompts=100, seed=1729):
    """Filter rows, then uniformly sample eligible prompt IDs without replacement.

    Retain every eligible row of each selected prompt, including incomplete
    groups. No score/outcome matching, title filter, or feature imputation.
    """
    if max_prompts < 0 or seed < 0:
        raise ValueError("max_prompts and seed must be nonnegative")
    mask = corpus.select(filters) if filters else np.ones(len(corpus.raw),dtype=bool)
    if sources is not None:
        if not sources or not set(sources) <= set(SOURCES):
            raise ArtifactError("Cohort sources must be known and nonempty")
        mask &= corpus.raw.source.isin(sources).to_numpy()
    if prompt_ids is not None:
        if not prompt_ids or not set(prompt_ids) <= set(corpus.raw.prompt_id):
            raise ArtifactError("Explicit prompt IDs must exist in the input corpus")
        mask &= corpus.raw.prompt_id.isin(prompt_ids).to_numpy()
    eligible = np.sort(corpus.raw.loc[mask,"prompt_id"].unique())
    if not len(eligible):
        raise ArtifactError("Empty explanation cohort after filtering")
    sampled = max_prompts > 0 and len(eligible) > max_prompts
    selected = np.sort(np.random.default_rng(seed).choice(eligible,size=max_prompts,replace=False)) if sampled else eligible
    positions = np.flatnonzero(mask & corpus.raw.prompt_id.isin(selected).to_numpy())
    raw = corpus.raw.iloc[positions].reset_index(drop=True)
    description = {"eligible_rows":int(mask.sum()),"eligible_prompt_groups":len(eligible),
                   "selected_rows":len(raw),"selected_prompt_groups":len(selected),
                   "selected_prompt_ids":[int(value) for value in selected],"sampled":sampled,
                   "sampling":"uniform eligible prompt IDs without replacement; keep all eligible rows; original row order",
                   "max_prompts":max_prompts,"seed":seed if sampled else None,
                   "filters":filters or [],"sources":list(sources) if sources is not None else list(SOURCES),
                   "explicit_prompt_ids":list(prompt_ids) if prompt_ids is not None else None,
                   "source_rows":raw.source.value_counts().astype(int).to_dict(),
                   "weighting":"each selected story once; pooled results follow selected case mix",
                   "membership":"unknown; cohort is descriptive, not a verified held-out population"}
    return raw,positions,description


def render_report(report):
    c = report["cohort"]
    lines = ["# Fixed-model TreeSHAP explanations","",f"Run: `{report['run_id']}`.","",
             f"Explained {c['selected_rows']:,} stories from {c['selected_prompt_groups']:,} prompt groups. "
             f"Eligible population: {c['eligible_rows']:,} stories / {c['eligible_prompt_groups']:,} groups.","",
             "Exact TreeSHAP uses the unchanged encoded inputs and fixed weights. The saved tree covers supply "
             "path-dependent expectations; the selected cohort is not fitted as a SHAP background. "
             "All class margins are checked for additivity. No retraining, LLM calls, calibration fitting, or LDA.","",
             "Model training membership remains unknown. SHAP explains these model outputs; it does not "
             "establish literary quality, assignment accuracy, causation, or manuscript authorship percentages.","",
             "## Units and direction","",
             "Binary contributions add to human-versus-pooled-AI log-odds. Six-way class contributions add "
             "to class logits; a positive human-logit contribution alone need not raise human probability. "
             "Human-minus-source contributions add to pairwise human/source log-odds. None is an additive "
             "percentage-point probability change. The SHAP base is not the selected cohort's mean score.","",
             "## Additivity checks","",
             "| Model | Stories | Outputs checked | Max absolute margin residual |","|---|---:|---:|---:|"]
    for name,m in report["models"].items():
        lines.append(f"| {name} | {c['selected_rows']:,} | {len(m['native_output_classes'])} | {m['native_additivity']['max_absolute_residual']:.8g} |")
    lines += ["","## Global importance on this cohort","",
              "Taxonomy importance is mean(abs(sum of signed encoded-column contributions)) per story. "
              "Absolute encoded-column mass is exported separately; within-feature cancellation makes it a "
              "different measurement. Grouped sums are not recomputed coalition SHAP values. "
              "Pooled and source-specific rankings are separate. These point summaries have no sampling intervals.","",
              "| Model | Human-target feature | Mean absolute contribution | Units |","|---|---|---:|---|"]
    for name,m in report["models"].items():
        target = m["targets"]["human"]
        for row in target["top_global_features"][:5]:
            lines.append(f"| {name} | {row['feature_id']} - {row['name']} | {row['mean_abs_contribution']:.4f} | {target['units']} |")
    lines += ["","## Local examples","",
              "Examples use the first selected human and first selected AI row in corpus order. They are "
              "illustrations, not selected for unusual scores. Full signed vectors and ranked drivers for "
              "every selected row/target are in the Parquet exports.","",
              "| Model | Prompt/source | Target | Feature | Contribution | Input status | Review flag |",
              "|---|---|---|---|---:|---|---|"]
    for row in report["local_examples"]:
        lines.append(f"| {row['model']} | {row['prompt_id']}/{row['source']} | {row['target']} | {row['feature_id']} | "
                     f"{row['contribution']:+.4f} | {row['statistical_status']} | {row['input_review_flag']} |")
    lines += ["","## Input review and limits","",
              "Assignment status uses strict statistical decoding only as an annotation after model encoding. "
              "Missing, n/a, unrecognized, partial, and encoding-disagreement inputs stay in the explanations. "
              "A review flag is not proof of an extraction error. Contributions on flagged cells describe the "
              "whole feature encoding; they do not isolate the causal effect of missingness or unfamiliar wording. "
              "Zero/unselected multi-hot columns can contribute, and absent selections are not automatically "
              "literary evidence. Raw assignments, statuses, and encoded inputs are preserved.","",
              "Correlated features can share attribution. Rankings depend on model, output, dependence policy, "
              "and cohort. Pooled results retain the selected source mixture; no weighting "
              "or p-value makes these effects causal or validates novels, chapters, scenes, or collaborative fiction.",""]
    return "\n".join(lines)


def main(argv=None):
    defaults = ArtifactPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxonomy",type=Path,default=defaults.taxonomy)
    parser.add_argument("--corpus",type=Path,default=defaults.corpus)
    parser.add_argument("--models-dir",type=Path,default=REPO_ROOT/"data/models")
    parser.add_argument("--models",nargs="+",choices=MODEL_IDS,default=list(MODEL_IDS))
    parser.add_argument("--baseline",choices=("released","custom"),default="released")
    parser.add_argument("--sources",nargs="+",choices=SOURCES)
    parser.add_argument("--prompt-ids",nargs="+",type=int)
    parser.add_argument("--where",action="append",default=[])
    parser.add_argument("--filters",type=Path)
    parser.add_argument("--max-prompts",type=int,default=100,help="0 selects every eligible prompt; default 100")
    parser.add_argument("--seed",type=int,default=1729)
    parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--top-k",type=int,default=10)
    parser.add_argument("--all-classes",action="store_true",help="Also export five AI class-logit explanations")
    parser.add_argument("--no-contrasts",action="store_true",help="Omit six-way human/source log-odds exports")
    parser.add_argument("--output",type=Path,default=Path("outputs/research/classifier_shap.json"))
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.top_k < 1 or args.max_prompts < 0 or args.seed < 0 or len(set(args.models)) != len(args.models):
        parser.error("Require positive batch size/top-k, nonnegative seed/max-prompts, and unique model IDs")
    output = args.output
    if output.suffix.lower() != ".json" or any(output.resolve().is_relative_to(REPO_ROOT/folder) for folder in ("storyscope","data")):
        parser.error("Use a .json output outside original code/data directories")
    paths = {name:path for name,path in default_model_paths(args.models_dir).items() if name in args.models}
    inputs = {"taxonomy":args.taxonomy,"corpus":args.corpus,**paths}
    if args.filters:
        inputs["filters"] = args.filters
    destinations = {output.resolve(),output.with_suffix(".md").resolve(),output.with_name(output.stem+".manifest.json").resolve()}
    destinations.update(output.with_name(output.stem+"."+name).resolve() for name in ATTACHMENTS)
    if destinations & {path.resolve() for path in inputs.values()}:
        parser.error("Outputs must not overwrite inputs")
    configuration = {key:str(value.resolve()) if isinstance(value,Path) else value for key,value in vars(args).items()}
    context = start_run("fixed_classifier_shap",configuration,
                        invocation=["python","-m","storyscope.research.explain",*(sys.argv[1:] if argv is None else argv)],
                        randomness_used=False)
    baseline = {"requested":args.baseline,"status":"unavailable"}
    attachments = {}
    try:
        baseline = verify_classifier_baseline(args.taxonomy,args.corpus,paths,args.baseline)
        if args.baseline == "released" and baseline["status"] != "matched":
            raise ArtifactError("Released baseline mismatch; custom experiments require --baseline custom")
        artifacts = {name:fingerprint(path) for name,path in inputs.items()}
        taxonomy = load_taxonomy(args.taxonomy)
        corpus = ReferenceCorpus(pd.read_parquet(args.corpus),taxonomy)
        filters = parse_filters(args.where,args.filters)
        raw,positions,cohort = select_cohort(corpus,sources=args.sources,prompt_ids=args.prompt_ids,
                                           filters=filters,max_prompts=args.max_prompts,seed=args.seed)
        context.randomness = {"used":cohort["sampled"],"seeds":{"cohort_sampling":args.seed} if cohort["sampled"] else {}}
        saved_cohort = raw.copy()
        saved_cohort.insert(0,"corpus_row",positions)
        attachments["cohort.parquet"] = parquet_bytes(saved_cohort)
        feature_frames,encoded_frames,driver_frames,global_frames,assignment_frames,input_frames,maps = [],[],[],[],[],[],[]
        models,examples = {},[]
        for variant in ("full","narrative"):
            selected = [name for name in paths if name.endswith("_"+variant)]
            if not selected:
                continue
            print(f"Encoding/annotating {len(raw):,} raw vectors: {variant}",flush=True)
            encoded = encode_raw_vectors(raw,taxonomy,variant)
            matrix_hash = hashlib.sha256(encoded.values.astype("<f4",copy=False).tobytes(order="C")).hexdigest()
            assignments = assignment_diagnostics(raw,taxonomy,encoded)
            assignment_frames.append(assignments.assign(variant=variant))
            input_frame = pd.DataFrame(encoded.values,columns=encoded.columns)
            input_frame.insert(0,"source",raw.source.to_numpy()); input_frame.insert(0,"prompt_id",raw.prompt_id.to_numpy())
            input_frames.append(input_frame.assign(variant=variant))
            for column,fid in zip(encoded.columns,encoded.column_feature_ids):
                feature = taxonomy.features[fid]
                maps.append({"variant":variant,"column":column,"feature_id":fid,"name":feature.definition["name"],
                             "dimension":feature.dimension,"response_type":feature.definition["type"]})
            for model_id in selected:
                print(f"Exact fixed-model TreeSHAP: {model_id}",flush=True)
                model = FixedClassifier(model_id,paths[model_id],taxonomy)
                explanation = explain_encoded(model,encoded,args.batch_size)
                targets = {}
                for target in explanation.targets(model,all_classes=args.all_classes,contrasts=not args.no_contrasts):
                    grouped,mass = aggregate_columns(target.values,encoded)
                    check = check_additivity(grouped,target.base_values,target.margins)
                    metadata = raw[["prompt_id","source","story_title"]].copy()
                    metadata["model"] = model_id; metadata["variant"] = variant
                    metadata["target"] = target.name; metadata["units"] = target.units
                    metadata["human_class_score"] = explanation.prediction.probabilities[:,model.human_index]
                    metadata["predicted_class"] = np.array(model.classes)[explanation.prediction.predicted_indices]
                    metadata["base_value"] = target.base_values; metadata["raw_margin"] = target.margins
                    metadata["reconstructed_margin"] = target.base_values+grouped.sum(axis=1)
                    metadata["additivity_residual"] = metadata.reconstructed_margin-metadata.raw_margin
                    feature_frames.append(pd.concat([metadata,pd.DataFrame(grouped,columns=encoded.feature_ids)],axis=1))
                    encoded_frames.append(pd.concat([metadata,pd.DataFrame(target.values,columns=encoded.columns)],axis=1))
                    importance = global_importance(grouped,mass,raw,encoded,taxonomy,assignments)
                    importance = importance.assign(model=model_id,target=target.name,units=target.units)
                    global_frames.append(importance)
                    drivers = top_drivers(grouped,raw,encoded,taxonomy,assignments,args.top_k)
                    drivers = drivers.assign(model=model_id,variant=variant,target=target.name,units=target.units,
                                             positive_means=target.positive_means)
                    driver_frames.append(drivers)
                    targets[target.name] = {"units":target.units,"positive_means":target.positive_means,
                                            "base_value":float(target.base_values[0]),"taxonomy_additivity":check,
                                            "top_global_features":json_records(importance.loc[importance.cohort.eq("all_selected")].head(10))}
                    if target.name == "human":
                        for mask in (raw.source.eq("human"),raw.source.ne("human")):
                            if not mask.any():
                                continue
                            row = raw.loc[mask].iloc[0]
                            example = drivers.loc[drivers.prompt_id.eq(row.prompt_id)&drivers.source.eq(row.source)].head(3)
                            examples.extend(json_records(example))
                models[model_id] = {"classes":list(model.classes),"human_class_index":model.human_index,
                                    "native_output_classes":list(explanation.classes),"model_artifact":model.fingerprint,
                                    "encoded_columns":list(encoded.columns),"column_feature_ids":list(encoded.column_feature_ids),
                                    "feature_ids":list(encoded.feature_ids),"encoded_matrix_shape":list(encoded.values.shape),
                                    "encoded_matrix_sha256_little_endian_float32":matrix_hash,
                                    "native_additivity":explanation.validation,"targets":targets,
                                    "input_quality_totals":{name:int(encoded.diagnostics[name].sum()) for name in encoded.diagnostics}}
        for name,frames in (("feature_shap.parquet",feature_frames),("encoded_shap.parquet",encoded_frames),
                            ("top_drivers.parquet",driver_frames),("assignments.parquet",assignment_frames),
                            ("encoded_inputs.parquet",input_frames)):
            attachments[name] = parquet_bytes(pd.concat(frames,ignore_index=True))
        attachments["global_importance.csv"] = csv_bytes(pd.concat(global_frames,ignore_index=True))
        attachments["feature_map.csv"] = csv_bytes(pd.DataFrame(maps))
        report = {"schema_version":1,"compatible":True,"operation":"fixed_classifier_shap","run_id":context.run_id,
                  "baseline":baseline,"artifacts":artifacts,"cohort":cohort,"models":models,"local_examples":examples,
                  "method":{"algorithm":"exact native XGBoost TreeSHAP","approx_contribs":False,
                            "feature_perturbation":"tree_path_dependent","background":"saved tree cover statistics; no external background sample",
                            "output":"raw margins; pairwise contrasts are class-logit differences",
                            "taxonomy_aggregation":"signed sum of encoded-column SHAP; not coalition-recomputed SHAP",
                            "global_importance":"row mean absolute taxonomy sum; absolute encoded-column mass separately",
                            "global_intervals":"not computed; point summaries only","assignment_annotations":"strict statistical decoding; never changes model inputs"},
                  "training_performed":False,"calibration_fitted":False,"verified_held_out_evaluation":False}
        # Fail within the recorded operation if a future summary introduces an
        # unsupported scalar or non-finite value, before archive serialization.
        json.dumps(report,allow_nan=False)
        attachments["summary.md"] = render_report(report).encode("utf-8")
    except (ArtifactError,OSError,ValueError,KeyError,TypeError,xgb.core.XGBoostError) as error:
        attachments = {}
        report = {"schema_version":1,"compatible":False,"operation":"fixed_classifier_shap","run_id":context.run_id,
                  "baseline":baseline,"error":str(error)}
    run = finish_run(context,report,output,baseline=baseline,inputs=inputs,
                     policy={"id":"fixed-treeshap-v1","encoder":"unchanged shipped multi_hot",
                             "statistical_normalization":"annotation/filtering only; not model input",
                             "weights":"fixed supplied artifacts","training":"not_run","lda":"not_run",
                             "shap":"exact tree_path_dependent raw margins; all native outputs checked",
                             "membership":"unknown","cohort":"explicit filters then uniform eligible prompt sample"},attachments=attachments)
    if not report["compatible"]:
        print(f"Explanation failed: {report['error']}\nManifest: {run['manifest_path']}")
        return 2
    for name,content in attachments.items():
        target = output.with_suffix(".md") if name == "summary.md" else output.with_name(output.stem+"."+name)
        target.write_bytes(content)
    print(f"Explained {len(raw):,} vectors with {len(models)} fixed models.\nReport: {output.resolve()}\nManifest: {run['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
