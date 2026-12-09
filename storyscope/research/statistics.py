"""Phase 1B CLI: quality, compare, matched, emotion-study, and lengths-dev."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys

import pandas as pd

from storyscope.research.artifacts import ArtifactError, ArtifactPaths, REPO_ROOT, SOURCES, fingerprint
from storyscope.research.baseline import verify_baseline
from storyscope.research.comparisons import compare_feature
from storyscope.research.emotion_study import investigate_emotion, render_emotion_report
from storyscope.research.inference import ClusterBootstrap, apply_fdr
from storyscope.research.quality import quality_report
from storyscope.research.reference import ReferenceCorpus, development_lengths
from storyscope.research.run_manifest import finish_run, start_run


def parse_filters(where, path=None):
    grouped = {}
    for text in where:
        if "=" not in text:
            raise ValueError("--where must be FEATURE=VALUE")
        fid,value = text.split("=",1)
        grouped.setdefault(fid,[]).append(value)
    result = [{"feature":fid,"op":"in","values":values} for fid,values in grouped.items()]
    if path:
        extra = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(extra,list) or not all(isinstance(item,dict) for item in extra):
            raise ValueError("Filter JSON must be an array of condition objects")
        result.extend(extra)
    return result


def rankings(rows):
    families = {}
    for row in rows:
        if "discrimination" not in row:
            continue
        effect = row["discrimination"]
        key = (row["design"],row["source"],effect["metric"])
        families.setdefault(key,[]).append(row)
    result = []
    for key,group in sorted(families.items()):
        for rank,row in enumerate(sorted(group,key=lambda x:(-x["discrimination"]["estimate"],x["feature"])),1):
            result.append({"feature":row["feature"],"source":row["source"],"design":row["design"],
                           "metric":key[2],"rank":rank,"estimate":row["discrimination"]["estimate"],
                           "ci_low":row["discrimination"]["ci"]["low"],"ci_high":row["discrimination"]["ci"]["high"],
                           "omnibus_q":row["omnibus"].get("q")})
    return result


def csv_bytes(rows):
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def concise_summary(report):
    lines = [f"# Reference corpus: {report['operation']}","",f"Run: `{report['run_id']}`.",
             f"Policy: `{report['normalization_policy']}`; {report['resamples']} prompt-cluster resamples; seed {report['seed']}.",""]
    analysis = report["analysis"]
    if report["operation"] == "quality":
        domains = analysis.get("thematic_domains",{})
        lines += [f"Verified {len(analysis['binary_verification'])} binary encoding/decoding contracts, including nonstandard labels.",
                  "", "Thematic-domain legacy partially recognized answers:", "",
                  "| Source | Legacy partial count | Source n | Legacy partial % | Strict partial count |", "|---|---:|---:|---:|---:|"]
        for source,n in domains.get("legacy_partially_recognized_by_source",{}).items():
            feature=analysis["features"]["PLT_THM_004"]
            denominator=sum(feature["legacy_status_counts_by_source"][source].values())
            strict_n=feature["statistical_status_counts_by_source"][source]["partially_recognized"]
            percentage=f"{100*n/denominator:.2f}%" if denominator else "unavailable"
            lines.append(f"| {source} | {n:,} | {denominator:,} | {percentage} | {strict_n:,} |")
        lines += ["", "Unknown tokens and source-specific status associations are preserved in JSON. "
                  "Partially recognized answers are excluded from primary feature distributions; recognized selections "
                  "and unknown tokens are retained in the value catalog.", ""]
        ranked=sorted((row for row in analysis["authorship_associations"] if "discrimination" in row),key=lambda row:-row["discrimination"]["estimate"])
        lines += ["Largest pooled quality-state distribution separations:", "",
                  "| Feature | JS bits | Omnibus BY q |", "|---|---:|---:|"]
        lines += [f"| {row['feature']} | {row['discrimination']['estimate']:.4f} | {row['omnibus'].get('q')} |"
                  for row in [x for x in ranked if x['source']=='pooled'][:12]]
    elif report["operation"] == "lengths-dev":
        lines += [f"Derived {len(analysis['rows'])} source-specific development lengths.",
                  "Human counts are published metadata; AI counts are whitespace-token counts of the corresponding AI story."]
    else:
        lines += [f"Computed {len(analysis['comparisons'])} comparisons. "
                  "Differences are AI minus human; classifier importance and authorship scores are not calculated.", "",
                  "Ranking is empirical Jensen–Shannon distribution separation in bits. Multi-select rankings "
                  "use the mean of selection-wise Bernoulli divergences and form a separate ranking family. "
                  "These scores are not cross-validated predictive accuracy or editorial quality.", "",
                  "| Feature | Source | Design | Metric | Rank | Separation |", "|---|---|---|---|---:|---:|"]
        lines += [f"| {r['feature']} | {r['source']} | {r['design']} | {r['metric']} | {r['rank']} | {r['estimate']:.4f} |"
                  for r in analysis["rankings"] if r['rank']<=5]
    lines += ["", "Confidence intervals are pointwise percentile intervals from resampling complete prompt clusters "
              "with their multiplicities. Small/degenerate estimates are explicitly flagged. Multiplicity-adjusted "
              "q-values use the named report-wide test families; intervals are not simultaneous. Observational "
              "associations do not establish causation, assignment correctness, editorial weakness, or performance "
              "on novels or AI-assisted manuscripts.", ""]
    return "\n".join(lines)


def main(argv=None):
    defaults = ArtifactPaths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("quality","compare","matched","emotion-study","lengths-dev"))
    parser.add_argument("--taxonomy",type=Path,default=defaults.taxonomy)
    parser.add_argument("--corpus",type=Path,default=defaults.corpus)
    parser.add_argument("--dev-metadata",type=Path)
    parser.add_argument("--baseline",choices=("released","custom"),default="released")
    parser.add_argument("--policy",choices=("strict","legacy"),default="strict")
    parser.add_argument("--features",nargs="+")
    parser.add_argument("--source",choices=("all","pooled",*SOURCES[1:]),default="all")
    parser.add_argument("--where",action="append",default=[])
    parser.add_argument("--filters",type=Path)
    parser.add_argument("--lengths",type=Path)
    parser.add_argument("--min-words",type=float)
    parser.add_argument("--max-words",type=float)
    parser.add_argument("--complete",action="store_true")
    parser.add_argument("--matched-filter",choices=("both","human_anchor"),default="both")
    parser.add_argument("--resamples",type=int,default=399)
    parser.add_argument("--seed",type=int,default=1729)
    parser.add_argument("--min-cell",type=int,default=20)
    parser.add_argument("--fdr",choices=("by","bh"),default="by")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(argv)
    if args.command in {"quality","emotion-study","lengths-dev"} and (args.where or args.filters or args.min_words is not None or args.max_words is not None):
        parser.error("Use compare/matched for custom filters; these commands have fixed research cohorts")
    if args.command in {"quality","emotion-study","lengths-dev"} and (args.source!="all" or args.complete or args.matched_filter!="both"):
        parser.error("Source/pair restrictions belong to compare/matched; this command has a fixed design")
    if args.command in {"emotion-study","lengths-dev"} and args.features:
        parser.error("This command has a fixed feature set")
    if args.command=="compare" and args.matched_filter!="both":
        parser.error("--matched-filter requires the matched command")
    try:
        filters=parse_filters(args.where,args.filters)
        if args.resamples<99 or args.min_cell<5:
            raise ValueError("Require resamples >=99 and min-cell >=5")
        if any(value is not None and value<0 for value in (args.min_words,args.max_words)):
            raise ValueError("Word limits must be nonnegative")
        if args.min_words is not None and args.max_words is not None and args.min_words>args.max_words:
            raise ValueError("Minimum length exceeds maximum length")
    except (OSError,ValueError) as error:
        parser.error(str(error))
    output=args.output or Path(f"outputs/research/{args.command.replace('-','_')}.json")
    if output.suffix.lower()!=".json":
        parser.error("--output must be a .json report path")
    if output.resolve().is_relative_to(REPO_ROOT/"storyscope") or output.resolve().is_relative_to(REPO_ROOT/"data"):
        parser.error("Outputs must not overwrite original code or data")
    dev_path=args.dev_metadata or (REPO_ROOT/"data/stories_dev.parquet" if args.baseline=="released" or args.command=="lengths-dev" else None)
    inputs={"taxonomy":args.taxonomy,"corpus":args.corpus}
    for key,path in (("dev_metadata",dev_path),("length_metadata",args.lengths),("filters",args.filters)):
        if path is not None:
            inputs[key]=path
    destinations={output.resolve(),output.with_suffix('.md').resolve(),
                  output.with_name(output.stem+'.manifest.json').resolve(),
                  output.with_name(output.stem+'.rankings.csv').resolve(),
                  output.with_name(output.stem+'.lengths.csv').resolve()}
    if destinations & {path.resolve() for path in inputs.values()}:
        parser.error("Output must not overwrite an input")
    config={key:str(value.resolve()) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config.update(resolved_filters=filters,output=str(output.resolve()),dev_metadata=str(dev_path.resolve()) if dev_path else None)
    random=args.command!="lengths-dev"
    context=start_run("reference_"+args.command,config,root=REPO_ROOT,
                      invocation=["python","-m","storyscope.research.statistics",*(sys.argv[1:] if argv is None else argv)],
                      seeds={"prompt_bootstrap":args.seed} if random else {},randomness_used=random)
    baseline={"id":None,"requested":args.baseline,"status":"unavailable"}
    attachments={}
    try:
        baseline=verify_baseline(ArtifactPaths(args.taxonomy,args.corpus),choice=args.baseline)
        if baseline["status"]=="mismatch":
            raise ArtifactError("Released baseline mismatch; use --baseline custom for separate inputs or code")
        artifacts={name:fingerprint(path) for name,path in inputs.items()}
        corpus=ReferenceCorpus.load(args.corpus,args.taxonomy,args.policy)
        dev=pd.read_parquet(dev_path) if dev_path else None
        relationships=corpus.prompt_relationships(dev)
        if args.lengths:
            lengths=pd.read_csv(args.lengths) if args.lengths.suffix.lower()==".csv" else pd.read_parquet(args.lengths)
            corpus.attach_lengths(lengths)
        elif dev is not None:
            corpus.attach_lengths(development_lengths(dev))
        features=args.features or list(corpus.taxonomy.features)
        if not set(features)<=set(corpus.taxonomy.features):
            raise ArtifactError("Unknown requested feature")
        bootstrap=ClusterBootstrap(args.resamples,args.seed)
        if args.command=="quality":
            analysis=quality_report(corpus,bootstrap,fdr=args.fdr,features=features,
                                    progress=lambda i,f:print(f"Quality {i}/{len(features)}: {f}",flush=True) if i%25==0 else None)
        elif args.command=="emotion-study":
            analysis=investigate_emotion(corpus,bootstrap,min_cell=args.min_cell,fdr=args.fdr,
                                         progress=lambda cohort:print(f"Study: {cohort}",flush=True))
        elif args.command=="lengths-dev":
            if dev is None:
                raise ArtifactError("Development metadata is required")
            lengths=development_lengths(dev)
            analysis={"rows":lengths.to_dict(orient="records"),"coverage":corpus.length_provenance}
            attachments["lengths.csv"]=csv_bytes(analysis["rows"])
        else:
            matched=args.command=="matched"
            sources=(SOURCES[1:] if matched else ("pooled",*SOURCES[1:])) if args.source=="all" else (args.source,)
            comparisons=[]
            for index,fid in enumerate(features):
                for source in sources:
                    comparisons.append(compare_feature(corpus,fid,source,bootstrap,filters=filters,matched=matched,
                                                       completeness="complete" if args.complete else "available",
                                                       matched_filter=args.matched_filter,min_words=args.min_words,max_words=args.max_words))
                if (index+1)%25==0:
                    print(f"Compared {index+1}/{len(features)} features",flush=True)
            analysis={"comparisons":comparisons,"multiplicity":apply_fdr(comparisons,args.fdr),"rankings":rankings(comparisons)}
            attachments["rankings.csv"]=csv_bytes(analysis["rankings"])
        report={"schema_version":1,"compatible":True,"operation":args.command,"run_id":context.run_id,
                "baseline":baseline,"artifacts":artifacts,"normalization_policy":args.policy,
                "seed":args.seed if random else None,"resamples":args.resamples if random else 0,
                "p_value_reporting_floor":1e-300,
                "prompt_relationships":relationships,"analysis":analysis}
        summary=render_emotion_report(report) if args.command=="emotion-study" else concise_summary(report)
        attachments["summary.md"]=summary.encode("utf-8")
    except (ArtifactError,OSError,ValueError,KeyError) as error:
        report={"schema_version":1,"compatible":False,"operation":args.command,"run_id":context.run_id,
                "baseline":baseline,"error":str(error)}
    run=finish_run(context,report,output,baseline=baseline,inputs=inputs,
                   policy={"id":"reference-statistics-v1","normalization":args.policy,"partial_values":"exclude entire response from distributions; retain catalog",
                           "resampling":"whole prompt IDs with multiplicity","fdr":args.fdr,
                           "classifier_inference":"not_run","model_training":"not_run","lda":"not_run"},attachments=attachments)
    if report["compatible"]:
        output.with_suffix(".md").write_bytes(attachments["summary.md"])
        for name in ("rankings.csv","lengths.csv"):
            if name in attachments:
                output.with_name(output.stem+"."+name).write_bytes(attachments[name])
        print(f"Completed {args.command}. JSON: {output.resolve()}\nSummary: {output.with_suffix('.md').resolve()}\nManifest: {run['manifest_path']}")
        return 0
    print(f"Analysis failed: {report['error']}\nManifest: {run['manifest_path']}")
    return 2


if __name__=="__main__":
    raise SystemExit(main())
