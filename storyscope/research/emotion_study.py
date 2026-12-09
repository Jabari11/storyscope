"""Prespecified POV/emotional-expression cohorts and readable research output."""

from storyscope.research.adjusted import standardized_comparison
from storyscope.research.artifacts import SOURCES
from storyscope.research.comparisons import compare_feature
from storyscope.research.inference import apply_fdr


OUTCOMES = ("AGENT_EMO_009", "AGENT_EMO_002", "AGENT_EMO_012", "AGENT_EMO_001")
CONTROLS = ("PER_POV_001", "PER_FOC_001", "PER_FOC_002", "PER_FOC_005", "SIT_GEN_001")


def condition(fid, *values):
    return {"feature": fid, "op": "in", "values": list(values)}


def study_cohorts():
    first = condition("PER_POV_001", "first_person")
    third = condition("PER_POV_001", "third_person")
    single = condition("PER_FOC_002", "single_focal_character")
    fantasy = condition("SIT_GEN_001", "fantasy")
    depth4 = condition("PER_FOC_001", "4")
    return {
        "unfiltered": [], "first_person": [first], "third_person": [third],
        "single_focal": [single], "interior_1_2": [condition("PER_FOC_001", "1", "2")],
        "interior_3": [condition("PER_FOC_001", "3")], "interior_4": [depth4],
        "interior_5": [condition("PER_FOC_001", "5")], "fantasy": [fantasy],
        "first_single": [first,single], "third_single": [third,single],
        "third_single_interior4": [third,single,depth4],
        "fantasy_first_single": [fantasy,first,single],
        "fantasy_third_single": [fantasy,third,single],
        "fantasy_third_single_interior4": [fantasy,third,single,depth4],
        "third_single_fid_2_3": [third,single,{"feature":"PER_FOC_005","op":"between","min":2,"max":3}],
    }


def investigate_emotion(corpus, bootstrap, *, min_cell=20, fdr="by", progress=None):
    results, adjusted = [], []
    cohorts = study_cohorts()
    for cohort, filters in cohorts.items():
        for outcome in OUTCOMES:
            for source in ("pooled", *SOURCES[1:]):
                row = compare_feature(corpus,outcome,source,bootstrap,filters=filters)
                row["cohort"] = cohort
                results.append(row)
            for source in SOURCES[1:]:
                row = compare_feature(corpus,outcome,source,bootstrap,filters=filters,matched=True)
                row["cohort"] = cohort
                results.append(row)
        if progress:
            progress(cohort)
    # Anchor sensitivity: select on the human story's context instead of requiring
    # both generated and original stories to satisfy it.
    for cohort in ("first_person","third_person","fantasy"):
        for source in SOURCES[1:]:
            row = compare_feature(corpus,"AGENT_EMO_009",source,bootstrap,filters=cohorts[cohort],
                                  matched=True,matched_filter="human_anchor")
            row["cohort"] = cohort+"_human_anchor"
            results.append(row)
    for outcome in OUTCOMES:
        for source in ("pooled",*SOURCES[1:]):
            row = standardized_comparison(corpus,outcome,source,CONTROLS,bootstrap,min_cell=min_cell)
            row["cohort"] = "shared_context_support"
            adjusted.append(row)
        if progress:
            progress("standardized_"+outcome)
    multiplicity = apply_fdr(results+adjusted,fdr)
    return {"question":"Does emotional-expression association with source persist within and across narrative contexts?",
            "outcomes":list(OUTCOMES),"controls":list(CONTROLS),"cohort_definitions":cohorts,
            "comparisons":results,"adjusted":adjusted,"multiplicity":multiplicity,
            "length_coverage":corpus.length_provenance,"length_adjusted":False,
            "limitations":[
                "Observational conditional associations; controls may be consequences of source, not causal confounders.",
                "Assignments are LLM-derived, not independently verified literary annotations.",
                "Common-support standardization changes the target population and excludes sparse contexts.",
                "Matched conditional both-story filters condition on both stories; human-anchor sensitivity answers a different question.",
                "Only development metadata supplies reliable source-specific lengths locally; main results are not length-adjusted.",
                "Pointwise percentile intervals are not simultaneous; significance flags use report-wide BY correction in named families.",
                "Prompt clustering does not account for repeated human authors; full author metadata is not yet joined.",
                "No conclusions about editorial quality, POV discipline, causal effects, or hybrid-authorship detection follow.",
            ]}


def _percent(value):
    if value is None:
        return "unavailable"
    return f"{100*value:.4f}%" if 0<abs(value)<.001 else f"{100*value:.1f}%"


def render_emotion_report(report):
    study = report["analysis"]
    rows = study["comparisons"]
    def find(cohort,source="pooled",design="ordinary_marginal",fid="AGENT_EMO_009"):
        return next(row for row in rows if row["cohort"]==cohort and row["source"]==source
                    and row["design"]==design and row["feature"]==fid)
    def category(row,label):
        return next((item for item in row.get("categories",[]) if item["label"]==label),None)
    body = "embodied_sensations_and_metaphors"
    raw = find("unfiltered")
    adjusted = next(row for row in study["adjusted"] if row["source"]=="pooled" and row["feature"]=="AGENT_EMO_009")
    lines = ["# POV and emotional expression: reference-corpus findings", "",
             f"Run: `{report['run_id']}`. Statistical policy: `{report['normalization_policy']}`. "
             f"Bootstrap: {report['resamples']} whole-prompt resamples; seed {report['seed']}.", "",
             "This analysis concerns assigned narrative characteristics in the released short-story corpus. "
             "It does not measure percentages of authorship or editorial quality.", ""]
    estimate = category(adjusted,body)
    if estimate:
        ci = estimate["ci"]
        persists = ci["low"] is not None and ci["low"]>0
        lines += [f"Embodied-dominant expression {'remains more common in AI stories' if persists else 'does not show a uniformly positive adjusted contrast'} "
                  "after direct standardization for narrative person, focalization breadth, interior-access depth, "
                  "free indirect discourse, and genre in the shared-support population. "
                  f"The adjusted difference is {100*estimate['ai_minus_human']:+.1f} percentage points "
                  f"(pointwise 95% interval {100*ci['low']:+.1f} to {100*ci['high']:+.1f})."
                  if ci["low"] is not None else "Adjusted contrast lacks enough defined bootstrap draws."]
        lines += [f"Standardization retained {adjusted['human_retained']:,} human and {adjusted['ai_retained']:,} AI stories "
                  f"in {adjusted['strata_retained']} shared contexts. This is a restricted overlap population, "
                  "not an estimate for every story in the corpus.", ""]
        lines += [f"Before standardization, embodied dominance in those same retained stories is "
                  f"{_percent(estimate['human_count']/estimate['human_denominator'])} for humans and "
                  f"{_percent(estimate['ai_count']/estimate['ai_denominator'])} for AI. "
                  "Comparing the full-corpus raw gap to the adjusted gap also changes support and target weights; "
                  "their difference is not a causal amount explained by POV.", ""]
    else:
        lines += ["There was insufficient common support for the prespecified adjusted comparison.", ""]
    lines += ["## All dominant emotional-expression categories", "",
              "| Category | Human, raw | AI, raw | Human, adjusted | AI, adjusted | Adjusted AI−human |",
              "|---|---:|---:|---:|---:|---:|"]
    for item in raw["categories"]:
        adj = category(adjusted,item["label"])
        lines.append(f"| {item['label']} | {_percent(item['human_proportion'])} | {_percent(item['ai_proportion'])} | "
                     f"{_percent(adj['human_proportion']) if adj else 'unavailable'} | {_percent(adj['ai_proportion']) if adj else 'unavailable'} | "
                     f"{100*adj['ai_minus_human']:+.1f} pp |" if adj else f"| {item['label']} | {_percent(item['human_proportion'])} | {_percent(item['ai_proportion'])} | unavailable | unavailable | unavailable |")
    lines += ["",f"Raw eligible denominators: {raw['human']['eligible_rows']:,} human, {raw['ai']['eligible_rows']:,} AI. "
              "The ambiguous/suppressed category is rare; its estimates require particular caution.", "",
              "## Narrative-context subsets", "",
              "These are row-filtered marginal comparisons. Both arms must satisfy each stated condition. "
              "All category distributions, intervals, exclusions, and tests are retained in JSON.", "",
              "| Context | Human n | AI n | Embodied H / AI | Behavioral H / AI | Explicit labels H / AI |",
              "|---|---:|---:|---:|---:|---:|"]
    for cohort in study["cohort_definitions"]:
        row = find(cohort)
        cells=[]
        for label in (body,"behavioral_cues_and_action_only","explicit_emotion_labels"):
            item=category(row,label)
            cells.append(f"{_percent(item['human_proportion'])} / {_percent(item['ai_proportion'])}" if item else "insufficient")
        lines.append(f"| {cohort} | {row['human']['eligible_rows']:,} | {row['ai']['eligible_rows']:,} | "+" | ".join(cells)+" |")
    lines += ["", "## Source-specific and matched-premise comparisons", "",
              "Paired results compare each human original to its corresponding AI story. Matching controls "
              "the originating premise, not authorship, text, or all realized narrative choices.", "",
              "| AI source | Raw embodied difference | Paired difference | Eligible pairs | Adjusted difference |",
              "|---|---:|---:|---:|---:|"]
    for source in SOURCES[1:]:
        ordinary=find("unfiltered",source)
        paired=find("unfiltered",source,"matched_prompt")
        adj=next(row for row in study["adjusted"] if row["source"]==source and row["feature"]=="AGENT_EMO_009")
        adjusted_body=category(adj,body)
        lines.append(f"| {source} | {100*category(ordinary,body)['ai_minus_human']:+.1f} pp | "
                     f"{100*category(paired,body)['ai_minus_human']:+.1f} pp | {paired['pair_coverage']['eligible_pairs']:,} | "
                     +(f"{100*adjusted_body['ai_minus_human']:+.1f} pp |" if adjusted_body else "insufficient support |"))
    lines += ["", "Paired transition matrices, multi-select additions/removals, and human-anchor POV/genre "
              "sensitivity comparisons are in the machine-readable results. Conditional matched subsets requiring "
              "both stories to share a characteristic select a different population from human-anchor subsets.", "",
              "## Distinct, co-occurring emotional channels", "",
              "The following channels are not mutually exclusive. Physiology and metaphor/environment are "
              "separate measurements; visible gestures/actions and emotional naming are not interchangeable.", "",
              "| Feature / channel | Human | AI |", "|---|---:|---:|"]
    for fid in ("AGENT_EMO_002","AGENT_EMO_012"):
        for item in find("unfiltered",fid=fid)["categories"]:
            lines.append(f"| {fid}: {item['label']} | {_percent(item['human_proportion'])} | {_percent(item['ai_proportion'])} |")
    lines += ["", "## Limits and interpretation", ""]+[f"- {text}" for text in study["limitations"]]
    lines += ["", "An association that survives these restrictions is not evidence of poor POV discipline, "
              "an editorial flaw, or AI authorship of a particular manuscript. The direct-standardization analysis "
              "conditions on recorded narrative choices and supports an observational diagnosis of this reference corpus.", "",
              "Next: implement inference for the supplied binary classifiers with explicit membership-qualified "
              "validation, then fixed-model SHAP with verified human-class direction, log-odds units, and "
              "encoded-column aggregation. Keep classifier use separate from statistical decoding.", ""]
    return "\n".join(lines)
