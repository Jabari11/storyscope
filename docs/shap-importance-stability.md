# Fixed-model SHAP uncertainty and cohort sensitivity

This increment adds reference-prompt uncertainty and population sensitivity to
the existing fixed-weight SHAP explanations. It reuses recorded signed taxonomy
contributions, verifies their provenance and native margins, and leaves local
SHAP values, classifier inputs, weights and extraction assignments unchanged.
See [recorded findings and validation](shap-stability-findings.md) for the
500-prompt analysis and its coverage/sparse-population limits.

## Workflow

Generate a recorded cache with enough prompts for conditional populations, then
analyze it:

```powershell
python -m storyscope.research.explain --max-prompts 500 --no-contrasts --output outputs/research/shap_sensitivity_cache.json

python -m storyscope.research.shap_stability --shap-manifest outputs/research/shap_sensitivity_cache.manifest.json
```

The first command uses the unchanged encoder and supplied weights. The second
loads those recorded contributions without recomputing SHAP or fitting a model.
It performs native inference to check margin/score consistency. Neither command
makes LLM calls. A smaller existing cache can be used, but its subgroups and
genre/POV overlap may be sparse; these limitations remain explicit in the output.

Use `--models` to restrict models. Default `--targets human` selects the binary
human margin and six-way human class logit. `--targets all` selects every cached
target. A requested target is used only for models that exported it; the report
lists the actual target set per model. For example, after creating a cache that
includes contrasts:

```powershell
python -m storyscope.research.shap_stability --shap-manifest outputs/research/classifier_shap.manifest.json --models multiclass_full multiclass_narrative --targets human_vs_gpt
```

Binary human contributions are log-odds against pooled AI. Six-way human logits
are not binary log-odds; pairwise contrasts use human/source log-odds. Different
models/targets are never pooled into one importance estimate. No number here is
an additive probability-percentage change or an authorship percentage.

Other options include `--taxonomy`, `--corpus`, `--models-dir`, `--baseline custom`,
`--cohorts`, `--strata`, `--match-cohorts`, `--resamples`, `--seed`, `--top-k`,
`--min-prompts`, `--min-cell-rows`, `--min-cell-prompts`, and `--output`.
The current taxonomy/corpus/model bytes must match the cache bindings even in
custom mode; custom does not authorize silently substituting a different corpus.

## Cache verification

`--shap-manifest` accepts a convenience manifest or the authoritative archived
`runs/<run-id>/manifest.json`. The loader requires a completed, stable
`fixed-treeshap-v1` execution and an identical archived manifest. It verifies the
report, every attachment and all preserved execution-source hashes. It reads
authoritative archived vectors rather than potentially stale convenient copies.

The saved raw cohort must exactly match its original positions in the currently
bound reference table. Current taxonomy, corpus and weight hashes must agree;
encoded-input digests, feature order, structural mapping, class direction and
target units are checked. Every cached target must contain exactly one aligned
vector for each recorded story. Native model margins/scores and class predictions
must agree, and all full taxonomy vectors must retain margin additivity.

This verifies recorded integrity and numerical consistency, not a new independent
TreeSHAP calculation or a cryptographic attestation that an arbitrary third-party
manifest is trustworthy. Historical source snapshots need not equal newer research
tool sources. The cache archive and original input artifacts remain required to
reproduce the calculation; share those alongside the new run archive.

## Importance and prompt resampling

For each feature and selected story population:

```text
importance = mean(abs(signed taxonomy contribution))
signed mean = mean(signed taxonomy contribution)
```

Signed multi-hot columns were summed before absolute value when the original cache
was created. This preserves the earlier taxonomy aggregation policy. Importance
measures model-output magnitude on a population, not independent literary quality,
source prevalence, causal influence, or assignment accuracy. See the
[SHAP global-importance convention](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/bar.html)
and [the fixed-model methods](fixed-model-shap.md).

The default is 399 bootstrap draws with seed 1729. The resampling universe is all
prompt IDs in the recorded cache. Each draw samples that many whole prompt IDs
with replacement, retaining their multiplicities. All available stories for a
prompt move together. Every cohort, source population, target and contrast uses
the **same draw matrix**, preserving covariance when groups overlap or share a
prompt. Point estimates and resampled means give each selected story one unit of
weight; they do not first average each prompt to give it equal total weight.

The output preserves exact prompt multiplicities. There is no classifier refit,
fresh extraction, alternative SHAP background, or independent resampling for each
feature. Intervals condition on fixed weights, assigned features, the path-dependent
SHAP policy and the selected cache. They describe empirical prompt perturbation,
without author-level clustering or a finite-population sampling correction.

Pointwise 95% percentile intervals cover mean absolute and mean signed
contributions. By default, fewer than 30 contributing prompt groups suppresses
intervals and rank perturbation summaries. Empty cases have undefined means, not
zero importance. At least 50 and at least 90% of bootstrap draws must be defined;
otherwise intervals are suppressed. Degenerate empirical intervals are labeled.
Changing `--min-prompts` is an explicit support-policy change, not evidence that
small groups support broad conclusions.

## Rank uncertainty

Point and bootstrap ranks use average ranks for exact ties, following the
[midrank convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html).
The exports give the 2.5th and 97.5th percentiles of bootstrap ranks. These are
**rank perturbation ranges**, not simultaneous confidence sets for population
feature order.

Top-k frequencies use fractional membership at tied positive boundaries. If two
equally important positive features tie for the final one slot, each gets half
membership in that draw. Exact-zero importance is never included simply to fill
k slots. The frequency is the mean of those memberships across defined draws;
it is not a p-value or the probability that a feature is truly important.

The default is `--top-k 10`. These ranks differ from the older deterministic
taxonomy-order tie breaker for otherwise identical point means. Rank correlation
and a Jaccard comparison of fractional top-k membership are descriptive summaries
of cohort similarity; no hypothesis test is attached to them.

## Conditional cohorts

Default cohorts are all selected stories, first person, third person, fantasy,
fantasy/first person, fantasy/third person, and single-focal-character stories.
Each is summarized for all sources, pooled AI, human and each of five AI sources.
Filter eligibility uses strict statistical decoding; SHAP vectors themselves are
not filtered or normalized feature by feature. Empty or small cases stay visible.

`--cohorts path.json` accepts an array such as:

```json
[
  {"name": "all_selected", "filters": []},
  {"name": "fantasy", "filters": [
    {"feature": "SIT_GEN_001", "values": ["fantasy"]}
  ]}
]
```

An unfiltered `all_selected` case is required. Other conditions use the existing
[typed filter format](reference-statistics.md). All-selected means the entire
cached population, which may itself already have been filtered or sampled by the
cache-creation command; its provenance is carried into the new report.

Each conditional cohort is compared against all-selected **within the same source
group, model and target**. The subset-minus-reference contrast includes magnitude
and signed-mean differences with shared-draw intervals, plus point rank changes.
It is a change of reference population, not the effect of changing a story's POV
or genre. The overlapping subset and reference are not treated as independent.

## Human-reference genre/POV standardization

Default strata are `SIT_GEN_001` and `PER_POV_001`. `--strata` accepts distinct
scalar taxonomy features; multi-select strata are rejected rather than converted
to arbitrary ordered or overlapping cells. Default matching uses `all_selected`;
`--match-cohorts fantasy first_person` can request conditional populations instead.

For each requested cohort and each AI population (pooled and individual), retain
only cells with at least five stories **and five distinct prompts on each side**.
Thresholds are configurable. Unknown/inapplicable stratum answers are excluded
explicitly. The observed common-support set is fixed for all bootstrap draws.

For retained cell `s`, let `h_s` and `a_s` be human and AI counts and let `H` be
the total retained human count. Human stories receive weight `1/H`. AI stories
in cell `s` receive weight `(h_s/H)/a_s`. Thus AI is standardized to the human
stratum distribution on overlap, while its within-cell content/source mixture
is retained. This is population reweighting, not classifier calibration or SHAP
background weighting. It does not alter any local contribution.

Each draw recomputes human cell masses and within-cell means. If a cell has positive
human mass but zero AI mass in that draw, the complete standardized estimate is
undefined for that draw; the cell is not silently dropped, imputed, or assigned
its original mean. A zero-human-mass cell contributes zero. Too many undefined
draws suppress intervals under the common 90% rule.

Exports distinguish human overlap, raw AI on that same overlap, and standardized
AI. Contrasts are standardized AI minus human, raw overlap AI minus human, and
standardized AI minus raw overlap AI. Importance-magnitude differences describe
changes in model reliance on a population; they are not signed human/AI lean.
Signed-mean differences are separate fields with the original target units.

Coverage and weighting diagnostics include candidate/stratum-eligible/retained
counts, each dropped cell and reason, human/AI coverage, maximum normalized AI
row weight, amplification relative to uniform row weighting, and effective row
count `1/sum(normalized_weight^2)`. Effective rows are a weight-concentration
diagnostic, not independent prompt or author counts. Native prompt counts remain
the support criterion for uncertainty.
Standardized AI uncertainty additionally requires the minimum prompt support in
its human target sample. `prompt_groups` retains the actual AI prompt count;
`uncertainty_prompt_groups` records the smaller of human and AI prompt support.

Common support is assessed separately for each AI population, so its retained
human reference can differ. Do not compare standardized source results as if they
all used an identical complete human population. Low coverage narrows the estimand.
No common support produces an unavailable matching plan rather than invented
weights. There is no causal interpretation, source-independent adjustment claim,
or assurance that genre/POV assignments are accurate.

## Artifacts and remaining limits

Default outputs share the `outputs/research/shap_stability` stem:

| Suffix | Contents |
|---|---|
| `.json` / `.md` | Verified cache reference, cohort/support policy, top features, overlap coverage and interpretation |
| `.manifest.json` | Input/cache/model hashes, execution-source snapshots, versions, settings, seeds and hashed attachments |
| `.importance.parquet` | Every feature/cohort/source magnitude and signed mean, intervals, midrank, rank perturbation range and top-k frequency |
| `.cohort_contrasts.parquet` | Conditional-cohort minus same-source reference differences and intervals |
| `.matched_importance.parquet` | Human overlap, raw overlap AI and standardized AI estimates, intervals and rank summaries |
| `.matched_contrasts.parquet` | Explicit standardization/population contrasts with shared-draw intervals |
| `.cohort_memberships.parquet` | Exact selected story identities for each ordinary cohort/source case |
| `.strata_support.parquet` | Original cell labels/counts, retained cells and exclusions per matching population |
| `.matching_weights.parquet` | Point-estimate human and AI row weights and stratum membership |
| `.bootstrap_weights.parquet` | Exact draw/prompt multiplicities, including zero counts |
| `.rank_similarity.csv` | Point rank correlation and fractional top-k similarity across conditional or standardized populations |

Matching `row` indexes refer to the cached raw cohort; join to the unfiltered
`all_selected`/`all_sources` membership rows for original corpus positions and
story identities. Population `human` in the weights corresponds to `human_overlap`
in the estimates, while the named AI population supplies the standardized weights;
raw-overlap AI estimates use uniform weights on that same retained AI row set.

All data attachments and source snapshots are archived using the existing run
manifest contract. Input/output collisions are rejected. Failed operations receive
error manifests; invalid arguments stop before a run starts. Lower-level reusable
functions are in `importance_uncertainty.py`, with verified-cache loading in
`shap_cache.py`; use the CLI for a fully recorded analysis.

There are no hypothesis tests, multiple-comparison discoveries, or simultaneous
intervals. Choosing features/cohorts after viewing results adds selection
uncertainty that these intervals do not correct. They do not validate training/test
membership, model calibration, extraction accuracy, editorial quality or novel/
chapter/scene/collaborative-fiction performance. The upstream evaluation-provenance
discrepancy remains unresolved. No paid LLM calls, retraining, LDA or GUI is added.
