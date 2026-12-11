# Fixed-model SHAP: methods, CLI and interpretation

The research tools now explain all four supplied classifiers without fitting any
weights. They use the same raw vectors and unchanged `multi_hot` encoder as
[fixed-model inference](classifier-inference.md). The upstream bootstrap SHAP
script remains untouched: it fits new models and answers a different question.
See [validation and initial findings](fixed-model-shap-findings.md) for the
reproduced reference-sample execution.

## Commands and cohorts

```powershell
# All four fixed models; reproducible sample of 100 eligible prompts.
python -m storyscope.research.explain

# A particular reference story and its available prompt counterparts.
python -m storyscope.research.explain --prompt-ids 42 --max-prompts 0

# Binary models only; all eligible first-person human stories.
python -m storyscope.research.explain --models binary_full binary_narrative --sources human --where PER_POV_001=first_person --max-prompts 0

# Also export the five AI class-logit explanations for each six-way model.
python -m storyscope.research.explain --all-classes
```

Filter values must be taxonomy labels or accepted strict equivalents. Inspect
`data/taxonomy.json` for exact labels before constructing a filter; the first-person
example uses an accepted label. Repeated `--where FEATURE=VALUE` accepts alternatives
within a feature and intersects different features. `--filters conditions.json`
uses the same JSON condition format as [reference statistics](reference-statistics.md),
including multi-select membership and ordered ranges. These filters choose rows;
they never normalize model inputs. Unknown or inapplicable filter answers are
excluded by the strict filtering policy.

Other options are `--taxonomy`, `--corpus`, `--models-dir`, `--models`, `--baseline`,
`--sources`, `--prompt-ids`, `--max-prompts`, `--seed`, `--batch-size`, `--top-k`,
`--no-contrasts`, and `--output`. Default output is
`outputs/research/classifier_shap.json`. Use `--baseline custom` for explicitly
separate inputs; custom models must still honor the declared upstream classes and
encoder semantics. This command consumes feature vectors, not manuscript text.

The default selects 100 prompt IDs uniformly without replacement, with seed 1729,
after applying explicit source, prompt, and taxonomy filters. It retains all
eligible rows for each sampled prompt, including incomplete groups, in original
corpus order. It does not select by scores, match genre automatically, or apply the
trainer's title filter. Explicit prompt IDs intersect the other filters. Sampling
only occurs if more than the requested maximum remain; the manifest distinguishes
actual sampling from a limit that did not bind. `--max-prompts 0` selects all
eligible prompts. Exact SHAP and in-memory exports scale with rows, classes, and
targets; use model/source filters for larger runs.

Global means give each selected story one unit of weight. Incomplete groups can
therefore receive different total weight, and pooled results follow the selected
source mixture. Source-specific summaries are also provided. This is a descriptive
cohort with unknown model-training membership, not a newly certified test set or
a matched human-versus-AI effect estimate. Current global importance summaries
have no confidence intervals, stability estimates, or significance claims.

## Algorithm, baseline and units

The backend is native XGBoost exact TreeSHAP:

```python
booster.predict(matrix, pred_contribs=True, approx_contribs=False,
                strict_shape=True, validate_features=True)
```

This returns encoded-column contributions plus a base term for each native output.
The dependence policy is explicitly `tree_path_dependent`, using the saved tree
cover statistics. The selected reference sample is **not** an external background
dataset, and changing its other rows does not change an individual explanation.
The saved covers can reflect training weights and Hessians; they are not an
unweighted human reference population. See the
[XGBoost contribution documentation](https://xgboost.readthedocs.io/en/stable/r_docs/R-package/docs/reference/predict.xgb.Booster.html)
and [SHAP TreeExplainer dependence policies](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html).

| Output/target | Additive identity | Positive contribution means |
|---|---|---|
| Binary `human` | base + contributions = human log-odds | A positive term in human-versus-pooled-AI log-odds, relative to the SHAP base |
| Six-way `human` or other native class | base + contributions = class logit | A positive term in that class logit; probability also depends on other class logits |
| Six-way `human_vs_<source>` | contrast base + contrast contributions = human logit minus source logit | A positive term in human/source log-odds, relative to the contrast base |

Human is binary class 1 and six-way class 4. Every native class is checked even
when only human explanations are exported. Default six-way exports include the
human logit and all five human/source contrasts; `--all-classes` additionally
exports the five AI logits. Binary explanations have one native output, the human
log-odds. They do not manufacture a second independent AI logit.

For a six-way contrast, subtract the source's contribution and base from the
human's contribution and base. By softmax cancellation, the resulting margin is
`log(P(human)/P(source))`. This remains stable even when exported float32
probabilities round to zero or one. It is **not** log-odds against pooled AI.
There is no additive pooled-AI or probability SHAP explanation in this increment.
Human probability depends nonlinearly on all six logits; applying sigmoid to the
human logit or to each contribution separately does not explain that probability.

The base term is a model/dependence-policy quantity, not the selected cohort's
mean score, a human-authorship prior, or the score for an empty story. Signed
contributions are not percentage-point probability changes, prevalence estimates,
editorial quality scores, causal effects, or revision instructions.

## Aggregation and importance

The structural taxonomy map groups all expanded multi-select columns, including
unselected/zero columns. For story `i` and feature `F`:

```text
feature_contribution[i,F] = sum(encoded_contribution[i,j] for j in F)
global_importance[F] = mean(abs(feature_contribution[:,F]))
absolute_column_mass[F] = mean(sum(abs(encoded_contribution[:,j]) for j in F))
```

Signed summation precedes absolute value. For example, two columns contributing
`+2` and `-3` yield feature contribution `-1` and magnitude `1`; absolute column
mass is `5`. The exports retain both measurements. Rankings use the former, with
taxonomy order breaking exact ties. Mean signed contributions and positive,
negative, and zero row counts accompany each rank.

These are post-hoc sums of encoded-column Shapley values. They preserve margin
additivity but are not SHAP recomputed with an entire taxonomy feature as one
coalition/player. The dependence model and correlated/redundant inputs affect how
credit is distributed. Nominal categories retain the shipped numeric encoding;
explanations diagnose the baseline's behavior rather than validate that encoding
as a measurement scale. Do not compare rank magnitudes across different models or
target units as if they formed one common scale.

## Input review annotations

`assignments.parquet` preserves raw responses and annotates each story/feature
with strict statistical status, normalization methods, agreement between eligible
strict decoding and actual baseline encoding, encoded NaN/sentinel counts,
nonempty multi-select all-zero encoding, and `input_review_flag`.

The flag covers missing, n/a, unrecognized, partially recognized or invalid
responses; disagreements between eligible strict decoding and shipped encoding;
NaN/sentinel columns; and nonempty multi-selects encoded as zero. Strict decoding
is applied **after** classifier encoding, solely for these annotations. It never
changes a score or contribution. Flags are joined onto local drivers. Global
tables report counts and mean absolute contributions on flagged/unflagged rows
for each feature, with null means when a subgroup is empty.

These are encoding/response review aids. Even an exact label can be an incorrect
literary assignment; a flagged answer may be legitimate but outside the taxonomy.
No evidence from source text is checked. Contributions on a flagged feature
describe that feature's entire encoding, not an independently isolated effect of
missingness, applicability, or fuzzy matching. Absence/unselected columns can
contribute to predictions; an all-zero multi-select is not confirmed absence.

## Recorded outputs

All convenient copies share the output stem; the manifest hashes archived copies:

| Suffix | Contents |
|---|---|
| `.json` / `.md` | Methods, cohort denominators, all native and grouped additivity checks, top global features and local examples |
| `.manifest.json` | Input/model hashes, selected settings, actual random seed use, source snapshots, runtime versions, Git state and hashed attachments |
| `.cohort.parquet` | Exact selected raw rows plus original zero-based `corpus_row` |
| `.encoded_inputs.parquet` | Model inputs per story/variant; distinguish absent variant columns from real NaNs using the schema map |
| `.feature_map.csv` | Ordered encoded-column to taxonomy-feature mapping per variant |
| `.assignments.parquet` | Raw and strict-status annotations per story/variant/feature |
| `.encoded_shap.parquet` | Full signed encoded-column vectors per story/model/target |
| `.feature_shap.parquet` | Full signed taxonomy vectors per story/model/target |
| `.top_drivers.parquet` | Largest absolute taxonomy contributions, retaining sign, units, raw answers and review annotations |
| `.global_importance.csv` | All taxonomy feature rankings, separately by model, target, all-selected cohort and source |

The two contribution tables also include base, raw margin, reconstructed margin,
residual, human-class score, and native predicted class. A column unavailable in a
variant is null; it is not a zero contribution. Use the model's recorded schema
before summing. The union schema must not be mistaken for Full/Narrative feature
identity. Default top-k is 10; omitted drivers are not omitted from full vectors.

Examples are the first selected human and first selected AI row in corpus order,
showing three human-target drivers each. Their selection is not based on scores.
If a source group is absent, its example is absent. Empty cohorts fail explicitly.
Failures receive error manifests without partially successful explanation exports.

## Validation and remaining work

Every native output and every exported grouped target must satisfy
`abs(reconstructed - margin) <= 1e-4 + 1e-5 * abs(margin)`, summing in float64.
Non-finite values or schema/map mismatches fail the operation. Residuals are
reported, never redistributed. Native values are stored as returned; pairwise
differences and taxonomy sums use float64. The small tolerance accommodates
float32 tree accumulation rather than permitting a changed explanation scale.

Tests use the actual released weights without training. They check all-model,
all-class additivity, comparison against explicitly configured SHAP TreeExplainer,
batch/order/cohort invariance, human-class direction, pairwise identities,
hand-computed cancellation and ranks, missing/unknown/partial handling, cohort
sampling, full exported vectors, failed runs and archived/latest hashes.

Training membership and the upstream performance discrepancy remain unresolved;
see [classifier validation findings](classifier-validation-findings.md). SHAP can
explain these weights without establishing held-out validity. Novels, scenes,
chapters and AI-assisted fiction remain outside the original reference domain.

Feature [correlation/redundancy within sources](feature-associations.md) is now
implemented. [Global-importance uncertainty and cohort sensitivity](shap-importance-stability.md)
are also available, including overlap-restricted human-reference genre/POV
standardization. External-background and
coalition SHAP would be separately named experimental policies. Text-evidence
assignment auditing and manuscript extraction remain later phases; no paid LLM
calls, detector integrations, LDA or GUI are introduced here.

## Python API

```python
from pathlib import Path
import pandas as pd
from storyscope.research.artifacts import load_taxonomy
from storyscope.research.classifiers import FixedClassifier, encode_raw_vectors
from storyscope.research.explanations import (
    explain_encoded, aggregate_columns, assignment_diagnostics, top_drivers,
)

taxonomy = load_taxonomy(Path("data/taxonomy.json"))
raw = pd.read_parquet("data/storyscope_features.parquet").iloc[:6].reset_index(drop=True)
model = FixedClassifier("binary_full", Path("data/models/binary_full.json"), taxonomy)
encoded = encode_raw_vectors(raw, taxonomy, "full")
explanation = explain_encoded(model, encoded)
target = explanation.targets(model)[0]
values, column_mass = aggregate_columns(target.values, encoded)
annotations = assignment_diagnostics(raw, taxonomy, encoded)
drivers = top_drivers(values, raw, encoded, taxonomy, annotations, top_k=10)
```

`FixedExplanations` exposes every native class's signed encoded values, base terms,
original predictions and additivity diagnostics. `targets` exposes native targets
and optional contrast targets with explicit units/direction. `global_importance`
accepts the signed taxonomy values and absolute column mass. These lower-level
calls do not create run manifests; use the CLI for recorded analyses. To reuse the
saved raw cohort as a reference input, remove its extra `corpus_row` column first.
