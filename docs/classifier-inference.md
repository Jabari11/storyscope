# Fixed classifier inference and membership-qualified evaluation

This increment follows the committed Phase 1B statistics work (`299dd85`). It adds
inference for all four supplied XGBoost models using the original StoryScope
encoder and weights. It does not extract text features, retrain models, tune
thresholds, fit calibration, implement SHAP, or construct LDA projections.

See [the recorded reference-corpus findings](classifier-validation-findings.md)
for the completed execution and unresolved upstream metric discrepancy.

## Commands

```powershell
python -m storyscope.research.classification predict
python -m storyscope.research.classification evaluate --resamples 199
```

`predict` exports scores and input-quality diagnostics. `evaluate` additionally
computes descriptive reference-corpus metrics, reliability bins, and pointwise
prompt-cluster intervals. The default model set includes Full and Narrative
binary and six-way classifiers. For example:

```powershell
python -m storyscope.research.classification predict --models binary_full binary_narrative --output outputs/research/binary_scores.json

python -m storyscope.research.classification evaluate --models binary_full --no-ci --output outputs/research/binary_evaluation.json
```

Use `--corpus`, `--taxonomy`, `--models-dir`, `--dev-metadata`, `--batch-size`,
`--seed`, and `--output` as needed. Input is a reference-compatible feature
Parquet, not manuscript text. The Python API can score feature DataFrames directly.
`--baseline custom` explicitly identifies separate artifacts or upstream changes;
the fixed class-order convention must still match those custom weights. The tool
cannot infer class semantics or training membership from a custom model's shape.

Default released-baseline checks pin the original files and verify selected model
content. With all four models selected, there are 54 checks: 48 original reference
files, taxonomy/corpus/two binary input bindings, and two six-way input bindings.
The earlier binary artifact audit retains its own 52-check contract.

## Outputs

For `evaluate`, default generated files include:

```text
outputs/research/classifier_evaluate.json
outputs/research/classifier_evaluate.md
outputs/research/classifier_evaluate.manifest.json
outputs/research/classifier_evaluate.predictions.parquet
outputs/research/classifier_evaluate.human_scores.parquet
outputs/research/classifier_evaluate.membership.parquet
outputs/research/classifier_evaluate.metrics.csv
outputs/research/runs/<run-id>/...
```

The development validation run uses the explicit output name
`outputs/research/classifier_evaluation.json`; its other files share that stem.
All generated outputs are ignored by Git. The run directory preserves the JSON,
source snapshots, configuration, dependency/runtime versions, input/model hashes,
seed, and hashed summary/Parquet/CSV attachments. The manifest is written last.
Failed executions receive failed run records; invalid CLI arguments exit before
a run starts. See [the baseline contract](research-baseline.md).

The score table is long-form: one row per `(prompt_id, source, model)`. It includes
the predicted class/index, human-class score/index, named class scores, margins,
margin units, candidate partition, discovery flag, and input-quality indicators.
Columns for classes absent from a model are null, not probability zero. For
example, a six-way model has no class named `AI`; its five AI classes are separate.

The headline `human_scores.parquet` has one row per reference story and a
`<model_id>_human_class_score` column for each selected model. These are values in
`[0,1]`, suitable for a display labeled **human-class model score**, not percentage
of human authorship. The metadata contains no paragraph-level authorship estimate.

## Exact input and decision policies

Only `storyscope.utils.feature_encoder.encode_features(..., mode="multi_hot")`
encodes model inputs. Phase 1B statistical decoding, conservative exclusions,
imputation, and text changes are not applied. All raw rows are scored, including
those with missing, n/a, unknown, or partially recognized answers. Metadata such
as source, title, and prompt ID is not a model feature.

Required feature columns must exist. Unexpected/duplicate columns are rejected,
as are model/variant/schema-order mismatches. Full uses 304 original features and
462 encoded columns; Narrative uses 265 and 410. Ordered encoded-column names and
the structural column-to-feature map are exported. An SHA-256 digest records each
encoded matrix as little-endian float32 in reference row order; the matrices can
be regenerated from the hashed input, taxonomy, and encoder snapshot.

Binary classes are `AI=0, human=1`. The native logistic output supplies the human
score; the human raw margin is log-odds. A score strictly greater than 0.5 predicts
human; exactly 0.5 predicts AI, matching the original sklearn interface.

Six-way classes are `claude=0, deepseek=1, gemini=2, gpt=3, human=4, kimi=5`.
Their scores use softmax over native class logits. The native predicted class is
preserved: float32 softmax can round very close logits into equal scores, so
recomputing argmax from displayed scores can lose the original decision. A six-way
human logit is **not** binary human-versus-AI log-odds. These label meanings are
declared by the upstream training code; the weights do not independently store
their literary/authorship meaning.

On a deterministic source-spanning sample, each execution checks native versus
sklearn outputs, score transforms, default decisions, and batch/single prediction
parity. Automated tests also verify raw-value preservation, reversed-row parity,
absence of source-label leakage, missing-value behavior, Narrative/Full column
alignment, and preservation of a constructed near-tie decision. Schema matching
alone cannot validate a reordered nominal taxonomy; released identity checks
protect the original mapping, and custom users must supply compatible semantics.

## Input-quality indicators

| Exported field | Meaning |
|---|---|
| `raw_missing_features` | Original feature cells missing before classifier encoding |
| `observed_na_features` | Literal raw `n/a` string markers; applicability remains unverified |
| `encoded_missing_columns` | NaN encoded columns, including missing or unmatched scalar answers |
| `encoded_na_scalar_columns` | Scalar `-1` sentinel columns |
| `nonempty_multiselect_all_zero_features` | Nonempty, non-`n/a` multi-select answers encoded entirely as zero |

Feature counts and encoded-column counts have different units. Multi-select
missingness can expand into several NaN columns. An entirely unrecognized
multi-select can become all zeros in the baseline; that does not establish
feature absence. Partially recognized answers may retain known selections and
escape the all-zero flag. These indicators are not a complete assignment audit;
use Phase 1B's source-specific quality catalogs for a fuller account.

Evaluation includes cohorts with/without encoded missingness and with/without
nonempty zeroed multi-selects. They describe selected input populations; they do
not explain causally why predictions differ. SHAP must later distinguish such
quality drivers from valid narrative-choice drivers.

## Membership reconstruction

`partitions.py` calls the unchanged title-matching and grouping helpers and
reconstructs the first split of `GroupKFold(n_splits=5)` in the current environment.
It preserves title grouping even where multiple prompt IDs share a title. It
does not repair the original trainer or refit any weights.

On the released table:

| Candidate partition | Rows |
|---|---:|
| candidate training | 49,067 |
| candidate test | 12,264 |
| excluded by original title filter | 244 |

Candidate train/test prompt overlap is zero. Discovery prompts contribute 492
candidate-training and 108 candidate-test rows. The reconstruction records the
trainer/helper hashes, library version, source order, row-order assumptions, title
collisions, and per-partition counts. Fewer than five matched title groups gives
an explicit unavailable reconstruction rather than inventing a test set.

Every row's `verified_model_membership` remains `unknown`. All evaluation results
have `verified_held_out=false`. Candidate train and candidate test are marked
`reconstructed_candidate`; full-reference, discovery, outside-discovery, and
quality-based cohorts retain mixed/unknown provenance. A known discovery split
is recorded separately as `published_partition=dev`; other original paper splits
are unknown locally. Original paper partitions would not themselves establish
membership of subsequently retrained weights.

The current reconstruction does not reproduce the upstream fix commit's claimed
held-out metrics. Neither interface agreement nor high reference scores resolves
that discrepancy. Group assignment can depend on environment and tie handling,
and saved training membership is absent; the actual reason is not established.
Do not infer membership from confidence, rename the candidate cohort held-out,
or create a fresh split of these already-scored rows and call it unseen data.

## Evaluation and calibration conventions

- Fixed default decisions; no threshold search or score optimization.
- Actual-by-predicted confusion matrices, per-class precision/recall/F1,
  accuracy, macro-F1, and balanced accuracy. Macro-F1 averages over all declared
  model classes, assigning absent-class F1 zero. Balanced accuracy averages
  recalls over observed true classes; sparse cohorts need care.
- Human-positive AUROC and average precision. For six-way models these use the
  human class versus all five other classes. They are undefined without both
  human and other examples; a one-class subset is not reported as perfect.
- Cross-entropy is the mean negative log of the native true-class score, clipped
  with float64 epsilon. Exported scores are not renormalized or recalibrated.
  Native float32 precision can produce scores exactly zero or one; clipping is
  necessary for finite scoring-rule diagnostics and is recorded.
- Binary Brier is mean `(human_score - human_indicator)^2`. Six-way Brier sums
  all six squared class errors before averaging and ranges from zero to two.
  These two conventions are not directly comparable.
- Ten fixed equal-width human-score reliability bins, counts, mean scores,
  observed human fractions, and expected calibration error (ECE). Empty bins are
  retained without dividing by zero. ECE is bin-dependent and can hide within-bin
  miscalibration; it is a diagnostic, not calibration certification.
- Evaluation gives each selected row unit weight. The original training class
  weights are not applied to evaluation. The reference case mix and class priors
  differ from arbitrary manuscript use.

The default 199 bootstrap draws resample whole prompt IDs with multiplicity.
Intervals cover accuracy, macro-F1, balanced accuracy, cross-entropy, Brier, ECE,
and class precision/recall/F1. Fewer than 30 distinct prompt groups suppresses
intervals. Degenerate intervals and undefined bootstrap draws remain explicit.
AUROC/AP currently have point estimates only. `--no-ci` disables sampling; only
the evaluate command with intervals enabled records randomness/seeds.

Intervals are pointwise, not simultaneous. They condition on these fixed weights
and assigned features; they do not address training-data reuse, assignment error,
repeated human authors, model uncertainty, or out-of-domain manuscripts. Calibration
on mixed/unknown membership can look much better than performance on unseen text.

## Python API

```python
from pathlib import Path
from storyscope.research.artifacts import load_taxonomy
from storyscope.research.classifiers import FixedClassifier, encode_raw_vectors

taxonomy = load_taxonomy(Path("data/taxonomy.json"))
model = FixedClassifier("binary_full", Path("data/models/binary_full.json"), taxonomy)
encoded = encode_raw_vectors(raw_feature_dataframe, taxonomy, "full")
prediction = model.predict_encoded(encoded)
human_scores = prediction.probabilities[:, model.human_index]
```

`predict_raw` is a convenience wrapper for the same encoding path. `EncodedVectors`
exposes the exact matrix, columns, structural feature mapping, and quality flags
for subsequent fixed-model explanations. Lower-level API calls do not create a
manifest automatically; use the CLI or the run-manifest wrapper for recorded work.

## Next step

Obtain an artifact-bound original training-membership manifest, or equivalent
evidence about the saved weights and training environment, before claiming
held-out validation. This remains unresolved; no model is retrained to conceal it.

The separate [fixed-model SHAP tools](fixed-model-shap.md) now explain these same
encoded inputs and weights. They check binary log-odds, all six class logits and
pairwise human/source contrasts; aggregate signed columns to taxonomy features;
and annotate input-review states without treating them as assignment accuracy.
Global importance names its cohort and aggregation policy.
[Correlation/redundancy analysis](feature-associations.md) is also implemented;
[global-importance uncertainty and cohort sensitivity](shap-importance-stability.md)
are also implemented using verified recorded SHAP caches.
