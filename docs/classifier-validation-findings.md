# Fixed-classifier reference-corpus findings

All four supplied models now run against the 61,575 released reference vectors,
producing 246,300 predictions. The original encoder and weights are unchanged.
Interface agreement and reproducible scoring pass; **verified held-out validation
remains unresolved**. These results do not estimate manuscript authorship shares.

## Recorded execution

```powershell
python -m storyscope.research.classification evaluate --resamples 199 --output outputs/research/classifier_evaluation.json
```

- Run: `20261210T000534433022Z-e297c212bfbf`.
- Bootstrap seed: `1729`; 199 whole-prompt resamples for pointwise intervals.
- Preserved manifest: `outputs/research/runs/20261210T000534433022Z-e297c212bfbf/manifest.json`.
- Report SHA-256: `676329d083820a024ea224c14d96eac5d4b46c8988ba9b541ffe6d5fe902a250`.
- Released-baseline identity: all 54 selected checks matched.

Generated JSON, Markdown, metrics CSV, score Parquets, and candidate-membership
Parquet are available under `outputs/research/classifier_evaluation.*`. Outputs
are ignored by Git; this document preserves the substantive findings. The archive
contains the execution sources, runtime versions, input/model fingerprints,
configuration, working-tree state, and hashed attachments.

## Descriptive discrimination and the unresolved discrepancy

Macro-F1 below uses native default predictions and all declared classes. The last
column transcribes the retraining commit's reported held-out macro-F1, from local
Git history at `070f5cf119ef7e8deaee8af67eaaf673d2af5e94`. It is a different
provenance claim, not an independently verified comparator on identical rows.

| Model | All reference rows | Reconstructed candidate test | Upstream claimed held-out |
|---|---:|---:|---:|
| Binary Full | 0.992299 | 0.993981 | 0.962 |
| Binary Narrative | 0.988189 | 0.990012 | 0.942 |
| Six-way Full | 0.954460 | 0.960016 | 0.776 |
| Six-way Narrative | 0.939683 | 0.944885 | 0.703 |

The current title-matching helper and first five-fold GroupKFold split yield
49,067 candidate training rows, 12,264 candidate test rows, and 244 excluded rows.
Candidate training and test have no overlapping prompt IDs, but 139 story titles
span multiple prompt IDs. The reconstruction retains the original title grouping.
Discovery prompts contribute 492 candidate training and 108 candidate test rows.

No saved artifact-bound training-membership manifest establishes which rows fitted
these weights. Every exported row therefore has
`verified_model_membership=unknown`, and every evaluation cohort has
`verified_held_out=false`. Full-reference metrics mix unknown membership;
reconstructed candidate-test metrics do not establish unseen performance.

The discrepancy is material and remains unexplained. Split reconstruction can
depend on library versions and tie handling; actual fit provenance is unavailable.
These are limitations, not demonstrated explanations for the difference. High
scores, interface agreement, and narrow bootstrap intervals cannot resolve it.
No fresh split, threshold search, recalibration, or retraining was used to make
the scores resemble the upstream claims.

## Input quality remains visible during scoring

The classifier consumes raw values through the unchanged encoder. Statistical
normalization and Phase 1B exclusions are not applied. The following totals count
feature cells or encoded columns across stories, **not affected stories**:

| Indicator | Full | Narrative | Unit |
|---|---:|---:|---|
| Missing raw values | 15,962 | 13,592 | Feature cells |
| Literal raw `n/a` markers | 9,995 | 9,993 | Feature cells |
| Encoded NaN values | 25,314 | 21,987 | Encoded columns across rows |
| Scalar `-1` values | 9,475 | 9,474 | Encoded columns across rows |
| Nonempty multi-selects encoded entirely as zero | 638 | 638 | Feature cells |

Full uses 304 features expanded to 462 columns; Narrative uses 265 expanded to
410. The same input totals apply to binary and six-way models of each variant.
All-zero multi-select encodings are not confirmed absence; partially recognized
answers can retain known selections and escape this indicator. These flags are
diagnostics rather than assignment-validity judgments or causal explanations.

## Verification and interpretation

The 77-test suite passes. Tests cover class direction, raw-value preservation,
schema rejection, metadata exclusion, batch/single and reversed-row parity,
missing/unknown inputs, hand-computed metrics, prompt-cluster reproducibility,
CLI exports, and a near-tie six-way decision that rounded probabilities can hide.
Native/sklearn scores and batch/single predictions agree on the deterministic
source-spanning sample for every supplied model.

An independent export check verified archive/latest hashes, preserved source
hashes, current input hashes, unique score keys, all 246,300 score rows, declared
class mappings, native decision/score transforms, membership counts, and diagnostic
totals. Independently recomputed confusion matrices and macro-F1 match the report.

Human is binary class 1 and six-way class 4. Binary margins are human log-odds;
six-way margins are class logits. Human-class scores retain the original model
outputs. Calibration diagnostics describe the reference case mix with unknown
membership; they do not certify performance on novels, chapters, scenes, or
collaborative fiction. Bootstrap intervals condition on fixed weights and assigned
features, and do not account for annotation errors or training reuse.

The next implementation increment is fixed-model SHAP using these exact encoded
inputs and model hashes. It should verify units and additivity, aggregate expanded
columns to taxonomy features, and distinguish missing-input effects from literary
features. Local contributions and cohort-defined global importance must remain
separate from prevalence and assignment validity. Resolving held-out performance
requires provenance evidence for the supplied weights. See
[the implementation and metric conventions](classifier-inference.md).

Follow-up: [fixed-model SHAP is now implemented](fixed-model-shap-findings.md).
The held-out provenance limitation above remains unresolved.
