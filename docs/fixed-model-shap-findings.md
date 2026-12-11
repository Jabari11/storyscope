# Fixed-model SHAP validation and initial findings

Exact fixed-weight SHAP now provides signed local contributions and source-specific
global importance for the supplied Full and Narrative binary and six-way models.
The original encoder, classifiers and upstream SHAP script remain unchanged.
Neither analysis execution trains a model or makes LLM calls. See
[methods, CLI and Python API](fixed-model-shap.md).

## Reproduced execution

```powershell
python -m storyscope.research.explain --all-classes --output outputs/research/classifier_shap.json
python -m storyscope.research.explain --all-classes --output outputs/research/classifier_shap_repeat.json
```

Both executions sampled the same 100 eligible prompt groups with seed 1729 from
10,272 groups / 61,575 stories. They retained 599 stories: 99 human and 100 from
each AI source. One selected group lacks a human story; it was retained without
inventing a partner. Local examples use original corpus order, not score selection.

| Execution | Preserved run ID | Report SHA-256 |
|---|---|---|
| First | `20261210T040300594742Z-f2e0784feafd` | `113980b53c84b7d09da41c958b16aac208af3b9724dc64a1d8e678d772c3043b` |
| Repeat | `20261210T040418887824Z-4d6c25a5bff1` | `d21713042d96c9fbc934eed3fb23323375e77641834ca8aba80160b5f13b2aa0` |

The JSON reports match after removing their run IDs, and Markdown matches after
normalizing those IDs. All eight data attachment hashes match exactly between
runs. Both manifests have `reproduction_status=recorded`, unchanged execution
sources/inputs during execution, and 54 matched released-baseline checks. Archives
are under `outputs/research/runs/<run-id>/`; convenient copies share each output
stem. Generated outputs are ignored by Git; this document records the findings.

Each execution exports 24 targets: one binary human log-odds target per binary
model, plus six logits and five human/source log-odds contrasts per six-way model.
That yields 14,376 full contribution vectors at both encoded and taxonomy levels,
143,760 ranked local-driver records, and 47,796 source/cohort feature-ranking rows.
Raw assignments, encoded inputs, schema mappings and review annotations are saved.

## Numerical validation

Every native class and exported contrast/aggregate reconstructs its raw margin.
Native maximum absolute residuals across the 599 stories are:

| Model | Native outputs checked | Maximum absolute residual |
|---|---:|---:|
| Binary Full | 1 | 0.0000247453 |
| Six-way Full | 6 | 0.0000253260 |
| Binary Narrative | 1 | 0.0000211676 |
| Six-way Narrative | 6 | 0.0000141321 |

The configured tolerance is `1e-4 + 1e-5 * abs(margin)`, with float64 summation.
Residuals are retained rather than redistributed. Binary contributions use human
log-odds; six-way logits are not binary log-odds. Pairwise human/source log-odds
come from subtracting source attributions and bases from the human's.

All 90 repository tests pass, including 13 new SHAP tests. They cover actual
released weights, comparison with explicitly configured SHAP TreeExplainer,
all-class additivity, class direction, pairwise identities, batch/order/cohort
invariance, hand-computed multi-select cancellation/ranking, input review,
sampling, failed runs and archived/latest outputs.

An independent integration check verified raw cohort identities against the
original table, seeded prompt selection, all archived/latest/source/input hashes,
all 14,376 vectors, exact native class decisions, score transforms, signed
column-to-feature aggregation, every source-specific ranking, and every exported
top-driver ordering. Direct native TreeSHAP checks on a deterministic row sample
also matched exported values and bases exactly.

## Initial descriptive importance

On this sampled mixture, the largest binary Full feature magnitude is Figurative
Device Density, followed by Post-Climax Denouement Length and Lexical Register and
Consistency. The binary Narrative model's leading features are Thematic
Explicitness and Moralizing, Post-Climax Denouement Length, and Density of
Figurative Language in Character Depiction.

Narrative excludes the taxonomy's Style dimension; other dimensions still contain
style-related judgments. Its name should not be interpreted as the removal of
every stylistic consideration from the classifier.

Features related to the earlier emotional-expression question have these sampled
binary importance ranks and mean absolute contributions:

| Feature | Full rank / 304 | Full mean absolute contribution | Narrative rank / 265 | Narrative mean absolute contribution |
|---|---:|---:|---:|---:|
| AGENT_EMO_002: Modes of Conveying Emotions | 26 | 0.2996 | 13 | 0.4779 |
| AGENT_EMO_009: Dominant Emotional Expression Mode | 211 | 0.0348 | 161 | 0.0626 |
| PER_POV_001: Dominant Narrative Person | 110 | 0.1098 | 108 | 0.1117 |

These magnitudes are binary human-log-odds contributions on this cohort. The two
models have different fitted functions, so the values are not interchangeable
literary-strength measurements. AGENT_EMO_002 aggregates several multi-hot
columns by signed summation before absolute value; it is not one embodied-emotion
indicator. Six rows have input-review flags for that feature in each variant.

Distribution separation and classifier reliance answer different questions. A
feature can be statistically associated with source yet add little to these
models after their other inputs. These ranks do not replace the Phase 1B
raw/matched/context-adjusted emotion study, establish POV discipline, or imply
that a feature is independently causal. Correlation and redundancy remain to be
investigated directly.

## A local contribution is only one part of the prediction

For the GPT reference story at prompt 5715, binary Full gives human-class score
`0.002895` and raw human log-odds approximately `-5.8420`. Its SHAP base is
approximately `+0.0950`. Selected taxonomy contributions are:

| Feature | Signed human-log-odds contribution |
|---|---:|
| AGENT_EMO_001: Explicit emotion naming | +1.2230 |
| SIT_MET_303: Thematic explicitness and moralizing | -1.2213 |
| STY_ALL_015: Lexical register and consistency | -1.1733 |

These are individual terms among all 304 taxonomy features. The complete signed
sum plus base reconstructs the margin. The positive emotion-naming term neither
makes the whole story human-classified nor shows that adding/removing emotion
labels would cause that score change. The score is a model output, not an
estimate that 0.2895% of the story was human-authored.

## Limits and next steps

The sampled input-review table flags 800 story/feature cells in each variant,
spanning 88 features. These are raw-response/encoding review flags, not verified
extraction mistakes. This sample contains no disagreement between eligible strict
decoding and baseline encoding; that does not establish assignment truth or
agreement throughout the full corpus. Contributions on flagged cells cannot
separate the causal effect of input quality from the feature's entire encoding.

The selected cohort is not an external SHAP background. Native path-dependent
expectations use saved tree covers, including training-weight/Hessian effects.
Global importance uses one unit of weight per selected story, preserves the case
mix, and currently has no confidence intervals or rank-stability estimates.

Training membership and the upstream performance discrepancy remain unresolved.
None of these results establishes held-out validity, calibration on manuscripts,
authorship percentages, assignment accuracy, or editorial weakness. Novels,
chapters, scenes and collaborative fiction remain outside the original domain.

Next: analyze correlations/redundancy within sources, then assess global importance
under prompt resampling and genre/POV-matched cohort choices. Text-evidence auditing
and manuscript extraction remain later phases, requiring separately recorded
extraction policies rather than changes to the baseline classifier.

Follow-up: [the full-corpus association layer is now implemented](feature-association-findings.md),
including within-source relationships and the emotional-channel/mode investigation.
