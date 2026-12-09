# POV and emotional expression: reference-corpus findings

Run: `20261209T051126963523Z-9cc3b3c2bfe6`. Statistical policy: `strict`. Bootstrap: 399 whole-prompt resamples; seed 1729.

This analysis concerns assigned narrative characteristics in the released short-story corpus. It does not measure percentages of authorship or editorial quality.

Embodied-dominant expression remains more common in AI stories after direct standardization for narrative person, focalization breadth, interior-access depth, free indirect discourse, and genre in the shared-support population. The adjusted difference is +33.6 percentage points (pointwise 95% interval +32.5 to +34.8).
Standardization retained 8,206 human and 46,828 AI stories in 77 shared contexts. This is a restricted overlap population, not an estimate for every story in the corpus.

Before standardization, embodied dominance in those same retained stories is 41.8% for humans and 82.3% for AI. Comparing the full-corpus raw gap to the adjusted gap also changes support and target weights; their difference is not a causal amount explained by POV.

## All dominant emotional-expression categories

| Category | Human, raw | AI, raw | Human, adjusted | AI, adjusted | Adjusted AI−human |
|---|---:|---:|---:|---:|---:|
| explicit_emotion_labels | 28.7% | 8.0% | 28.6% | 8.3% | -20.3 pp |
| embodied_sensations_and_metaphors | 38.8% | 80.8% | 45.1% | 78.8% | +33.6 pp |
| behavioral_cues_and_action_only | 32.5% | 11.1% | 26.3% | 12.9% | -13.3 pp |
| consistently_ambiguous_or_suppressed | 0.0195% | 0.0351% | 0.0% | 0.0092% | +0.0 pp |

Raw eligible denominators: 10,233 human, 51,320 AI. The ambiguous/suppressed category is rare; its estimates require particular caution.

## Narrative-context subsets

These are row-filtered marginal comparisons. Both arms must satisfy each stated condition. All category distributions, intervals, exclusions, and tests are retained in JSON.

| Context | Human n | AI n | Embodied H / AI | Behavioral H / AI | Explicit labels H / AI |
|---|---:|---:|---:|---:|---:|
| unfiltered | 10,233 | 51,320 | 38.8% / 80.8% | 32.5% / 11.1% | 28.7% / 8.0% |
| first_person | 4,345 | 17,864 | 32.0% / 78.5% | 33.5% / 10.8% | 34.5% / 10.7% |
| third_person | 5,701 | 33,425 | 43.5% / 82.1% | 32.1% / 11.3% | 24.4% / 6.6% |
| single_focal | 8,117 | 46,620 | 38.5% / 82.0% | 32.8% / 10.3% | 28.6% / 7.7% |
| interior_1_2 | 611 | 477 | 2.1% / 9.0% | 82.7% / 76.3% | 14.9% / 11.3% |
| interior_3 | 2,376 | 6,283 | 10.8% / 37.3% | 63.8% / 52.8% | 25.4% / 9.9% |
| interior_4 | 6,857 | 40,973 | 50.4% / 87.5% | 18.8% / 4.9% | 30.8% / 7.6% |
| interior_5 | 369 | 3,578 | 62.9% / 90.1% | 3.8% / 0.6% | 33.3% / 9.3% |
| fantasy | 665 | 4,012 | 49.6% / 86.0% | 23.0% / 7.5% | 27.4% / 6.5% |
| first_single | 4,133 | 17,658 | 32.0% / 78.5% | 33.8% / 10.8% | 34.2% / 10.7% |
| third_single | 3,906 | 28,948 | 44.9% / 84.2% | 32.2% / 9.9% | 22.9% / 5.8% |
| third_single_interior4 | 2,813 | 24,953 | 57.1% / 90.4% | 18.6% / 4.1% | 24.4% / 5.5% |
| fantasy_first_single | 179 | 848 | 35.2% / 83.0% | 21.8% / 6.1% | 43.0% / 10.8% |
| fantasy_third_single | 325 | 2,821 | 53.8% / 87.7% | 24.6% / 7.2% | 21.5% / 5.1% |
| fantasy_third_single_interior4 | 258 | 2,485 | 61.2% / 92.4% | 16.3% / 3.0% | 22.5% / 4.5% |
| third_single_fid_2_3 | 3,277 | 27,500 | 52.2% / 86.7% | 24.5% / 7.6% | 23.3% / 5.7% |

## Source-specific and matched-premise comparisons

Paired results compare each human original to its corresponding AI story. Matching controls the originating premise, not authorship, text, or all realized narrative choices.

| AI source | Raw embodied difference | Paired difference | Eligible pairs | Adjusted difference |
|---|---:|---:|---:|---:|
| claude | +28.7 pp | +28.8 pp | 10,219 | +20.0 pp |
| deepseek | +46.4 pp | +46.5 pp | 10,228 | +38.7 pp |
| gemini | +46.7 pp | +46.7 pp | 10,217 | +39.5 pp |
| gpt | +40.3 pp | +40.3 pp | 10,229 | +32.3 pp |
| kimi | +47.9 pp | +47.9 pp | 10,233 | +41.1 pp |

Paired transition matrices, multi-select additions/removals, and human-anchor POV/genre sensitivity comparisons are in the machine-readable results. Conditional matched subsets requiring both stories to share a characteristic select a different population from human-anchor subsets.

## Distinct, co-occurring emotional channels

The following channels are not mutually exclusive. Physiology and metaphor/environment are separate measurements; visible gestures/actions and emotional naming are not interchangeable.

| Feature / channel | Human | AI |
|---|---:|---:|
| AGENT_EMO_002: explicit emotion words/labels | 64.3% | 58.4% |
| AGENT_EMO_002: bodily sensations or physiology (e.g., heartbeat, nausea, trembling) | 59.6% | 74.1% |
| AGENT_EMO_002: metaphorical or environmental imagery reflecting mood | 50.2% | 89.0% |
| AGENT_EMO_002: actions and choices as emotional indicators | 98.6% | 98.1% |
| AGENT_EMO_002: dialogue content or tone revealing emotion | 68.9% | 48.6% |
| AGENT_EMO_012: bodily sensations or physiology (e.g., heartbeat, nausea, tight chest) | 68.4% | 88.2% |
| AGENT_EMO_012: facial expressions or gestures (e.g., frowns, smiles, posture) | 74.5% | 65.5% |
| AGENT_EMO_012: action choices and behavior (e.g., slamming doors, withdrawing, calling someone) | 86.0% | 59.7% |
| AGENT_EMO_012: metaphorical or environmental mirroring (weather, setting, or images echoing mood) | 47.1% | 87.3% |
| AGENT_EMO_012: dialogue content and tone (what and how characters speak) | 92.6% | 89.4% |

## Data-quality follow-up

All 44 binary features passed canonical, missing, not-applicable, and observed-value encoding/decoding checks. There are 22 literal yes-first, five no-first, and 17 nonstandard binary label sets; no shared meaning of code zero is assumed.

The 21,144 legacy partially recognized thematic-domain responses are preserved. The stricter statistical policy excludes additional uncertain aliases; it does not rewrite them.

| Source | Legacy partial | Source rows | Legacy partial rate | Strict partial |
|---|---:|---:|---:|---:|
| human | 2,936 | 10,239 | 28.67% | 3,027 |
| claude | 4,128 | 10,259 | 40.24% | 4,255 |
| deepseek | 3,351 | 10,272 | 32.62% | 3,456 |
| gemini | 3,307 | 10,261 | 32.23% | 3,413 |
| gpt | 4,128 | 10,272 | 40.19% | 4,262 |
| kimi | 3,294 | 10,272 | 32.07% | 3,407 |

Under strict decoding, the AI-minus-human partial-response difference is 7.04 percentage points (pointwise 95% interval 6.06 to 7.85; BY-adjusted q=3.7e-50). Frequent unrecognized terms include `memory/history`, `history/memory`, `death/mortality`, `war/conflict`, and `knowledge/truth/reality_stability`. These are schema/answer mismatches, not confirmed absence of legitimate themes.

In the pooled comparisons, source-associated missingness is detected after BY correction for 196 features, applicability markers for three, unrecognized answers for ten, and partial recognition for eight. These are correlated feature-level findings, not counts of independent extraction failures. Applicability markers are not independently verified against text.

The primary dominant-emotion feature has only 22 missing values and no unrecognized answers; its missingness association was not detected after correction (q=1). The co-occurring emotion-mode feature has 166 partial human responses versus 220 partial AI responses, so its complete-response population differs by source.

AGENT_EMO_002 raw complete-response denominators: 10,067 human and 51,100 AI.
AGENT_EMO_012 raw complete-response denominators: 10,230 human and 51,304 AI.

These diagnostics limit interpretation of thematic-domain and channel distributions. Missing or unknown answers can themselves be source-related inputs to the existing classifiers; later explanations must separate such data-quality drivers from narrative choices.

## Limits and interpretation

- Observational conditional associations; controls may be consequences of source, not causal confounders.
- Assignments are LLM-derived, not independently verified literary annotations.
- Common-support standardization changes the target population and excludes sparse contexts.
- Matched conditional both-story filters condition on both stories; human-anchor sensitivity answers a different question.
- Only development metadata supplies reliable source-specific lengths locally; main results are not length-adjusted.
- Pointwise percentile intervals are not simultaneous; significance flags use report-wide BY correction in named families.
- Prompt clustering does not account for repeated human authors; full author metadata is not yet joined.
- No conclusions about editorial quality, POV discipline, causal effects, or hybrid-authorship detection follow.

An association that survives these restrictions is not evidence of poor POV discipline, an editorial flaw, or AI authorship of a particular manuscript. The direct-standardization analysis conditions on recorded narrative choices and supports an observational diagnosis of this reference corpus.

Next: implement inference for the supplied binary classifiers with explicit membership-qualified validation, then fixed-model SHAP with verified human-class direction, log-odds units, and encoded-column aggregation. Keep classifier use separate from statistical decoding.

## Reproduction and validation

Methods and CLI commands: [reference-statistics.md](reference-statistics.md). Original baseline: [research-baseline.md](research-baseline.md). Phase 1A was committed at `4bd2d27` before Phase 1B started.

| Output | Recorded run | Bootstrap draws |
|---|---|---:|
| reference_quality | `20261209T051127957452Z-8e662012d0f6` | 199 |
| reference_comparisons | `20261209T051126963625Z-e043c9015891` | 199 |
| reference_matched | `20261209T051126962837Z-ae33e0c6880d` | 199 |
| pov_emotion | `20261209T051126963523Z-9cc3b3c2bfe6` | 399 |

Machine-readable JSON, concise summaries, CSV rankings, and preserved manifests are local generated artifacts under `outputs/research/`; they are not committed dataset copies. Each run archives exact execution sources and hashes its report and summary attachments. Re-run the documented commands to regenerate them after a clone. The code and numeric controls recorded by each manifest define its execution, including any uncommitted source snapshots.

Validation: 57 automated tests pass. The full exports contain 1,824 ordinary feature/source comparisons, 1,520 matched comparisons, and 743 prespecified study contrasts (719 raw/matched/anchored plus 24 standardized). All 44 binary contracts passed. Independent checks verified all report/manifest/source/attachment/input hashes, status totals, comparison denominators, and transition-matrix totals. The pinned upstream baseline still matches. A length-filter smoke test selected 44 human and 193 AI stories from the available 600-row development length coverage.
