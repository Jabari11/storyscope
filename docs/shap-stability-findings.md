# Fixed-model global SHAP stability findings

The uncertainty/cohort layer now reuses verified fixed-model SHAP vectors to
estimate prompt-resampling variability, rank perturbation, conditional-population
changes and human-reference genre/POV standardization. Local contributions,
classifier weights and extraction assignments remain unchanged. See
[methods and CLI usage](shap-importance-stability.md).

## Recorded executions

```powershell
python -m storyscope.research.explain --max-prompts 500 --no-contrasts --output outputs/research/shap_sensitivity_cache.json
python -m storyscope.research.shap_stability --shap-manifest outputs/research/shap_sensitivity_cache.manifest.json --output outputs/research/shap_stability.json
python -m storyscope.research.shap_stability --shap-manifest outputs/research/shap_sensitivity_cache.manifest.json --output outputs/research/shap_stability_repeat.json
```

The larger cache contains 2,997 stories from 500 uniformly sampled prompt groups:
497 human stories and 500 from each of five AI sources. Three groups lack a human
story and are retained without inventing counterparts. Native SHAP was computed
once for this cache. Both uncertainty executions reuse it, with 399 common
whole-prompt bootstrap draws and seed 1729.

| Execution | Preserved run ID | Report SHA-256 |
|---|---|---|
| Fixed-SHAP cache | `20261211T021611458574Z-adfc320dd1c0` | `581324f5a0b019400e686cf4b8fce0b4992a9ea3c814058457f6221ca8bc9234` |
| Uncertainty | `20261211T021957727495Z-da3a73c43f8c` | `4ba684e4fa4304a1e63b864c24d4ba364f40dbef9fd1481cb2fb734303ca15b6` |
| Repeat uncertainty | `20261211T022318040405Z-80bdca25bcdd` | `50251c13ec73c9030328ebb7d7bb3da2b77af602669ceb769f0b87bfac857f17` |

The two uncertainty reports are substantively identical after removing run IDs;
Markdown is identical after normalizing them. All nine data-export hashes match.
Both manifests report stable inputs/sources, `reproduction_status=recorded`, and
54 matched released-baseline checks. Archives are under
`outputs/research/runs/<run-id>/`. Generated outputs are ignored by Git; this
document records the substantive results.

The outputs contain 63,728 ordinary feature/cohort/source estimates, 54,624
conditional-cohort contrasts, 20,484 matched-population estimates, and 20,484
matched contrasts. Exact cohort membership, common-support strata, point weights
and all 399 x 500 prompt multiplicities are preserved.

## Validation

All 119 repository tests pass, including 15 new uncertainty/cache tests. These
cover prompt multiplicity with unequal group sizes, shared-draw covariance, tied
positive top-k membership, zero importance, empty/small populations, dynamic human
stratum masses, unsupported/empty comparison cells, distinct-prompt cell support,
human-reference support for standardized intervals, corrupt cache rejection,
target units, reproducible outputs and failed runs. A constructed composition
example has raw human/AI means 1.4 and 2.6, with standardized AI mean 1.4; its
bootstrap human target distribution varies rather than being held artificially
fixed.

Independent integration checks verified all report/archive/source/input hashes,
recreated the saved seeded prompt multiplicities, and recomputed all-source and
human magnitude/signed intervals and rank frequencies for all four models from
row-level vectors. They also checked every matching population's point estimates
and weight concentration, the shared-draw first-person human contrast, and the
binary Narrative pooled-AI standardized intervals and standardized-minus-human
contrast. Sparse-case suppression, unique keys and numerical bounds passed.

## Stable inclusion does not imply a fixed internal order

On the entire sampled source mixture, selected binary human-target results are:

| Model / feature | Mean absolute contribution | Pointwise 95% interval | Bootstrap rank range | Positive top-10 frequency |
|---|---:|---|---|---:|
| Full / STY_FIG_001: Figurative Device Density | 1.5907 | [1.5684, 1.6148] | [1, 1] | 1.000 |
| Narrative / SIT_MET_303: Thematic Explicitness and Moralizing | 1.4598 | [1.4389, 1.4817] | [1, 1] | 1.000 |
| Narrative / AGENT_ATTR_024: Figurative Language in Character Depiction | 1.2889 | [1.2605, 1.3171] | [2, 3] | 1.000 |
| Narrative / PLT_MOR_007: Post-Climax Denouement Length | 1.2693 | [1.2262, 1.3044] | [2, 3] | 1.000 |

These are magnitudes in each binary model's human-log-odds output, not direction
of a human/AI association or an authorship percentage. Frequencies summarize the
399 empirical draws, not the probability that a feature is truly important.
Intervals and rank ranges are pointwise/perturbation summaries, not simultaneous
feature-order guarantees.

The population also matters. On the 497 human stories, Narrative ranks character-
depiction figurative language first (mean magnitude 1.7432), and thematic
explicitness/moralizing second (1.6687). Both have bootstrap rank ranges [1, 2]
and top-10 frequency 1.000. Thus stable top-ten inclusion and uncertain ordering
can coexist, and a rank on the five-AI-to-one-human mixture need not equal the
rank on human reference stories.

## Conditional populations and sparse groups

| Population | All-source stories | Human stories |
|---|---:|---:|
| All selected | 2,997 | 497 |
| First person | 1,017 | 200 |
| Third person | 1,971 | 291 |
| Fantasy | 221 | 32 |
| Fantasy / first person | 24 | 4 |
| Fantasy / third person | 196 | 28 |
| Single focal character | 2,671 | 398 |

Fantasy/first-person has only 15 distinct prompts across all sources, and no
intervals or rank perturbation summaries are reported for any of its source cases.
Human fantasy/third-person has 28 prompts and is also suppressed under the
30-prompt rule. Human fantasy has 32 prompts: intervals are available, but this
remains a small population. For example, Narrative character-depiction figurative
language has human-fantasy magnitude 1.8109 with interval [1.3957, 2.2863], much
wider than its all-human interval [1.6394, 1.8397]. This is not evidence that genre
causes that importance change.

For Narrative human reference stories, the point rank correlation with all-human
ranks is 0.9876 for first person and 0.9958 for third person. These broad rank
similarities can coexist with changes near the top-ten boundary. They are
descriptive correlations across feature ranks, not classification-performance
metrics or a test of POV discipline.

## Genre/POV standardization has explicit coverage

Common support uses the extracted primary genre and dominant narrative person,
with at least five stories and five distinct prompts in each retained human/AI
cell. Human references differ by AI comparison because support is assessed
separately:

| AI population | Retained human stories | Human coverage | Retained AI stories | AI effective rows |
|---|---:|---:|---:|---:|
| Pooled AI | 459 | 92.4% | 2,404 | 2,261.8 |
| Claude | 452 | 90.9% | 487 | 450.6 |
| DeepSeek | 452 | 90.9% | 469 | 409.3 |
| Gemini | 459 | 92.4% | 485 | 434.3 |
| GPT | 444 | 89.3% | 478 | 440.2 |
| Kimi | 459 | 92.4% | 471 | 451.3 |

Effective rows measure point-weight concentration, not independent prompt/author
counts. These populations exclude unsupported or ineligible cells; they do not
represent every sampled human story, much less an arbitrary manuscript genre.
Pooled AI retains its within-cell source mixture rather than equalizing AI sources.

Human stratum proportions are recomputed in each bootstrap draw on the original
fixed support. The pooled-AI comparison is defined in all 399 draws. Claude and
GPT each have one undefined draw, Kimi has three, and DeepSeek/Gemini have none.
These draws are explicitly excluded under the declared valid-draw rule; empty
AI cells with positive human mass are not silently dropped or imputed.

For the Narrative emotional-channel feature AGENT_EMO_002, mean absolute
contributions on the pooled-AI overlap are:

| Population | Mean magnitude | Pointwise 95% interval |
|---|---:|---|
| Human overlap | 0.5952 | [0.5570, 0.6312] |
| Raw AI on that overlap | 0.4364 | [0.4202, 0.4525] |
| AI standardized to the human genre/POV distribution | 0.4381 | [0.4205, 0.4551] |

In this sample the reweighting changes that AI point magnitude only slightly.
This concerns the summed contribution of all five emotional-channel options,
not embodied emotion alone. It neither resolves the original authorship
association question nor says those options are assignment-correct, editorially
weak, or unaffected by POV. Magnitude differences and signed model lean are
separate quantities, and this is descriptive population standardization rather
than causal adjustment.

## Limits and next work

All uncertainty conditions on the fixed supplied weights, assigned features,
cached sample and path-dependent SHAP policy. It does not account for extractor
mistakes/instability, repeated human authors, training-set reuse, alternative
backgrounds or unseen-manuscript calibration. There is no finite-population
sampling correction, simultaneous interval guarantee or significance-discovery
claim. Post hoc choice of features/cohorts adds selection uncertainty.

The original held-out membership discrepancy and corpus-wide reliable length
coverage remain unresolved. No paid LLM calls, classifier retraining, LDA, external
detector requests or GUI were introduced. The next recommended step is a Phase 1
readiness review and a concrete design for manuscript ingestion and evidence-
supported assignment auditing, preserving these limitations and the original
baseline before implementing later-phase extraction.
