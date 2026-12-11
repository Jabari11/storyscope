# Reference feature association findings

The new correlation/redundancy layer covers all 61,575 reference stories and all
304 taxonomy features. It expands multi-selects into labeled response-option
components, giving 462 components and 106,491 component pairs. Across eight
cohorts, the recorded inventory contains 851,928 associations and 368,448
between-feature summaries. It preserves the original code, models and data.

See [methods and CLI/API](feature-associations.md). Association here describes
assigned features, not authorship probability, extraction truth or editorial
weakness. No model inputs were removed or classifiers retrained.

## Reproduction and verification

```powershell
python -m storyscope.research.redundancy inventory --output outputs/research/redundancy_inventory.json
python -m storyscope.research.redundancy inventory --output outputs/research/redundancy_inventory_repeat.json
python -m storyscope.research.redundancy pair --features AGENT_EMO_002 AGENT_EMO_009 --resamples 399 --output outputs/research/redundancy_emotion_channels.json
```

| Execution | Preserved run ID | Report SHA-256 |
|---|---|---|
| Inventory | `20261211T014644900865Z-62bf2fba9b6d` | `d1ba8e9819e5fdd99d82d1f0d5806578aba9af0856d493bd90429265d1e8ad7f` |
| Repeat inventory | `20261211T015012674382Z-5f948d64c17b` | `0974fac269b2d83cef90730dcb2246011d700be004ef31b9a0e2f5f32aefe739` |
| Emotion channel/mode pair | `20261211T014922707727Z-80262cb21648` | `03f4cee81eb3c0ecb56e9b55f28fe09631b5cab55502bd74a6dc5fbea8018344` |

The two inventories have identical substantive JSON, Markdown after normalizing
run IDs, and identical hashes for all six data exports. Both manifests report
stable inputs/sources and `reproduction_status=recorded`. All 52 released-baseline
identity checks passed. The inventory uses no randomness. The pair run uses 399
whole-prompt bootstrap draws with seed 1729.

All 104 repository tests pass, including 14 new association tests. Independent
verification compared 208 random/top component-cohort coefficients to SciPy or
NumPy calculations from decoded observations, checked their exact joint prompt
denominators and co-eligibility correlations, and independently regrouped 100
feature edges. All inventory exclusion arithmetic, quality totals, support rules,
cohort identities, and archived/latest/source/input hashes were also verified.
All 40 emotion-pair tables and joint denominators were checked independently;
the human bodily-channel interval was also reproduced using independent SciPy
coefficient calculations on the 399 prompt-bootstrap count tables.

The run archives are under `outputs/research/runs/<run-id>/`. Reports and data
exports share the command output stems above. Generated outputs remain ignored
by Git; this document preserves the substantive findings.

## Clear examples of overlapping measurements

Some closely related feature judgments remain highly associated within human
and individual AI sources, rather than appearing related only after pooling.
Examples from the exploratory inventory:

| Feature pair | Metric | All selected | Human | Range across individual AI sources |
|---|---|---:|---:|---:|
| STY_TON_002: Evaluative Commentary Density / STY_TON_020: Evaluative Stance Intensity | Spearman rho | 0.9871 | 0.9922 | 0.9818 to 0.9914 |
| REV_SUS_003: Resolution of Backward-Looking Mysteries / REV_SUS_009: Mystery Resolution Closure | Corrected Cramer's V | 0.9779 | 0.9804 | 0.9673 to 0.9852 |
| SIT_MET_002: Fourth-Wall Breaking / SIT_MET_104: Narrator Address Mode | Corrected Cramer's V | 0.9392 | 0.9286 | 0.8786 to 0.9672 |

Joint counts are respectively 61,513, 61,534 and 61,527 stories for all-selected,
covering all 10,272 prompt groups. These are selected descriptive examples, not
independent discoveries with multiplicity-adjusted significance. The coefficient
families differ and should not be ranked together as a universal redundancy scale.

This overlap is relevant when interpreting multiple model drivers as separate
literary findings. However, observed association does not show that two features
are interchangeable in the classifier. Nor does it distinguish genuine narrative
covariation from related taxonomy definitions or shared extraction decisions.
No feature removal or reallocation of SHAP credit is justified by this analysis
alone. Co-eligibility is also high for these pairs; missingness/applicability is
reported separately rather than folded into primary answer correlations.

## Emotional channels and dominant emotional mode are related, not identical

AGENT_EMO_009 has one dominant-mode category that combines **embodied sensations
and metaphors**. AGENT_EMO_002 instead permits several channels, including separate
bodily-physiology and metaphorical/environmental-imagery options. The pair analysis
retains all four dominant categories and all five channel options.

There are 61,167 jointly eligible stories: 10,067 human and 51,100 AI. The remaining
408 stories are excluded pairwise under strict decoding, with their response-status
counts preserved in the quality export. Selected point estimates are:

| Channel option versus the complete dominant-mode distribution | All-selected corrected V | Human corrected V |
|---|---:|---:|
| Explicit emotion words/labels | 0.3618 | 0.5326 |
| Bodily sensations or physiology | 0.4889 | 0.5134 |
| Metaphorical or environmental imagery | 0.7314 | 0.6891 |
| Actions and choices as emotional indicators | 0.0535 | 0.0724 |
| Dialogue content or tone revealing emotion | 0.3538 | 0.3987 |

For human stories, the pointwise prompt-bootstrap intervals are approximately
`[0.4983, 0.5283]` for bodily physiology and `[0.6757, 0.7013]` for metaphorical
imagery. These are unsigned association coefficients against the entire dominant
category distribution, not direct embodied-versus-behavioral contrasts or a test
of the difference between those two coefficients. The exports include all 40
component/cohort estimates, full labeled tables and intervals.

The human contingency table further illustrates the distinction:

| Dominant mode | Human stories | Bodily-physiology channel selected |
|---|---:|---:|
| Explicit emotion labels | 2,907 | 1,507 |
| Embodied sensations and metaphors | 3,962 | 3,531 |
| Behavioral cues and action only | 3,196 | 966 |
| Consistently ambiguous or suppressed | 2 | 0 |

The ambiguous/suppressed category is undersized; no category-specific conclusion
should rest on its two observations. A channel's presence does not necessarily
make it dominant. The physiology option itself includes examples such as trembling,
which can be externally observable. Thus even these labels do not cleanly separate
all interior sensation from all outward behavior. Text-evidence auditing is needed
to decide whether any particular assignment is sound; this table cannot establish
inconsistency or POV discipline.

This analysis does not replace Phase 1B's raw/matched/context-adjusted authorship
comparisons. It measures dependence between two extracted descriptions. Their
association, source prevalence differences, and SHAP importance remain separate
measurements. The current pair results are not additionally genre/POV adjusted.

## Source-mixture screens and limits

No pairs met the two prespecified exploratory screen thresholds: substantial
pooled signed association with opposite associations in at least two supported
sources, or strong pooled association with uniformly weak supported within-source
associations. That does not establish an absence of source-mixture effects.
Smaller changes, changes in one source, unsupported rare categories, and
genre/POV composition remain outside those screens. Inspect coefficients and
denominators in every relevant source and conditional cohort.

The inventory makes no significance claims. Pair intervals are pointwise and do
not correct for choosing features/options after inspecting results; prompt
resampling does not cover repeated authors or assignment errors. Missing,
not-applicable, unrecognized and partially recognized responses remain visible
but excluded from the primary association coefficients. Nominal values never
receive an invented numerical order.

Next is uncertainty and cohort sensitivity of fixed-model global SHAP importance,
using prompt resampling and explicit genre/POV reference populations. The original
held-out provenance discrepancy remains unresolved. Manuscript extraction,
text-evidence assignment auditing, external detectors, LDA and a GUI remain later
phases; no paid LLM calls or model retraining are introduced here.
