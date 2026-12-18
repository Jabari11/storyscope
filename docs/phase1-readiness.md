# Phase 1 closeout and current roadmap

Phase 1's local reference-analysis tooling is implemented and suitable for
controlled research. This is a qualified readiness statement: held-out model
validity and textual feature-assignment accuracy remain unestablished. The goal
continues to be understanding human-authored, AI-assisted fiction, not optimizing
human-class scores or automatically rewriting prose.

This is the current roadmap. Earlier findings are historical records of their
specified runs; their old "next step" paragraphs do not supersede this document.
See [reproduction and archive verification](phase1-reproduction.md) and the
[next-phase implementation slices](manuscript-research-plan.md).

Phase 1 closeout was approved and committed by the owner as `b3e545e`.
[Offline Phase 2](phase2-offline.md) is now implemented; the
[live pilot](phase2-extraction-pilot.md) awaits configuration/budget/sharing review.
Remaining upstream provenance and length/author-adjusted analyses do not block it.

## Implemented foundation

| Capability | State and evidence |
|---|---|
| Frozen baseline | Original taxonomy, source, prompts, configurations and all four model files remain pinned and unchanged; [contract](research-baseline.md) |
| Taxonomy and raw vectors | 304 features / 10 dimensions / five response types; 61,575 reference rows; [baseline](research-baseline.md) |
| Data quality and statistics | Raw/strict-decoded values, source-specific quality states, distributions, effect sizes, prompt intervals and declared multiplicity policies; [methods](reference-statistics.md) |
| Conditional and matched-premise comparisons | Genre/POV/interiority filters and human/AI prompt counterparts, explicit exclusions and support; [emotion findings](pov-emotion-findings.md) |
| Fixed inference | All four supplied models, native decisions, human-class scores and descriptive membership-qualified evaluation; [validation](classifier-validation-findings.md) |
| Local and global explanations | Exact fixed-model TreeSHAP, class units/direction, signed taxonomy aggregation, input-review annotations; [methods](fixed-model-shap.md) |
| Correlation/redundancy | Typed component associations, within-source estimates, common eligibility and source-mixture screens; [findings](feature-association-findings.md) |
| SHAP uncertainty and reference populations | Shared prompt draws, pointwise intervals, rank/top-k perturbation, genre/POV overlap standardization; [findings](shap-stability-findings.md) |
| Full published metadata | All original split files imported separately; every reference row has a length and metadata join; some AI prompt-origin author fields remain null; see below |
| Reproduction tooling | Separate pinned numerical environment, clean installation/test run, archive verifier and rendered offline extraction prompts |

## Closeout validation

The isolated Windows/CPython 3.13.7 environment installed the separate 25-package
pin set successfully. `pip check` found no broken requirements, and the final
frozen suite passed **135 tests in 102.054 seconds**. The saved log, validation
receipt and wheel-install report are under `outputs/research/environments/`.

A clean-environment replay scored all 61,575 vectors with all four supplied
models. Its 246,300 prediction rows, headline human-score table and reconstructed
membership table have the same data hashes as the earlier recorded evaluation.
The replay run is `20261211T043852818090Z-65d843bf7860`; its report SHA-256 is
`506c5cb10bf6c332f4aba08ceeff98961be8209edd60771620c521419ba93c7c`.
This verifies numerical/export reproduction, not held-out accuracy.

The closeout verifier passed all **18 selected production archives**, including
765 archive/convenience-file checks and 91 bound-input checks across those runs.
Its own archive and bound inputs were then verified independently. The run is
`20261211T044750352970Z-8a81a1dc6dc9`; report SHA-256
`02e6d30c61dac0aebae6d89ea9a34129175d7f0bfb7da0a30b0a178d506ae42c`.
The report is `outputs/research/phase1_verification.json`. It preserves public
API snapshots, source-download/install receipts, the final test log and the
dependency pin as passive evidence attachments. Intentional failures and
superseded unstable development runs are not promoted to successful records.

Metadata validation independently compared all 10,272 published prompt rows and
all 10,239 human reference counts to the source files. It also checked 320 sampled
AI lengths using a separate regex implementation and verified their UTF-8 text
hashes. These checks establish import/count consistency, not literary assignment
truth or equivalence of the human/AI count conventions.

Binary scores use human class 1; six-way human is class 4. Binary SHAP contributions
are human log-odds; six-way outputs are class logits or explicitly named pairwise
human/source log-odds. Scores are not percentages of authorship. Feature prevalence,
classifier reliance, contribution uncertainty and assignment validity remain
different measurements. LDA/PCA projections remain deferred.

## Main research conclusions and their boundaries

- The assigned embodied-dominant emotional mode is more common in AI rows, including
  after the original POV/focalization/interiority/FID/genre standardization on
  shared support. The original pooled adjusted gap is +33.6 percentage points.
  That study is not length-adjusted and does not validate the assignments or show
  a cause of AI classification.
- The dominant emotional-mode category combines sensations and metaphors; the
  channel features distinguish bodily physiology, imagery, behavior, dialogue and
  explicit labels. These are related but nonidentical judgments. For example,
  physiology's taxonomy examples include externally observable trembling.
- Some taxonomy measurements strongly overlap within sources. Several important
  model features also involve style-like judgments outside the excluded Style
  dimension. Narrative is not a guarantee that every stylistic consideration was
  removed.
- Rankings depend on population. Stable top-ten inclusion does not imply certain
  internal ordering, and sparse genre/POV subsets need suppressed or cautious
  inference. Prompt uncertainty does not cover author identity, assignment errors,
  different SHAP backgrounds or training uncertainty.
- A model's consistent explanation is not evidence that its input assignments are
  correct or that the identified convention is an editorial weakness.

## Metadata gap: coverage resolved

The public [StoryScope dataset](https://huggingface.co/datasets/jjrussell10/storyscope)
was retrieved at immutable revision
`befcb672d8b2c8d42a952fa6e40aa723290ff4ea`. Its feature-table SHA-256 matches the
bundled table. All four downloaded story files were checked against published
LFS content hashes and a separate [source profile](../storyscope/research/reference_sources/hf_storyscope_befcb672.json).
The files total 810,130,317 bytes (about 773 MiB), stored under ignored research
outputs rather than replacing shipped data.

The import joins all 10,272 prompt IDs and covers all 61,575 reference rows:

| Source | Rows with source-specific lengths |
|---|---:|
| Human | 10,239 |
| Claude | 10,259 |
| DeepSeek | 10,272 |
| Gemini | 10,261 |
| GPT | 10,272 |
| Kimi | 10,272 |

The metadata preserves 3,047 recorded human-author labels and 698 anthology
labels. On AI rows these identify the human prompt origin, not an AI author.
Author labels have not been independently disambiguated. The published splits
contain 7,383 train, 1,405 validation, 1,384 test and 100 discovery prompts.
All 10,239 human reference rows have author/anthology labels. A total of 164 AI
rows lack prompt-origin author/anthology labels; those unknowns must not be merged
into one fictitious author or silently treated as independent known authors.

Human lengths are published counts; AI lengths are whitespace-token counts of
their corresponding source texts. Those conventions are not independently shown
to be equivalent. No human length was assigned to an AI row. The importer exports
the accepted source-specific length format, text hashes for measured AI texts,
raw metadata fields and an explicit unknown model-membership column.

The import run is `20261211T042927877112Z-f2e610ec97be`; report SHA-256
`0a58ad62be38800d83ab99d05cdec23d370dd5bd4a4f629c749cc4f373d3e3e1`.
Convenient copies are `outputs/research/reference_metadata.*`. Full coverage does
not retroactively length-adjust earlier studies or author-cluster their intervals.
A fixed 3,000–8,000-count comparison validates integration with the existing
statistical CLI; it is a length-window sensitivity, not full length adjustment.
It retains 5,318 eligible human and 23,242 AI dominant-emotion assignments. The
assigned embodied-category gap is +40.7 percentage points (pointwise interval
+39.5 to +42.0); this remains a marginal assigned-label comparison within a window,
not a new joint POV/interiority/genre/length-adjusted result.

## Extraction gap: mechanically characterized, accuracy still open

The offline contract audit renders ten original prompts for a synthetic fixture,
preserving both prompts and the unchanged extractor source. It makes no provider
calls and generates no feature assignments. It confirms:

- Seventeen binary definitions conflict with the prompt's literal yes/no rule.
- Three features show only their first ten choices.
- Taxonomy detection guidance is not transmitted as a feature field for all 304
  definitions.
- A raw null normalizes to `n/a`, losing missing-output versus applicability state.
- The original prompt builder truncates story text after 280,000 characters.

These are review targets, not proof that individual corpus assignments are wrong.
Nor is the exact extraction configuration that generated the released table
independently established. The original implementation stays unchanged. Later
experimental prompts and auditing must have separate identities and preserve raw
responses before baseline normalization.

The contract audit run is `20261211T042930831260Z-4ef415e77cc3`; report SHA-256
`faaab045ae77b5140b2a1f477ba6bf5635d0eb994ef81b4443e0a76b8dc543c8`.
Convenient copies are `outputs/research/extraction_contract.*`.

## Current gap register

| ID | Gap and present status | Exit evidence / next action | Blocks |
|---|---|---|---|
| G01 | Released-weight training membership and performance discrepancy remain unresolved | Artifact-bound fit membership, filtering/order, environment and evaluation record; draft questions below | Verified held-out accuracy/calibration claims, not offline tool development |
| G02 | Corpus-wide length coverage and available author metadata **recovered** by pinned import | Use source-specific measurements and an explicit policy for missing prompt-origin labels; plan analyses that consume the metadata | Earlier findings remain unadjusted until rerun under a specified new protocol |
| G03 | Assignment accuracy on prose remains unassessed; baseline prompt risks are catalogued | Source-linked evidence, manually reviewed text/feature labels, and fixed-config repetition study | Trustworthy manuscript-level diagnosis |
| G04 | Live extraction provider/model, budget and permitted text-sharing scope are not selected | Review a concrete small pilot and recorded configurations before external calls | Live/paid extraction; does not block offline ingestion and fixtures |
| G05 | Author-aware uncertainty and length-augmented context analysis are not implemented | Prespecify recorded-author/anthology clustering and length support/bins; compare with existing prompt-only/no-length protocols | Stronger generalization claims, not existing descriptive analyses |

## Provenance follow-up

The public [upstream main revision](https://api.github.com/repos/jenna-russell/storyscope/commits/main)
still returned the pinned `b82d935` release during this review. The checked
[release tree](https://api.github.com/repos/jenna-russell/storyscope/git/trees/b82d93534ab25dbf20dfe902c21e77d0b0602ca1?recursive=1)
has 68 entries with no membership/indices/manifest/metrics filename candidates.
[PR 3](https://github.com/jenna-russell/storyscope/pull/3) documents the encoding fix
and retraining, but the checked material supplies no artifact-bound row-membership
record. This is a bounded search result, not proof that no such record exists.
Public API snapshots and their hash catalog are under
`outputs/research/upstream_evidence/`. No upstream messages were sent.

Questions ready for a later upstream inquiry, without presuming the cause:

1. For each supplied model SHA-256, which exact prompt/source rows were fitted,
   tuned and evaluated? Was a final export refitted on additional rows?
2. Which corpus/taxonomy hashes, filtering rules, row/group ordering and library
   versions produced those weights and the reported metrics?
3. Is there a saved membership/prediction/evaluation artifact we can join by ID?
4. Which extractor model/version, prompts, settings and postprocessing produced
   the released feature table?

A new split of existing vectors, inference from high scores, or original paper
partition labels cannot answer these questions for already fitted weights.

## Readiness decision

Proceed with the offline manuscript/section and evidence-record contracts in the
[next-phase plan](manuscript-research-plan.md). Keep actual extraction and any
accuracy claims behind G03/G04's concrete pilot. No paid LLM calls, classifier
retraining, LDA, external detector requests or GUI work were introduced during
the closeout. The original StoryScope baseline remains intact.
