# StoryScope research baseline and reproducibility contract

This project develops an explainable narrative analysis tool, particularly for
investigating human-authored, AI-assisted fiction. It examines associations and
model behavior; it does not optimize a manuscript's classification score or
automatically rewrite text. A convention that is common in a genre can also be
associated with AI examples in this corpus. Neither that association nor a model
contribution establishes an editorial weakness.

## Baseline identities

| Identity | Meaning | Execution support |
|---|---|---|
| Paper experiments | Experiments described in [StoryScope v1](https://arxiv.org/html/2604.03136v1) | Documentary reference; no claim of an exact runnable reproduction |
| `storyscope-released-2026-09-28` | Upstream revision `b82d93534ab25dbf20dfe902c21e77d0b0602ca1`, following the model/encoding fix in `070f5cf119ef7e8deaee8af67eaaf673d2af5e94` | Default pinned repository baseline |
| `custom` | Explicitly separate artifacts or modified upstream behavior | Audit structural compatibility; do not certify released identity |

The machine-readable profile is
[`released_2026_09.json`](../storyscope/research/baselines/released_2026_09.json).
Its reference hashes were computed from the upstream Git revision, not generated
by accepting whatever happens to be in the current working tree. It pins 48
original source, prompt, configuration, requirements, script, and data files,
including all four model weights. Research code and this documentation are
separate additions.

Default audits verify those files and the four selected input paths. Copied
inputs can match: content identity matters, not location. A modified upstream
file or input causes a failed released-baseline audit. Use `--baseline custom`
to identify a separate experiment; do not regenerate the released profile to
silently accept changed behavior. New research dependencies can be managed
separately from the pinned original `requirements.txt`.

Text reference hashes normalize CRLF to LF for portability across Git checkouts.
Parquet files are hashed byte for byte. Every run also records the actual raw
SHA-256 hashes, including raw source snapshots. Baseline matching therefore
allows text line-ending differences without losing their exact byte provenance.

Pinning all four model files checks identity. The current artifact audit loads
and checks the input schemas of only the **two binary models**. The separate
[classifier inference tools](classifier-inference.md) now load, validate, and score
all four models. Neither tool establishes their training/test membership.

## Taxonomy and actual model inputs

[`data/taxonomy.json`](../data/taxonomy.json) contains 304 unique features across
10 dimensions. There are 124 categorical, 59 ordinal, 45 scale, 44 binary, and
32 multi-select features. Each definition includes an ID, name, question, allowed
values, and detection guidance; dimensions contain smaller aspects. Some
definitions overlap conceptually. The dimensions are not independent scores.

The baseline uses `storyscope.utils.feature_encoder.encode_features` with
`mode="multi_hot"`. The function's default is `first_value`, so callers must
select the model-compatible mode explicitly.

| Feature/input case | Released model encoding |
|---|---|
| Categorical, ordinal, scale, binary | Zero-based index into the taxonomy's allowed-value list |
| Multi-select | One 0/1 column per allowed selection, in taxonomy order |
| Missing scalar or multi-select | NaN; XGBoost's missing-value handling applies |
| Unrecognized scalar after matching | NaN |
| Unrecognized multi-select tokens | Dropped; an entirely unrecognized nonmissing answer can become all zeros |
| Scalar `n/a` | `-1` |
| Multi-select `n/a` | All zeros |

Raw strings are matched using the encoder's `_best_match` heuristics. Nominal
indices are not quantities or distances. A scale encoded as 0–4 might represent
the substantive scale 1–5; statistical analysis must decode the definition rather
than average model codes. A binary feature need not use literal yes/no labels,
and its first allowed value is not necessarily an affirmative answer.

| Model file | Original features | Encoded columns | Objective |
|---|---:|---:|---|
| `binary_full.json` | 304 | 462 | `binary:logistic` |
| `binary_narrative.json` | 265 | 410 | `binary:logistic` |
| `multiclass_full.json` | 304 | 462 | `multi:softmax` |
| `multiclass_narrative.json` | 265 | 410 | `multi:softmax` |

The released Narrative variant excludes the 39 Style features. It retains some
style-related measurements in other dimensions. Full and Narrative are separately
fitted models; their score difference is not an isolated estimate of style's
effect.

## Outputs and interpretation

Binary training labels are **0 = AI, 1 = human**. The human-class score is the
binary model's logistic output (`XGBClassifier.predict_proba(... )[:, 1]`). The
raw margin is in human-class log-odds. These are model outputs, not percentages
of human or AI authorship. Training class weights also matter when considering
probability calibration. Descriptive calibration diagnostics are implemented on
reference rows with unknown membership; unseen-manuscript calibration remains
unestablished.

Six-way labels follow alphabetical source order: **claude=0, deepseek=1,
gemini=2, gpt=3, human=4, kimi=5**. A native Booster with `multi:softmax` returns
class indices by default; a probability interface must be separately validated.
Do not reuse the binary human index for six-way explanations. Label meanings
follow the repository's training code; the weights do not independently establish
that provenance.

Keep these measurements separate:

| Measurement | What it can establish |
|---|---|
| Statistical feature prevalence/association | Differences in assigned feature values between specified reference populations |
| Classifier importance/contribution | How a particular fitted model uses those assigned values |
| LDA/PCA contribution | Contribution to a specified saved transformation and coordinate; deferred |
| Assignment accuracy | Whether textual evidence supports a value; unassessed by the corpus-vector audit |

The audit's `valid` status means an exact allowed answer, not a correct literary
interpretation. Its canonical values are diagnostic annotations alongside the raw
data, not an automatic replacement for baseline classifier inputs. Formatting
matches and substantive heuristic matches share the legacy audit status. The
separate Phase 1B statistical decoder now distinguishes deterministic formatting/
numeric normalization from rejected ambiguous guesses, with explicit inclusion
policies. It never silently replaces classifier inputs.

## Paper/repository discrepancy ledger

The upstream fix explicitly retrained the released weights on the released
taxonomy. Its reported performance is an upstream claim, not an independently
reproduced result of this research tool.

| Topic | Paper v1 | Current released repository |
|---|---|---|
| Nominal encoding | One-hot | Taxonomy-list indices |
| Narrative feature count | 257 | 265 |
| Full / Narrative encoded width | 1,108 / 958 | 462 / 410 |
| Narrative exclusions | Style dimension plus eight additional style-related features | Style dimension only |
| Evaluation | Published train/validation/test arrangement | First split of five-way GroupKFold in the supplied trainer |
| Six-way training weights | Uniform, per appendix | Human examples receive weight 5; other sources weight 1 |

Sources: [paper experiments](https://arxiv.org/html/2604.03136v1#S3),
[paper evaluation protocol](https://arxiv.org/html/2604.03136v1#A4), upstream
commit `070f5cf`, and the pinned encoder/trainer implementations. The incompatible
pre-fix weights mentioned in the commit are a third historical state; their widths
must not be confused with either this release or the paper's figures.

The current extraction implementation also omits taxonomy `detection_method`
guidance from scoring prompts and lists only the first ten choices for three
features. Seventeen binary definitions use labels that differ from the prompt's
literal yes/no instruction. Current configuration defaults are preserved, but
their use to generate the bundled feature table is not independently established.
Extraction changes and accuracy/stability studies are deferred; these issues are
documented rather than repaired inside the upstream baseline.

## Evaluation membership and reference coverage

The feature table contains 61,575 rows with prompt ID, title, source, and 304
feature columns. It has no train/test or length columns. No saved training-membership
manifest accompanies the supplied weights. A new split of existing rows does not
make those rows held out for an already-trained model.

Report evaluation membership as one of:

- **Verified held-out:** evidence establishes exclusion from the relevant model's training and tuning.
- **Reconstructed candidate:** inferred from code/version assumptions, not established for the weights.
- **Training:** known training membership.
- **Mixed/unknown:** membership cannot be separated reliably.

The published original partitions are listed on
[Hugging Face](https://huggingface.co/datasets/jjrussell10/storyscope/tree/main):
7,383 training, 1,405 validation, 1,384 test, and 100 discovery/development prompts.
Original partition labels and the later released models' membership are different
questions. The [published metadata importer](phase1-reproduction.md) now joins all
four original splits. Their availability does not prove that a released model
left their test rows unseen; the enriched rows retain unknown model membership.

Review observations on the pinned local feature table:

- There are 10,272 prompt IDs but 10,119 titles; 139 titles span multiple prompts.
- The original matching filter uses title rather than prompt ID. It admits seven
  incomplete prompt groups: 61,331 rows versus 61,296 in complete prompt-ID groups.
- Reconstructing the trainer with the review environment produces 49,067 training
  and 12,264 candidate test rows. Discovery examples are included in both portions.
  This is not a frozen membership contract or a verified performance result.
- The original SHAP bootstrap uses membership filtering after sampling groups with
  replacement, discarding repeated draws. It also fits new models rather than
  explaining the fixed supplied weights. This code is preserved; the separate
  fixed-model research SHAP and prompt-bootstrap tools now provide that path.

Future cohort and uncertainty calculations should use prompt IDs explicitly.
Variants share a premise and cannot be treated as independent observations for
confidence intervals. Repeated authors/anthologies may require additional
sensitivity analyses once metadata is available. Any change to grouping belongs
to a named research policy, not a silent rewrite of baseline results.

Only the 100-prompt development story file is bundled locally. It includes human
author/anthology/word-count metadata and AI text, with no original human story text.
The closeout additionally retrieves four checksum-pinned published splits under
research outputs, joining metadata and source-specific lengths to all 61,575
reference rows. Human reference author labels are covered; 164 AI rows have unknown
prompt-origin author labels. Human published word counts and AI whitespace-token
counts retain distinct conventions. This closes the local length-coverage gap,
but does not retroactively length-adjust earlier studies. The original human
story's length is not the length of its AI variants. See the
[current readiness/gap register](phase1-readiness.md).

There are no independent editorial-quality labels, hybrid-authorship labels, or
external detector scores in these artifacts. Novels, chapters, scenes, and
human/AI collaborative writing are outside the original classification domain.
Their later analysis must expose scope and reference-population limitations.

## Run manifests

Run an audit with:

```bash
python -m storyscope.research.audit
```

Each CLI run, including a failed artifact audit, records:

- A unique run ID, UTC start/finish times, operation, invocation, resolved paths,
  expected counts, baseline choice, and named analytical policy.
- Git revision and dirty state, the tracked working-tree patch including staged
  changes, and fingerprints of untracked files. Git unavailability is explicit.
- Exact snapshots of research and utility source files, the package initializer,
  requirements, and baseline profile, including untracked execution sources.
- Input artifact fingerprints, baseline verification results, Python/platform
  details, installed distribution versions, and selected numerical runtime controls.
- Randomness use and named seeds. The audit is nonrandom and records no invented
  seed. Future callers must actually apply the seeds they record; the recorder
  does not seed algorithms automatically.
- A report hash and checks for execution-source changes during the run and input
  changes after successful loading.

`--help` and rejected command-line arguments exit before a run starts.

Credentials and arbitrary environment variables are not inventoried. Installed
versions are an environment record, not a portable dependency lock or a recovery
of the original model-training environment. A separate Windows/CPython 3.13.7
research pin file and clean-install recipe are now documented in
[Phase 1 reproduction](phase1-reproduction.md).

With default output settings, the layout is:

```text
outputs/research/
  artifact_audit.json                 # convenient current report
  artifact_audit.manifest.json        # corresponding current manifest
  runs/<unique-run-id>/
    report.json                      # preserved report
    manifest.json                    # complete run record; written last
    working-tree.patch               # present when tracked changes exist
    sources/...                      # exact execution-source snapshots
```

`--output path/to/report.json` places the convenient copies there and the run
snapshot under `path/to/runs/<unique-run-id>/`. Run directories are exclusively
created and are not reused. Copy an entire run directory when sharing a preserved
result; source snapshot and report references inside its manifest are relative.
The original input locations are also recorded, and inputs must be obtained
separately and verified by hash.

The report hash permits detecting mixed current-report/current-manifest pairs if
refreshing the convenience copies is interrupted. The archived run remains the
authoritative pair. The existence of its final manifest marks a complete snapshot.

`reproduction_status: recorded` means provenance was captured and the checked
sources/inputs stayed stable. It does not establish model accuracy, calibration,
assignment accuracy, or deterministic replay across different machines. Failed
audits record errors and unavailable inputs, without claiming successful loading.
No automatic environment restoration or source-patch application is implemented.

## Phase 1 implementation sequence

| Increment | State | Required validation/output |
|---|---|---|
| Artifact audit | Implemented | Taxonomy/corpus/schema census, raw/canonical answer preservation, fixture tests |
| Baseline specification and manifests | Implemented | Pinned release identity, isolated custom mode, preserved successful/failed run records |
| Reference querying/decoding and metadata | Implemented; published metadata imported | Typed values, explicit normalization, full reference length coverage and published splits/author labels; missing AI prompt-origin author labels remain explicit |
| Supplied-model inference and evaluation | Implemented; held-out provenance unresolved | Batch/single parity, native class directions, candidate-only membership reconstruction, descriptive metrics and calibration diagnostics |
| Statistical summaries | Implemented in Phase 1B | Human/pooled-AI/per-source distributions, effect sizes, prompt-grouped confidence intervals, declared ranking metrics |
| Conditional comparisons | Implemented in Phase 1B | Saved genre/POV/interiority/length cohorts, exclusion counts, sparse-group and overlap checks |
| Redundancy | Implemented | Typed component associations across all reference rows and within sources, eligibility/status accounting, source-mixture screens, explicit-pair prompt intervals; no automatic input removal; see [methods](feature-associations.md) |
| Fixed-model explanations | Implemented | Exact fixed-weight path-dependent TreeSHAP, signed taxonomy sums, source-specific global point summaries, pairwise human/source log-odds and input-review annotations; see [methods](fixed-model-shap.md) |
| Global-importance uncertainty and population sensitivity | Implemented | Verified-cache reuse, shared prompt bootstrap, tie-aware ranks/top-k stability, genre/POV cohorts and overlap-restricted human-reference standardization; see [methods](shap-importance-stability.md) |
| Embodied-emotion study | Implemented in Phase 1B; length follow-up pending | Prespecified raw, matched, context-standardized contrasts; full lengths are now available but the original study remains unadjusted for length |

For the first study, keep dominant emotional mode (`AGENT_EMO_009`) separate from
the co-occurring channels in `AGENT_EMO_002` and `AGENT_EMO_012`, and explicit
emotion-naming frequency (`AGENT_EMO_001`). Separate physiology and metaphors from
externally observable gestures/actions. Candidate adjustments are narrative person
(`PER_POV_001`), focalization breadth (`PER_FOC_002`), interior-access depth
(`PER_FOC_001`), genre (`SIT_GEN_001`), and measured source-specific length. Treat
the results as conditional descriptive associations, with prompt grouping,
source-specific comparisons, sparse-group checks, and explicit missing-data
policies. Do not call results fully length-adjusted before length coverage exists.

Later phases remain design constraints only: manuscript/section ingestion,
cached LLM extraction, evidence-supported assignment reviews, extraction-variant
and repeated-run comparisons, matched human populations, saved LDA/PCA
transformations, externally supplied detector scores, revision tracking, and
interactive exploration. Phase 1 uses local Python/CLI and machine-readable
artifacts, with readable reports. It makes no paid LLM API calls.
