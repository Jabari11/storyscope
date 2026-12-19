# StoryScope: Investigating idiosyncrasies in AI fiction

*Jenna Russell, Rishanth Rajendhran, Chau Minh Pham, Mohit Iyyer, John Wieting*   
University of Maryland, Google DeepMind

[![arxiv](https://img.shields.io/badge/arXiv-2604.03136-b31b1b.svg)](https://arxiv.org/abs/2604.03136)

Paper: [StoryScope: Investigating idiosyncrasies in AI fiction](https://arxiv.org/abs/2604.03136)

## Research Fork Status

The local research tools preserve the original StoryScope implementation and
analyze fixed-model behavior, reference populations and explanation uncertainty.
See the [Phase 1 closeout and current gap register](docs/phase1-readiness.md),
[clean reproduction and archive verification](docs/phase1-reproduction.md), and
[next manuscript/evidence slices](docs/manuscript-research-plan.md).
Full source-specific reference lengths and available author metadata are now
imported separately; held-out model membership and textual assignment accuracy
remain unresolved. No paid LLM extraction is needed for Phase 1.

The [offline manuscript/evidence workflow](docs/phase2-offline.md) now supports
versioned text units, separate raw/normalized/encoded assignments, exact evidence
anchors and mock/manual extraction runs. The [live extraction pilot proposal](docs/phase2-extraction-pilot.md)
prioritizes existing subscriptions and Gemini free-tier usage. Live execution
remains disabled for Gemini/Claude pending configuration, budget and text-sharing approval.
The [bounded Codex Plus pilot](docs/codex-plus-pilot.md) now supports subscription
preflight, isolated extraction and quota-aware continuation. Three independent
304-feature extractions of one public story are complete, with verified
classifier/SHAP comparisons. Repeat agreement was 88.7–91.9% on eligible features;
agreement with released assignments was 65.5–67.7%, not an accuracy estimate.
No API-key billing or paid-credit fallback was used. A separate offline quality
audit prepares assignment-blinded evidence-review tasks; human review is pending.

The [Anagram detector detour](docs/anagram-local-detector.md) provides an isolated
local CPU detector and a DOCX/text-to-HTML report wrapper for an additional,
separately recorded detector measurement.


## Overview

StoryScope is a pipeline that automatically induces a fine-grained, interpretable feature space of discourse-level narrative features across 10 dimensions (plot, agents, temporal structure, etc.). We apply StoryScope to a parallel corpus of 10,272 writing prompts, each written by a human author and five LLMs, yielding 61,608 stories (~5,000 words each) and 304 extracted features per story.

**Results:**
- Narrative features alone achieve **93.2% macro-F1** for human-vs-AI detection and **68.4% macro-F1** for 6-way authorship attribution
- A compact set of **30 core features** captures much of this signal
- AI-generated stories cluster in a shared region of narrative space, while human-authored stories exhibit greater diversity. 

## Pipeline

<p align="center">
  <img src="assets/storyscope.png" alt="StoryScope Pipeline" width="100%">
</p>

<!-- | Stage | Script | Description |
|-------|--------|-------------|
| 1 | `storyscope.1_story_generation.generate_stories` | Generate AI stories from writing prompts |
| 2 | `storyscope.2_template_extraction.extract_templates` | Extract NarraBench-structured narrative templates |
| 3 | `storyscope.3_cross_source_comparison.compare_sources` | Compare templates across sources (blinded) |
| 4a | `storyscope.4_feature_discovery.discover_features` | Discover discriminative features per dimension |
| 4b | `storyscope.4_feature_discovery.build_taxonomy` | Merge discovery runs into union taxonomy |
| 4c | `storyscope.4_feature_discovery.cluster_features` | Deduplicate features via embedding clustering |
| 5 | `storyscope.5_feature_application.apply_features` | Apply taxonomy to stories (10 calls/story) |
| 6a | `storyscope.6_classification.train_classifier` | Train XGBoost classifiers (binary + 6-way) |
| 6b | `storyscope.6_classification.shap_analysis` | Bootstrap SHAP for feature importance & roles | -->

## Installation

```bash
git clone https://github.com/jenna-russell/storyscope.git
cd storyscope
pip install -r requirements.txt
```

## Data

See [`data/README.md`](data/README.md) for detailed documentation.

| File | Description | Size |
|------|-------------|------|
| `data/stories_dev.parquet` | Dev set stories (100 prompts, included in repo) | 7.5 MB |
| `data/storyscope_features.parquet` | 304 features x 61,575 stories | 7.3 MB |
| `data/taxonomy.json` | Feature taxonomy (304 features, 10 dimensions) | 279 KB |
| `data/models/` | Trained XGBoost weights (binary + multiclass; narrative + full) | 60 MB |

**Full dataset hosting:** The complete story splits and data artifacts are hosted externally due to file size limits.

- Hugging Face: <https://huggingface.co/datasets/jjrussell10/storyscope>
- Google Drive: <https://drive.google.com/drive/folders/1o8RC6Crf6vnoL79BDcqON8xsZvGOsxSx?usp=sharing>

**Note:** Human story text is excluded due to copyright (sourced from Books3). The dataset includes book metadata (author, anthology, word count) and all AI-generated stories.

## Configuration

StoryScope uses a config-driven provider system supporting **OpenAI**, **Anthropic (Claude)**, **Google Vertex AI (Gemini)**, and **local HuggingFace models**.

Edit `config/models.yaml` to set your preferred provider per pipeline stage:

```yaml
pipeline:
  story_generation:
    provider: openai          # openai, anthropic, vertex, or huggingface
    model: gpt-5.4
  feature_application:
    provider: vertex
    model: gemini-3-flash
```

Set the required API key environment variables:
```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_CLOUD_PROJECT="my-project-id"  # for Vertex AI
```

## Quick Start

```bash
# Generate stories from prompts
python -m storyscope.1_story_generation.generate_stories \
    --prompts data/prompts.json --output-dir outputs/stories --parallel 4

# Extract structured templates
python -m storyscope.2_template_extraction.extract_templates \
    --csv data/stories_dev.parquet --output-dir outputs/templates --parallel 4

# Compare sources (blinded)
python -m storyscope.3_cross_source_comparison.compare_sources \
    --templates-dir outputs/templates --output-dir outputs/comparisons --parallel 4

# Discover features (3 runs for stability)
python -m storyscope.4_feature_discovery.discover_features \
    --comparisons-dir outputs/comparisons --output-dir outputs/taxonomy --runs 3

# Build union taxonomy and deduplicate
python -m storyscope.4_feature_discovery.build_taxonomy \
    --input-dir outputs/taxonomy --output outputs/taxonomy/union_taxonomy.json

python -m storyscope.4_feature_discovery.cluster_features \
    --taxonomy outputs/taxonomy/union_taxonomy.json \
    --output-dir outputs/taxonomy/clustered --sim-threshold 0.85

# Apply features to stories
python -m storyscope.5_feature_application.apply_features \
    --csv data/stories_train.parquet --taxonomy data/taxonomy.json \
    --output-dir outputs/features --parallel 24

# Train classifiers
python -m storyscope.6_classification.train_classifier \
    --features data/storyscope_features.parquet --taxonomy data/taxonomy.json \
    --output-dir outputs/classification --task both --feature-set narrative

# SHAP analysis
python -m storyscope.6_classification.shap_analysis \
    --features data/storyscope_features.parquet --taxonomy data/taxonomy.json \
    --output-dir outputs/shap --task both --bootstrap 50
```

## Local Research Artifact Audit

The research tools start with an offline audit of the bundled taxonomy, feature
vectors, and two binary classifiers. No API keys or LLM calls are required.
The [research baseline specification](docs/research-baseline.md) documents model
semantics, paper/repository discrepancies, evaluation limits, and the Phase 1
implementation sequence.

```bash
python -m storyscope.research.audit
```

The command prints a summary and writes `outputs/research/artifact_audit.json`
and `artifact_audit.manifest.json`. Each run also preserves its report, manifest,
execution-source snapshots, and any tracked working-tree patch in
`outputs/research/runs/<unique-run-id>/`. Failed audits receive run records too.
Use `--output` to choose another report path. Input paths can be overridden with
`--taxonomy`, `--corpus`, `--full-model`, and `--narrative-model`; defaults resolve
relative to this repository, while the output path is relative to your current
directory. See `--help` for all options.

By default, `--baseline released` verifies the
[pinned upstream release](storyscope/research/baselines/released_2026_09.json),
including all four model identities, original code/configuration, and selected
inputs. Modified inputs or upstream files fail this identity check. Use
`--baseline custom` for an explicitly separate experiment; structural validation
still applies. Text baseline hashes allow CRLF/LF differences; run manifests also
retain exact raw hashes. The separate classifier commands below support all four
binary and six-way models.

Manifests record the baseline and analytical policy, resolved configuration, Git
revision/dirty state, input fingerprints, installed versions, platform, and
randomness/seeds. They preserve untracked execution sources and flag source/input
changes during a run. This audit uses no randomness. The recorded environment is
an inventory, not the original training environment or a portable lock file.

The audit checks:

- 304 unique features across 10 dimensions, with consistent taxonomy metadata.
- Corpus columns, source labels, and unique `(prompt_id, source)` row identities.
- Exact encoded column names and order for the Full (462 columns) and Narrative
  (410 columns) binary models, using the existing encoder in `multi_hot` mode.
- Feature values across every corpus row, distinguishing exact allowed values,
  heuristic matches, missing cells, `n/a`, unrecognized answers, partially
  recognized multi-select answers, and malformed answers.

The JSON report includes SHA-256 fingerprints for the input artifacts and audit/
encoder code, runtime versions, complete feature definitions with dimension and
aspect context, source counts, and per-feature value catalogs. Each catalog entry
retains the original raw answer, canonical answer, status, issues, and occurrence
count. The complete census makes the report larger than the terminal summary.

`compatible: true` means the artifact structures and model input schemas agree.
Data-quality findings remain visible as warnings; they do not make the artifacts
structurally incompatible. The `valid` cell status means an allowed value, **not**
a text-supported assignment. No story text is evaluated, and assignment validity
is explicitly unassessed. The human/AI label mapping follows the repository's
training code; it is not independently recorded in the model weights.

The audit preserves the original vectors and does not modify the classifier
encoder. In particular, it exposes the encoder's heuristic matching and unknown
multi-select answers that could otherwise become all-zero selections. `n/a`
records an observed marker without claiming its applicability was verified.

The loader is also available as a Python API:

```python
from storyscope.research.artifacts import load_artifacts

bundle = load_artifacts()
raw_vectors = bundle.raw_vectors
assignment = bundle.assignments_for_row(0)["SIT_MET_303"]
print(assignment.to_dict())  # raw, canonical, status, unrecognized, issues
```

Exit status is `0` for a compatible audit (including data-quality warnings) and
`2` for invalid inputs; failures also produce a JSON error report. Reports are
written atomically. The classifier commands below now provide scores; prediction
explanations and text extraction remain subsequent research slices.

Run the offline fixture tests with:

```bash
python -m unittest discover -s tests -v
```

## Reference Corpus Statistical Analysis (Phase 1B)

Phase 1B adds source-specific data-quality diagnostics, conservative statistical
decoding, distributions and effect sizes for all five feature types, prompt-aware
confidence intervals and multiple-comparison correction, matched-premise
comparisons, arbitrary feature filters, and source-specific length filtering.
It preserves original classifier encoding and weights.

```bash
python -m storyscope.research.statistics quality --resamples 199
python -m storyscope.research.statistics compare --resamples 199
python -m storyscope.research.statistics matched --resamples 199
python -m storyscope.research.statistics emotion-study --resamples 399
python -m storyscope.research.statistics lengths-dev
```

Commands produce machine-readable JSON, concise Markdown, applicable CSV exports,
and preserved run manifests with seeds and hashed attachments. Statistical
normalization is separate from baseline model encoding. Unknown and partially
recognized answers remain explicit; nominal labels are never treated as ordered
numerical measurements. These commands do not call LLM APIs, retrain classifiers,
or implement LDA.

See [statistical methods and CLI/API usage](docs/reference-statistics.md) and the
[POV/emotional-expression research findings](docs/pov-emotion-findings.md).

## Fixed Classifier Inference and Evaluation

Use the unchanged StoryScope encoder and all four supplied weight files:

```bash
python -m storyscope.research.classification predict
python -m storyscope.research.classification evaluate --resamples 199
```

These commands export per-story model scores, native decisions, margins,
input-quality indicators, and candidate-membership Parquets, with preserved run
manifests. Evaluation adds confusion matrices, class metrics, calibration
diagnostics, and prompt-cluster intervals. Human-class scores are not percentages
of human authorship. The reconstructed candidate test split is **not verified
held-out membership**, and does not reproduce the upstream commit's claimed test
metrics. No training, threshold tuning, or calibration fitting is performed.

See [inference/API and validation conventions](docs/classifier-inference.md) and
the [reference-corpus validation findings](docs/classifier-validation-findings.md).
Fixed-model SHAP explanations are available separately:

```bash
python -m storyscope.research.explain
```

This explains a reproducible sample of 100 prompt groups using the supplied
weights, exports signed local drivers and source-specific global importance, and
checks additivity for every native class. Six-way human/source contrasts retain
explicit log-odds units; input-review annotations remain separate from assignment
accuracy. See [fixed-model SHAP methods and outputs](docs/fixed-model-shap.md).
The [validation and initial findings](docs/fixed-model-shap-findings.md) record
the reproduced sample analysis and explain how local contributions differ from
the full prediction.

## Feature Correlations and Redundancy Screens

```bash
python -m storyscope.research.redundancy inventory
python -m storyscope.research.redundancy pair --features AGENT_EMO_009 PER_POV_001
```

These commands compare typed feature relationships across the full reference
corpus and within each authorship source. Multi-select options, pairwise
eligibility, source-mixture screens, and explicit-pair prompt-cluster intervals
remain visible. Nominal categories are never treated as ordered measurements;
the exploratory inventory makes no significance claims or automatic feature
removals. See [association methods and CLI/API](docs/feature-associations.md).
The [full-corpus findings](docs/feature-association-findings.md) include examples
of overlapping measurements and the distinction between emotional channels and
dominant emotional mode.

## SHAP Importance Uncertainty and Reference Populations

```bash
python -m storyscope.research.shap_stability --shap-manifest outputs/research/classifier_shap.manifest.json
```

This reuses a verified fixed-model SHAP archive to compute prompt-bootstrap
importance intervals, rank perturbation and top-k stability, conditional genre/
POV populations, and human-reference genre/POV standardization on explicit common
support. It preserves contributions and weights. Coverage, sparse cases, exact
bootstrap multiplicities and matching weights are exported. See
[methods and CLI usage](docs/shap-importance-stability.md).
The [recorded stability findings](docs/shap-stability-findings.md) show stable
feature inclusion, uncertain ordering, and the limits of sparse genre/POV subsets.

## Feature Taxonomy

The taxonomy covers 304 features across 10 NarraBench dimensions:

| Dimension | Features | Examples |
|-----------|----------|----------|
| Agents | 54 | Character complexity, emotional trajectory, archetype usage |
| Social Networks | 39 | Relationship dynamics, power hierarchies, communication patterns |
| Style | 39 | Figurative language, sentence complexity, allusion types |
| Plot | 28 | Conflict structure, resolution type, thematic unity |
| Setting | 27 | Spatial detail, atmosphere, world-building depth |
| Events | 26 | Event causality, escalation patterns, schema types |
| Revelation | 25 | Suspense mechanisms, surprise depth, irony |
| Situatedness | 25 | Genre awareness, thematic explicitness, intertextuality |
| Temporal Structure | 24 | Chronological discontinuity, flashback frequency, pacing |
| Perspective | 17 | POV consistency, focalization depth, narrative distance |

Feature types: categorical (124), ordinal (59), scale (45), binary (44), multi-select (32).


## License

See [LICENSE](LICENSE) for details.

## AI Use Disclosure

All code written with the help of Claude Code. 
