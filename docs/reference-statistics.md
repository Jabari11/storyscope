# Phase 1B: reference corpus statistics

Phase 1A was already committed at `4bd2d27` before this work started. The original
StoryScope code, taxonomy, models, and dataset remain the pinned upstream
baseline. Phase 1B adds research modules; it does not score arbitrary manuscripts,
fit/retrain a classifier, change classifier encoding, or calculate LDA.

## Commands and outputs

Run from the repository with its existing Python requirements installed:

```powershell
python -m storyscope.research.statistics quality --resamples 199
python -m storyscope.research.statistics compare --resamples 199
python -m storyscope.research.statistics matched --resamples 199
python -m storyscope.research.statistics emotion-study --resamples 399
python -m storyscope.research.statistics lengths-dev
```

Defaults use seed 1729, conservative statistical decoding, the released baseline,
all features for corpus-wide commands, and Benjamini–Yekutieli (BY) correction.
`compare` includes pooled AI and each of five AI sources. `matched` defaults to
the five individual AI sources. `--source pooled` also permits a pair-weighted
pooled matched comparison; its repeated human counterparts remain clustered by
prompt and are not treated as independent human observations.

Each command writes JSON, a concise Markdown summary, and a reproducibility
manifest under `outputs/research/`. Ranking commands also write CSV rankings.
`lengths-dev` writes a source-specific length CSV. Each run preserves these
outputs, source snapshots, settings, environment, seed, input hashes, baseline
checks, and Git state under its unique `runs/<run-id>/` directory. Auxiliary
reports and CSVs are hashed attachments in that run's manifest. Existing run
directories are not reused. Outputs are ignored by Git; the research findings
in [`pov-emotion-findings.md`](pov-emotion-findings.md) are the concise tracked
report. See [the baseline contract](research-baseline.md) for reproduction limits.

Failed data/configuration operations produce failed run records. Command-line
argument errors exit before a run starts. `--baseline custom` explicitly labels
separate inputs or upstream behavior; it does not turn a custom dataset into the
released baseline. No command makes paid API calls.

Examples:

```powershell
python -m storyscope.research.statistics compare --features AGENT_EMO_009 AGENT_EMO_002 --source pooled --where PER_POV_001=third_person --where PER_FOC_002=single_focal_character

python -m storyscope.research.statistics matched --features AGENT_EMO_009 --source gpt --where PER_POV_001=first_person --matched-filter human_anchor

python -m storyscope.research.statistics matched --complete --features AGENT_EMO_009 --source all

python -m storyscope.research.statistics compare --features AGENT_EMO_009 --source pooled --lengths outputs/research/lengths_dev.lengths.csv --min-words 3000 --max-words 7000
```

Repeated `--where` values for one feature form an OR condition; different
features are ANDed. `--filters path.json` adds arbitrary structured conditions:

```json
[
  {"feature": "SIT_GEN_001", "op": "in", "values": ["fantasy", "science_fiction"]},
  {"feature": "PER_FOC_001", "op": "between", "min": 3, "max": 5},
  {"feature": "AGENT_EMO_002", "op": "contains_all", "values": ["actions and choices as emotional indicators", "dialogue content or tone revealing emotion"]}
]
```

Supported operations are `in`, `contains_any`, `contains_all`, and `between`.
Numeric ranges require ordinal or explicitly numeric scale features; nominal
codes cannot be used as numeric ranges. Ordinal numeric range bounds denote
zero-based positions in the declared order; use `in` with named labels when that
convention would be ambiguous. Filters require recognized assignments.
`quality` and `emotion-study` use their fixed research cohorts; use `compare` or
`matched` for custom filters.

Length sidecars require unique `(prompt_id, source)` keys, positive `word_count`,
and `measurement`. Recognized methods are `published_human_word_count` (human
rows only) and `source_text_whitespace_tokens`. Missing length coverage is
explicitly excluded when filtering. The bundled development data covers only
600 of 61,575 rows: 100 published human lengths and 500 measured AI lengths.
The AI counts come from their own stored text, never the corresponding human
story's length. These length methods are not guaranteed to use identical token
definitions. Main POV/emotion results are **not length-adjusted**.

## Statistical normalization and data quality

The shipped classifier encoder is unchanged. Its existing matching rules can be
inspected alongside the statistical interpretation; neither replaces the raw
answers. The default `strict` policy accepts:

1. An exact allowed label.
2. A unique equivalent after Unicode normalization, case folding, trimming, and
   whitespace normalization.
3. A numeric shorthand for a unique explicitly numbered ordinal/scale label,
   for example `2` or `2.0` for `2_sparse`.

Prefix and token-overlap guesses are retained as proposals and rejected by
`strict`. The opt-in `legacy` policy accepts those heuristic proposals when
available, records them as `ambiguous_fuzzy`, and still retains unknown tokens.
Legacy-compatible proposals do not constitute independently validated synonyms.

Statuses distinguish exact/normalized, missing, observed `n/a`, unrecognized,
partially recognized, and malformed answers. `n/a` is an observed marker, not
proof that the feature was inapplicable to the text. A multi-select empty answer
is distinct from a missing cell. A partially recognized answer retains both its
known selections and unknown tokens, but the **entire response is excluded from
primary feature distributions**. It never supplies confirmed negative selections.
Exclusions and their source-specific denominators remain visible.

`quality` provides per-feature, per-source status counts, nonexclusive matching-
method counts, complete raw/canonical value catalogs with source counts, and
associations between quality states and authorship source. It also reproduces the
older audit's status counts for comparison. Thus deterministic numeric shorthand
does not disappear inside an undifferentiated fuzzy-match count.

All 44 binary definitions are checked using both canonical labels, `n/a`, missing,
and every distinct observed raw answer. Each canonical label is encoded through
the shipped encoder and decoded back by its own feature's allowed-value order.
There are 22 literal yes/no features with yes first, five with no first, and 17
with other labels. No global interpretation of code zero or "positive" category
is assumed. The report retains observed classifier codes beside statistical
decodings; it does not change the encoder or classifier weights.

The thematic-domain diagnostic specifically preserves the original 21,144
legacy-partial responses, source-specific counts, and unknown token frequencies.
Tokens such as `memory/history`, `death/mortality`, and `war/conflict` are not
silently mapped to different thematic categories. Their presence indicates an
answer/schema mismatch, not absence of those themes. Additional strict-policy
exclusions are reported separately.

## Ordinary comparisons and effect sizes

Every feature has human versus pooled-AI and human versus individual-source
comparisons, with counts, selected/eligible/excluded denominators, status counts,
and category/selection distributions. Ordinary pooled estimates weight each
eligible story once, using the observed AI-source mixture; there is no classifier
class weighting in these statistics.

| Response type | Descriptive output | Primary additional effect |
|---|---|---|
| Categorical | Named category counts and proportions | AI minus human proportion for each category |
| Binary | Both actual named states and their proportions | State-specific proportion differences; no universal positive state |
| Ordinal | Ordered distribution and quartile/median labels | Rank-biserial effect: P(AI higher) minus P(AI lower) |
| Scale | Distribution, decoded mean, median, minimum, maximum | AI minus human mean in declared scale units |
| Multi-select | Selection-wise counts/proportions, with co-occurrence allowed | Selection-wise prevalence differences |

Nominal label indices never enter means or ordinal differences. Ordinal order
follows the taxonomy and does not imply equal substantive distances. Scale
numbers are decoded from explicit allowed levels; the classifier's zero-based
code is not substituted for a 1–5 or other declared scale.

## Prompt verification and matched comparisons

The [paper's data description](https://arxiv.org/html/2604.03136v1#S2), published
schema, and repository generation code identify prompt IDs as a human original
and AI stories generated from a reverse-engineered prompt based on that original.
The local 100-prompt development metadata corroborates 600 feature rows, title
agreement, and nonempty shared prompts. The full table has unique prompt/source
identities, consistent titles within prompt, 10,272 prompt groups, 10,216 complete
six-source groups, and 56 incomplete groups. Titles themselves are not unique IDs.

This supports **matched-premise** observations, not text alignment, revisions,
identical realized plots, randomized treatment, or shared authorship. The
relationship checks and evidence references are included in each result.

Matched comparisons join each human row to the requested AI source by prompt ID:

- Available-pair mode includes pairs from incomplete groups when both rows exist.
- `--complete` first restricts to groups containing all six source rows. Feature
  assignment exclusions are then applied; structural completeness does not make
  all assignments available.
- Categorical and binary outputs include a transition matrix, human categories in
  rows and AI categories in columns.
- Ordinal and scale outputs include paired difference distributions. The ordinal
  inferential effect is the fraction increasing minus the fraction decreasing;
  category-step histograms/means are descriptive and do not imply equal spacing.
- Multi-select outputs include additions, removals, both-present, and both-absent
  counts. Its paired prevalence difference equals additions minus removals divided
  by eligible pairs.

Default matched filters require **both** stories to satisfy the context. With
`--matched-filter human_anchor`, only the human original must satisfy it. These
are different selected populations; the latter does not imply that the AI
counterpart retained its human original's POV or genre. Reports keep individual
eligibility, counterpart-induced exclusions, eligible pairs, and distinct prompt
counts separate.

## Uncertainty, tests, and rankings

Bootstrap draws sample whole prompt IDs with replacement and preserve their
actual multiplicities. Human and AI versions travel together. Conditional
comparisons retain the selected cohort and assignment-exclusion policy. Seeds
derive reproducibly from the recorded master seed and prompt universe; results
do not depend on the order features are processed.
Counts are exact for the supplied table. Intervals describe uncertainty under
prompt resampling, not uncertainty in the LLM's feature assignments.

Proportion differences, ordered effects, mean differences, and distribution-
distance ranges use pointwise 95% percentile bootstrap intervals. Intervals with
too few defined draws are unavailable; zero-width empirical intervals are flagged
as degenerate, including individual components of multivariate results. A zero
interval for an unobserved category is not a guarantee of population absence.
399 draws are used for the initial study; corpus-wide exports use 199. Increase
`--resamples` for more precise tail estimates in publication-oriented work.

Category/selection and mean/rank effect tests use prompt-cluster influence
covariance and asymptotic normal/Wald reference distributions. Standardized
contrasts use prompt-bootstrap covariance. Omnibus tests use the estimable
covariance rank, accounting for redundant category-sum constraints. Formal tests
are withheld below 30 contributing prompt clusters or 30 eligible rows per arm;
this threshold is a guard, not a guarantee of adequate sparse-category inference.
Rare categories carry separate warnings. Tail probabilities are conservatively
floored at `1e-300` to avoid reporting numerical underflow as exact p=0.

BY correction is the default because features and contrasts are dependent.
`--fdr bh` offers Benjamini–Hochberg as an explicit alternative. The JSON identifies
report-wide families: feature omnibus tests, category/selection contrasts, and
ordered effects. The study's families include its raw, matched, anchored, and
adjusted comparisons. Confidence intervals are **not** multiplicity-adjusted.
Exploring additional filters after reading results remains exploratory; q-values
do not repair post-selection, annotation bias, or unmeasured dependence.

Feature rankings use empirical Jensen–Shannon divergence in bits, based on named
category distributions. Ordered features retain their full discrete distributions
for this ranking; their ordered effects are supplied separately. Multi-select
features use mean Bernoulli divergence across allowed selections and form a
separate ranking family. Rankings are separated by design, comparison source, and
metric. They measure distributional separation, not out-of-sample classification
accuracy, SHAP importance, LDA contributions, literary originality, or quality.
Cardinality and sparse-data bias can affect empirical distance rankings. Their
bootstrap ranges are descriptive uncertainty summaries, particularly near zero;
use the explicit tests and corrected q-values rather than a distance range as a
null test.

## Adjusted POV/emotion analysis

The study reports all four dominant-mode categories, all five emotion-mode
selections, all five preferred-cue selections, and emotion-naming frequency. It
includes first/third person, single focal character, interior-access strata,
fantasy, and prespecified combinations, plus matched and human-anchor sensitivity
comparisons. Definitions are exported with the results.

Adjustment uses **direct standardization**, with no statistical classifier or
regression fit. Context strata jointly encode narrative person, focalization
breadth, interior-access depth, free indirect discourse, and genre. Each retained
stratum requires at least 20 eligible rows **and distinct prompt groups in each
arm**. `--min-cell` changes this explicit support rule. Both source distributions
are standardized to the same target: the equal mixture of their empirical
stratum distributions within common support.

Support and target weights are held fixed during resampling. Intervals are
conditional on this empirical overlap target; they do not include uncertainty
from selecting the support boundary or estimating a new population target. Each
individual AI comparison has its own support and weights, so adjusted effect
magnitudes are not a common-population ranking of AI models. The JSON preserves
strata, counts, target weights, retained/excluded coverage, and all category effects.

Controls may be consequences of source and share extractor errors with emotional
features. Neither these adjusted results nor matched-premise comparisons identify
causal effects or demonstrate POV discipline. The report distinguishes raw full-
corpus results, raw results on retained support, and standardized results. Their
differences cannot be read as a causal share explained by perspective.

## Remaining limits and next work

- Full author/anthology metadata and source-specific lengths are not joined;
  prompt clustering alone does not address repeated human authors. Discovery
  examples remain in these exploratory reference summaries.
- Strict complete-response analysis can have source-dependent selection bias.
  The quality report diagnoses exclusions; it does not prove the surviving
  assignments correct or make missingness ignorable.
- Common-support rules exclude rare contexts. Sparse categories, finite bootstrap
  resolution, asymptotic tests, and empirical distance bias limit strong claims.
- LLM-assigned genre, POV, and emotion labels lack independent validation here.
  Novels, scenes, chapters, and hybrid-authorship fiction remain outside-domain.
- Next, add supplied-model inference through the untouched encoder, explicitly
  distinguish verified held-out from reconstructed/mixed membership, and validate
  class direction, batch parity, thresholds, and calibration. Do not pass the
  statistical decoder's outputs into the baseline models silently.
- Then explain fixed weights using SHAP: verify margin additivity and log-odds
  units, sum expanded columns by original feature before global aggregation, and
  distinguish missing-input drivers from narrative-choice drivers. Source-related
  missingness makes that distinction essential.

## Python API and tests

```python
from pathlib import Path
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.inference import ClusterBootstrap
from storyscope.research.comparisons import compare_feature

corpus = ReferenceCorpus.load(Path("data/storyscope_features.parquet"),
                              Path("data/taxonomy.json"), policy="strict")
result = compare_feature(corpus, "AGENT_EMO_009", "gpt",
                         ClusterBootstrap(resamples=399, seed=1729), matched=True)
# corpus.raw remains available; corpus.view(feature_id) retains the raw-value catalog.
```

Use the CLI for a fully recorded execution; these lower-level functions are
reusable builders and do not create a run automatically.

```powershell
python -m unittest discover -s tests -v
```

Tests cover all response types, known effect sizes, opposite binary meanings of
code zero, missing/partial exclusions, incomplete pairs, anchored versus both-side
filters, source-specific lengths, prompt multiplicity and reproducibility, FDR
hand calculations, degenerate intervals, effective cluster counts, CLI artifacts,
and a constructed Simpson-association example whose adjusted difference must be
zero despite a large raw difference.
