# Feature associations and redundancy screens

This increment measures relationships between reference features, including
within-source relationships. It uses strict statistical decoding from Phase 1B
and preserves the classifier encoder, weights and inputs. It does not remove
features, refit classifiers, redistribute SHAP credit or judge literary quality.
See [the reproduced findings](feature-association-findings.md) for the full-corpus
inventory and the emotional-channel investigation.

## Commands

```powershell
# Census of all feature/option pairs, using all released reference rows.
python -m storyscope.research.redundancy inventory

# Explicit investigation with complete tables and prompt-cluster intervals.
python -m storyscope.research.redundancy pair --features AGENT_EMO_009 PER_POV_001

# All emotional-mode/channel and perspective relationships in a smaller inventory.
python -m storyscope.research.redundancy inventory --features AGENT_EMO_009 AGENT_EMO_002 PER_POV_001 PER_FOC_001 PER_FOC_002

# Human fantasy fiction, retaining only eligible answers to the filter.
python -m storyscope.research.redundancy inventory --sources human --where SIT_GEN_001=fantasy
```

Use `--taxonomy`, `--corpus`, `--baseline custom`, `--features`, `--sources`,
`--where`, `--filters`, and `--output` as needed. Repeated `--where` arguments and
JSON filter conditions use the [reference statistics](reference-statistics.md)
policy: alternatives within a feature, intersections across features, with
strict-eligible answers. A filter selects rows; it never changes classifier inputs.
The `pair` command requires exactly two distinct taxonomy feature IDs.

`--lengths` accepts source-specific Parquet metadata with `prompt_id`, `source`,
`word_count` and `measurement`, using the existing reliable-length contract.
`--min-words` and `--max-words` require that metadata. Human length is never copied
to an AI counterpart. Corpus-wide reliable lengths remain unavailable by default.

The inventory is deterministic. The pair command defaults to 199 prompt-cluster
bootstrap draws and seed 1729; change these with `--resamples` and `--seed`.
There are no model-fitting operations or paid LLM calls.

## Response types and coefficients

Each scalar taxonomy feature stays one component. A multi-select feature supplies
one binary absent/present component per response option. All original taxonomy
categories and their labels are retained. This yields 462 statistical components
for the 304 released features. These are statistical components, not a claim that
the classifier used the same decoding policy.

| Pair types | Coefficient | Direction |
|---|---|---|
| Binary/binary, including multi-select options | Phi | Positive means the second labels co-occur relative to the first labels |
| Ordered/ordered, or binary/ordered | Spearman rho | Declared category order; for binary, the second label is the positive end |
| Any pair involving a nominal categorical feature | Bias-corrected Cramer's V | Unsigned categorical association |

Ordinal and scale responses use joint-sample midranks, handling ties after
pairwise eligibility selection. Declared scale spacing is not assumed linear.
Nominal label indices are never treated as ordered numerical measurements. A
nominal/ordered comparison uses a categorical contingency table and therefore
does not summarize monotonic direction on the ordered side. See
[SciPy's Spearman definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)
and [nominal association measures](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.contingency.association.html).

Binary directions must be read from the saved component labels. Some taxonomy
features put `no` second; a positive coefficient is not automatically an association
between the presence of two literary properties. Multi-select components explicitly
use `absent=0, present=1`. A negative correlation can reflect complementary options
without making two literary features interchangeable.

For Cramer's V, let `n` be the joint count, `r,c` the numbers of observed nonempty
marginal levels, and `phi2 = chi_squared/n`, without Yates correction. The estimator
is the square root of:

```text
max(0, phi2 - (r-1)*(c-1)/(n-1))
----------------------------------------------------
min(r-1 - (r-1)^2/(n-1), c-1 - (c-1)^2/(n-1))
```

Unobserved levels have zero margins and do not inflate the correction. Constant
variables, empty pairs and undefined correction denominators produce an explicit
undefined estimate, not zero association. The correction follows
[Bergsma's method](https://stats.lse.ac.uk/bergsma/pdf/cramerV3.pdf).
It is a finite-sample convention derived for multinomial sampling; applying it
does not make clustered corpus observations independent or guarantee an unbiased
population estimate. Prompt-aware resampling addresses a different uncertainty.

## Eligibility, applicability and source mixture

The primary analysis accepts `valid` and deterministically `normalized` statistical
answers. Missing, not-applicable, unrecognized, partially recognized and invalid
answers are excluded pairwise. A partially recognized multi-select answer is
excluded in its entirety, rather than counting its unknown selections as absent.
No original raw value is corrected or discarded from the source table.

Every pair records selected and jointly eligible story counts, each side's
eligible count, left-only/right-only/neither counts, and joint prompt groups.
A prompt counts only if at least one **same story** is eligible for both features;
two different stories with one eligible feature each do not make an eligible pair.
The complete per-feature/cohort quality CSV preserves all seven status counts.

`coeligibility_phi` measures the association between each feature's
valid-or-normalized eligibility indicator across all selected stories. It is
separate from primary feature association. It combines applicability and response
recognition with missingness; it must not be called raw missingness correlation.
Constant eligibility indicators produce an undefined coefficient.

Each analysis includes `all_selected`, `pooled_ai`, human, and each of five AI
sources when present. Pooled summaries retain the observed selected source mix;
they are not source-adjusted estimates. Different source prevalences can produce
pooled relationships that weaken or reverse within sources. Incomplete prompt
groups are retained. This is not the matched human-versus-AI difference estimand
from Phase 1B.

Two exploratory screens retain all supported within-source coefficients:

- Signed reversal: `abs(all_selected) >= 0.3`, with at least two supported sources
  showing the opposite sign at magnitude `>= 0.1`.
- Pooled-only strength: `abs(all_selected) >= 0.5`, with every defined supported
  source magnitude `< 0.2`, and at least two supported sources.

These fixed thresholds organize inspection. They are not significance tests,
proof of confounding, or estimates of how much attribution is explained by source.
Sources without support are absent from the screen's within-source comparison;
inspect the supported-source count and full inventory.

## Rankings and feature edges

The default ranking support thresholds are 200 jointly eligible stories, 100
jointly eligible prompt groups and five observations in each observed marginal
level. Change them with `--min-rows`, `--min-prompts` and `--min-level`. All pairs
remain exported, including rare, small and constant cases, with support/status
fields. Expected cell counts below five are also reported; they do not trigger
an asymptotic chi-square significance test.

Rankings are separate by coefficient and pair structure: scalar/scalar,
multi-select/scalar, and multi-select/multi-select. The latter two use the
strongest supported option-pair magnitude. Feature edges preserve the maximum
across all defined components as well as the maximum among supported components,
the chosen labels, signed estimate and number of comparison opportunities. A
rare perfect component is not silently promoted above a supported component.

A multi-select maximum is an inspection screen, **not** a whole-set association
measure; more options give more opportunities for a large maximum. Do not compare
it to a scalar coefficient as one universal redundancy scale. Relationships
between options of the same multi-select are in the component inventory as
`within_multi`, and are excluded from between-feature edges.

The component inventory also reports whether the observed contingency table
defines deterministic mappings in each direction. These concern observed answers
only, not unseen levels or semantic equivalence. Even Cramer's V equal to one can
occur for a rectangular table without a one-to-one mapping.

## Uncertainty and multiplicity

The full inventory makes no significance claims and calculates no p-values or
FDR discoveries. Its ranks and source screens are descriptive. A census of the
released corpus is still conditional on its assigned features and composition.

The explicit `pair` command supplies every component's complete labeled table and
pointwise 95% percentile intervals. It resamples whole prompt IDs with replacement
and multiplicity, preserving available source rows together. The resampling
universe is the selected cohort's prompt IDs before pairwise eligibility, so
missing and inapplicable assignments are not conditioned away from resampling.
Fewer than 30 jointly eligible prompt groups or an undefined point estimate
suppresses intervals. Undefined bootstrap draws and degenerate intervals remain
explicit under the existing interval policy.

These are fixed-pair, fixed-component intervals, not simultaneous taxonomy-wide
intervals. Choosing a pair or its strongest option after seeing the inventory
introduces selection uncertainty that these intervals do not correct. Neither
unadjusted intervals nor inventory ranks authorize significance claims across
all comparisons. Repeated authors, assignment errors, extraction instability and
out-of-domain manuscripts are not covered by prompt resampling.

## Artifacts and API

Default outputs share `outputs/research/redundancy_inventory` or
`outputs/research/redundancy_pair` as a stem:

| Suffix | Contents |
|---|---|
| `.json` / `.md` | Methods, denominator/support settings, separate top-ranking families and pair intervals/tables when requested |
| `.manifest.json` | Pinned release identity, input hashes, source snapshots, runtime versions, settings and seeds, attachment hashes |
| `.cohort.parquet` | Selected identities and original zero-based corpus row positions |
| `.components.parquet` | Stable component IDs, original feature/name, response option, category labels and orientation |
| `.associations.parquet` | Every component/cohort coefficient, exclusions, prompt support, sparse cells and mapping flags |
| `.feature_edges.parquet` | Between-feature component maxima with explicit opportunity/support counts |
| `.quality.csv` | Every feature/cohort response-status count |
| `.mixture_screens.parquet` | Exploratory source-mixture screens and source coefficients |

The run archive preserves authoritative report/manifest pairs and hashed data
attachments. Failed operations receive error manifests; argument-parsing errors
occur before a run starts. The count backend uses one-hot category cross-products,
not correlations of category codes.
Counts use exact binary float32 accumulation below `2^24` selected source rows,
otherwise float64. All coefficient calculations use float64.

```python
from pathlib import Path
from storyscope.research.reference import ReferenceCorpus
from storyscope.research.associations import association_inventory, feature_edges

corpus = ReferenceCorpus.load(Path("data/storyscope_features.parquet"), Path("data/taxonomy.json"))
inventory, quality, components = association_inventory(
    corpus, ["AGENT_EMO_009", "AGENT_EMO_002", "PER_POV_001"],
)
edges = feature_edges(inventory)
```

`pair_intervals` accepts an explicit-pair inventory and `ClusterBootstrap` instance.
Lower-level calls do not create manifests; use the CLI for recorded research.
No classifier is loaded for statistical calculations, although released-baseline
identity checks still verify the pinned repository/model files.

The [SHAP global-importance uncertainty tools](shap-importance-stability.md) now
support prompt resampling and genre/POV reference sensitivity. Statistical
association can guide that inspection;
it does not establish that correlated features share classifier importance in a
particular way. Manuscript ingestion and text-evidence assignment auditing remain
later phases. The existing held-out provenance limitation remains unresolved.
