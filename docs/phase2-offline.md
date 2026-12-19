# Offline manuscript ingestion and evidence records

Update, 2026-12-19: [Codex Plus extraction](codex-plus-pilot.md) now has a separate,
bounded live runner and a preserved partial result. The generic extraction
command remains mock/manual-only, and Gemini/Claude launchers remain disabled.
The original offline validation below is a historical record.

Phase 1 was committed by the owner as `b3e545e` ("commit phase 1"). The owner
handles subsequent commits, tags and pushes. The original extractor, providers,
taxonomy, classifier weights and encoder remain unchanged.

This implements the offline M1–M3 foundation in the
[roadmap](manuscript-research-plan.md). No extraction API or model CLI has been
called. Gemini/Codex/Claude support currently consists of request preparation,
configuration/authentication checks and recorded-response parsers. **Live process
and HTTP launchers are deliberately disabled**, including when a live-provider
plan is supplied to `run`. They need the approved pilot and installed-version
isolation preflight before being enabled. This is not a validated live integration.

The [pilot proposal](phase2-extraction-pilot.md) covers samples, models, repeats,
manual review, granularity, costs and sharing. Remaining Phase 1 provenance and
length/author adjustment work can continue independently.

## Storage and interpretation

`storyscope.research.manuscript` accepts UTF-8 `.txt`/`.md` files and explicit
half-open Python Unicode-character offsets. It preserves every byte, including
CRLF, BOM if present and Unicode representation; it does not render Markdown,
normalize newlines or infer scenes. Byte offsets are recorded separately.
Manuscript edits produce a new content-addressed version; segmentation or
completeness edits produce a separate immutable unit view of the same bytes.
Unit kind and declared
narrative completeness are independent fields; an unspecified input defaults to
unknown completeness. The same unchanged text with different scope has a
different extraction-plan identity.

The store is intentionally simple files:

| Layer | Artifact | Meaning |
|---|---|---|
| Original manuscript | `documents/<id>/<version>/<unit-view>/original.utf8`, `document.json` | Immutable bytes, version hash, explicit units and anchors |
| Original assignments | `vectors/<id>/assignments.original.json` | Raw parsed answers or explicitly identified released values |
| Provider responses | `response.<dimension>.raw`; extraction attempt/cache files | Exact responses, including invalid output; absent original responses are explicitly marked not supplied |
| Baseline normalization | `values.baseline_normalized.json` | Unchanged original extractor normalizer, unless input is already released-normalized |
| Classifier inputs | `values.classifier.json`, `encoded.*.npy`, schema files | Original encoder; full 462 / narrative 410 columns; statistical annotations do not alter inputs |
| Statistical annotations | `annotations.statistical.json` | Strict decoding of original answers, including missing/unrecognized/partially recognized states |
| Scope annotations | `annotations.scope.json` | Provisional local/context/whole-work assessability; separate from assignments |
| Evidence | `reviews/<hash>/review.json` | Append-only competing literary reviews, not replacement values |
| Analysis | JSON, Markdown, archived run manifest | Fixed Full/Narrative binary scores and all signed taxonomy SHAP contributions |

Document directory hash components use 16-character prefixes to limit Windows
path length; records retain full SHA-256 hashes and immutable writes reject
prefix collisions. Pilot archives flatten attachment names and preserve a
complete path/hash index for restoration.

Raw nulls remain nulls in original assignments even though the baseline normalizer
maps them to `n/a`. Released feature rows must use `released_normalized` input
representation to avoid applying the extractor normalizer a second time.
`attach-run` copies all ten raw responses into the vector bundle and binds
provider observations, plan identity, repetition ID and ledger fingerprint.
Manually attached vectors require an explicit origin, configuration and text hash.
Fixtures stay labeled as fixtures through inference and explanations.

The 280,000-character cutoff is detected at planning time, at exactly the same
Python-character boundary as the upstream builder. Plans report original,
transmitted and discarded character counts, prefix hash and truncation marker.
They retain the complete original document. Ingestion does not split oversized
texts automatically. Reports flag truncated inputs; do not interpret resulting
features as observations of the whole manuscript.

## CLI examples

Use the pinned environment from [Phase 1 reproduction](phase1-reproduction.md).
The examples below use `python` for readability. All generated/private material
belongs under ignored `outputs/` or another private store, never in source control.

```powershell
python -m storyscope.research.manuscript ingest scene.txt --document-id draft --units units.json
```

Example `units.json` (replace the offsets with actual boundaries):

```json
[{"unit_id":"scene-1","start":0,"end":1240,"kind":"scene","completeness":"incomplete"}]
```

The command prints the content-addressed `document.json` path. Use it below as
`<document>`; arguments in angle brackets are placeholders.

```powershell
python -m storyscope.research.extraction plan <document> scene-1 --config storyscope/research/extraction_configs/mock.json --output outputs/research/scene.plan.json
python -m storyscope.research.extraction run outputs/research/scene.plan.json --repeat repeat-01 --max-requests 10
python -m storyscope.research.extraction attach-run <document> scene-1 outputs/research/scene.plan.json <ledger.json>
python -m storyscope.research.manuscript analyze <document> scene-1 <vector.json> --output outputs/research/scene.analysis.json
```

Mock answers choose first allowed values solely to exercise software. Their
scores say nothing about the manuscript. For existing responses, choose the
manual configuration and put one JSON object per dimension in `<responses>`:

```powershell
python -m storyscope.research.extraction run <manual-plan.json> --manual-dir <responses> --repeat manual-01 --max-requests 10
python -m storyscope.research.manuscript attach <document> scene-1 <complete-vector.json> --origin released_reference --configuration <config.json> --source-text-sha256 <hash> --representation released_normalized
```

Manual responses are not declared human gold annotations. Original external
envelopes can be inspected with `parse_recording` for Gemini, Codex JSONL or
Claude JSON: it retains raw bytes, whitelists observable usage/model metadata and
rejects incomplete responses and detected tool activity. Authentication/billing
cannot be inferred from a response recording and remain unknown.

## Isolation, caching and recovery

Planning invokes only the original prompt builder: one independent request per
dimension, ten dimensions, no appended source labels, existing assignments or
scores. A separate structured **shape** schema checks keys and types without
replacing the original response choices. Unsupported labels and raw nulls are
retained with diagnostics, not silently repaired for statistics. JSON duplicate
keys, invalid containers, nonfinite numbers and missing/extra IDs fail parsing.

Provider request plans contain only prompt/schema material. Controller plans and
evaluation sidecars must never be placed in a provider working directory or
passed as CLI context. Future launchers must create an empty per-request working
directory outside this repository, disable tools/MCP/skills/hooks/context loading
where supported, send prose through stdin, and reject any contamination. An
empty cwd and a read-only sandbox alone do not guarantee isolation. Managed
hooks/settings need separate verification; unavailable controls are a blocker
for that provider, not a reason to weaken the experiment.

Cache identity binds text/version/scope, prompt bytes, taxonomy, wrapper/provider
code hashes, explicit provider/model/settings and repetition ID. It deliberately
includes requested unsupported controls only when marked as such in plans;
CLI seed/temperature settings are rejected. All current configurations have
separate experimental IDs; preserving baseline prompt text does not make a new
provider or output limit equivalent to the original Vertex configuration.

The default repetition ID reuses responses. **A new `--repeat` ID creates an
independent extraction**, bypassing all previous repetition caches; repeating
the same ID resumes that run. Record provider versions at live preflight; an
unversioned alias does not establish reproducibility. Future seed support also
cannot establish deterministic literary assignment.

The run ledger is atomically updated under a single-writer lock. Request limits
count attempts, including failures, cumulatively across resume. Increase
`--max-requests` explicitly to extend a budget. Offline runs reserve/spend $0;
`--max-estimated-usd` does **not** establish a live billing cap. Each invocation's
limits are recorded. Rate-limit retry times defer execution without sleeping;
the whole provider pauses until eligible. Minimum request spacing is configurable.
Malformed responses remain failed until `--retry-failed` is supplied; they retain
their original bytes and a fresh numbered attempt records the retry. Maximum
attempts default to three. A process interrupted with an inflight entry is not
automatically replayed: inspect its numbered attempt and billing/response status
before deliberately editing the recovery ledger. Stale locks similarly require
operator inspection. No provider/authentication fallback exists.

## Evidence and scope

Each review binds an immutable document/version/unit and vector/feature. Spans
are unit-relative half-open character offsets with exact quotes; counterevidence
uses the same structure. Allowed states are `unreviewed`, `supported`, `ambiguous`,
`unsupported`, `unverifiable_missing_context`. Human and experimental-model
reviewers are recorded separately. A model review requires its own configuration;
it never becomes human-reviewed by asserting confidence.

```json
{
  "binding": {"document_id":"...","version_sha256":"...","unit_id":"...","text_sha256":"...","kind":"scene","completeness":"incomplete","start":0,"end":1240},
  "vector_id":"...",
  "feature_id":"AGENT_EMO_009",
  "status":"ambiguous",
  "reviewer_kind":"human",
  "reviewer_id":"reviewer-1",
  "reviewed_at":"2026-12-11",
  "spans":[{"start":0,"end":18,"quote":"exact saved text..."}],
  "counterevidence":[],
  "rationale":"Explain the inference and competing readings.",
  "alternative_values":[],
  "missing_context":["Earlier focalization context"]
}
```

```powershell
python -m storyscope.research.evidence <document> scene-1 <vector.json> <review.json>
```

Copy the exact binding from the saved vector record; the example is schematic.
Exact quote validation establishes anchoring, not relevance or literary truth.
Scope is provisional: sentence-fragment evidence is locally assessable; emotional
dominance, POV and focalization require context; themes, endings and resolution
may require the whole work. The other features conservatively default to
context-dependent unless the documented whole-work heuristic applies. All 304
scope annotations remain explicitly unvalidated pending feature-by-feature
manual review. Do not infer absence from an excerpt or equate a complete scene
with a complete story.

## Offline comparisons

```powershell
python -m storyscope.research.extraction_comparison <left-vector-values.json> <right-vector-values.json> --output outputs/research/agreement.json
python -m storyscope.research.extraction_comparison <left-analysis.json> <right-analysis.json> --analyses --output outputs/research/variation.json
```

Assignment comparison reports strict eligibility/status denominators, canonical
agreement, multi-select Jaccard/additions/removals, ordinal step differences and
scale differences. Nominal categories are never treated as ordered numbers.
Analysis comparison requires identical text/scope/model identities, and exports
score, margin and every SHAP contribution difference. Granularity comparisons
need a separately labeled protocol rather than passing this repeated-text guard.
These are descriptive pairwise measurements; small pilots do not justify
taxonomy-wide significance claims or accuracy estimates without reviewed labels.

Inference uses the two supplied binary classifiers and native exact TreeSHAP,
with signed expanded columns summed to features. Contributions are human-versus-AI
log-odds relative to the SHAP base, not probability changes or percentages of
authorship. Prevalence comes from the existing reference statistics; SHAP is
classifier reliance; evidence review is assignment validity. None substitutes
for either of the other two.

## Validation receipt

The final full suite passed **150 tests** in 140.118 seconds in the pinned
Windows/Python 3.13 research environment. The offline integration run exercised
budget pause/resume, two independent mock repetitions, raw-response attachment,
fixed-model/SHAP analysis and exact evidence anchoring. Attaching one released AI
reference vector to its original public prose reproduced both existing binary
classifier scores exactly; both SHAP additivity checks passed. This validates
the software path, not new literary extraction accuracy or model stability.

Local generated artifacts (ignored by Git):

- `outputs/research/phase2-pilot-v3/pilot.json`: final blinded sample preparation,
  rendered prompts, excerpt boundaries, costs and restoration index;
  run `20261211T235432136239Z-b48a7dbb603c`.
- `outputs/research/phase2-offline-validation-v2/receipt.json`: integration/parity
  receipt; adjacent `tests.receipt.json` records the test result.
- `outputs/research/phase2_verification.json`: all three final pilot/analysis
  archives verified, **427 archive/convenience checks and 46 bound input checks**;
  run `20261211T235722265412Z-55dcb28f44c2`.

Earlier `phase2-pilot*` and `phase2-offline-validation` directories are development
attempts, including superseded path-length and missing-convenience-copy failures.
Use the final paths above. The original StoryScope code, configuration, data,
encoder and models have no diff against the approved Phase 1 commit. **Zero live
extraction calls and zero human literary reviews were performed.**
