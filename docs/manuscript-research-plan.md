# Next-phase plan: manuscript evidence and assignment validity

Implementation update (2026-12-11): the [offline M1–M3 workflow](phase2-offline.md)
is implemented. The [current staged pilot proposal](phase2-extraction-pilot.md)
supersedes the illustrative M4 request counts below and adds subscription CLI
providers, repeated public-reference extraction, manual review and granularity
controls. Live launchers remain disabled. The owner handles commits/tags/pushes.

The [Phase 1 closeout](phase1-readiness.md) establishes the fixed-model reference
tools and records remaining gaps. Next is a small offline manuscript workflow,
followed by a controlled extraction/audit pilot. This document specifies those
slices; it does not authorize paid calls, select a provider, or claim that an
assignment auditor has already been implemented.

## Slice M1: offline text units and feature-vector attachment

Input is UTF-8 plain text or Markdown with explicitly supplied scene/chapter
boundaries. Preserve the original bytes/text, a document/version hash, stable unit
IDs and offsets into the document. Keep excerpt scope separate from chapter or
novel scope; do not silently choose segmentation with an LLM. Edits produce new
versions rather than overwrite old evidence anchors.

Allow user-supplied or cached complete feature vectors to be attached to a unit
with origin, configuration and source-text hash. Fixture vectors must be marked
as fixtures, not literary extractions. Reuse the unchanged classifier encoder,
native inference and SHAP modules to produce Full/Narrative human-class model
scores, signed local drivers, raw assignments and input-quality annotations.
Default audit status is unreviewed. Scope/domain warnings remain attached to
scene, chapter, novel and collaborative-fiction reports.

Acceptance: an offline fixture can be traced from exact text/hash/offsets through
vector/configuration identity to scores and explanations; changed text cannot
silently reuse the old vector or evidence. No provider is called.

## Slice M2: evidence and review records

Store each feature assignment independently of its audit: raw extractor answer,
baseline-encoded interpretation, statistical decoding, applicable scope and
configuration. Evidence records reference exact text/version/unit, quote spans
and offsets, plus relevant counterevidence or missing context. Mechanical quote
and offset validation is separate from literary relevance.

Review states should distinguish unreviewed, supported, ambiguous, unsupported,
and unverifiable due to missing scope/context. Record whether a human or an
experimental model made the review. A valid allowed label or an exact quotation
is not sufficient evidence of a correct inference. Keep alternative readings
and uncertainty rather than silently replace the baseline assignment.

Acceptance: every cited span resolves to the saved text; stale/mismatched spans
fail validation; competing readings can coexist; no assignment is labeled
human-verified because an LLM expressed confidence. The three measurements remain
visible: prevalence, classifier reliance and assignment validity.

## Slice M3: baseline extraction wrapper and cache, initially mocked

Wrap the untouched original extractor separately from experimental policies.
Cache identity includes exact text/unit scope, taxonomy hash, prompt bytes,
provider/model/version, generation settings, extraction code/configuration,
attempt identity and requested seed/support. Preserve raw responses, structured
parse, baseline normalization and failures/retries as distinct intermediates.
Never overwrite original outputs or mix policies in an unlabeled vector table.

Use a fake provider only for software tests. A cache hit needs no external call;
deliberate repeated-run experiments need distinct attempt IDs so caching does not
masquerade as extraction stability. Record unsupported provider controls rather
than invent determinism. Export a dry-run request/token-estimate plan before calls.

Acceptance: identical input/configuration reuses a result; any relevant change
invalidates the cache; repeated experiments retain separate raw attempts;
malformed/missing output remains an explicit failure state. No paid calls are
required for this slice.

## Slice M4: manually reviewed pilot and comparative extraction

Prepare a small text/feature reference set spanning the intended prose and POV
conditions. Begin with two text units and a focused manual review of emotional
mode/channels, explicit labels, genre, person, focalization and interior access.
Complete model vectors still require all model features; reviewing selected
features does not validate the other assignments or the whole taxonomy.

Compare the frozen baseline policy with a named experimental policy that makes
full response choices, taxonomy-specific binary labels, detection guidance,
missing/applicability states and evidence requirements explicit. Experimental
evidence requests change the prompt and may change assignments; they are not a
transparent repair to baseline behavior.

An initial upper-bound extraction design is two units x two configurations x
three independent attempts x ten dimensions = 120 extraction requests, plus
separately budgeted auditing requests. Before live calls, decide provider/model,
model-version reporting, budget cap, permitted text-sharing scope and any local
provider alternative. Do not assume the current repository configuration generated
the released corpus or represents the desired pilot choice.

Acceptance: report response validity separately from manually assessed correctness,
reviewer disagreements, repeated-run assignment stability, and downstream
score/SHAP variability. Preserve intermediate raw data. Do not optimize prompts,
select attempts, or rewrite prose to maximize human-class scores.

## Parallel research follow-ups

- G01: obtain artifact-bound training/evaluation provenance if available. No
  messages have been sent; [draft upstream questions](phase1-readiness.md) are ready.
- G02/G05: use the new full lengths and recorded author/anthology labels in a
  prespecified sensitivity study. Keep human-count/AI-token conventions explicit,
  report common support, and label author-identity/disambiguation limits. Earlier
  statistics and prompt-only intervals are unchanged until a new protocol is run.
- After assignment reliability is understood, support imported external detector
  scores such as Pangram, with detector version/date, exact input text and unit
  identity. Treat correlation as observational, including detector instability.
- Revision tracking, interactive exploration and saved LDA/PCA transformations
  remain later work, driven by concrete research needs. No GUI is required for
  the first useful end-to-end investigative report.
