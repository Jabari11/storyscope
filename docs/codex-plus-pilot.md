# Codex Plus reference extraction pilot

The first reference is an **actually generated public story**, with generation
provenance in the released StoryScope prose dataset. It is not selected because
a detector called it AI. Its released feature vector is a comparator, not a gold
annotation. No new sample needs to be found for this stage.

A documented human-authored story that receives AI flags is a separate, useful
later diagnostic sample. We also need ordinary human controls, rather than
selecting only detector mistakes, to investigate false positives without that
selection bias. AI-assisted manuscripts need their own process history and
manual feature review. The public download does not contain original human prose.

## Completed three-repeat pilot

All **30 dimensions / three complete 304-feature vectors** finished on December
19, 2026 at approximately **1:18 PM America/New_York**. There were 31 native CLI
invocations including the two preserved earlier attempts. The worker reached an
enforced quota pause after 22 successful dimensions, waited for the service's
reported 1:14:16 PM reset, checked eligibility again and completed the remaining
eight. It did not use the rumored 7 PM reset, buy credits or switch billing.

| Repeat | Eligible agreement with released assignments | Full human-class score | Narrative human-class score |
|---|---:|---:|---:|
| 1 | 193 / 285 (67.7%) | 6.21133e-7 | 7.05995e-6 |
| 2 | 188 / 284 (66.2%) | 9.25982e-7 | 1.89879e-7 |
| 3 | 188 / 287 (65.5%) | 2.75364e-5 | 5.84675e-5 |

Eligible agreement **between the independent repeats** was 91.9%, 89.1% and
88.7%. This is substantially higher than agreement with the released vector.
Neither is an assignment-accuracy estimate. Unknown original extraction settings,
provider differences, prompt ambiguities and literary interpretation remain
possible contributors; one story cannot distinguish their population effects.

All scores favored the AI class for this known-generated story. Yet repeat
margin ranges were **3.7917 Full** and **5.7299 Narrative** human-class log-odds,
and pairwise SHAP L1 differences reached **19.0507 Full** and **17.0639 Narrative**.
Near-zero scores can conceal explanation variation. All exact SHAP additivity
checks passed. SHAP reflects model behavior and interactions, not a causal or
independent literary effect of a feature.

The final [study summary](../outputs/research/codex-plus-pilot-study.md),
[JSON results](../outputs/research/codex-plus-pilot-study.json) and
[verification](../outputs/research/codex-plus-pilot-study-verification.json)
preserve all comparisons and the completed worker receipt. The final study
archive is `20261219T181823723068Z-458178c6096e`; its archive and bound inputs
passed verification. Original implementation, taxonomy, classifiers and
reference vectors remain unchanged.

Each run had **13–17 raw answers unrecognized by strict decoding** and 3–4
`n/a` answers. Many raw exceptions were short labels accepted heuristically by
the shipped normalizer. Those mappings are retained, separately from strict
status counts. The offline closeout tool inspects every raw/normalized answer
and the actual encoded arrays, distinguishes recurring reference differences
from repeat instability, and prepares a separate review packet containing prose
and taxonomy guidance without model assignments or scores:

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe tools/audit_codex_study.py outputs/research/codex-plus-pilot-study.json --output outputs/research/codex-plus-pilot-quality.json
```

See [quality audit](../outputs/research/codex-plus-pilot-quality.md) and
[unreviewed task packet](../outputs/research/codex-plus-pilot-quality.review-tasks.json).
This packet is assignment-blinded, not a guarantee that the reviewer is unaware
of the story's origin. It includes influential discrepancies, agreement controls
and raw response issues. These are diagnostic tasks, not a representative sample
for estimating accuracy. No human review or private-manuscript extraction has
been performed. Further live samples/providers remain a separate pilot decision.

Across all three repeats, **170 features consistently matched the released
assignment, 69 consistently differed, 43 varied between repeats, and 22 were not
jointly eligible for strict comparison**. The 69 recurring differences deserve
particular attention: consistency alone does not establish validity. One raw
`no` answer for `SOC_REL_012` remained unrecognized after baseline normalization
in repeat 1 and became a missing classifier input. The other two repeats had
no missing encoded features. No replacement value was supplied.

The quality audit prepared **20 unreviewed tasks**, including influential
discrepancies, five agreement controls and five raw-response issues. It adds one
passing consensus/eligibility test to the 29 passing provider/workflow tests.

## Initial concrete protocol (preserved)

The user asked to proceed within the included Plus allowance on 2026-12-19.
The recorded protocol for this initial pilot lives in
`outputs/research/codex-plus-pilot-20261219/protocol.json`.

The initial recovery continuation is `outputs/research/codex-plus-pilot-20261219-r3`.
The initial and `-r2` directories preserve startup/parser failures and a completed
response that was recovered offline. The continuation carries their two CLI
invocations and the original allowance baseline forward, leaving at most 28 new
invocations. It does not start a fresh 30-call allowance envelope.

| Control | Configuration |
|---|---|
| Text | Existing sample-01, 2,144 whitespace words; verified against the pinned public generation record |
| Extraction | All ten unchanged original dimension prompts, 304 features |
| Provider | Official installed `codex exec`, ChatGPT subscription authentication |
| Model | `gpt-6.2-sol`, low reasoning, standard service tier; no fast/ultrafast mode |
| Experimental identity | `experimental-codex-plus-low-v2` |
| CLI | Native Windows `codex-cli 0.177.4`, executable hash bound to the protocol |
| Repetitions | Three independent runs; separate processes per dimension and repeat |
| Maximum | 30 dimension invocations total, including failures; no automatic retry |
| Financial scope | $0 incremental API budget; API keys/routing overrides and paid-credit fallback rejected |
| Reserve | Pause at 30% remaining in any returned allowance window |
| Pilot usage budget | Pause after an observed reduction of ten percentage points in any quota window |
| Execution batch | One new invocation by default; operator can explicitly request a larger bounded batch |
| Input/time bounds | At most 40,000 rendered prompt characters and 180 seconds per invocation |
| Sharing | This public reference text only; no private manuscript |

The old Gemini, Claude and generic live-provider entry points remain disabled.
The bounded Codex runner uses the same provider-independent prompt planner,
response validation, normalization/cache artifacts and vector/inference tools.
Preserving the prompts does not establish equivalence to the historical Gemini
extraction settings or identify exactly how the released assignments were made.

## December 19 included-usage continuation

The user explicitly removed the voluntary five-hour/weekly allowance reserves
and authorized waiting through service-enforced limits for today. The separate
controller `storyscope.research.codex_continue` records this amendment in
`outputs/research/codex-plus-pilot-20261219-continued/policy.json`. It does not
change the pinned original extraction implementation, prompt plan, native CLI
configuration, existing recordings or cache identities.

- Goal: 30 successful dimension extractions, forming three independent complete
  vectors for the same public story. The recovered first dimension is reused.
- Maximum: 40 total native CLI invocations, including the two earlier attempts.
  This allows limited service-confirmed quota denials without unbounded retries.
- Voluntary allowance reserve and observed ten-point usage-drop cap: removed
  for this continuation only. The earlier policy remains recorded unchanged.
- Automatic waiting requires an actual service-reported exhausted-window reset
  and a fresh eligible account check. A rumored reset time is never used.
- Authorization expires at midnight America/New_York after December 19. A
  reset outside that interval does not authorize another day's extraction.
- Plus included usage only; $0 API budget, no paid-credit fallback, no credit
  purchases/reset consumption, no provider/model substitution. Unknown account
  states, unknown failures and unchecked work stop for review.
- Create a `STOP` file inside the continuation directory to pause between
  requests or interrupt a quota wait. A request already in progress may finish.

The source of this controller is hashed separately in the amendment. Finish
controller changes before preparation; do not modify pinned sources mid-run.

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_continue amend outputs/research/codex-plus-pilot-20261219-r3 --output-dir outputs/research/codex-plus-pilot-20261219-continued
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_continue run outputs/research/codex-plus-pilot-20261219-continued --execute --jobs 40 --wait-for-quota
```

Prepare only once. Reusing the run command resumes the saved schedule and
invocation count; successful responses are never regenerated. Only a recorded
quota denial with no completed model turn may be retried automatically after
the provider actually permits included usage again. Other failures require
inspection, even if a quota limit also appears.

The provider-free evaluator freezes the current ledger, validates cached
responses, and compares assignments against the released vector. It scores
only complete ten-dimension vectors using the unchanged binary Full and
Narrative classifiers and exact TreeSHAP. Complete repeats are compared with
each other for eligible agreement, category transitions, ordered differences,
multi-select additions/removals, class-score changes and per-feature SHAP
changes. It never selects the most human-associated repeat.

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_study outputs/research/codex-plus-pilot-20261219-continued --output outputs/research/codex-plus-pilot-study.json
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.verify_run outputs/research/codex-plus-pilot-study.manifest.json --check-inputs --output outputs/research/codex-plus-pilot-study-verification.json
```

The JSON, Markdown summary and manifest archive preserve status counts,
eligibility denominators, raw/normalized/encoded layers, fixed-model hashes,
SHAP additivity checks, source snapshots and environment information. A partial
study cannot produce a full classifier score. Re-running the evaluator while
extraction continues creates a new immutable archive rather than rewriting the
earlier snapshot. Agreement is not accuracy, SHAP values are human-class
log-odds, and class scores are not authorship percentages. One text and three
repeats provide descriptive results, not population confidence intervals.

For a long quota wait, `tools/run_codex_pilot_day.py CONTINUATION --output REPORT
--execute` runs the same approved continuation and then performs the offline
evaluation and archive verification automatically. It does not prepare a new
protocol or extend the day's authorization. The completed hidden desktop worker
records its process ID and terminal status in `CONTINUATION/worker.json`; its
stdout/stderr are `outputs/research/codex-plus-pilot-worker.{stdout,stderr}.log`.
Keep Windows awake and network-connected for the worker to continue. Unknown
failures still stop for review. An operator pause or expired authorization is
reported as paused, never as a completed experiment.

The initial complete run found **193/285 eligible agreements (67.7%)** across
304 assignments. Its human-class scores were approximately **6.21133e-7 Full**
and **7.05995e-6 Narrative**. Relative to the released vector, the Narrative
margin changed only +0.0528 human log-odds, while summed absolute feature SHAP
changes reached 30.5482. Similar scores therefore need not imply similar
explanations. These were preliminary one-run results; all three completed
repeats and final scope/status are recorded in the
[study report](../outputs/research/codex-plus-pilot-study.md), with full
[machine-readable results](../outputs/research/codex-plus-pilot-study.json).

The new continuation/evaluation tests cover removal of the voluntary reserve,
hard invocation limits, stopping on unknown failures, real-reset resumption,
day expiry, completed-turn protection against retry, incomplete-vector exclusion,
fixed-model/SHAP output and archive verification. They make no live model calls.
The combined subscription, budget-resumption, continuation, evaluation and
background-wrapper checks passed **29 tests** on December 19.

## Account and allowance preflight

The sandbox runs under a different local user from the desktop CLI. Its “not
logged in” result was not the desktop account's status. A read-only check under
the desktop user confirmed ChatGPT authentication and **Plus**. The initial
redacted snapshot reported 53% of the five-hour window and 74% of the weekly
window remaining, ordinary included usage allowed, no paid credits, and no
managed additional instructions/requirements. These are historical observations;
the runner refreshes them before and after every invocation.

The control client uses only official stdio app-server metadata methods:
initialization, `account/read`, `account/rateLimits/read`, `model/list` and
`configRequirements/read`. It cannot start model turns, log in, buy credits,
consume earned resets, send credit-request emails or change account settings.
Only allowlisted fields are saved: no account email, account ID, tokens or
credential contents. The account service must explicitly confirm included usage,
Plus, advertised low reasoning support, sufficient quota and no available paid
credit fallback before extraction is eligible. Unknown state pauses execution.

For current usage behavior see the
[official plan guide](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan).
Plus usage can be shared with other chats and has both short and weekly limits.
It is not a fixed number of requests: model, context, reasoning and other
settings affect consumption. Usage observations cannot be attributed entirely
to the pilot when other account activity runs concurrently.

Read-only metadata access is documented in the
[official app-server protocol](https://developers.openai.com/codex/app-server).
We use that interface for account checks; generation remains the requested
noninteractive `codex exec` interface.

## Isolation and retained records

Each extraction starts a new CLI process in a fresh empty temporary directory
outside the repository. The only request files are the neutral literary analyst
instructions and structured response schema. Prose is sent via stdin. Authorship
labels, released assignments, classifier results, SHAP explanations, controller
paths and evaluation files are never supplied as model context.

The runner ignores user/project configuration and exec-policy rules, supplies
replacement neutral instructions, disables project instructions and skill
instructions/discovery, and disables shell, image, browser, app, plugin, hook,
memory and delegation integrations. It uses read-only sandboxing, no approvals,
no session resume/persistence, forced ChatGPT authentication and the built-in
OpenAI provider. Managed requirements are not bypassed: their presence blocks
this pilot pending review. Any tool/context operation in the output stream stops
the process and marks the response contaminated.

The isolated child never receives inherited parent conversation/session IDs.
Sandbox controls remain intact. CLI settings and effective versions are recorded;
secrets and provider-routing overrides cause a failure, not a silent change of
authentication.

Every invocation retains the exact prompt, stdout JSONL, final answer, stderr,
execution configuration, request identity, usage metadata and before/after quota
snapshots. Raw responses, parsed assignments, baseline normalization and strict
statistical diagnostics remain separate. Complete vectors can subsequently be
attached to the saved text and encoded/explained with the unchanged classifiers.
Assignment validity remains unreviewed.

The upstream prompt's 280,000-character truncation behavior is preserved and
reported by the planner; the selected story is below that threshold. The extra
40,000-character bound applies to this small pilot's entire rendered requests.
No shorter or rewritten replacement story is substituted to fit a budget.

## Running and resuming

Commands below assume the desktop user's existing Codex login and the pinned
research Python. The sandbox identity may not have access to that login; it
must not receive a copied token as a workaround.

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_subscription --output outputs/research/codex-account-check.json
```

Use a fresh output filename for a new immutable preflight record. Prepare a new
pilot only when it does not already exist:

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_pilot prepare --reference-pilot outputs/research/phase2-pilot-v3/pilot.json --output-dir outputs/research/codex-plus-pilot-20261219
```

The protocol, exact text identity, prompt hashes, executable hash, limits and
experimental configuration are reviewable before the first model request.
Explicitly launch a bounded batch:

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_pilot run outputs/research/codex-plus-pilot-20261219 --execute --jobs 1
```

The same command resumes the fixed schedule and skips successful invocations.
The global 30-invocation counter persists across batches and all three repeats.
New repeats bypass prior-repeat caches; they do not reuse cached assignments as
evidence of stability. A failure, tool event, timeout or unchecked post-call state
stops continuation for review. Inspect the raw attempt before any reattempt;
unknown charged/inflight work is never silently repeated.

A quota-window reset requires an explicit read-only-account review/rebase:

```powershell
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_budget_resume outputs/research/codex-plus-pilot-20261219-r3 --apply
.\outputs\research\environments\phase1-py313\Scripts\python.exe -m storyscope.research.codex_pilot run outputs/research/codex-plus-pilot-20261219-r3 --execute --jobs 1
```

The review requires an observed natural reset and a currently eligible Plus
snapshot. It renews only expired-window budget baselines; unchanged weekly
budgets and all invocation counters remain intact. It cannot buy/consume reset
credits or rebase a still-active window merely because time has passed. The
before-ledger, new observation, derived budget baseline and controller source
hash are preserved in an audit folder. A failure/unchecked invocation still
requires review first.

A new CLI version or changed extraction sources requires a new recorded
configuration; old raw responses and manifests remain intact. No model/provider
fallback or extra-credit purchase is attempted.

## Practical limits and interpretation

Allowance snapshots are not reservations. Codex can perform internal retries or
structured-output repair; one dimension invocation is not guaranteed to be one
underlying HTTP call. The wrapper cannot enforce a hard output-token or
provider-side per-turn allowance cap through `codex exec`. Requested output
limits are recorded as unsupported controls, not falsely advertised as enforced.
One in-flight request can cross an observed-usage boundary before the following
check. The reserve, small input, low reasoning, timeout and one-job start limit
that exposure; paid-credit/API fallback is not permitted.

The first dimension checks the isolation/response path. Complete ten-dimension
repeats are needed for whole-vector agreement and fixed-model/SHAP comparisons.
Report agreement eligibility and unrecognized/missing labels separately. The
original prompt's contradictory binary instructions, omitted detection guidance
and abbreviated choice lists are preserved experimental limitations. We do not
repair them silently or select the best-scoring repeat.

Repeated agreement measures stability, agreement with the released vector
measures comparability, and manually reviewed text evidence measures assignment
validity. These do not establish one another. Human-class scores remain model
outputs, not percentages of authorship. No false-positive conclusion about a
human manuscript follows from this known-generated reference pilot.

## Initial result, 2026-12-19

One dimension completed: **25 feature assignments**, with 23 recognized labels
and two `n/a` answers. Against the released assignments, **14 of 23 eligible
features agreed (60.9%)**, and nine differed. The two inapplicable assignments
are excluded from that eligible agreement denominator. This is a single text and
dimension, not a measured accuracy rate, nor a repeated-extraction stability
result. No full 304-feature vector, new classifier prediction or SHAP variation
estimate has been produced.

The native CLI emits two specific startup notices as `error` items: the opted-in
host-skill-discovery control is developmental, and disabled Code Mode host makes
Code Mode fail closed. The first attempt was interrupted by an overly strict
event guard. A second invocation returned a complete JSON answer but the parser
initially rejected those notices. Both attempts remain recorded. An explicit
offline audit verified identical prompt/schema/model settings, matching final
answer/JSONL, and no tool events, then recovered the answer without regenerating
it. Only those exact known notices are exempted; unknown errors and all tool
activity still fail. All assignments remain literarily unreviewed.

The completed response reports 9,273 input tokens and 725 output tokens, with
361 reasoning-output tokens reported within the usage record. Preserve the raw
usage fields rather than assume these categories should be added together.
The earlier interrupted invocation has no completed turn/usage record; its
unreported consumption is unknown, not asserted to be zero.

Before further extraction, the live account check reported **30% remaining in
the five-hour window and 70% weekly**. The runner paused without another model
request. The short window's reported reset is **December 19, 2026, 1:14:16 PM
America/New_York**; the weekly reset is December 23 at 3:15:07 PM. Those are
recorded account timestamps, not a promise about future entitlement or remaining
usage. This coding conversation and other activity share the same allowance.
Subscription authentication was verified throughout; no API-key billing or
paid-credit fallback was used.

The machine-readable [partial research report](../outputs/research/codex-plus-pilot-partial.json)
and [short summary](../outputs/research/codex-plus-pilot-partial.md) preserve the
comparison, scope limitations, snapshots and archived execution evidence. The
original full suite passed 164 tests before live execution. After correcting
notice handling and adding offline recovery/reset review, 30 targeted tests
passed. No human literary review has yet adjudicated the nine disagreements.
