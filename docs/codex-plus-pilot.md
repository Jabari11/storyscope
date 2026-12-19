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

## Current concrete protocol

The user asked to proceed within the included Plus allowance on 2026-12-19.
The recorded protocol for this initial pilot lives in
`outputs/research/codex-plus-pilot-20261219/protocol.json`.

The current continuation is `outputs/research/codex-plus-pilot-20261219-r3`.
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
