# Proposed extraction validation pilot — approval pending

Update, 2026-12-19: the user approved proceeding with the initial public-reference
Codex pilot within Plus included usage. See the [concrete protocol and partial
result](codex-plus-pilot.md). One dimension completed; the quota reserve paused
further calls. Other providers, private text and expanded sample stages remain
unapproved. The proposal below records the original broader design.

As of 2026-12-11, this is a proposed protocol, not authorization to transmit
texts. No live extraction has occurred. The immediate question is whether new
prose yields reliable comparable assignments and explanations, not whether a
prompt can raise human-class scores. Software fixtures do not answer that question.

## Start small and use existing plans

Recommended first approval: **one selected AI story, Codex subscription only,
three independent complete extractions: 30 requests, $0 incremental API budget**.
Begin with one dimension as an isolation/response-format check, then resume the
remaining 29 requests within that same cap. This is a feasibility stage, not an
accuracy study. Stop on quota exhaustion, unexpected billing/authentication,
unexpected tool/context access, or invalid execution provenance. Do not use
credits, extra usage, API keys or another model as automatic fallbacks.

After inspecting the first stage, extend to the two-story, three-provider design
below. Providers can be run on different days, one dimension at a time. No
concurrency is necessary; quotas are constraints to pace against, not bypass.
Human sampling and granularity stages are separate approvals, not included in
the initial 30 requests.

Here, a CLI "request" means one isolated dimension invocation, not a guarantee
of one internal provider HTTP call. A CLI can perform internal retries or
structured-output repair; record observable usage and treat unobservable internal
call counts as a limitation. The wrapper must not promise a hard provider-call
or token cap that the CLI cannot enforce.

| Provider | Proposed model/configuration | Authentication and price intent | Status |
|---|---|---|---|
| Codex CLI | `gpt-6.2-sol`, low effort, `experimental-codex-subscription-v1` | Existing ChatGPT subscription, no API credentials or extra paid usage | CLI 0.175.0 installed; model/account access and effective isolation unverified |
| Claude Code CLI | `sonnet`, low effort, `experimental-claude-subscription-v1` | Existing claude.ai subscription, no Console/API/helper/third-party routing or extra usage | CLI 2.1.346 installed; resolve and pin actual model before approving a run |
| Gemini Developer API | `gemini-3-flash-preview`, low thinking, 8,192 maximum output tokens/dimension, `experimental-gemini3flash-direct-free-v1` | Free-tier project only; no paid fallback | Official model/pricing page still lists it; account-specific availability, quota and free-tier eligibility unverified |
| Manual/mock | Saved JSON / deterministic fixture | Entirely offline | Implemented and tested |

The Codex model is an explicit candidate from the current
[official model guide](https://developers.openai.com/codex/models), not a claim
that the local account can use it. Claude's alias is intentionally **not yet a
frozen model version**; resolve it and approve an explicit identity before the
pilot. See [Claude model configuration](https://code.claude.com/docs/en/model-config).
If a chosen model is unavailable, amend and review the configuration rather
than silently substituting. Different providers/settings remain distinct
experiments even with identical prompt text.

The repository's untouched extractor currently selects **Vertex** and
`gemini-3-flash-preview`, with a 65,536 output-token limit. This pilot uses the
same ten original prompts but proposes a separately named **direct API**
configuration and smaller limit. It does not establish which exact historical
extraction produced the released corpus. Original binary label mismatches,
ten-choice display limits, omitted detection guidance and null normalization
are preserved for comparison; see [baseline contract](phase1-readiness.md).

## Samples and blinding

The offline preparer verifies the published dev parquet and feature-table hashes
against revision `befcb672d8b2c8d42a952fa6e40aa723290ff4ea`. It finds **500 AI
texts with exact released prompt/source/title matches**. Selection is deterministic
SHA ordering within first/third-person strata, distinct source and prompt,
1,600–10,000 whitespace words and below the original truncation threshold.
Those strata use existing labels only in the selection controller; they are not
assumed correct for validation.

| Opaque sample | Evaluation identity, hidden from extractors | Released POV stratum | Words | Characters |
|---|---|---|---:|---:|
| sample-01 | prompt 6736, Kimi | first person | 2,144 | 12,811 |
| sample-02 | prompt 7482, Claude | third person | 5,708 | 35,045 |

The generated `evaluation/sample-map.json` and released vectors stay outside
provider working directories. Provider payloads contain only one original
dimension prompt with the prose and response shape schema. They must never see
the source identity, original reverse-engineered writing prompt, other model
assignments, authorship labels, detector/classifier scores or SHAP values.
Controller plans also stay outside the provider's directory. Human reviewers
should receive opaque sample IDs and initially no model outputs/source labels.
Recognizable prose and provider identity can still weaken blinding; record that.

The public parquet contains AI prose but **no original human prose**. Add two
human short-fiction samples only after checking permission and exact text
identity. Prefer owner-authorized or suitably licensed/public-domain short
stories with complete narratives, one first-person and one third-person, then
seek overlap in genre, length and interior access where possible. Public-domain
or external human stories have no released reference vector; their comparator
is manual review, not a fabricated reference join. A manuscript scene can later
be a separate out-of-domain sample with its scope declared.

## Repeated extraction and cross-provider comparison

The expanded core design is 2 AI texts × 3 providers × 3 independent repeats ×
10 dimensions = **180 requests**, 60/provider. Add the two human samples in a
later stage for another 180 requests. All ten dimension requests start fresh;
there is no conversation continuation across dimensions, repeats or samples.
Repeat IDs bypass prior-response caches while allowing interrupted work to
resume under the same ID. Randomize/interleave repeat order using a recorded
schedule after quota constraints are known. Record day/time, returned model
identity, CLI version and requested/observed reasoning settings.

Measure, without selecting the best-scoring attempt:

- Response completeness/parse failures and quality status rates for every
  feature, including applicability, missing/null and nonstandard labels.
- Within-provider repeated agreement and between-provider agreement on the
  identical text. Report exact categorical/binary agreement and transitions,
  ordinal step/scale differences, multi-select exact-set agreement and Jaccard,
  additions/removals. Keep raw answers, baseline-normalized answers and strict
  statistical decoding separate. Report excluded/eligible denominators.
- Agreement with released assignments for the AI samples, explicitly **not gold
  accuracy**. Provider/historical model drift can explain disagreement.
- Every repeat's Full/Narrative human-class score, raw margin and exact signed
  taxonomy TreeSHAP vector. Report score range/SD and pairwise differences,
  contribution changes/L1 distance and top-driver turnover. SHAP differences
  are log-odds differences, not percentage-point authorship contributions.
- Feature-level manually assessed support/ambiguity/error/missing-context rates,
  reported separately from stability and downstream effect magnitude.

Three repeats and two stories provide descriptive pilot diagnostics, not
population confidence intervals. The story/prompt is the sampling unit; do not
treat 304 assignments, ten dimensions or repeated calls as independent stories.
At larger sample sizes, bootstrap whole parent stories with all repeats,
report uncertainty, and prespecify multiplicity handling for taxonomy-wide
claims. Different texts or narrative scopes require separately labeled
granularity comparisons; the implemented same-text comparison rejects them.

## Manual assignment review

Before seeing model/source outputs, a human reviewer labels selected features
in each of the two AI and two permitted human texts. Use allowed categories,
exact supporting and conflicting spans, rationale, alternative readings and
missing-context notes. Review:

- AGENT_EMO_009 and AGENT_EMO_002: every emotional-expression category, separating
  embodied sensations/metaphors, observable behavior and explicit labels.
- AGENT_EMO_001 and AGENT_EMO_012, plus PER_POV_001, PER_FOC_001/002/005 and
  SIT_GEN_001: emotional context, person, interior access, focalization, FID,
  genre and applicability.
- At least one locally assessable feature and one whole-work-dependent feature
  such as sentence fragments and PLT_THM_004 thematic domains. Explicitly audit
  whether the supplied scope makes the judgment possible.

Use a second reviewer if available; otherwise conduct a delayed blind rereview
of a fixed subset and report the single-reviewer limitation. Preserve independent
readings before adjudication. Do not call model-generated evidence "manually
reviewed". No actual human review has been performed by this software task.
Selected-feature review does not validate the remaining classifier inputs.

## Length and narrative completeness experiment

The preparer creates explicit, anchored **800- and 1,600-word starting and
middle excerpts** for each selected AI parent, alongside the full story. These
are excerpts, not automatically detected scenes. All cut points and source
offsets are saved. Complete-story status is provisional from source provenance
and requires manual confirmation; a short output can still be unfinished.

The 2 parents × 4 excerpts × 3 providers × 3 repeats × 10 dimensions would add
**720 requests** beyond the full-story core; do not approve this entire expansion
by default. Begin with one provider and one repeat (80 additional requests),
then repeat or expand only if informative under quotas.

Within each parent, compare equal-length start versus middle excerpts to expose
position/content effects, and 800 versus 1,600 words at comparable positions for
length/context sensitivity. Human reviewers separately identify bounded scenes,
mark scene closure and distinguish local completeness from whole-story
completeness. Do not relabel an arbitrary word window a scene.

To assess completeness beyond length, add **complete short stories in matching
word-count bands**, matched on POV/genre/interior access where feasible, and
compare with equal-length incomplete excerpts. Prefer naturally complete short
works rather than model-written summaries/compressions, which introduce another
intervention. This control set and exact manually selected scene boundaries are
not yet supplied. The present two full stories versus their excerpts alone
**cannot identify an independent causal completeness effect**: length, content
and global narrative structure change together. Keep that limitation explicit.
Report local/context/whole-work features separately with provisional scope
metadata and human-review coverage, not blanket assumptions about absence.

## Rendered-prompt Gemini cost estimate

The offline calculation actually renders all ten untouched prompts for each
selected text and for 15 representative dev stories (10th/50th/90th character
length percentile within each AI source). It includes **ten repetitions of the
prose and all feature instructions**, not one copy of a chapter.

The current official [Gemini pricing table](https://aistudio.google.com/docs/pricing#gemini-3-flash-preview)
lists $0.50/million text input tokens and $3.00/million output tokens, including
thinking; eligible free-tier input/output is free. Exact account eligibility is
not established by that listing. Free-tier sharing conditions differ from paid
service: the same table says free-tier content may be used to improve products.

Token counts here are **estimates, not measured bills**. They use actual rendered
characters and Google's documented approximately four-character/token rule,
with 3–5 characters/token sensitivity. Exact `countTokens` requires an external
request and was not called. After sharing approval, use it on the actual request
payloads and preserve returned counts; reconcile actual extraction usage,
including reasoning/cache tokens. See [token accounting](https://aistudio.google.com/docs/tokens).
The 60-generation-request Gemini core would also need up to 20 unique input
token-count requests, plus an explicitly budgeted model-availability check.
Approve that preflight allowance separately; the extraction counts above exclude
those non-generation requests and do not imply that any have already occurred.

| Text | Estimated input tokens for ten requests | 3–5 chars/token range | Paid-rate scenario with all ten output caps filled |
|---|---:|---:|---:|
| sample-01 | 54,822 | 43,861–73,098 | $0.2732 |
| sample-02 | 110,409 | 88,330–147,210 | $0.3010 |
| Both, three repeats | 495,693 | 396,573–660,924 | **$1.7224** (about $1.8050 with high input estimate) |

The cap scenario uses 8,192 output tokens per request, including any thinking;
it is conservative about output use but **not a hard live spending guarantee**
because inputs are approximate. Across the 15 representative stories, estimated
ten-dimension input is 39,079–195,799 tokens; using the released feature JSON as
a visible-output size proxy gives roughly **$0.031–$0.110/story** before unknown
reasoning tokens. Filling every 8,192-token output cap gives $0.265–$0.344/story.
Using the original 65,536 cap instead gives about $1.986–$2.064/story if filled.
Do not mistake a JSON size proxy for the model's actual generated output.

Recommended current authorization remains **$0 incremental API spend** and
subscription-first pacing. Gemini should use an independently verified free-tier
project, with no billing upgrade/fallback. If free-tier access is unavailable,
pause Gemini and use the approved subscription provider. Any paid pilot would
need a separate approval; a plausible future budget is $2.50 for the two-story,
three-repeat Gemini core including retry allowance, after exact input counting
and bounded generation. It is not approved now and excludes human/granularity
expansions. CLI reported API-equivalent costs are usage diagnostics, not proof
that a subscription incurred that invoice amount. Subscription extra-usage
settings and entitlements must be checked independently.

## Isolation, data sharing and approval record

Official interfaces only. Codex uses
[`exec` noninteractive mode](https://developers.openai.com/codex/noninteractive)
and a [forced ChatGPT login mode](https://developers.openai.com/codex/config-reference),
no user config, a fresh empty cwd, replacement neutral instructions, JSON output,
disabled shell/web tools and ephemeral state. The installed configuration must
also prove no MCP/plugin/skill/managed-context leakage. Read-only filesystem
permissions are insufficient by themselves. Reject tool events rather than
using contaminated results.

Claude uses the documented [`-p` interface](https://code.claude.com/docs/en/cli-reference),
empty built-in tool set, strict empty MCP configuration, safe/restricted mode,
neutral system instructions, no stored session and ignored project/user settings.
Do **not** use `--bare`, which turns off OAuth authentication. Managed hooks can
survive ordinary customization suppression; review them before allowing the
provider. Require `claude auth status` to show claude.ai authentication, as
described in [authentication](https://code.claude.com/docs/en/authentication).
Credential values/account emails must not enter research logs. Both CLI plans
mark unsupported hard output-token limits explicitly; only request counts and
subscription quotas constrain their current proposal.

These CLIs run locally but send prose to their providers. Subscription privacy
settings/retention still apply; ephemeral sessions do not imply zero provider
retention. Review [Claude data usage](https://code.claude.com/docs/en/data-usage)
and [Codex plan/data controls](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)
for the actual account. Public reference prose is the first-stage sharing scope;
do not include unpublished manuscripts, identifying metadata or human text
without separate permission. Local caches, manifests and evidence quotes also
contain prose and remain in ignored private output storage. Do not publish the
reference text bundles merely because the dataset can be downloaded.

Before enabling live execution, approve an exact, recorded configuration that
binds provider/model/version and CLI version, auth/billing mode, sample text
hashes and units, ten prompt hashes, reasoning/output settings, repeat IDs,
maximum total requests including retries, $0 or explicit USD cap, pacing/quota
policy, permitted sharing scope and retention choice. Verify model availability,
account authentication, effective tool isolation and billing mode without
extracting features, then run only the approved stage. No silent subscription
to API, free to paid, provider or model fallback is permitted.

## Reproduce the offline preparation

```powershell
python -m storyscope.research.pilot --stories outputs/research/reference_downloads/befcb672d8b2c8d42a952fa6e40aa723290ff4ea/stories_dev.parquet --output-dir outputs/research/phase2-pilot
```

Use a fresh output directory for a new preparation. It writes controller plans,
isolated request material, evaluation-only vectors/map, representative cost
records, excerpt boundaries and an archived reproducibility manifest. No SDK,
API credential or subscription login is needed to prepare it. The source JSON
configurations live under `storyscope/research/extraction_configs/`; they do not
modify `config/models.yaml` or authorize calls.
