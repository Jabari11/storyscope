# Anagram local detector detour

Anagram can run locally and produce the raw ingredients for a Pangram-style
highlighted report. A working CPU environment and a standalone document/report
wrapper have been prepared in this workspace. Manuscript text stays local;
model/package downloads are the only network steps used in setup.

## Repository and model inspected

- Clone: `C:/GitHub/anagram`, clean at commit
  `78fec08c52a7c0d83512bc1a415ef3088eafc368`, package version 2.0.0.
- Default: Ettin 400M, 394,802,193 parameters, pinned model revision
  `68493e3c88e4ff439c3d73a3d28a55f0ba00657c`.
- Architecture: ModernBERT encoder, overlapping 512-token windows with a
  256-token stride; token, segment and mixed heads; calibrated CRF/Viterbi
  decoding, sentence voting and optional short-run merging.
- Code license: MIT. Model/data terms are separate; this inspection does not
  establish redistribution rights for all downloaded artifacts.
- The Anagram clone and existing StoryScope implementations were not modified.
  Installation uses a frozen source copy under ignored `outputs/`.

Sources: [repository](https://github.com/cal-data-audit/anagram),
[inference guide](https://github.com/cal-data-audit/anagram/blob/78fec08c52a7c0d83512bc1a415ef3088eafc368/docs/inference.md),
[checkpoint](https://huggingface.co/cal-data-audit/anagram-detector/tree/68493e3c88e4ff439c3d73a3d28a55f0ba00657c).

## What it reports

Native `detect` returns a document verdict, weighted `ai_share`, H/AA/AG
character counts, preprocessing coverage/findings, and labeled passages with
original-input character ranges. It does not include a built-in HTML/PDF document
report. The repository's `evaluate` report concerns benchmark performance.

The wrapper [anagram_report.py](../tools/anagram_report.py) creates:

- `report.html`: self-contained, colored original-text view with a legend,
  verdict, weighted score, coverage, preprocessing notes and provenance.
- `anagram.raw.json`: unchanged detector result.
- `input.txt`: exact text supplied to the detector, preserving text-file newlines.
- `original.docx`/`.txt`/`.md`: original input copy.
- `provenance.json`: source/input hashes, checkpoint file hashes/configuration,
  installed detector source hashes, versions, device, thread/batch settings,
  conversion details and elapsed time.

Green means an H model label, amber AA, red AG. Gray means the source characters
were not mapped to assessed prose, not that they were found human. Conflicting
overlapping source mappings receive a separate marker. The wrapper preserves
discontinuous mappings, checks offsets, escapes manuscript HTML and makes no
remote resource requests. Open the HTML locally or print it to PDF from a browser.

The native weighted score is:

```text
AI share = (AG characters + 0.5 × AA characters) / all labeled characters
Human verdict: share <= 0.10
AI verdict:    share >= 0.80
Mixed:        between those cutoffs
```

These are labels assigned to assessed, normalized text, not established amounts
of human/AI authorship. A document labeled AA throughout has a 50% weighted share
by construction. AA is a learned category based on training examples and
clause-level source/output matching; it does not recover the author's tool-use
history or prove a particular editorial process.

## Run on your manuscript

From `C:/GitHub/storyscope`, use a fresh output folder for each run:

```powershell
.\outputs\research\environments\anagram-py312\Scripts\python.exe -X utf8 `
  tools/anagram_report.py "C:\Manuscripts\My manuscript.docx" `
  --assume-english `
  --output-dir outputs/research/anagram-manuscript-01
```

The same command accepts `.txt` and `.md`. English text should contain at least
50 words of continuous prose. The wrapper forces Hugging Face/Transformers offline
mode and reads the downloaded checkpoint from
`outputs/research/anagram-cache/ettin-400m`. It uses CPU, four threads and one
window per batch; adjust `--threads` and `--batch-size` if useful. No external
LLM extraction or paid detector API is involved.

Ordinary DOCX body paragraphs, hyperlinks, tabs, line breaks and table text are
converted locally in XML reading order. Offsets/highlights refer to `input.txt`,
not Word page numbers, formatting or ZIP bytes. Headers, footers, comments and
images are outside the prose extraction. Tracked insertions/deletions, moved text,
text boxes, footnotes/endnotes or embedded text cause an explicit conversion
error: export the intended reading view from Word as **UTF-8 plain text** first.
This avoids silently choosing which draft/revision or text-bearing part to score.
The native detector itself does not read DOCX.

Anagram refuses input over **1,000,000 Unicode characters**; it does not silently
truncate it. Divide a larger work at explicit chapter boundaries. Do not average
separate chapter scores and assume that equals a whole-document score: window
boundaries, normalization, passage eligibility and sentence smoothing can change.
Its neural context is 512 tokens at a time, even when the file is a whole novel.

It normalizes prose typography/whitespace and can exclude unsupported/repeated
blocks. Coverage uses non-whitespace source characters, whereas weighted AI
share uses all labeled normalized characters, including spaces. Inspect coverage
and raw findings alongside flags. A preprocessing reason is not a reason for an
H/AA/AG classification.

For native JSON only, use the installed CLI and explicitly select the local model:

```powershell
$env:HF_HUB_OFFLINE = '1'
.\outputs\research\environments\anagram-py312\Scripts\anagram.exe detect `
  "C:\Manuscripts\chapter.txt" --device cpu --assume-english `
  --model outputs/research/anagram-cache/ettin-400m `
  --output outputs/research/anagram-chapter.raw.json
```

## Windows installation findings

The project's standard `.[ettin]` CPU install failed here because
`fasttext-numpy2-wheel==0.9.2` tried to compile and Microsoft C++ Build Tools
were unavailable. Its language checker is not imported when the documented
`--assume-english` option is selected.

The working installation therefore uses the original base package plus all
pinned Ettin dependencies **except fastText**, in known-English mode. Detector
weights, preprocessing and decoding are unchanged. Language eligibility checking
is bypassed explicitly and recorded; this environment cannot assess mixed or
unknown languages through the native language gate. Adding a compiler/fastText
later would restore that capability; it is unnecessary for this English trial.

Runtime: Python 3.12.16, PyTorch 2.14.0+cpu, Transformers 4.57.6. Anagram also
offers Qwen 0.8B, but it requires a separate Transformers 5 environment and has
not been installed or tested here. CPU execution was tested; physical GPU
capability was not established by this inspection.

Setup records and downloads are all under ignored `outputs/research/`:

- `environments/anagram-py312/`: isolated runnable environment.
- `anagram-runtime/source/`: frozen source copy, with a separate source receipt.
- `anagram-runtime/requirements-english-cpu.txt`: generated exact upstream
  base/Ettin requirements except fastText. The portable tracked copy is
  [requirements-anagram-english-cpu.txt](../requirements-anagram-english-cpu.txt).
  Install using `uv pip install --torch-backend cpu` with the frozen base package
  and this requirements file.
- `anagram-runtime/environment.freeze.txt`: installed dependency closure.
- `anagram-runtime/model-receipt.json`: eight checkpoint files, about 1.58 GB,
  checked against the pinned Hugging Face tree, Git blob hashes and LFS SHA-256s.

These generated files are local setup state, not committed model assets. They
are separate from the pinned Phase 1 StoryScope environment.

## What “comparable to Pangram” means here

The authors' [research report](https://anagram.cal-data-audit.org/) presents
comparable recall, and explicitly acknowledges a remaining gap in false
positives and false highlighting. It is not a general equivalence claim.
Their headline human false-positive rates for Anagram and Pangram use different
human corpora, so those rates are not a controlled head-to-head comparison.
The small comparison subset, model versions, operating thresholds and task
mixture matter. We have not independently reproduced their benchmark results
or established reliability on this manuscript/AI-assisted fiction workflow.

## Relationship to StoryScope explanations

Anagram's public inference path contains no 304-feature taxonomy, narrative
assignment audit, SHAP driver report or natural-language literary rationale.
It learns neural text representations and produces localization labels. Its
internal token logits, segment priors, calibrated class biases and sequence
smoothing are inspectable, but do not directly translate into explanations such
as “linear chronology” or “embodied emotional language.”

It fits this project as an **additional external detector measurement**: preserve
the exact text/version and Anagram checkpoint, inspect flagged regions, then
compare those regions with independently extracted/reviewed StoryScope features.
Agreement, disagreement and scope effects are research observations. Detector
flags alone do not establish editorial weakness or the cause of a classification.
The existing approval boundary for live StoryScope feature extraction remains
in force; this detour only runs a local pretrained detector.

## Local verification

Four automated tests passed for DOCX paragraph/table ordering, tabs and line
breaks, refusal to drop tracked changes, escaped HTML, unmapped gaps, Unicode
offsets and conflicting source mappings.

The unchanged detector also ran with network downloads disabled on both the
repository's short example and a real 2,144-word public AI reference story from
the existing StoryScope download, saved into a standard DOCX for this test.
Model loading plus scoring took approximately 49.5 and 55.7 seconds respectively
on this CPU setup, excluding earlier Python imports. Those timings are observed
examples, not a full-manuscript speed guarantee. The public reference run is a
functional test, not an accuracy or false-positive study. No private manuscript
has been scored.

Open the local [DOCX demonstration report](../outputs/research/anagram-reference-demo/report.html).
Its neighboring JSON and provenance files preserve the detector output and
input conversion. The simpler [bundled-example report](../outputs/research/anagram-demo/report.html)
is also available. Generated reports contain their input prose and remain ignored
by Git.
