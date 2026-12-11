# Reproduce and verify Phase 1

The upstream `requirements.txt` and original implementation stay unchanged. The
separate [research pin file](../requirements-research-windows-py313.txt) records
the 25-package offline numerical/test dependency closure tested on Windows AMD64
with CPython 3.13.7. It includes no LLM provider SDKs. This is the tested platform,
not a claim of binary portability or the original model-training environment.

## Clean environment

From the repository root, in PowerShell:

```powershell
python -m venv outputs/research/environments/phase1-py313
./outputs/research/environments/phase1-py313/Scripts/python.exe -m pip install --only-binary=:all: -r requirements-research-windows-py313.txt
./outputs/research/environments/phase1-py313/Scripts/python.exe -m pip check

$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MPLCONFIGDIR = (Join-Path (Get-Location) 'outputs/research/environments/mpl-cache')
./outputs/research/environments/phase1-py313/Scripts/python.exe -m unittest discover -s tests -v
```

Use a new environment path when preserving an existing environment. The executed
clean install additionally saved wheel URLs/hashes in
`outputs/research/environments/phase1-install-report.json`; the observed validation
summary is `validation-receipt.json` in that directory. `pip check` reported no
broken requirements. The frozen closeout run passed 135 tests; the saved log is
`outputs/research/environments/phase1-tests.txt`. New run source snapshots include the separate pin file.
Installed-distribution/runtime inventories remain recorded in every manifest.

## Research command sequence

Use the isolated interpreter above in place of `python`:

```powershell
python -m storyscope.research.audit
python -m storyscope.research.statistics quality --resamples 199
python -m storyscope.research.statistics compare --resamples 199
python -m storyscope.research.statistics matched --resamples 199
python -m storyscope.research.statistics emotion-study --resamples 399
python -m storyscope.research.classification evaluate --resamples 199
python -m storyscope.research.explain --max-prompts 500 --no-contrasts --output outputs/research/shap_sensitivity_cache.json
python -m storyscope.research.redundancy inventory
python -m storyscope.research.shap_stability --shap-manifest outputs/research/shap_sensitivity_cache.manifest.json
```

These commands use no provider calls. They are separate reproducible analyses,
not one held-out validation experiment. SHAP importance depends on the selected
cache/population and declared target units. Statistical normalization is separate
from the unchanged classifier encoder. See each method document for fixed cohorts,
support, seeds and interpretation limits. No environment/source replay is applied
automatically from an archive.

## Recover full reference metadata

The separate source profile pins dataset revision
`befcb672d8b2c8d42a952fa6e40aa723290ff4ea` and all four story-file content hashes.
Fetching the files downloads about 773 MiB of public data. Keep them under
`outputs/research/reference_downloads/<revision>/`, not in the shipped data paths.
Verify SHA-256 and size against the profile before importing. For example:

```powershell
$profile = Get-Content -Raw storyscope/research/reference_sources/hf_storyscope_befcb672.json | ConvertFrom-Json
$downloadDir = Join-Path 'outputs/research/reference_downloads' $profile.revision
New-Item -ItemType Directory -Force -Path $downloadDir | Out-Null
foreach ($entry in $profile.files.PSObject.Properties) {
    $fileName = $entry.Name
    if ([IO.Path]::GetFileName($fileName) -ne $fileName) { throw 'Invalid source filename' }
    $targetFile = Join-Path $downloadDir $fileName
    $sourceUrl = 'https://huggingface.co/datasets/' + $profile.repository + '/resolve/' + $profile.revision + '/' + $fileName
    curl.exe --fail --location --output $targetFile $sourceUrl
    if ($LASTEXITCODE -ne 0) { throw 'Download failed' }
    $actualHash = (Get-FileHash -LiteralPath $targetFile -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $entry.Value.sha256 -or (Get-Item -LiteralPath $targetFile).Length -ne $entry.Value.size_bytes) {
        throw 'Pinned source mismatch'
    }
}
```

Then pass the four files to the offline importer:

```powershell
python -m storyscope.research.metadata --stories outputs/research/reference_downloads/befcb672d8b2c8d42a952fa6e40aa723290ff4ea/stories_dev.parquet outputs/research/reference_downloads/befcb672d8b2c8d42a952fa6e40aa723290ff4ea/stories_train.parquet outputs/research/reference_downloads/befcb672d8b2c8d42a952fa6e40aa723290ff4ea/stories_val.parquet outputs/research/reference_downloads/befcb672d8b2c8d42a952fa6e40aa723290ff4ea/stories_test.parquet --source-profile storyscope/research/reference_sources/hf_storyscope_befcb672.json --require-complete
```

`--require-complete` rejects omitted pinned files. A pinned partial import is
possible without that flag; unprofiled local files are explicitly labeled.
`--metadata-only` imports published metadata/human counts without loading AI text.
Duplicate prompt IDs, conflicting titles and invalid published counts are rejected.

The importer writes `reference_metadata.json`, `.md`, `.manifest.json` and:

| Suffix | Meaning |
|---|---|
| `.prompts.parquet` | Published split/raw split label, title, raw human-author/anthology/count metadata, source filename |
| `.story_metadata.parquet` | Exact reference identities with prompt-origin metadata and unknown model membership |
| `.source_lengths.parquet` | Every available source-specific count, measurement convention and AI UTF-8 text hash |
| `.lengths.parquet` | Counts restricted to identities in the reference feature table; accepted by existing length filters |
| `.coverage.csv` | Per-source metadata, length and prompt-origin label coverage |

The corresponding raw AI text is not exported into the derived metadata files.
Public source files remain research inputs. Human text is absent from the published
files; human lengths are metadata, not newly measured human text lengths. On AI
rows the named human is the prompt origin. No published `test` label is promoted
to verified model membership.

An integration/sensitivity example, using a fixed count window:

```powershell
python -m storyscope.research.statistics compare --features AGENT_EMO_009 --source pooled --lengths outputs/research/reference_metadata.lengths.parquet --min-words 3000 --max-words 8000 --resamples 199 --output outputs/research/length_window_sensitivity.json
```

This changes the reference population; it does not fully adjust the earlier
POV/emotion study for length. Human published counts and AI whitespace tokens
retain distinct measurement conventions. Author-aware resampling also remains a
separately specified follow-up.

## Inspect the original extraction contract without calls

```powershell
python -m storyscope.research.extraction_contract
```

This renders ten unchanged upstream prompts for a short synthetic fixture and
archives the prompts, source and mechanical risk catalog. It does not instantiate
a provider, generate assignments or prove extraction accuracy. The audit describes
the pinned baseline renderer; a changed renderer needs a separately named audit
policy rather than an assumed reproduction of these observations.

## Verify preserved runs

```powershell
python -m storyscope.research.verify_run outputs/research/reference_metadata.manifest.json outputs/research/extraction_contract.manifest.json --check-inputs
```

You can instead pass `runs/<run-id>/manifest.json`. Archive mode verifies saved
reports, sources, attachments and patches without requiring old convenience
copies to remain current. Convenience-manifest mode additionally checks its
sibling report and attachment copies against the authoritative archive. Path
escapes, hash/size mismatches, failed executions and unstable source/input records
cannot pass as reusable successful runs. Historical code can differ from the
current checkout; its saved bytes are checked rather than executed or replaced.

`--check-inputs` also hashes original bound input paths. A portable copy of an
archive can pass internal integrity while its original absolute input locations
are unavailable; that is distinct from having all inputs for replay. To share a
run, copy its entire directory and obtain hash-matching input artifacts separately.

The verifier preserves its own report/manifest. `--evidence` can additionally
archive small JSON/text receipts or public-source snapshots (up to 5 MiB each):

```powershell
python -m storyscope.research.verify_run outputs/research/reference_metadata.manifest.json --check-inputs --evidence outputs/research/environments/validation-receipt.json --output outputs/research/phase1_verification.json
```

Preserving a receipt is not independent attestation of its contents. Hash
consistency does not establish scientific validity, model membership, trustworthy
third-party provenance or manuscript accuracy. The verifier never executes saved
source or applies a historical working-tree patch. Invalid argument/output
collisions stop before writing an archive; failed verification receives an
explicit failed verification record.
