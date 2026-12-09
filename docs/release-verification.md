# Release verification

`tutorials/smoldocling_document_extraction_colab.ipynb` (`E2E`, **standalone** carrier) is a **release candidate** until the
exact notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests, JSON validation, code-cell
compilation, the generator parity checks and `tools/validate_release_assets.py` are necessary checks but are **not**
runtime evidence under DIMER Notebook Specification 2.2 (REL8). This file is the durable release-gate record for the
notebook. The earlier `TASK-INFERENCE` notebook's Kaggle CPU run (2026-09-14, retained below) is history for a
superseded blob, not evidence for this one.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version
  and the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`, a §3.3 pedagogical mode,
  `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`pipeline.py`, `metrics.py`, `samples.py`), each equal to its source after the
  generator's documented rewrites; the inline `MANIFEST` equal to the committed 13-entry snapshot manifest and the
  inline `PINS` equal to the `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to
  `tools/build_notebook.py` output for its recorded revision; the isolated-environment bootstrap (one kernel cell, no
  kernel pip install, no restart request, environment reuse by lock digest); `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions (the Belfort-line
  parquet-conversion revision `c4a74bbd39f2df314752e7e6026649a39d365cbb` is the one other 40-hex revision the
  documents may cite);
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `SmolDoclingPipeline.from_pretrained(weights_dir=...)`, `fetch_corpus` from the pinned cache path, `read_corpus`,
  `build_sample_dataset(corpus, seed=SPLIT_SEED)` / `load_byod_dataset` + `split_dataset`, `validate_dataset` per
  split, `check_split_disjoint`, `write_dataset_csv`, the four dataset refusal probes, the ceiling print,
  `validate_inputs` with the unsupported-instruction refusal probe, `convert` for the report page with the
  structural checks, `doctags_summary` and the `evaluation_report` against the rendered words and counts, `empty_baseline`, `constant_baseline`,
  `pipe.evaluate` on the frozen model, `pipe.adapt` with its explicit hyperparameters, `pipe.evaluate` on the
  validation and test splits after adaptation with the two CER assertions, the report page converted again after
  adaptation, the example panels, `pipe.save_artifact`, `SmolDoclingPipeline.from_artifact` and the transcript-parity
  assertion, and the result fields `weight_file` / `weight_format` / `weight_sha256`, the `corpus` block), the seven expected `outputs/` paths, the learner-facing statements (CDLA-Permissive-2.0 weights, greedy decoding,
  generated markup with no score, adaptation of one instruction on transcribed lines through the DocTags output, the
  two non-adapted baselines, CER and WER, rates above 1.0, the empty-string and constant-transcript baselines, the
  DocTags line target, the causal language-model loss, the frozen-prefix cache, lowest validation CER, no dispersion
  estimate, no score exists, the caller-owned request parameters, float32 on every device, the leakage guidance, the
  excluded PDF/multi-page scope, the snapshot note, the troubleshooting block) and the gated-off BYOD default;
  forbidden patterns (credential-in-URL, any `git clone` / `github.com/kurtvalcorza` / repository import on the primary
  path, a mutable `revision='main'`, direct `from transformers import` / `AutoModelForImageTextToText` /
  `AutoProcessor` / `apply_chat_template(` / `model.generate(` / `torch.inference_mode(` / `from
  huggingface_hub import` / `urllib.request` / `pyarrow` / `safetensors` imports / `torch.optim` / `.backward(` /
  `requires_grad` / `pipe._model` / `pipe._processor` / `extractall(` use **outside the carried module cells**,
  `trust_remote_code=True`, `pickle.load`, `torch.load(`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also installs the pinned CPU-only torch wheel plus `transformers`, `huggingface-hub`, `safetensors`, `numpy`,
`pillow` and `pyarrow`, the package with `--no-deps`, runs `ruff check src tests tools`, `tools/build_notebook.py
--check`, and the unit suite (`tests/`, including `test_adaptation.py`, `test_import_boundary.py`,
`test_role_helpers.py`, `test_notebook_parity.py`; injected runner and parquet opener, no weights —
`tests/test_model_backed.py` is skipped without the snapshot). These are source/provenance and unit checks. They are
**not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab GPU runtime (CUDA; a CPU runtime is not practical for the default path) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh GPU container, Python 3.12 image; the committed notebook executed verbatim in a fresh interpreter with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; promotion evidence |
| Kaggle script kernel (pre-flight only) | Fresh GPU container that clones the candidate branch, installs the pins and runs `tests/test_model_backed.py` plus the package-API recipe probe | Builder pre-flight to catch defects and fix the recipe before spending a notebook run; **not** promotion evidence for the notebook blob |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CUDA runtime (Colab GPU, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/smoldocling-256m-preview/` or the row-group cache `weights/belfort/` (the standalone path writes
   the manifest itself, stages the missing files from the Hub and reads the pinned row groups over range requests, so
   neither directory may be seeded);
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `SPLIT_SEED = 42`, `LINE_MAX_NEW_TOKENS = 128`, `EPOCHS = 8`, `LEARNING_RATE = 1e-4`,
   `BATCH_SIZE = 8`);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `transformers==5.20.2`, `huggingface-hub==1.32.0`, `safetensors==0.8.0`,
   `numpy==2.5.3`, `pillow==13.0.0`, `pyarrow==25.0.1`, installed by Section 1 into the isolated environment
   (`dimer_isolated_env_<lock digest>/`, managed CPython 3.12.12, `--require-hashes`) with **no** restart: a run that
   needed a restart is recorded with `restarted: true` and is not promotion evidence (RUN10/REL2);
5. verify every default-path stage completes:
   - the isolated environment built from the carried hash lock with no GitHub access, every later cell routed to its worker;
   - the three carried module cells execute (defining `SmolDoclingPipeline`, `verify_snapshot`, `stage_missing_files`,
     `validate_inputs`, `build_messages`, `evaluation_report`, `doctags_to_text`, `doctags_summary`, `line_doctags`, `edit_distance`, `normalise_text`, `ocr_metrics`,
     `empty_baseline`, `constant_baseline`, `medoid_transcript`, `fetch_corpus`, `read_corpus`,
     `build_sample_dataset`, `validate_dataset`, `check_split_disjoint`, `split_dataset`, `load_byod_dataset`,
     `write_dataset_csv`, the instruction constant and the ceilings) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(WEIGHTS_DIR,
     allow_download=True)` reporting all 13 manifest entries fetched from `docling-project/SmolDocling-256M-preview` at the
     immutable revision on a clean runtime, `verify_snapshot` returning its dict (13 files, the 513 MB
     `model.safetensors` re-hashed), and `from_pretrained(weights_dir=WEIGHTS_DIR)` loading from the verified
     directory on `cuda:0` in float32 ;
   - Section 4: `fetch_corpus` reading the eight pinned row groups over HTTPS range requests with every SHA-256 and
     byte total matching (800 lines, about 44 MB); the seeded split into 600 / 60 / 140 with `check_split_disjoint`
     reporting no shared image and the three dataset digests printed; `outputs/…_train.csv` and
     `outputs/…_example_line.png` written; the four dataset refusal probes each raising `ValueError`;
   - Section 5: the ceilings surfaced; the report page rendered; the input manifest written to
     `outputs/…_input_manifest.json` (verdict `accepted`, one recorded rejection finding from the
     unsupported-instruction probe); the page converted with every structural check `True`,
     `outputs/…_page_frozen.json` written and the `evaluation_report` verdict `sample-sanity` with a
     `word_error_rate` and three `element_count` entries (the inference-only card recorded 0.19 with both tables
     cell-perfect — an observation, not an assertion);
   - Section 6: the empty baseline (CER 1.0 exactly), the constant-transcript baseline (≈ 0.94) and the frozen model's
     test rates (≈ 1.439 CER / 2.491 WER in the Tesla T4 build record — the frozen model answers the transcription instruction with almost nothing — 62 of the 140 hypotheses are empty and 100 are three characters or fewer — while 21 lines loop on a digit or a syllable to the 160-token budget (29 truncated), which is how a CER above 1.0 coexists with hypotheses shorter than the references) with four hypotheses printed under their references;
   - Section 7: `pipe.adapt` printing epoch 0 as the frozen model, 28,321,344 trainable of 256,484,928 parameters,
     `first_trainable_layer` 22, and an eight-epoch history with the validation CER falling (build record:
     1.600 → 2.254 / 1.904 / 2.289 / 1.815 / 1.129 / 1.068 / 1.024 / 0.871, `best_epoch` 8);
   - Section 8: `pipe.evaluate` on the validation and test splits with the four-way comparison, the hypothesis
     lengths and `outputs/…_evaluation_report.json` written (the verdicts `adapted_vs_frozen_cer` and `adapted_below_empty_baseline` are
     reported and recorded, not asserted — 0.782 against 1.439 in the earlier blob's Kaggle record, WER 2.491 →
     0.975; the adapted model also cleared the constant baseline there);
   - Section 9: six example panels under `outputs/…_examples/`; the report page converted again by the
     adapted model with `outputs/…_page_adapted.json` (build record: before adaptation 630 new tokens, page WER 0.192, element counts (expected, observed) `section_header_level_1` 1/1, `text` 3/3, `otsl` 2/2, verdict `sample-sanity`; after adaptation 92 new tokens, page WER 0.709, element counts (expected, observed) `section_header_level_1` 1/0, `text` 3/1, `otsl` 2/0, verdict `sample-sanity` — a recorded observation,
     not an assertion); `pipe.save_artifact` writing `outputs/…_adapter/{adapter.safetensors,manifest.json}` (73
     tensors, about 113 MB) and `SmolDoclingPipeline.from_artifact` reloading it with 8/8 identical transcripts on
     eight test lines (the cell asserts it); `outputs/…_result.json` written with `NOTEBOOK_SOURCE`, the model
     identity and licence, the snapshot block (`weight_file`, `weight_format`, `weight_sha256`), the `corpus` block,
     the inference-contract records before and after adaptation, the comparison, the artifact digest, the reload
     parity, the runtime versions, device and dtype;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model
   identifier and immutable revision, whether the model cache, the weights directory and the row-group cache were
   clean, outcome, produced outputs, the observed metrics (as observations, not a benchmark) and any warning or
   applicable `SHOULD` deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `smoldocling_document_extraction_colab.ipynb` (`E2E`, blob of 2026-10-11) | `6c81408` / `e3d9e0a5` | 2026-10-11 | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (`cuda:0`, float32), via the workspace `colab-cli-serial-test-suite`; isolated uv CPython 3.12.12 environment built from the carried CUDA hash lock (48 packages, 66 s; `torch 2.14.0+cu130`). Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/13–13/13) | **PASSED — one pass, no restart, 0 errors, 13/13 code cells** (cells 3–5, the carried module definitions, print nothing by design). Every value matches the 2026-09-21 Kaggle T4 run at printed precision: Section 5 frozen page 630 new tokens, WER 0.192, element counts 1/1, 3/3, 2/2; Section 6 frozen test CER 1.439 against the empty baseline 1.0 and the constant baseline 0.944; Section 7 epoch-0 validation CER 1.600, `started_from` `pinned base`, best epoch 8 (validation CER 0.871), 1112.3 s of training; Section 8 adapted test CER 0.782 (WER 0.975, Δ CER vs frozen −0.657, beats both baselines); Section 9 reload parity 8/8, adapter 73 tensors, 113,294,224 bytes. Observation (no expected value exists): the adapted model's element counts on the synthetic page are 1/0, 3/1, 2/0 (frozen 1/1, 3/3, 2/2). Carried provenance names `1ba0fa8` (generation-time HEAD, not `6c81408`). Not exercised: the Colab upload dialog, BYOD on a hosted runtime, the optional experiment. Evidence `docs/execution-evidence/2026-10-11/smoldocling_document_extraction_colab_6c81408_colab-cli-t4.ipynb` (sha256 `e26817f37b2a8ce78e5f337b5bd9947ebad11e37943adfe0d7ca269b9d509e69`; `…_run_summary.json` `cba54250318d…`, `…_exec.log` `92450d385b65…`). Status stays **Candidate** |
| `smoldocling_document_extraction_colab.ipynb` (`E2E`) — **earlier blob (generator /1, in-kernel pip install), superseded; history only** | `bc77841` / `aaf8fbf0` | 2026-09-21 | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-smoldocling-document-extraction` v3; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`, float32) | **History only (REL14), `restarted: true`** — 11/11 code cells ok only after a manual restart after the install cell, so not clean-runtime evidence under RUN10/REL2, and the blob is not the current one; 36 files, 560 MB staged from the Hub into a clean cache; comparison {cer: {empty: 1, constant: 0.944, frozen: 1.439, adapted: 0.782}, wer: {empty: 1, constant: 0.999, frozen: 2.491, adapted: 0.975}, cer_macro: {empty: 1, constant: 0.952, frozen: 1.392, adapted: 0.882}, exact_match: {empty: 0, constant: 0, frozen: 0, adapted: 0.014}, delta_vs_frozen: {cer: -0.657, wer: -1.516, cer_macro: -0.51, exact_match: 0.014}, hypothesis_length: {ref_chars: 6169, frozen_hyp_chars: 4839, adapted_hyp_chars: 5225, frozen_truncated: 29, adapted_truncated: 2}}; drawing / scene / page check frozen vs adapted {frozen: {word_error_rate: 0.192}, adapted: {word_error_rate: 0.709}}; reload parity {identical_lines: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-smoldocling-document-extraction/v3/evidence/` in the workspace |
| `smoldocling_document_extraction_colab.ipynb` (`TASK-INFERENCE`, superseded) | `c81ca57` / `1c51b0de3d6d` | 2026-09-14 | Kaggle CPU (`kurtvalcorza/dimer-nb2-smoldocling-document-extraction` v1) | PASSED — 8/8 code cells, 28 files, 518 MB staged, 367.9 s; evidence for the earlier inference-only notebook, not for the `E2E` blob |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/smoldocling_document_extraction_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/smoldocling_document_extraction_colab.ipynb`). Wall times, when recorded, are the sum of
per-cell times reported by the executor and include installs and the model download; they are measurements for the
stated runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-09 | `140dba6` / `6a752eb3` (branch `deps/transformers-5.20.2`; transformers 5.20.2 with the 4.57.6 vision-position restore and the PIL image processor; generated at `e5e316f`, notebook committed at `3a77d88`) | Colab CLI `colab exec -f` on a fresh Colab Tesla T4 (session `suite-smoldocling-140dba6-47c4`; the CLI version is not recorded in `exec.log` or `run_summary.json`); isolated uv CPython 3.12.12 environment built from the carried CUDA hash lock (61 packages, 60 s; kernel Python 3.13.16; `torch 2.14.0+cu130`, `transformers 5.20.2`, `PIL 13.0.0`, `cuda:0`, float32). Not a browser `Run all`; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/13–13/13) | Default path, every form field at its default, no overrides; notebook bytes fetched at the full commit SHA `140dba69e4a98468ace08f1f9ba3543fbed0d010`, git blob SHA-1 `6a752eb3571df4c2fa07d48e489e1d78be6fe5ae` checked, input unchanged; captured executed-notebook SHA-256 `250e68af40df1492dc05bf430675219df9e6ec71b576bc2445659c09fb0696b0` equals `run_summary.json` `executed_sha256` | 1706.3 s | **PASSED in one pass, no restart, 0 errors** — 13/13 code cells (`exec.log`; cells 3–5, the carried module definitions, print nothing by design; `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `stop_verified` true, `code_cells` 13, `executed_cells` 10); Belfort-line 600 / 60 / 140 lines; test CER empty 1.0, constant 0.944, frozen 1.439 (WER 2.491, CER macro 1.392, exact match 0.0, 29 truncated) in 166.4 s; prefix cache 342.204 s; eight epochs in 1,131.5 s, validation CER 1.6 → 2.254 / 1.904 / 2.289 / 1.815 / 1.129 / 1.068 / 1.024 / 0.871, loss 1.362 → 0.0392, epoch 8 kept; adapted test CER 0.782 (WER 0.975, CER macro 0.882, exact match 0.014, 2 truncated), verdicts `improved` and below the empty baseline; drawn report page (SHA-256 prefix `f3d55fda631f1ec2`) frozen 2048 new tokens (truncated), page WER 9.089, element counts 1/1, 3/2, 2/0; adapted 101 new tokens, page WER 0.7, element counts 1/0, 3/1, 2/0; adapter 73 tensors, 113,294,224 bytes; reload parity 8/8 lines. **Against transformers 4.57.6:** test CER, WER, CER macro, exact match, the truncation counts, best epoch 8 and epoch-0 validation CER 1.6 are identical to the 2026-10-25 runs above; every printed metric line, the full validation history and the drawn-page lines included, is identical to the 2026-11-09 run of `9f619f17` (same Pillow 13.0.0; the 2026-10-25 runs predate Pillow 13, which is why their drawn page reads 630 tokens). Differences from the 2026-11-09 run: timings, run ids and process ids, the carried source revision (`e5e316f`), the lock size (61 packages, 48 then) and the adapter SHA-256 prefix (`c98cef752e8694c9`, `9f40947799c2e9fa` then) at the same tensor count and byte size, not investigated. Not exercised: the scripted DAT20 refusal, the Colab upload dialog, BYOD on a hosted runtime, the optional experiment. Evidence `docs/execution-evidence/2026-12-09/` (table under [Current status](#current-status)). Status stays **Candidate** |
| 2026-10-25 | `ce00bba` / `4706aa88` (PR #10 head; historical wording, commit `7479932`; confirming run) | Colab CLI sequential execution, fresh Colab Tesla T4 VM (`colab exec -f` on a fresh session; fresh VM, empty Hugging Face cache, no repository checkout) — not a browser `Run all`; no execution counts, order from `exec.log` | Default path, every form field at its default, no overrides; notebook bytes fetched at the full commit SHA `ce00bbae01b80406c68452657b66a4a7960ab00a`, git blob SHA-1 `4706aa88ff8814042b128eccf8b85776891d947c` checked, input unchanged; captured executed-notebook SHA-256 `ade9ea5cffafd3bf84b279ea862b9444fc7ec6e89da54ec29a7bccafbc6f9f4d` equals `run_summary.json` `executed_sha256` | 1576.1 s | **PASSED in one pass, no restart, 0 errors** — 13/13 code cells (`exec.log`); isolated environment 53 s (48 locked packages); Belfort-line 600 / 60 / 140 lines; synthetic page frozen 630 new tokens, page WER 0.192, element counts 1/1, 3/3, 2/2; test CER empty 1.0, constant 0.944, frozen 1.439 (WER 2.491, 29 truncated) in 155.8 s; prefix cache 337.757 s; eight epochs in 1,092.5 s, validation CER 1.6 → 2.254 / 1.904 / 2.289 / 1.815 / 1.129 / 1.068 / 1.024 / 0.871, loss 1.362 → 0.0392, epoch 8 kept; adapted test CER 0.782 (WER 0.975, CER macro 0.882, exact match 0.014, 2 truncated), verdicts `improved` and below the empty baseline; adapted page 92 new tokens, page WER 0.709, element counts 1/0, 3/1, 2/0; reload parity 8/8 lines. Drift against the prose's recorded values (recorded, not fixed, per the 2026-10-26 ruling): session 1,576.1 s, epochs 1,092.5 s and frozen scoring 155.8 s, each just below the recorded spans. Evidence in `docs/execution-evidence/2026-10-25/` |
| 2026-10-25 | `c17daed` / `282a5afd` (PR #10 head; prose kept true across runs, regenerated at `bd01442`; downloaded from GitHub at the PR head and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4 (`cuda:0`, float32), via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/13–13/13) | Default sample path, full size (600 / 60 / 140 lines, 8 epochs), no overrides, input unchanged | 1618.9 s session wall | **PASSED — one pass, no restart, 0 errors, 13/13 code cells** (cells 3–5, the carried module definitions, print nothing by design). Section 1: isolated uv CPython 3.12.12 environment, 48 locked packages, 55 s (kernel Python 3.13.16). Section 5: frozen report page 630 new tokens, WER 0.192. Section 6: empty baseline CER 1.0, constant baseline 0.944, frozen test CER 1.439 (WER 2.491, 29 truncated, 156.5 s); Section 7: epoch-0 validation CER 1.6, best epoch 8 (validation CER 0.871), 1129.1 s of training, prefix cache 352.639 s; Section 8: adapted test CER 0.781 (WER 0.975, Δ CER vs frozen −0.657, exact match Δ 0.014), verdict `improved`, below the empty baseline; Section 9: adapter 73 tensors, 113,294,224 bytes, reload parity 8 identical lines; adapted synthetic page 92 new tokens, WER 0.709. Prose check (confirming run, notebook not edited): the adapted CER 0.781 lies inside the stated 0.781–0.782 range; 1.439, 0.975, 0.871, epoch 8, 630 / 92 tokens and the baselines equal this run's output; the approximate timings hold as approximations (this run: 1618.9 s session wall, eight epochs 1129.1 s, frozen scoring 156.5 s, prefix cache 352.6 s). Not exercised: the Colab upload dialog, BYOD on a hosted runtime, the optional experiment. Evidence `docs/execution-evidence/2026-10-25/smoldocling_document_extraction_colab_c17daed_colab-cli-t4_default.ipynb` (sha256 `408e8edc299e7d6c484b4078620585817e5a31664db2e797401cf77b9025930f`; table under [Current status](#current-status)). Status stays **Candidate** |
| 2026-10-25 | `168f661` / `5b9a54dc` (PR #10 head; tier C review fixes generated at `2e178a4`; downloaded from GitHub at the PR head and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4 (`cuda:0`, float32), via the workspace `colab-cli-serial-test-suite`; isolated uv CPython 3.12.12 environment built from the carried CUDA hash lock (48 packages, 57 s; kernel Python 3.13.16). Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/13–13/13) | Default sample path, full size (600 / 60 / 140 lines, 8 epochs), no overrides, input unchanged | 1590.8 s session wall | **PASSED — one pass, no restart, 0 errors, 13/13 code cells** (cells 3–5, the carried module definitions, print nothing by design). Section 6: empty baseline CER 1.0, constant baseline 0.944, frozen test CER 1.439 (WER 2.491, 29 truncated, 160.1 s); Section 7: epoch-0 validation CER 1.600, best epoch 8 (validation CER 0.871), 1103.7 s of training; Section 8: adapted test CER 0.781 (WER 0.975, CER macro 0.882, exact match 0.014, Δ CER vs frozen −0.657), verdict `improved`, below both baselines; Section 9: adapter 73 tensors, 113,294,224 bytes, reload parity 8/8 (`reloaded_best_epoch` 8); adapted synthetic page WER 0.709, element counts 1/0, 3/1, 2/0. Prose check (REL13, notebook not edited): the prose quotes adapted test CER **0.782** for "the recorded runs" (Sections 8, 9 and the summary); this run printed **0.781** (WER 0.975, CER macro 0.882 and Δ CER −0.657 equal). Every other quoted metric equals this run's output; the timings in the introduction and Section 2 are labelled as the `e3d9e0a5` run's (this run: frozen scoring 160.1 s, eight epochs 1103.7 s, 1590.8 s wall). Not exercised: the Colab upload dialog, BYOD on a hosted runtime, the optional experiment. Evidence `docs/execution-evidence/2026-10-25/smoldocling_document_extraction_colab_168f661_colab-cli-t4_default.ipynb` (sha256 `a19b476d9a854b78325e4a3fc693af638a79727fb2807b6e3cf6057ddd348dcc`; table under [Current status](#current-status)). Status stays **Candidate** |
| 2026-10-11 | `6c81408` / `e3d9e0a5` (previous blob, history (REL14); downloaded from GitHub at the PR head and blob-verified before the session) | Colab CLI 0.7.4 sequential execution, fresh Colab Tesla T4 (`cuda:0`, float32), via the workspace `colab-cli-serial-test-suite`; isolated uv CPython 3.12.12 environment built from the carried CUDA hash lock (48 packages, 66 s; `torch 2.14.0+cu130`). Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/13–13/13) | Default sample path, full size (600 / 60 / 140 lines, 8 epochs); first full-size run and first CUDA run of this blob | 1633.5 s session wall | **PASSED — one pass, no restart, 0 errors, 13/13 code cells** (cells 3–5, the carried module definitions, print nothing by design). Every value matches the 2026-09-21 Kaggle T4 run at printed precision: Section 5 frozen page 630 new tokens, WER 0.192, element counts 1/1, 3/3, 2/2; Section 6 frozen test CER 1.439 against the empty baseline 1.0 and the constant baseline 0.944; Section 7 epoch-0 validation CER 1.600, `started_from` `pinned base`, best epoch 8 (validation CER 0.871), 1112.3 s of training; Section 8 adapted test CER 0.782 (WER 0.975, Δ CER vs frozen −0.657, beats both baselines); Section 9 reload parity 8/8, adapter 73 tensors, 113,294,224 bytes. Observation (no expected value exists): the adapted model's element counts on the synthetic page are 1/0, 3/1, 2/0 (frozen 1/1, 3/3, 2/2). Carried provenance names `1ba0fa8` (generation-time HEAD, not `6c81408`). Not exercised: the Colab upload dialog, BYOD on a hosted runtime, the optional experiment. Evidence `docs/execution-evidence/2026-10-11/smoldocling_document_extraction_colab_6c81408_colab-cli-t4.ipynb` (sha256 `e26817f37b2a8ce78e5f337b5bd9947ebad11e37943adfe0d7ca269b9d509e69`; `…_run_summary.json` `cba54250318d…`, `…_exec.log` `92450d385b65…`). Status stays **Candidate** |
| 2026-09-21 | `7415a38` / `c27ef8ae` (pre-flight: the build-record placeholders still unfilled in the prose, code identical) | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-smoldocling-document-extraction` v2) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout | 1708.5 s | **PASSED after a manual restart — history only** (earlier blob, `restarted: true`; not evidence for the current blob) — 11/11 code cells ok (1 restart after install cell); 36 files, 560 MB staged; the metrics the build record quotes |
| 2026-09-21 | `bc77841` / `aaf8fbf0` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-smoldocling-document-extraction` v3; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`, float32) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout (blob SHA-1 verified against GitHub before execution) | 1730.3 s | **PASSED after a manual restart — history only** (earlier blob, `restarted: true`; not evidence for the current blob) — 11/11 code cells ok (1 restart after install cell); 36 files, 560 MB staged from the Hub into a clean cache; comparison {cer: {empty: 1, constant: 0.944, frozen: 1.439, adapted: 0.782}, wer: {empty: 1, constant: 0.999, frozen: 2.491, adapted: 0.975}, cer_macro: {empty: 1, constant: 0.952, frozen: 1.392, adapted: 0.882}, exact_match: {empty: 0, constant: 0, frozen: 0, adapted: 0.014}, delta_vs_frozen: {cer: -0.657, wer: -1.516, cer_macro: -0.51, exact_match: 0.014}, hypothesis_length: {ref_chars: 6169, frozen_hyp_chars: 4839, adapted_hyp_chars: 5225, frozen_truncated: 29, adapted_truncated: 2}}; drawing / scene / page check frozen vs adapted {frozen: {word_error_rate: 0.192}, adapted: {word_error_rate: 0.709}}; reload parity {identical_lines: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-smoldocling-document-extraction/v3/evidence/` in the workspace |
| 2026-09-21 | package API at `7415a38` (pre-flight, not the notebook blob) | Kaggle Tesla T4 script kernel (`kurtvalcorza/dimer-probe-smoldocling-e2e` v1; `torch 2.14.0+cu130`, `transformers 4.57.6`, Python 3.12, `cuda:0`, float32), branch cloned, pins installed, snapshot staged from the Hub | `tests/test_model_backed.py` (7 passed, 19 warnings in 136.42s (0:02:16)) and the recipe probe: the eight pinned row groups read over range requests (800 lines, digest match), empty and constant baselines, frozen transcription instruction on the 140 test lines, `adapt(epochs=8, lr=1e-4, batch_size=8)` with validation-CER selection (the DocTags line target), adapted evaluation, artifact round trip | 1907 s | **PASS (history only; package API of an earlier revision, not a notebook run)** — 7 passed, 19 warnings in 136.42s (0:02:16); the notebook's 8 code cells re-executed through the package API in 1563 s with peak CUDA memory 5.24 GB; the metrics it produced are the ones the notebook run above recorded (same seed, same split, same recipe) |
| 2026-09-14 | `c81ca57` / `1c51b0de3d6d` (`TASK-INFERENCE`, superseded) | Kaggle CPU (`kurtvalcorza/dimer-nb2-smoldocling-document-extraction` v1) | Default sample path, `Run all` from a fresh interpreter, no repository checkout | 367.9 s | PASSED — 8/8 code cells, 28 files, 518 MB staged; not evidence for the `E2E` blob |

### Local lock-only drives (not clean-runtime evidence)

Builder pre-flight of blob `e3d9e0a51040` (generated at `1ba0fa8`): the notebook's own code cells run in
order in an IPython shell standing in for the kernel, in WSL Ubuntu x86_64 with the GPU hidden
(`CUDA_VISIBLE_DEVICES=-1`), so every stage ran on the CPU. The isolated environment was pre-built by the builder
from `tutorials/requirements-colab.lock.txt` with `--require-hashes` (managed CPython 3.12.12) **minus the 22 CUDA
packages, with the `+cpu` builds of torch 2.14.0 / torchvision 0.29.0 / torchaudio 2.11.0**, and marked with the lock
digest, so Section 1 took its reuse path; the full CUDA lock was not installed here (the same lock, byte-identical
apart from comment lines, built and ran on a Colab T4 in `smolvlm-vision-language-pipeline`). Snapshot fetched from
the Hub (13 files, re-hashed) with `HF_HUB_DISABLE_XET=1` (the Xet transfer stalled in WSL). Driver-only changes, all
printed: reduced split sizes, `EPOCHS = 2`, budgets lowered as stated, `RUN_EXPERIMENT = True` with
`EXPERIMENT_EPOCHS = 2`. Not a supported runtime, not hosted, not the default configuration, and not promotion
evidence; the numbers below are not the default path's.

| Date (UTC) | Path exercised | Cells | Wall | Printed results |
|---|---|---|---|---|
| 2026-10-11 | Default budgets, split 24 / 8 / 12, `EPOCHS = 2` (stopped by the builder during Section 9's adapted page re-conversion, which had run over 60 min on the CPU at the 2048-token budget; the frozen conversion took 40 min) | 11/13 ok before the stop | 7040 s for the 11 cells | Section 5 frozen page: 630 new tokens, page WER 0.192, element counts `section_header_level_1` 1/1, `text` 3/3, `otsl` 2/2, verdict `sample-sanity` (identical to the 2026-09-21 T4 record); Section 7 `started_from: pinned base`, 28,321,344 of 256,484,928 trainable, first layer 22; Section 8 verdicts `adapted_vs_frozen_cer: improved`, `adapted_below_empty_baseline: False`, and the notebook carried on (SDL-M3) |
| 2026-10-11 | Split 16 / 4 / 8, `EPOCHS = 2`, `PAGE_MAX_NEW_TOKENS = 64`, `LINE_MAX_NEW_TOKENS = 48`, Section 10 on; then Section 1 re-run, then BYOD by `BYOD_PATH` (20 Belfort lines in a folder) through Sections 4 and 6 | 13/13 ok, then 5/5 re-run and BYOD cells ok | 2381 s (13 cells) | Section 10: epoch-0 validation CER default 0.881 = experiment 0.881; `default_exports_unchanged` adapter / evaluation_report / result all `True`; Section 9 reload parity 8/8, adapter 73 tensors, 113,294,224 bytes; Section 1 re-run `reused: True`, `worker_reused: True`, later cells kept their state; BYOD re-run of Section 4: `restored_pinned_base: 73`, adapter `None`, 0 tensors still differing from the base, split 13 / 3 / 4 with the 20-test-line caution, effective minimum 12, so Section 6 scored the frozen model (SDL-M2, SDL-m1) |

### Hosted Colab T4 runs of blob `875bdb6a` (2026-10-30; history, REL14)

These runs executed the PR head `38df0e66f31de98b6c3969533831c16aafcefbd3`, notebook `tutorials/smoldocling_document_extraction_colab.ipynb` blob `875bdb6aa0d9c54e936f1976318568488d40acb1`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-30 19:22:02 UTC start).** Default settings, no overrides; session `suite-smoldocling-38df0e6-47c4`; wall 1674.2 s (`wall_s`); `code_cells` 13, `executed_cells` 10, 0 errors. Retained evidence: [`docs/execution-evidence/2026-10-30/`](execution-evidence/2026-10-30/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 13, 'revision': 'ce51f56c4ebe36e0b1c3a55f67b261ba22a50bf8'}
{'frozen_model_test': {'cer': 1.439, 'wer': 2.491, 'cer_macro': 1.392, 'exact_match': 0.0}, 'n': 140, 'ref_chars': 6169, 'hyp_chars': 4839, 'truncated': 29, 'verdict': 'measured', 'seconds': 167.7}
{'cer': {'empty': 1.0, 'constant': 0.944, 'frozen': 1.439, 'adapted': 0.781}}
{'wer': {'empty': 1.0, 'constant': 0.999, 'frozen': 2.491, 'adapted': 0.975}}
{'cer_macro': {'empty': 1.0, 'constant': 0.952, 'frozen': 1.392, 'adapted': 0.882}}
{'exact_match': {'empty': 0.0, 'constant': 0.0, 'frozen': 0.0, 'adapted': 0.014}}
{'delta_vs_frozen': {'cer': -0.657, 'wer': -1.516, 'cer_macro': -0.51, 'exact_match': 0.014}}
{'reload_parity': {'identical_lines': 8, 'of': 8}, 'reloaded_best_epoch': 8}
```

**DAT20 refusal record (2026-10-30, blob `875bdb6a`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `smoldocling_document_extraction-16`, dropping 20 cells (6 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `bcce8463a7543a8638c8f9352985b3836bc9415742f0c00741287aee2027a49d` (Git blob `a8a164c1`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: sample_data: BYOD data must include transcripts.csv with the columns file and text; fix the input and run this cell again (the earlier results of this session were removed).
```

This run says nothing about the 20 cut cells, which did not run in it. Session `suite-smoldocling-38df0e6-47c4`, wall 113.6 s. Retained evidence: [`docs/execution-evidence/2026-10-30/`](execution-evidence/2026-10-30/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-10-30/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_default.ipynb` | `d538ef6825bf2181d0a10761cbf7d27a77a13d06c101dd0db028673ca414ac13` | `d538ef6825bf2181d0a10761cbf7d27a77a13d06c101dd0db028673ca414ac13` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_default_exec.log` | `1bfafbe93ca58c4b02d6d963a32cf899f366cd793b1eee4c7f2c1c5164589dcf` | `e19a0d78913528491deae6d2c9b720a2cbb64f8185e9d844511cfa599eebf9c4` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_default_run_summary.json` | `e0cd9f352e25ef752f50908c8628576aac42ad7c0f476581ecd3f67f588ca2c0` | `e0cd9f352e25ef752f50908c8628576aac42ad7c0f476581ecd3f67f588ca2c0` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-30/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_refusal.ipynb` | `4397cabb08f613e8a049c4f3cb87febc8d602af42ba47f1899c773bad7266f72` | `4397cabb08f613e8a049c4f3cb87febc8d602af42ba47f1899c773bad7266f72` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_refusal_exec.log` | `97569f846f5fd7ae54c3c7cfd3193b14acbaabc25e8442d952f486ae12ec4dd2` | `30feea1c6a3d31b9b88abe51cbe5587932dd9a8f0cf0d2f63f4d8aa6103d4a86` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_refusal_run_summary.json` | `5735fdd08e9b5e0f4eebd0ab1567c566ecc9c4d0a325288f1389c28f13b297e7` | `5735fdd08e9b5e0f4eebd0ab1567c566ecc9c4d0a325288f1389c28f13b297e7` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_38df0e6_colab-cli-t4_refusal_run_copy.ipynb` | `bcce8463a7543a8638c8f9352985b3836bc9415742f0c00741287aee2027a49d` | `bcce8463a7543a8638c8f9352985b3836bc9415742f0c00741287aee2027a49d` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### REL14 hosted runs of blob `63e42073` (2026-11-03)

These 2 runs executed main `0aa60958e963ad02898fccf1d7921fd16e87746c` (`tutorials/smoldocling_document_extraction_colab.ipynb` blob `63e4207361bdf054712950e9438a21d3039602e5`) as Colab CLI sequential executions (`colab exec -f`) on fresh Colab Tesla T4 VMs (session `suite-smoldocling-0aa6095-47c4`), not a browser `Run all`. The Colab CLI version is not recorded in `exec.log` or `run_summary.json`. The saved notebooks have no execution counts; cell order is taken from `exec.log`. Each `run_summary.json` records the commit and notebook blob above, `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released); the SHA-256 of each executed notebook equals the summary's `executed_sha256`. Local paths in the exec logs are redacted byte-wise to `<local-run-dir>`; the notebooks and summaries carried none.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Code cells | Wall time | Outcome |
|---|---|---|---|---:|---:|---|
| 2026-11-03 08:09 | `0aa6095` / `63e42073` | Colab CLI sequential execution, fresh Colab Tesla T4 | default settings, no overrides | 13/13 | 1746.8 s | **One pass, no restart, 0 errors**; [retained evidence](execution-evidence/2026-11-03/) |
| 2026-11-03 08:39 | `0aa6095` / `63e42073` | Colab CLI sequential execution, fresh Colab Tesla T4 | scripted DAT20 refusal: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data'` | 7/7 of the cut copy | 114.8 s | **Refused as designed**: one `Refused:` line, no traceback, earlier cells clean; [retained evidence](execution-evidence/2026-11-03/) |

Lines printed by the default run (quoted from the executed notebook):

```text
{'verified_files': 13, 'revision': 'ce51f56c4ebe36e0b1c3a55f67b261ba22a50bf8'}
{'cer': {'empty': 1.0, 'constant': 0.944, 'frozen': 1.439, 'adapted': 0.781}}
{'delta_vs_frozen': {'cer': -0.657, 'wer': -1.516, 'cer_macro': -0.51, 'exact_match': 0.014}}
{'reload_parity': {'identical_lines': 8, 'of': 8}, 'reloaded_best_epoch': 8}
```

Apart from timings, run ids, process ids and the carried source revision, every corpus figure (splits, baselines, frozen and adapted test CER / WER / exact match, the validation path, best epoch 8, reload parity 8/8) equals the 2026-10-30 default run of blob `875bdb6a`. The Section 3 drawn report page differs: its SHA-256 prefix changed, and on it the frozen model now ran to the 2,048-token budget (`'new_tokens': 2048, 'truncated': True, 'n_elements': 3, 'n_table_cells': 0, 'word_error_rate': 9.089`) where it stopped at 630 tokens with 6 elements, 68 table cells and word error rate 0.192 then; the adapted model's page output changed slightly (101 new tokens and word error rate 0.7 here, 92 and 0.709 then). The adapter SHA-256 prefix differs at the same tensor count (73) and byte size (113,294,224). No cause is established here.

**DAT20 refusal record (2026-11-03).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `smoldocling_document_extraction-16`, dropping 20 cells (6 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `69751d0bbaa2fab7664545fe769b30d69c7bf2a66a2e882a3b39dc11189e0cc8` (Git blob `a6fd6ae3`), equal to the summary's `run_copy_sha256`. The 6 earlier code cells completed without an error. The refusing cell halted with `ename` `IsolatedCellRefusal` and printed exactly one `Refused:` line, with no traceback:

```text
Refused: sample_data: BYOD data must include transcripts.csv with the columns file and text; fix the input and run this cell again (the earlier results of this session were removed).
```

This run says nothing about the 20 cut cells, which did not run in it.

| File (under `docs/execution-evidence/2026-11-03/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_default.ipynb` | `2295c0b3ce2e275e9d7af1c51325a3148cf0e6cd54ed08d86ddbd898d1bbab8e` | `2295c0b3ce2e275e9d7af1c51325a3148cf0e6cd54ed08d86ddbd898d1bbab8e` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_default_exec.log` | `94201bce68289f4a19635ae835472770e9a72373ef74d37eb29fb72dfda894f4` | `9e0e611fda33b8c7c60c49083ae4c0b796268d63d3977ce8e1c1ee52f51f77fe` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_default_run_summary.json` | `71a8c566e72720a54a8aecb8fa30f3d9bc823d1e6a25a5cc72365a30baf1a3d7` | `71a8c566e72720a54a8aecb8fa30f3d9bc823d1e6a25a5cc72365a30baf1a3d7` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_refusal.ipynb` | `4c4d01106f8be1af0177f5d9e301310ff2678dfec6caa0c85973096be839dd66` | `4c4d01106f8be1af0177f5d9e301310ff2678dfec6caa0c85973096be839dd66` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_refusal_exec.log` | `c520ad7e52b03b9665cff77add431711ea57c678fc3ca01c61f61c5f5d00662a` | `c2c19a702b2e45c86f75b8e8c5ce01824423e62494cad2ce9a3a01e9efb0c079` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_refusal_run_summary.json` | `03c3f9b467cdc5596aa79cc05d0cde2acdb88638a744771e0df2dd7dcae6848e` | `03c3f9b467cdc5596aa79cc05d0cde2acdb88638a744771e0df2dd7dcae6848e` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_0aa6095_colab-cli-t4_refusal_run_copy.ipynb` | `69751d0bbaa2fab7664545fe769b30d69c7bf2a66a2e882a3b39dc11189e0cc8` | `69751d0bbaa2fab7664545fe769b30d69c7bf2a66a2e882a3b39dc11189e0cc8` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2).

### REL14 hosted runs of blob `9f619f17` (2026-11-09)

These 2 runs executed PR #16's head `38ff9404f19ee811688a526cee42a18733e4cd91` (branch `docs/page-render-sensitivity`, prose commit `200d82c`), notebook `tutorials/smoldocling_document_extraction_colab.ipynb` blob `9f619f17532e38910145f32bf6ab4490f0222b0b`. They ran as Colab CLI 0.7.5 sequential executions (`colab exec -f`; the version is the one installed, not one recorded in `exec.log` or `run_summary.json`) on fresh Colab Tesla T4 VMs (session `suite-smoldocling-38ff940-47c4`), not a browser `Run all`.

The saved notebooks have no execution counts; cell order is taken from `exec.log`. Each `run_summary.json` records the commit and notebook blob above, `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released). The SHA-256 of each executed notebook equals the summary's `executed_sha256`. Local paths in the exec logs are redacted byte-wise to `<local-run-dir>`; the notebooks and summaries carried none.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Code cells | Wall time | Outcome |
|---|---|---|---|---:|---:|---|
| 2026-11-09 06:06 | `38ff940` / `9f619f17` | Colab CLI sequential execution, fresh Colab Tesla T4 | default settings, no overrides | 13/13 | 1679.0 s | **One pass, no restart, 0 errors**; [retained evidence](execution-evidence/2026-11-09/) |
| 2026-11-09 06:36 | `38ff940` / `9f619f17` | Colab CLI sequential execution, fresh Colab Tesla T4 | scripted DAT20 refusal: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data'` | 7/7 of the cut copy | 128.5 s | **Refused as designed**: one `Refused:` line, no traceback, earlier cells clean; [retained evidence](execution-evidence/2026-11-09/) |

**What changed.** Only the Section 5 and Section 9 markdown and the carried source revision changed since `63e42073`. The prose now quotes the drawn-page numbers recorded under the locked Pillow 13.0.0, and the Pillow 11.3.0 numbers as the comparison.

Apart from timings, run ids, process ids and the carried source revision, every frozen-model figure and every split and baseline line equals the 2026-11-03 default run of `63e42073`. That includes the Section 3 drawn page (SHA-256 prefix `f3d55fda631f1ec2`), on which the frozen model again ran to the 2,048-token budget:

```text
'new_tokens': 2048, 'truncated': True, 'n_elements': 3, 'n_table_cells': 0, 'word_error_rate': 9.089, 'element_counts (expected, observed)': {'section_header_level_1': (1, 1), 'text': (3, 2), 'otsl': (2, 0)}
```

The adapted page output also equals that run: 101 new tokens, word error rate 0.7, counts 1/0, 3/1, 2/0. These are the numbers the new Section 5 and Section 9 prose quotes.

The adapted side differs only by training noise:
- adapted test CER 0.782 here, 0.781 then;
- adapted hypothesis characters 5,225, against 5,214;
- the adapter SHA-256 prefix, at the same tensor count (73) and byte size (113,294,224).

Adapted test WER 0.975, best epoch 8 and reload parity 8/8 are unchanged.

**Cause of the 2026-11-03 drawn-page change (established 2026-11-09).** The `pillow` 11.3.0 → 13.0.0 lock upgrade (commit `17fc4f4`) moved the bundled FreeType from 2.13.3 to 2.14.3. `ImageFont.load_default(size=…)` therefore antialiases glyphs differently, and the synthetic page changed in 244 of its 935,000 pixels, all at glyph edges. The ink-pixel count is the same.

The verbatim `synthetic_page` function, run offline on Python 3.12 without the model, reproduces both recorded SHA-256 prefixes exactly: `e57ef5522f7ee4cd` with `pillow==11.3.0` and `f3d55fda631f1ec2` with `pillow==13.0.0`. On the new rendering, the frozen model's greedy decode runs to its budget. The 140-line handwriting metrics did not change. This is a property of a one-page sanity check, not a regression of the pipeline.

**DAT20 refusal record (2026-11-09).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data'`. The suite cut the run copy right after the refusing cell `smoldocling_document_extraction-16`, dropping 20 cells (6 of them code cells). This reproduces `Run all` stopping at the first error. The cut copy is `run_copy.ipynb`, SHA-256 `90b358b4ef43f14e6f8802723c31f6adfc38ded5902a43a70215eb6c5814266d` (Git blob `a8629c6e`), equal to the summary's `run_copy_sha256`.

The 6 earlier code cells completed without an error. The refusing cell halted with `ename` `IsolatedCellRefusal` and printed exactly one `Refused:` line, with no traceback:

```text
Refused: sample_data: BYOD data must include transcripts.csv with the columns file and text; fix the input and run this cell again (the earlier results of this session were removed).
```

This run says nothing about the 20 cut cells, which did not run in it.

| File (under `docs/execution-evidence/2026-11-09/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_default.ipynb` | `2b02fff413bb281f5bae5e45a461d623b24dc53399ca61c89025d4fcc841401f` | `2b02fff413bb281f5bae5e45a461d623b24dc53399ca61c89025d4fcc841401f` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_default_exec.log` | `1934f4f2698041075440b9110a19a25d9ad42d86de18678e94032c4912b0d5bc` | `7aba75c365cbf53700f7328de3b6fc946c16da5406f38486f2e74979a1b84865` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_default_run_summary.json` | `1311c76d2435ab9a0f5e23f0776efb12bfcedc2cb73068ee29366ca29049a714` | `1311c76d2435ab9a0f5e23f0776efb12bfcedc2cb73068ee29366ca29049a714` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-09/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_refusal.ipynb` | `35b86cdc4c6916361653dd90059282c86201413c239bb91bb4a8533ba9ec66c2` | `35b86cdc4c6916361653dd90059282c86201413c239bb91bb4a8533ba9ec66c2` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_refusal_exec.log` | `a8328af030506b27194121e2c48ca7ea058bf6dde50b6800347566bd28242bf1` | `522726e989c8b30ce3bd04d9445bcf1bb45bde4c509ad72b7e55b06691d3f711` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_refusal_run_summary.json` | `8020a9002227654b55c1718a727292c3a133c0854cdbbcf18d2774518ea9f0af` | `8020a9002227654b55c1718a727292c3a133c0854cdbbcf18d2774518ea9f0af` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_38ff940_colab-cli-t4_refusal_run_copy.ipynb` | `90b358b4ef43f14e6f8802723c31f6adfc38ded5902a43a70215eb6c5814266d` | `90b358b4ef43f14e6f8802723c31f6adfc38ded5902a43a70215eb6c5814266d` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2).

## Current status

**Candidate** — current blob `6a752eb3` (committed at `140dba6`; transformers 5.20.2 with the 4.57.6 vision arithmetic restored) passed its default path on a hosted Colab T4 on 2026-12-09 (0 errors, every printed metric line equal to the 2026-11-09 transformers 4.57.6 run; see the transformers 5.20.2 move below); REL14 is not claimed for it, because its scripted DAT20 refusal has not been run. History: blob `9f619f17` (the current blob until the transformers 5.20.2 move below, history now (REL14); committed at `38ff940`; its prose commit `200d82c` quotes the Section 5 and 9 drawn-page numbers recorded under the locked Pillow 13.0.0) passed on a hosted Colab T4 on 2026-11-09: its default path (13/13 code cells, one pass, no restart, 0 errors; the drawn-page numbers equal those the prose quotes) and its scripted DAT20 refusal (exactly one `Refused:` line at cell `smoldocling_document_extraction-16`, no traceback, earlier cells clean, VM released); REL14 for this blob. The gates left open for that blob were REL12 (a hosted BYOD run with one accepted and one refused input), REL2 (a browser `Run all`) and the optional experiment. Blob `63e42073` (`main` at `0aa6095`: the lock upgrades of PRs #12 and #14 (pillow 13) and PR #13, which narrowed the Section 4 BYOD catches to input errors only), the current blob on 2026-11-03 and history now (REL14), passed the same default path and scripted refusal on 2026-11-03; the drawn-page change seen in that run is caused by the Pillow 13 font renderer (see `docs/release-verification.md`). 

**transformers 5.20.2 move (2026-12-09; hosted run recorded):** the runtime pins move to `transformers==5.20.2` and `huggingface-hub==1.32.0`. Two transformers 5.x changes alter this checkpoint's outputs, and `SmolDoclingPipeline.from_pretrained` (the one load path for inference, `adapt`, `from_artifact` and the notebook) undoes both: it binds the transformers 4.57.6 `Idefics3VisionEmbeddings` position-id formula on the loaded model's own vision-embeddings instance (5.20.2 rewrote the formula, which moves the position embedding of every patch past row and column 0 of a 512-px tile by one bucket), and it loads the image processor with `backend="pil"` (5.x otherwise picks the torchvision backend; 4.57.6 used PIL). On CPU, with the 5.20.2 pins and this code, the step-0 logits and greedy tokens for the drawn report page and four Belfort test lines are bit-exact to transformers 4.57.6. The regenerated blob `6a752eb3` (generated at `e5e316f`, committed at `3a77d88`), the current blob, passed its default path on a hosted Colab T4 on 2026-12-09 at `140dba6` (Colab CLI `colab exec -f` on a fresh Colab Tesla T4, not a browser `Run all`; 13/13 code cells, one pass, no restart, 0 errors, 1706.3 s; evidence in `docs/execution-evidence/2026-12-09/`). Test CER frozen 1.439 / adapted 0.782, WER 2.491 / 0.975, CER macro 1.392 / 0.882, exact match 0.0 / 0.014, best epoch 8, truncated lines 29 / 2 and epoch-0 validation CER 1.6 are identical to the 2026-10-25 transformers 4.57.6 runs, and every printed metric line, the drawn-page lines included, is identical to the 2026-11-09 transformers 4.57.6 run of `9f619f17`; the adapter SHA-256 prefix differs at the same tensor count and byte size. The scripted DAT20 refusal was not run for this blob. The remaining gates for this blob are REL12 (a hosted BYOD run with one accepted and one refused input), REL2 (a browser `Run all`) and the optional experiment, and the status stays Candidate.

Evidence files for the 2026-12-09 default run of blob `6a752eb3`, copied from the run directory; the exec log is redacted byte-wise (the local run directory became `<local-run-dir>`), and the notebook and summary, which carried no local path, are byte copies; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`:

| File (under `docs/execution-evidence/2026-12-09/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_140dba6_colab-cli-t4.ipynb` | `250e68af40df1492dc05bf430675219df9e6ec71b576bc2445659c09fb0696b0` | `250e68af40df1492dc05bf430675219df9e6ec71b576bc2445659c09fb0696b0` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_140dba6_colab-cli-t4_exec.log` | `d07618d07eeb9268ac516f16a3ef083bf8f95927175ff038ff0f1d6e36619fc9` | `af71baa5e42314c71d515ad0bd56d373dcaae9f7690ba466094c628c54995b63` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_140dba6_colab-cli-t4_run_summary.json` | `4e6f79a58795c805c1f78521830b4b4f0301bc19d91c47f33a6b13a80f6af879` | `4e6f79a58795c805c1f78521830b4b4f0301bc19d91c47f33a6b13a80f6af879` (unchanged, no local path) |

**DAT20 refusal display (2026-10-26; history, REL14):** Blob `875bdb6a` (code commit `4e2c04a`), which was the current blob on 2026-10-30 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); its default path (2026-10-30; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-10-30; `USE_BYOD=True;BYOD_PATH=/content/sample_data`: exactly one `Refused:` line at cell `smoldocling_document_extraction-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including the 2026-10-25 run of `4706aa88ff88`, are history for it (REL14). The status below is history.

**Candidate — historical wording, hosted run recorded (2026-10-26):** the blob of `tutorials/smoldocling_document_extraction_colab.ipynb` was then `4706aa88ff8814042b128eccf8b85776891d947c` (commit `7479932`, regenerated from `ee85063`) under Kurt's 2026-10-26 ruling: every run-derived number in the prose names the hosted runs that printed it (Kaggle T4 of `aaf8fbf0` 2026-09-21; Colab T4 of `e3d9e0a5` 2026-10-11, `5b9a54dc` and `282a5afd` 2026-10-25), with no timing promises, expectations or run-status sentences; it adds the `282a5afd` run (CER 1.439 → 0.781, 1,618.9 s), which printed no prose mismatch. Markdown only. This exact blob (PR #10 head `ce00bba`) **passed** its confirming hosted run: Colab CLI sequential execution on a fresh Colab Tesla T4, 2026-10-25, 13/13 code cells in one pass, no restart, 0 errors, 1576.1 s wall; test CER 1.439 → 0.782, validation CER 0.871 at epoch 8, reload parity 8/8; evidence in `docs/execution-evidence/2026-10-25/`. This PR's runs cover the default path only. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser Run all). Runs of earlier blobs are history (REL14). The records below stay as history.

**Drift recorded, not fixed (2026-10-26, Kurt's 2026-10-26 "historical wording, then stop" ruling).** The notebook prose of blob `4706aa88` labels every run-derived number with the named recorded runs that printed it, so these differences are not prose errors. This confirming run printed these values outside the recorded values and spans the prose names. The notebook is not edited:

- Prerequisites and Section 1 timing: the session took 1576.1 s (26.3 minutes), the eight epochs 1,092.5 s and scoring the 140 frozen lines 155.8 s; the prose records 26.5 to 27.2 minutes (1,590.8 s to 1,633.5 s), 1,103.7 s to 1,129.1 s and 156.5 s to 163.1 s for the named Colab T4 runs.

Evidence files for the 2026-10-25 default run of blob `4706aa88`, copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-25/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_ce00bba_colab-cli-t4_default.ipynb` | `ade9ea5cffafd3bf84b279ea862b9444fc7ec6e89da54ec29a7bccafbc6f9f4d` | `ade9ea5cffafd3bf84b279ea862b9444fc7ec6e89da54ec29a7bccafbc6f9f4d` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_ce00bba_colab-cli-t4_default_exec.log` | `fde137f4d2f6e02d092e1c8b0c68f96217e7ea0a5c07da3c752d3b596732e477` | `aa4dbad6cde07bb574d3e25b3ac5f9939a6adb2c19db18764555538f3b0223bc` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_ce00bba_colab-cli-t4_default_run_summary.json` | `3f4b930f4c0faf0f50d8a6504e9905bd3fd4c9f1dddc3afd7dbfb0d8e55e0e0f` | `3f4b930f4c0faf0f50d8a6504e9905bd3fd4c9f1dddc3afd7dbfb0d8e55e0e0f` (unchanged, no local path) |

**Candidate — prose kept true across runs, hosted run recorded 2026-10-25:** the previous blob was `tutorials/smoldocling_document_extraction_colab.ipynb` `282a5afdb399399513ea6f3952852ddcfbf52b57` (PR #10 head `c17daed`, regenerated at `bd01442`; markdown only). Its default path ran in one pass on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, not a browser Run all; 13/13 code cells, no restart, 0 errors, 1618.9 s; frozen test CER 1.439 → adapted 0.781, reload parity 8/8; first row of the recorded-executions table). Every number in the revised prose holds for this run: the adapted CER 0.781 is inside the stated 0.781–0.782 range and the other quoted values are equal. This PR's runs cover the default path only; the upload dialog, hosted BYOD and the optional experiment were not exercised. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser run of the interactive journeys). The 2026-10-25 run of the previous blob `5b9a54dc` (`168f661`) described next is history (REL14), as are the runs of earlier blobs.

Evidence files, redacted byte-wise (the local run directory became `<local-run-dir>`, the Colab CLI install path `<colab-cli-tool-dir>`; no JSON re-serialised):

| File (under `docs/execution-evidence/2026-10-25/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_c17daed_colab-cli-t4_default.ipynb` | `408e8edc299e7d6c484b4078620585817e5a31664db2e797401cf77b9025930f` | `408e8edc299e7d6c484b4078620585817e5a31664db2e797401cf77b9025930f` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_c17daed_colab-cli-t4_default_exec.log` | `1bc59982190b5f10614f8cad088deeef74f84e554e4a1b3a078bb56a8fde190e` | `e999f89bbacefb6691707ef9b609fc9a87c120af097e5806bffae64d87acc727` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_c17daed_colab-cli-t4_default_run_summary.json` | `845b1a40683cbee749fda9e5fafbf1f5122306d956fd6b3c7a8ef56285f99fee` | `845b1a40683cbee749fda9e5fafbf1f5122306d956fd6b3c7a8ef56285f99fee` (unchanged, no local path) |

**Candidate — tier C review fixes, 2026-10-25:** the previous blob was `tutorials/smoldocling_document_extraction_colab.ipynb` `5b9a54dc139dd8185fe0cddecde24b34b8217e07` (PR #10 head `168f661`, generated at `2e178a4`, T83-1..T83-5; markdown, the use notice, `metadata.dimer` and the `NOTEBOOK_SOURCE` record changed). Its default path ran in one pass on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, not a browser Run all; 13/13 code cells, no restart, 0 errors, 1590.8 s; frozen test CER 1.439 → adapted 0.781, reload parity 8/8; first row of the recorded-executions table). This PR's run covers the default path only; the upload dialog, hosted BYOD and the optional experiment were not exercised. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser run of the interactive journeys). The prose's adapted CER (0.782) differs from this run's 0.781 by 0.001; see the table row. Runs of earlier blobs, including the 2026-10-11 run of `e3d9e0a5` described next, are history (REL14).

Evidence files, redacted byte-wise (the local run directory became `<local-run-dir>`; no JSON re-serialised):

| File (under `docs/execution-evidence/2026-10-25/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `smoldocling_document_extraction_colab_168f661_colab-cli-t4_default.ipynb` | `a19b476d9a854b78325e4a3fc693af638a79727fb2807b6e3cf6057ddd348dcc` | `a19b476d9a854b78325e4a3fc693af638a79727fb2807b6e3cf6057ddd348dcc` (unchanged, no local path) |
| `smoldocling_document_extraction_colab_168f661_colab-cli-t4_default_exec.log` | `5079138cfa2701fa04521f54ca5593e7ff7b143bd4e48fe6e23bd5c589bfc462` | `5c820de1d0beb3e34780909f953f47bf9ca4512962507e798c0c9a57c4cc9a7e` (2 local-path replacements) |
| `smoldocling_document_extraction_colab_168f661_colab-cli-t4_default_run_summary.json` | `2a1ff7aa8254f522727e765eb7fd76b51aa10857cb6c222bbecad0454589c72c` | `2a1ff7aa8254f522727e765eb7fd76b51aa10857cb6c222bbecad0454589c72c` (unchanged, no local path) |

**Candidate.** **2026-10-11 — a one-pass hosted run of the previous blob is recorded** (`e3d9e0a5` at `6c81408`, first row of the recorded-executions table): Colab CLI 0.7.4 sequential execution on a fresh Colab Tesla T4 (not a browser Run all), no restart, 0 error outputs. Notes for the reviewer: (a) this is the first full-size CUDA run of this blob, and every value matches the 2026-09-21 Kaggle T4 run at printed precision; 1633.5 s; Section 1 built the 48-package CUDA lock environment in 66 s with no restart; (b) the adapted model's element counts on the synthetic page are 1/0, 3/1, 2/0 (frozen 1/1, 3/3, 2/2) — no expected value exists, recorded as an observation; (c) the carried revision label reads `1ba0fa8` (generation-time HEAD) — follow-up; (d) the history text below says the adapter has 37 tensors while the code writes 73 — follow-up, the history text is left unedited; (e) not exercised: the Colab upload dialog, BYOD on a hosted runtime, and the optional experiment, which remain **pending**. Before 2026-10-11 no clean-runtime execution of the then-current notebook blob was recorded. The 2026-09-21 Kaggle T4 runs above are of earlier blobs and needed a manual restart after the install cell, so they are history only (REL14) and do not satisfy RUN10/REL2; the package-API pre-flight and the superseded TASK-INFERENCE run are history as well. The local lock-only drives are builder pre-flight, not clean-runtime evidence. Static validation (`tools/validate_release_assets.py`), the generator parity check and the offline unit suite pass on the current source, which is necessary but not sufficient. The registry status stays **Candidate** until a reviewer confirms a recorded one-pass run against the blob under review; promotion is not performed by the builder.

Facts a reviewer should weigh: the sample is nineteenth-century French cursive, far outside the checkpoint's rendered-document
training distribution, which is why the frozen `Convert this page to docling.` instruction sits near the empty baseline (the frozen model answers the transcription instruction with almost nothing — 62 of the 140 hypotheses are empty and 100 are three characters or fewer — while 21 lines loop on a digit or a syllable to the 160-token budget (29 truncated), which is how a CER above 1.0 coexists with hypotheses shorter than the references) and why the gain is a
repair of a domain gap, not evidence about other hands or scripts; the rates are uncapped micro
CER/WER over one crowdsourced transcription and the notebook says so; the 60-line validation split selects the epoch;
the SigLIP encoder and the connector are frozen, so what they cannot resolve in a 128-px line tiled at 512 px
stays unread; the decoder that was tuned answers every instruction, and the page re-converted after adaptation is the
only evidence about what happened to page conversion. Greedy decoding is deterministic on a fixed device and dtype, but the
training of eight decoder layers is not bit-reproducible across GPUs, so a Kaggle number a few hundredths off the build
record is the expected spread, not a finding. The sibling rows on the same split — GOT-OCR 2.0 at 0.759, Florence-2 at 0.797 and
SmolVLM-500M at 0.890 CER — are compared in the card.
