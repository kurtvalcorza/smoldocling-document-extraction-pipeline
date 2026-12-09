# SmolDocling-256M-preview document extraction pipeline

DIMER pipeline for **SmolDocling-256M-preview** (`docling-project/SmolDocling-256M-preview`), IBM Research's 256M-parameter vision–language model (SigLIP encoder + SmolLM-2 decoder in the Idefics3 arrangement, fine-tuned from SmolVLM-256M-Instruct) that converts one document page image into **DocTags** — layout elements with location tokens, reading order, OCR text and OTSL tables — pinned to an immutable Hugging Face revision and loaded only from a digest-verified local snapshot. The pipeline accepts one of the seven instructions the upstream README lists, decodes greedily under a caller-owned token budget, and returns the DocTags string with the plain text recovered from it and a `truncated` flag; it does not render PDFs, export documents, or score its own output. On top of inference it carries the **adaptation contract for one instruction** (`Convert this page to docling.`) on transcribed text lines, through the DocTags output: corpus-level character and word error rates over the text the DocTags carry, two non-adapted baselines, a bounded fine-tuning of the last eight SmolLM2 decoder layers on cached prefix hidden states with a DocTags line target, and a verified safetensors adapter that reloads against the pinned base.

## Upstream alignment

- Model: `docling-project/SmolDocling-256M-preview`
- Revision: `ce51f56c4ebe36e0b1c3a55f67b261ba22a50bf8`
- Upstream weight license: CDLA-Permissive-2.0 (README front matter; the README body says Apache 2.0 — see `docs/WEIGHTS.md`)
- Upstream task: image-text-to-text — document page image + instruction → DocTags markup
- Repository adaptation: **bounded supervised fine-tuning of one instruction through the DocTags output** — the last eight of the 30 SmolLM2 decoder layers and the final norm (28,321,344 of 256,484,928 parameters) on `{id, image, text}` line records, each trained to emit `<doctag><text><loc_0><loc_0><loc_500><loc_500>` + transcript + `</text></doctag>` (the markup the frozen model already uses for one text element that fills the image) under the causal language-model loss; the SigLIP vision encoder, the connector, the embeddings, the output head and the first 22 decoder layers stay frozen. Trained tensors are exported as a safetensors adapter with a manifest and overlaid on a freshly loaded, re-verified base. The other six instructions are inference-only; the tuned decoder answers them too, which the tutorial shows on one rendered page and the card records.

## Quick start

```python
from PIL import Image
from smoldocling_document_extraction_pipeline import SmolDoclingPipeline, doctags_summary

pipe = SmolDoclingPipeline.from_pretrained()          # stages + verifies weights/smoldocling-256m-preview first
result = pipe.convert(Image.open("page.png"))          # default instruction: "Convert this page to docling."
print(result["doctags"][:500])                         # DocTags markup: <doctag><section_header_level_1><loc_..>…
print(result["text"][:200])                            # plain words, tags and <loc_N> removed
print(result["truncated"], result["new_tokens"])       # True when the max_new_tokens budget was exhausted
print(doctags_summary(result["doctags"]))              # per-element counts, loc tokens, OTSL cells

# other supported instructions and a larger budget
result = pipe.convert(Image.open("table.png"), instruction="Convert table to OTSL.", max_new_tokens=4096)

from smoldocling_document_extraction_pipeline import fetch_sample_dataset
splits = fetch_sample_dataset()                    # 800 digest-pinned Belfort handwritten lines, 600 / 60 / 140
print(pipe.evaluate(splits["test"])["cer"])        # frozen corpus CER of the text the DocTags carry
pipe.adapt(splits["train"], splits["validation"])  # last eight decoder layers, lowest-validation-CER epoch kept
print(pipe.evaluate(splits["test"])["cer"])
pipe.save_artifact("outputs/adapter")
again = SmolDoclingPipeline.from_artifact("outputs/adapter")   # re-verifies the base, checks the manifest, overlays
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`; run `pytest -q -o addopts= tests` for the offline test suite (no weights needed; `tests/test_model_backed.py` runs only where the snapshot is staged). On a fresh clone the manifest is committed but the weights are not: `SmolDoclingPipeline.from_pretrained(allow_download=True)` fetches exactly the missing manifest-listed files at the pinned revision, then verifies them.

## Weights layout

```
weights/smoldocling-256m-preview/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256 (13 files)
  config.json                # Idefics3ForConditionalGeneration: SigLIP vision + 30-layer llama text, 8192 positions
  preprocessor_config.json   # longest edge 2048, 512-px tiles, image splitting on
  processor_config.json  chat_template.json  generation_config.json
  tokenizer.json  tokenizer_config.json  vocab.json  merges.txt  added_tokens.json  special_tokens_map.json
  model.safetensors          # git-ignored, 513,028,808 bytes
  README.md
```

## Input ceilings and request parameters

`MIN_IMAGE_SIDE = 16`, `MAX_IMAGE_SIDE = 16384`, `MAX_IMAGE_PIXELS = 4096²` (the ceilings bound decode and resize memory: a 9,000 px wide text line is accepted); `INSTRUCTIONS` — the seven forms from the upstream README (`DEFAULT_INSTRUCTION = "Convert this page to docling."`); `MAX_NEW_TOKENS = 8192` (the README example's budget and the text model's `max_position_embeddings`), `DEFAULT_MAX_NEW_TOKENS = 2048`; `DECODING = "greedy"`. One page image per call; the processor resizes it so its longest edge is 2048 px and splits it into 512-px tiles. Any other instruction is refused (`ValueError`). See `MODEL_CARD.md` for who owns the budget, the licence discrepancy and the measured CPU timings.

## Adaptation contract

- **Records:** `{id, image, text}` — a PIL image (sides within the ceilings) and its transcript (1..512 characters after whitespace runs are collapsed); `validate_dataset` checks the structure, `split_dataset` de-duplicates by decoded pixels and `check_split_disjoint` asserts no image is shared. The default sample (`samples.py`) is the first eight parquet row groups of the Belfort-line test shard (`Teklia/Belfort-line`, MIT; nineteenth-century French council minutes in cursive) read over HTTPS range requests at an immutable Hub revision, each row group refused on any SHA-256 or byte-total mismatch — the same digest-pinned sample and split as the sibling `got-ocr2-pipeline`, `florence2-vision-language-pipeline` and `smolvlm-vision-language-pipeline` rows; `load_byod_dataset` reads a zip or directory of line images plus `transcripts.csv`.
- **Measures (`metrics.py`):** `ocr_metrics` — micro CER and WER (total edits over total reference characters or words) over the text the DocTags carry (`doctags_to_text`), macro rates, exact match, and the hypothesis length; uncapped, so a rate above 1.0 means the model generates text the line does not carry. `empty_baseline` (CER 1.0 by construction) and `constant_baseline` (the medoid training transcript for every line).
- **Fine-tuning:** `adapt(train, val, *, instruction=DEFAULT_INSTRUCTION, epochs=8, lr=1e-4, batch_size=8, seed=0)` caches the hidden states entering decoder layer 22 for every training line (the tiles' visual tokens, the chat-templated user turn and the assistant turn, one frozen forward each), then trains layers 22–29 and the final norm on those states with the causal LM loss over the assistant turn — the DocTags line target `line_doctags(text)` and the end-of-utterance token — AdamW (no weight decay), gradient clipping at 1.0 and seeded shuffling; the loss equals the full model's loss exactly. Epoch 0 records the frozen validation rates; the epoch with the lowest validation CER is kept; on any exception the frozen weights are restored.
- **Artifact:** `save_artifact` writes `adapter.safetensors` (about 113 MB) + `manifest.json` (`org.valcorza.smoldocling-256m-preview.adapter.v1`: base identity and weight digest, tensor names, file size and SHA-256, the instruction and the line target, configuration, history); `from_artifact` re-verifies the base and checks the manifest, digest and exact tensor set before deserialising.
- **Build record (Tesla T4, seed 42 split):** frozen CER 1.439 / WER 2.491 on the 140 held-out lines (the frozen model answers the transcription instruction with almost nothing — 62 of the 140 hypotheses are empty and 100 are three characters or fewer — while 21 lines loop on a digit or a syllable to the 160-token budget (29 truncated), which is how a CER above 1.0 coexists with hypotheses shorter than the references), adapted **0.782** / **0.975** (epoch 8 of 8, 2 lines exact), reload parity 8/8; the report page after adaptation: before adaptation 630 new tokens, page WER 0.192, element counts (expected, observed) `section_header_level_1` 1/1, `text` 3/3, `otsl` 2/2, verdict `sample-sanity`; after adaptation 92 new tokens, page WER 0.709, element counts (expected, observed) `section_header_level_1` 1/0, `text` 3/1, `otsl` 2/0, verdict `sample-sanity`. One seeded split of one 800-line sample; no dispersion estimate. The sibling rows on the same split: GOT-OCR 2.0 0.759, Florence-2 0.797, SmolVLM-500M 0.890.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/smoldocling-document-extraction-pipeline/blob/main/tutorials/smoldocling_document_extraction_colab.ipynb)

`tutorials/smoldocling_document_extraction_colab.ipynb` is declared `E2E` / `GUIDED` under DIMER Notebook Specification 2.5 and is **standalone** (§4): generated by `tools/build_notebook.py`, it carries the three pipeline modules, the model identity, the manifest digests and the runtime pins, so the exported notebook runs without this repository (parity enforced by `tests/test_notebook_parity.py`). Its default `Run all` path stages and verifies the pinned snapshot, fetches the eight pinned Belfort row groups and splits the 800 lines 600 / 60 / 140, converts a synthetic report page through the inference contract, measures the frozen `Convert this page to docling.` instruction's CER and WER on the held-out lines (on the text its DocTags carry) beside the empty and constant baselines, runs `adapt` with validation-CER epoch selection, scores the held-out lines again, writes six line panels and converts the page again with the adapted model, and exports the adapter and reloads it with verified transcript parity. BYOD is optional and gated off by default. See `tutorials/README.md` for the registry and `docs/release-verification.md` for the release gate.

## Release status

**Candidate** — current blob `6a752eb3` (committed at `140dba6`; transformers 5.20.2 with the 4.57.6 vision arithmetic restored) passed its default path on a hosted Colab T4 on 2026-12-09 (0 errors, every printed metric line equal to the 2026-11-09 transformers 4.57.6 run; see the transformers 5.20.2 move below); REL14 is not claimed for it, because its scripted DAT20 refusal has not been run. History: blob `9f619f17` (the current blob until the transformers 5.20.2 move below, history now (REL14); committed at `38ff940`; its prose commit `200d82c` quotes the Section 5 and 9 drawn-page numbers recorded under the locked Pillow 13.0.0) passed on a hosted Colab T4 on 2026-11-09: its default path (13/13 code cells, one pass, no restart, 0 errors; the drawn-page numbers equal those the prose quotes) and its scripted DAT20 refusal (exactly one `Refused:` line at cell `smoldocling_document_extraction-16`, no traceback, earlier cells clean, VM released); REL14 for this blob. The gates left open for that blob were REL12 (a hosted BYOD run with one accepted and one refused input), REL2 (a browser `Run all`) and the optional experiment. Blob `63e42073` (`main` at `0aa6095`: the lock upgrades of PRs #12 and #14 (pillow 13) and PR #13, which narrowed the Section 4 BYOD catches to input errors only), the current blob on 2026-11-03 and history now (REL14), passed the same default path and scripted refusal on 2026-11-03; the drawn-page change seen in that run is caused by the Pillow 13 font renderer (see `docs/release-verification.md`). Blob `875bdb6a` (code commit `4e2c04a`), which was the current blob on 2026-10-30 and is history now (REL14), shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); its default path (2026-10-30; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-10-30; `USE_BYOD=True;BYOD_PATH=/content/sample_data`: exactly one `Refused:` line at cell `smoldocling_document_extraction-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including the 2026-10-25 run of `4706aa88ff88`, are history for it (REL14). Before that change, blob `4706aa88ff88` (commit `7479932`, historical wording) passed its confirming hosted Colab T4 run on 2026-10-25 (PR #10 head `ce00bba`, 13/13 code cells, one pass, 0 errors; test CER 1.439 → 0.782; drift recorded in `docs/release-verification.md`); the previous blob `282a5afdb399` (PR #10 head `c17daed`, prose regenerated at `bd01442`) ran its default path in one pass on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, 13/13 cells, no restart, 0 errors, 1618.9 s; frozen test CER 1.439 → adapted 0.781); the upload dialog, hosted BYOD and the optional experiment were not exercised. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser run of the interactive journeys). Earlier blobs' runs are history (REL14): the previous blob `5b9a54dc139d` (PR #10 head `168f661`, tier C review fixes generated at `2e178a4`) ran its default path in one pass on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, 13/13 cells, no restart, 0 errors, 1590.8 s; frozen test CER 1.439 → adapted 0.781; `docs/release-verification.md`); and the one-pass Colab T4 run of `e3d9e0a5` (2026-10-11, `6c81408`, 1633.5 s) and the earlier blob `aaf8fbf0` (committed at `bc77841`), which ran on a Kaggle Tesla T4 on 2026-09-21 only after a manual restart after the install cell (11/11 ok, 1730.3 s). The notebook now runs in an isolated hash-locked environment and needs no restart. Static and unit checks — including the standalone generator parity checks — and local lock-only drives are necessary but are not the evidence; the hosted run is. See `docs/release-verification.md` and `STATUS.md`.

**transformers 5.20.2 move (2026-12-09; hosted run recorded):** the runtime pins move to `transformers==5.20.2` and `huggingface-hub==1.32.0`. Two transformers 5.x changes alter this checkpoint's outputs, and `SmolDoclingPipeline.from_pretrained` (the one load path for inference, `adapt`, `from_artifact` and the notebook) undoes both: it binds the transformers 4.57.6 `Idefics3VisionEmbeddings` position-id formula on the loaded model's own vision-embeddings instance (5.20.2 rewrote the formula, which moves the position embedding of every patch past row and column 0 of a 512-px tile by one bucket), and it loads the image processor with `backend="pil"` (5.x otherwise picks the torchvision backend; 4.57.6 used PIL). On CPU, with the 5.20.2 pins and this code, the step-0 logits and greedy tokens for the drawn report page and four Belfort test lines are bit-exact to transformers 4.57.6. The regenerated blob `6a752eb3` (generated at `e5e316f`, committed at `3a77d88`), the current blob, passed its default path on a hosted Colab T4 on 2026-12-09 at `140dba6` (Colab CLI `colab exec -f` on a fresh Colab Tesla T4, not a browser `Run all`; 13/13 code cells, one pass, no restart, 0 errors, 1706.3 s; evidence in `docs/execution-evidence/2026-12-09/`). Test CER frozen 1.439 / adapted 0.782, WER 2.491 / 0.975, CER macro 1.392 / 0.882, exact match 0.0 / 0.014, best epoch 8, truncated lines 29 / 2 and epoch-0 validation CER 1.6 are identical to the 2026-10-25 transformers 4.57.6 runs, and every printed metric line, the drawn-page lines included, is identical to the 2026-11-09 transformers 4.57.6 run of `9f619f17`; the adapter SHA-256 prefix differs at the same tensor count and byte size. The scripted DAT20 refusal was not run for this blob. The remaining gates for this blob are REL12 (a hosted BYOD run with one accepted and one refused input), REL2 (a browser `Run all`) and the optional experiment, and the status stays Candidate.

## Documentation

- `MODEL_CARD.md` — MODEL_CARD_SPEC 1.1 card, provenance digests, input/output contract, measured runtime.
- `docs/WEIGHTS.md` — weight provenance, licence note, the adapter artifacts, the sample corpus and hosting notes.
- `STATUS.md` — release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are CDLA-Permissive-2.0; the Belfort-line sample is MIT and is not redistributed; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
