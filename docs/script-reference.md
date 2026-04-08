# Script Reference

Detailed documentation for every script in the pipeline.

---

## Term Collection Scripts

### collect_terms_snomed.py

**Collect SNOMED CT terms from the UMLS REST API.**

Traverses SNOMED CT hierarchies (clinical findings, procedures, body structures, substances, observable entities) via BFS, plus supplemental keyword search for nursing-relevant terms.

- **Input:** UMLS REST API (requires `UMLS_API_KEY`)
- **Output:** `prep/datasets/terms/snomed_ct/terms.jsonl`
- **Required env vars:** `UMLS_API_KEY`
- **Resume:** Saves checkpoint to `snomed_ct/checkpoint.json`

```bash
source .env.local
python3 scripts/collect_terms_snomed.py
```

**Expected output:**
```
SNOMED CT Term Collector for Medical ASR Training
API Key: abc12345...xyz9
UMLS API connection verified.
Loaded 45,000 existing terms for dedup
  Collecting: condition (SNOMED 64572001)
  ...
Total terms: 28,534
```

**Common errors:**
- `UMLS_API_KEY environment variable required` -- Set the API key in `.env.local` and source it
- `HTTP 401` -- API key is invalid or expired, regenerate at [uts.nlm.nih.gov](https://uts.nlm.nih.gov/uts/profile)
- `HTTP 429` -- Rate limited, the script handles this automatically with exponential backoff

---

### collect_terms_v2.py

**Collect terms from RxNorm, openFDA, ICD-10, LOINC, medical abbreviations, and curated nursing terms.**

This is the broadest collector, pulling from 7 different sources in a single script.

- **Input:** Multiple APIs + local data files
- **Output:** `prep/datasets/terms/{rxnorm,fda,icd10,loinc,abbreviations,nursing,cms}/terms.jsonl`
- **Required env vars:** None (UMLS_API_KEY optional for extended coverage)
- **Optional data:** `data/abbreviations/`, `data/icd10/`, `data/loinc/`

```bash
python3 scripts/collect_terms_v2.py
```

**Expected output:**
```
=== 1. RxNorm API -- Drug Names ===
  Fetching RxNorm tty=IN...
  Saved 12,345 terms to .../rxnorm/terms.jsonl
=== 2. openFDA -- Drug Labels ===
  ...
```

---

### collect_terms_dailymed.py

**Extract natural-language phrases from DailyMed drug labels.**

Searches for ~200 common drugs and parses their SPL XML labels to extract indications, adverse reactions, dosage/route phrases, contraindications, and boxed warnings.

- **Input:** DailyMed API (no auth required)
- **Output:** `prep/datasets/terms/dailymed/terms.jsonl`
- **Required env vars:** None
- **Resume:** Checkpoint saved every 25 drugs

```bash
python3 scripts/collect_terms_dailymed.py
```

**Expected output:**
```
DailyMed Term Collector -- Natural Language Phrases from Drug Labels
  200 target drugs, 0 already done, 200 remaining
  [1/200] lisinopril...
    Extracted 45 phrases from 4 sections
  ...
  Total terms: 12,847
```

---

### collect_terms_mesh.py

**Collect medical terms from MeSH via SPARQL endpoint.**

Fetches descriptors and their synonyms (entry terms) from the MeSH SPARQL endpoint, filtered to medical categories (anatomy, conditions, substances, procedures, physiology).

- **Input:** MeSH SPARQL endpoint (no auth)
- **Output:** `prep/datasets/terms/mesh/terms.jsonl`
- **Required env vars:** None
- **Flags:** `--resume` to resume from checkpoint, `--batch-size N` to adjust SPARQL batch size

```bash
python3 scripts/collect_terms_mesh.py
python3 scripts/collect_terms_mesh.py --resume  # resume interrupted run
```

---

### collect_terms_nci.py

**Collect nursing-relevant oncology terms from NCI Thesaurus.**

Searches for cancer types, chemo drugs, side effects, staging terms, procedures, and lab values. Includes synonym extraction.

- **Input:** NCI EVS REST API (no auth)
- **Output:** `prep/datasets/terms/nci_thesaurus/terms.jsonl`
- **Required env vars:** None
- **Flags:** `--resume`

```bash
python3 scripts/collect_terms_nci.py
python3 scripts/collect_terms_nci.py --resume
```

---

### collect_terms_hcpcs.py

**Collect HCPCS Level II procedure codes and descriptions.**

Uses NLM Clinical Tables API as primary source, with CMS annual file download as fallback.

- **Input:** NLM Clinical Tables API (no auth) / CMS download
- **Output:** `prep/datasets/terms/hcpcs/terms.jsonl`
- **Required env vars:** None
- **Resume:** Checkpoint per prefix letter

```bash
python3 scripts/collect_terms_hcpcs.py
```

---

## Term Cleaning

### clean_terms_v3.py

**Apply 12 quality rules to remove garbage terms.**

Reads all `terms.jsonl` files, applies cleaning rules, and writes `terms_clean.jsonl` + `terms_removed.jsonl` per source. Also generates a global cleaning report.

- **Input:** `prep/datasets/terms/*/terms.jsonl`
- **Output:** `prep/datasets/terms/*/terms_clean.jsonl`, `prep/datasets/terms/*/terms_removed.jsonl`, `prep/datasets/cleaning_report.json`
- **Required env vars:** None

```bash
python3 scripts/clean_terms_v3.py
```

**Expected output:**
```
RN Scribe Term Cleaning Pipeline v3
Found 8 sources with terms.jsonl
Loading RxNorm drug whitelist...
  Loaded RxNorm whitelist: 45,234 terms

Source                Original       Removed        Clean
----------------------------------------------------------------------
  rxnorm                45,234      2,145 ( 4.7%)     43,089
  snomed_ct             28,534      3,201 (11.2%)     25,333
  ...
  TOTAL                187,456     32,890 (17.5%)    154,566
```

---

## Sentence Generation

### generate_sentences_v2.py

**Generate clinical sentences from collected terms using templates.**

Uses ~250 templates across 7 categories (drug administration, side effects, labs, abbreviations, nursing, ICD diagnoses, cross-category combinations).

- **Input:** `prep/datasets/terms/*/terms.jsonl`
- **Output:** `prep/datasets/sentences-v2.jsonl`
- **Required env vars:** None

```bash
python3 scripts/generate_sentences_v2.py
```

---

### generate_sentences_v3.py

**Comprehensive sentence generation with optional LLM support.**

Adds physician-specific templates, nursing-specific templates, and optional LLM generation (Qwen 0.5B with 4GB VRAM cap). Falls back to template-only mode if no GPU available.

- **Input:** `prep/datasets/terms/*/terms_clean.jsonl`
- **Output:** `prep/datasets/sentences-v3.jsonl`
- **Required env vars:** None
- **GPU:** Optional (for LLM generation), 4GB VRAM hard cap

```bash
CUDA_VISIBLE_DEVICES=0 python3 scripts/generate_sentences_v3.py
```

---

## Merge and Split

### merge_v2_into_v3.py

**Merge unique v2 sentences into the v3 set with quality filtering.**

- **Input:** `sentences-v3.jsonl`, `sentences-v2.jsonl`
- **Output:** `sentences-v3-merged.jsonl`

```bash
python3 scripts/merge_v2_into_v3.py
```

---

### split_audience_v3.py

**Split merged sentences into nursing, physician, and general files.**

- **Input:** `sentences-v3-merged.jsonl`
- **Output:** `sentences-nursing.jsonl`, `sentences-physician.jsonl`, `sentences-general.jsonl`, `split_report.json`

```bash
python3 scripts/split_audience_v3.py
```

---

### split_train_val_test.py

**Create 70/15/15 train/val/test splits and upload to HuggingFace.**

- **Input:** `sentences-{audience}.jsonl`
- **Output:** `sentences-{audience}-{split}.jsonl` + HuggingFace upload
- **Required env vars:** `HF_TOKEN` (for upload)

```bash
source .env.local
python3 scripts/split_train_val_test.py
```

---

## TTS Synthesis

### synthesize_audio_v2.py

**GPU-accelerated TTS synthesis using Kokoro for v2 sentences.**

- **Input:** `sentences-v2.jsonl`
- **Output:** `audio-v2/*.wav`, `manifest-v2.jsonl`
- **Required:** GPU with CUDA, `pip install kokoro soundfile scipy`
- **Flags:** `--max N` (limit samples), `--resume` (continue from checkpoint), `--accents {all,us,br,in}`, `--sample-rate N`

```bash
python3 scripts/synthesize_audio_v2.py --max 100        # test run
python3 scripts/synthesize_audio_v2.py --max 0 --resume  # full run with resume
```

---

### synthesize_audio_v3.py

**GPU-accelerated TTS synthesis for audience-split sentences.**

Same engine as v2 but processes one audience split at a time with a 4GB VRAM hard cap.

- **Input:** `sentences-{split}.jsonl`
- **Output:** `audio-{split}/*.wav`, `manifest-{split}.jsonl`
- **Flags:** `--split {nursing,physician,general}` (required), `--max N`, `--resume`

```bash
python3 scripts/synthesize_audio_v3.py --split nursing --max 100
python3 scripts/synthesize_audio_v3.py --split nursing --resume
```

---

### check_synthesis_progress.sh

**Quick progress check for v2 synthesis.**

Shows file count, rate, ETA, GPU status, and process status.

```bash
bash scripts/check_synthesis_progress.sh
```

---

## Upload Scripts

### upload_dataset_v2.py

**Upload v2 audio dataset to HuggingFace as Parquet.**

- **Input:** `manifest-v2.jsonl`, `audio-v2/`
- **Output:** HuggingFace dataset
- **Required env vars:** `HF_TOKEN`
- **Flags:** `--dry-run` (show stats only), `--repo REPO` (override target)

```bash
source .env.local
python3 scripts/upload_dataset_v2.py --dry-run  # preview
python3 scripts/upload_dataset_v2.py             # upload
```

---

### upload_dataset_16khz.py

**Upload v1 audio with resampling from 24kHz to 16kHz.**

Memory-safe: processes one shard at a time, never holds full dataset in RAM.

- **Input:** `manifest.jsonl`, `audio/`, `canary/`
- **Output:** HuggingFace dataset (Parquet shards)
- **Required env vars:** `HF_TOKEN`

```bash
source .env.local
python3 scripts/upload_dataset_16khz.py
```

---

### upload_fixed_shards.py

**Resume interrupted Parquet uploads one shard at a time.**

Useful when a large upload fails partway through.

- **Input:** Local Parquet shards directory
- **Output:** HuggingFace dataset (remaining shards)
- **Required env vars:** `HF_TOKEN`, optionally `HF_REPO` and `PARQUET_DIR`

```bash
source .env.local
python3 scripts/upload_fixed_shards.py
```

---

## Utility Scripts

### create_readme_v2.py

**Generate a README with data provenance and statistics for v2 dataset.**

- **Input:** `manifest-v2.jsonl`, `sentences-v2.jsonl`, `terms/`
- **Output:** `README-v2.md`

```bash
python3 scripts/create_readme_v2.py
```

---

### fix_medical_asr_typos.py

**Fix known typos in medical ASR recordings dataset.**

Applies 37 word-boundary-safe regex corrections to Parquet files.

- **Input:** `data/medical-asr-recordings/` (Parquet files)
- **Output:** Overwrites Parquet files in place

```bash
MEDICAL_ASR_DIR=data/medical-asr-recordings python3 scripts/fix_medical_asr_typos.py
```

---

### fix_upload_16khz.py

**Fix HuggingFace dataset by embedding audio bytes into Parquet shards.**

Fixes an issue where audio was stored as file paths instead of embedded bytes.

- **Input:** `manifest.jsonl`, `audio/`
- **Output:** Fixed Parquet shards + HuggingFace upload

```bash
source .env.local
python3 scripts/fix_upload_16khz.py
```

---

### chunk_primock_med.py

**Chunk long medical audio into 30-second segments for Whisper training.**

Uses Silero VAD to find natural pause points. Resamples to 16kHz.

- **Input:** `Na0s/Primock_med` dataset from HuggingFace
- **Output:** Chunked dataset (local + optional HuggingFace upload)
- **Required:** GPU with CUDA, PyTorch, torchaudio

```bash
python3 scripts/chunk_primock_med.py
```

---

### update_medical_speech_collections_readme.py

**Upload a curated README to the medical speech data collections repo.**

Updates the `jfmdai/medical-speech-data-collections` HuggingFace repository with a comprehensive directory of public medical speech datasets.

- **Required env vars:** `HF_TOKEN`

```bash
source .env.local
python3 scripts/update_medical_speech_collections_readme.py
```
