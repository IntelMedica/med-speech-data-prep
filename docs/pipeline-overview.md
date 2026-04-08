# Pipeline Overview

A detailed walkthrough of each stage in the medical speech data preparation pipeline.

---

## Architecture

```
                          +-------------------+
                          |   Medical APIs    |
                          | UMLS, RxNorm, FDA |
                          | DailyMed, MeSH   |
                          | NCI, HCPCS, LOINC |
                          +---------+---------+
                                    |
                         Stage 1: Term Collection
                          (6 collector scripts)
                                    |
                                    v
                    +-------------------------------+
                    |  terms/<source>/terms.jsonl    |
                    |  rxnorm, snomed_ct, dailymed,  |
                    |  mesh, nci_thesaurus, hcpcs,   |
                    |  loinc, fda, abbreviations,    |
                    |  nursing                       |
                    +---------------+---------------+
                                    |
                         Stage 2: Term Cleaning
                          (clean_terms_v3.py)
                           12 rules + 5 fixes
                                    |
                                    v
                    +-------------------------------+
                    | terms/<source>/terms_clean.jsonl|
                    +---------------+---------------+
                                    |
                         Stage 3: Sentence Generation
                      (generate_sentences_v2.py -- drugs)
                      (generate_sentences_v3.py -- all)
                                    |
                                    v
                    +-------------------------------+
                    |  sentences-v2.jsonl (101K)     |
                    |  sentences-v3.jsonl (360K)     |
                    +---------------+---------------+
                                    |
                         Stage 4: Merge
                       (merge_v2_into_v3.py)
                                    |
                                    v
                    +-------------------------------+
                    | sentences-v3-merged.jsonl (461K)|
                    +---------------+---------------+
                                    |
                         Stage 5: Audience Split
                       (split_audience_v3.py)
                                    |
                          +---------+---------+
                          |         |         |
                          v         v         v
                    +---------+ +--------+ +--------+
                    | nursing | | physic | | general|
                    |  40K    | | 108K   | | 313K   |
                    +---------+ +--------+ +--------+
                          |         |         |
                         Stage 6: Train/Val/Test Split
                       (split_train_val_test.py)
                           70% / 15% / 15%
                                    |
                                    v
                    +-------------------------------+
                    |  sentences-{aud}-train.jsonl   |
                    |  sentences-{aud}-val.jsonl     |
                    |  sentences-{aud}-test.jsonl    |
                    +---------------+---------------+
                                    |
                         Stage 7: TTS Synthesis
                    (synthesize_audio_v2.py / v3.py)
                     Kokoro TTS, 19 voices, 16kHz
                                    |
                                    v
                    +-------------------------------+
                    |  audio-{split}/*.wav           |
                    |  manifest-{split}.jsonl        |
                    +---------------+---------------+
                                    |
                         Stage 8: HuggingFace Upload
                       (upload_dataset_v2.py etc.)
                       Parquet shards -> HF Hub
                                    |
                                    v
                    +-------------------------------+
                    | huggingface.co/intelmedica/    |
                    |   nursing-sentences-1          |
                    |   physician-sentences-1        |
                    |   general-medical-sentences-1  |
                    +-------------------------------+
```

---

## Stage 1: Term Collection

Six collector scripts pull medical terms from 8+ public APIs and local data files.

| Script | Source | Auth | Terms (approx) |
|--------|--------|------|----------------|
| `collect_terms_v2.py` | RxNorm, openFDA, ICD-10, LOINC, abbreviations, nursing | Mixed | ~90K |
| `collect_terms_snomed.py` | UMLS/SNOMED CT | API key | ~30K |
| `collect_terms_dailymed.py` | DailyMed drug labels | None | ~15K |
| `collect_terms_mesh.py` | MeSH SPARQL | None | ~25K |
| `collect_terms_nci.py` | NCI Thesaurus | None | ~20K |
| `collect_terms_hcpcs.py` | NLM Clinical Tables / CMS | None | ~7K |

Each script writes to `prep/datasets/terms/<source>/terms.jsonl`.

**Resume support:** All collectors save checkpoints so interrupted runs can be resumed.

**Deduplication:** Each collector deduplicates against previously collected sources.

**Schema:** Every term entry follows this format:
```json
{
  "term": "atrial fibrillation",
  "category": "condition",
  "source": "snomed_ct",
  "metadata": {
    "concept_id": "49436004",
    "semantic_tag": "disorder"
  }
}
```

---

## Stage 2: Term Cleaning

`clean_terms_v3.py` reads all `terms.jsonl` files and applies 12 cleaning rules.

**Input:** `terms/<source>/terms.jsonl`
**Output:** `terms/<source>/terms_clean.jsonl` + `terms/<source>/terms_removed.jsonl`
**Report:** `prep/datasets/cleaning_report.json`

The cleaning pipeline typically removes 15-20% of raw terms. See [data-quality.md](data-quality.md) for the full rule reference.

---

## Stage 3: Sentence Generation

Two scripts generate clinical sentences from cleaned terms.

### v2 (Drug-focused)

`generate_sentences_v2.py` uses ~250 templates across 7 categories:
- Drug administration, side effects, lab tests, abbreviations, nursing procedures, ICD diagnoses, cross-category combinations

### v3 (Comprehensive)

`generate_sentences_v3.py` adds:
- Physician-specific templates (SOAP, HPI, ROS, physical exam, discharge)
- Nursing-specific templates (SBAR, wound care, triage, vitals)
- Optional LLM generation (Qwen 0.5B, 4GB VRAM cap)
- More template diversity per category

---

## Stage 4: Merge

`merge_v2_into_v3.py` combines the drug-heavy v2 set with the broader v3 set:
- Case-insensitive deduplication
- Quality filters (same rules as cleaning)
- Audience tagging (nursing / physician / general)

---

## Stage 5: Audience Split

`split_audience_v3.py` routes each sentence to one or more audience files based on category:

| Audience | Categories | Output |
|----------|-----------|--------|
| Nursing | SBAR, vitals, med admin, wound care, pain, triage, safety | `sentences-nursing.jsonl` |
| Physician | SOAP, HPI, ROS, physical exam, discharge, radiology, surgical | `sentences-physician.jsonl` |
| General | Drugs, labs, diagnoses, procedures, abbreviations | `sentences-general.jsonl` |

Multi-label support: A sentence can appear in multiple audience files if its content spans audiences.

---

## Stage 6: Train/Val/Test Split

`split_train_val_test.py` creates stratified splits per audience:
- **70% train** / **15% validation** / **15% test**
- Stratified by category to maintain distribution across splits
- Uploads directly to HuggingFace with proper split metadata

---

## Stage 7: TTS Synthesis

`synthesize_audio_v2.py` and `synthesize_audio_v3.py` convert text to speech using Kokoro TTS:

- **Model:** Kokoro-82M (fits in 4GB VRAM)
- **Voices:** 19 total -- 12 American English, 5 British English, 2 Indian English
- **Output:** 16kHz mono WAV (Whisper training format)
- **Speed:** ~0.94x base with per-voice variation
- **Resume:** Checkpoint-based, can restart after interruption
- **Memory:** 4GB VRAM hard cap to leave room for other processes

---

## Stage 8: HuggingFace Upload

Three upload scripts handle different scenarios:
- `upload_dataset_v2.py` -- Upload v2 audio as Parquet dataset
- `upload_dataset_16khz.py` -- Upload with resampling from 24kHz to 16kHz
- `upload_fixed_shards.py` -- Resume interrupted uploads, one shard at a time

All scripts support:
- Parquet shard format (500MB max per shard)
- Embedded audio bytes (not file paths)
- Private/gated dataset options
- Resume from checkpoint
