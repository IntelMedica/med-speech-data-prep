# Getting Started

This guide walks you through setting up the pipeline and running your first term collection.

---

## Prerequisites

- **Python 3.10+** (3.12 recommended)
- **pip** (comes with Python)
- **git**
- **GPU with CUDA** (only required for TTS synthesis and LLM sentence generation; term collection and cleaning run on CPU)

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/intelmedica/med-speech-data-prep.git
cd med-speech-data-prep
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For TTS synthesis (GPU required):
```bash
pip install kokoro soundfile scipy
```

### 4. Configure API Keys

```bash
cp .env.example .env.local
```

Edit `.env.local` with your API keys. At minimum you need:
- `UMLS_API_KEY` -- for SNOMED CT term collection (see [api-access-guide.md](api-access-guide.md))
- `HF_TOKEN` -- for uploading datasets to HuggingFace (optional, only for upload stage)

Most APIs (RxNorm, DailyMed, MeSH, NCI, HCPCS) require no authentication.

```bash
source .env.local
```

---

## Directory Structure

After running the pipeline, your directory will look like this:

```
med-speech-data-prep/
  scripts/               # Pipeline scripts (checked in)
  configs/               # Configuration files
  docs/                  # Documentation
  data/                  # Gitignored -- large data files go here
  prep/                  # Gitignored -- created by scripts
    datasets/
      terms/             # Raw + cleaned terms per source
        rxnorm/
          terms.jsonl
          terms_clean.jsonl
        snomed_ct/
          terms.jsonl
          terms_clean.jsonl
        dailymed/
          terms.jsonl
          terms_clean.jsonl
        ...
      sentences-v2.jsonl
      sentences-v3.jsonl
      sentences-v3-merged.jsonl
      sentences-nursing.jsonl
      sentences-physician.jsonl
      sentences-general.jsonl
      audio-v2/          # Synthesized WAV files (16kHz)
      audio-nursing/
      audio-physician/
      audio-general/
      manifest-v2.jsonl
```

---

## First Run Walkthrough

Let's collect 100 terms from a source that needs no API key, then generate some sentences.

### Step 1: Collect Terms from DailyMed

DailyMed requires no authentication. It extracts indication, side-effect, and dosage phrases from drug labels.

```bash
python3 scripts/collect_terms_dailymed.py
```

This will:
- Search DailyMed for ~200 common drugs
- Extract phrases from drug label XML (indications, adverse reactions, dosage, contraindications, warnings)
- Write output to `prep/datasets/terms/dailymed/terms.jsonl`
- Save checkpoints so you can resume if interrupted

Expected runtime: 15-30 minutes (rate-limited by API politeness).

### Step 2: Collect Terms from RxNorm

```bash
python3 scripts/collect_terms_v2.py
```

This collects from RxNorm (drugs), openFDA (side effects, active ingredients), LOINC (lab tests), ICD-10 (diagnoses), and clinical abbreviations.

### Step 3: Clean the Terms

```bash
python3 scripts/clean_terms_v3.py
```

This reads all `terms.jsonl` files, applies 12 quality rules, and writes `terms_clean.jsonl` alongside each source. It also writes a cleaning report to `prep/datasets/cleaning_report.json`.

### Step 4: Generate Sentences

```bash
python3 scripts/generate_sentences_v2.py
```

This generates clinical sentences from templates using the collected terms. Output goes to `prep/datasets/sentences-v2.jsonl`.

### Step 5: Verify

Check the output:
```bash
wc -l prep/datasets/terms/*/terms.jsonl
wc -l prep/datasets/terms/*/terms_clean.jsonl
wc -l prep/datasets/sentences-v2.jsonl
head -5 prep/datasets/sentences-v2.jsonl | python3 -m json.tool
```

---

## Next Steps

- Run more collectors (SNOMED CT requires UMLS API key -- see [api-access-guide.md](api-access-guide.md))
- Run the full pipeline through TTS synthesis (see [pipeline-overview.md](pipeline-overview.md))
- Read [script-reference.md](script-reference.md) for details on each script
- Read [data-quality.md](data-quality.md) to understand the cleaning rules
