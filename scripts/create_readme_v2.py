#!/usr/bin/env python3
"""
Step 5: Create README-v2.md with data provenance and statistics.

Run after synthesis is complete (or while in progress for partial stats).
"""
import json
import os
from pathlib import Path
from collections import defaultdict
from datetime import datetime

REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
MANIFEST_FILE = REPO / "training/prep/datasets/manifest-v2.jsonl"
SENTENCES_FILE = REPO / "training/prep/datasets/sentences-v2.jsonl"
TERMS_DIR = REPO / "training/prep/datasets/terms"
README_FILE = REPO / "training/prep/datasets/README-v2.md"

# Load manifest stats
manifest_entries = []
if MANIFEST_FILE.exists():
    with open(MANIFEST_FILE) as f:
        for line in f:
            manifest_entries.append(json.loads(line.strip()))

# Load sentence stats
sentence_count = 0
sentence_cats = defaultdict(int)
sentence_sources = defaultdict(int)
if SENTENCES_FILE.exists():
    with open(SENTENCES_FILE) as f:
        for line in f:
            obj = json.loads(line)
            sentence_count += 1
            sentence_cats[obj.get("category", "?")] += 1
            sentence_sources[obj.get("source_api", "?")] += 1

# Load term stats
term_counts = {}
for term_file in TERMS_DIR.rglob("terms.jsonl"):
    source = term_file.parent.name
    count = sum(1 for _ in open(term_file))
    term_counts[source] = count

# Manifest stats
accent_counts = defaultdict(int)
category_counts = defaultdict(int)
total_duration = 0
for e in manifest_entries:
    accent_counts[e.get("accent", "?")] += 1
    category_counts[e.get("category", "?")] += 1
    total_duration += e.get("duration", 0)

today = datetime.now().strftime("%Y-%m-%d")

readme = f"""# Medical TTS Dataset v2 (16kHz)

> **Author:** Junaid Farooq, MD / IntelMedica LLC
> **License:** CC BY-NC 4.0
> **Date Generated:** {today}
> **HuggingFace Repo:** `intelmedica/medical-tts-parquet-2-16khz` (private, gated)

## Overview

Synthetic medical speech dataset for training Whisper-based ASR models on clinical/nursing terminology. Generated using Kokoro-82M TTS with balanced multi-accent voice synthesis.

**This is v2** -- a companion to the v1 dataset (`jfmdai/voxtral-medical-tts-parquet`). v2 focuses on new terms from additional data sources (RxNorm API, FDA openFDA API, LOINC) that were not covered in v1.

## Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total sentences** | {sentence_count:,} |
| **Total WAV files** | {len(manifest_entries):,} |
| **Total audio duration** | {total_duration/3600:.2f} hours |
| **Sample rate** | 16,000 Hz |
| **Audio format** | WAV (float32) |
| **TTS model** | Kokoro-82M (`hexgrad/Kokoro-82M`) |
| **Base speed** | 0.94x |

## Data Provenance

### Term Sources

| Source | API/Database | Terms Collected | Auth Required | Date |
|--------|-------------|-----------------|---------------|------|
| **RxNorm** | `rxnav.nlm.nih.gov/REST/` | {term_counts.get('rxnorm', 0):,} | No | {today} |
| **FDA openFDA** | `api.fda.gov/drug/` | {term_counts.get('fda', 0):,} | No | {today} |
| **LOINC** | Local JSON (Top 500) | {term_counts.get('loinc', 0):,} | Licensed | {today} |
| **Medical Abbreviations** | Local CSV (Train2-5) | {term_counts.get('abbreviations', 0):,} | Open dataset | {today} |
| **Nursing Terms** | Hand-curated | {term_counts.get('nursing', 0):,} | N/A | {today} |
| **CMS/HCPCS** | Curated procedures | {term_counts.get('cms', 0):,} | Public | {today} |

**Total terms: {sum(term_counts.values()):,}**

### Sentences by Category

| Category | Count |
|----------|-------|
"""

for cat, count in sorted(sentence_cats.items(), key=lambda x: -x[1]):
    readme += f"| {cat} | {count:,} |\n"

readme += f"""
### Sentences by Source API

| Source | Count |
|--------|-------|
"""

for src, count in sorted(sentence_sources.items(), key=lambda x: -x[1]):
    readme += f"| {src} | {count:,} |\n"

readme += f"""
## Audio Synthesis

### Accent Distribution

| Accent | Count | Percentage |
|--------|-------|------------|
"""

total_audio = len(manifest_entries) or 1
for ac, count in sorted(accent_counts.items()):
    pct = count / total_audio * 100
    readme += f"| {ac} | {count:,} | {pct:.1f}% |\n"

readme += f"""
### Voice Inventory

| Accent | Voices |
|--------|--------|
| American English (en-us) | af_sarah, af_nova, af_sky, af_bella, af_jessica, af_nicole, am_adam, am_echo, am_eric, am_liam, am_michael, am_onyx |
| British English (en-gb) | bf_emma, bf_isabella, bm_george, bm_lewis, bm_daniel |
| Indian English (en-in) | hf_alpha, hm_omega |

**Total: 19 voices** (12 US, 5 GB, 2 IN)

## Category Breakdown (Audio)

| Category | Count |
|----------|-------|
"""

for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
    readme += f"| {cat} | {count:,} |\n"

readme += f"""
## Pipeline

1. **Term Collection** (`collect_terms_v2.py`) -- Pull terms from RxNorm, FDA, LOINC, local files
2. **Sentence Generation** (`generate_sentences_v2.py`) -- Wrap terms in clinical sentence templates
3. **TTS Synthesis** (`synthesize_audio_v2.py`) -- Kokoro-82M on GPU, 16kHz WAV output
4. **Manifest Creation** -- Auto-generated during synthesis
5. **Upload** -- Convert to Parquet and push to HuggingFace

## De-duplication

All v2 sentences are deduplicated against:
- Other v2 sentences (exact match)
- All v1 sentences ({len(open(str(REPO / 'training/prep/datasets/sentences.jsonl')).readlines()) if (REPO / 'training/prep/datasets/sentences.jsonl').exists() else 0:,} sentences, case-insensitive)

## Legal / Compliance

- **No PHI:** All data is synthetic -- generated from public terminology databases and curated clinical templates
- **UMLS License:** NLM-10000066889 (for abbreviation expansions)
- **RxNorm/FDA:** Public domain US government APIs
- **LOINC:** Regenstrief Institute license (research use)
- **TTS Model:** Kokoro-82M (Apache 2.0)
- **Classification:** Training data for clinical documentation tool (NOT SaMD)

## Pending Work

- [ ] Upload to HuggingFace as `intelmedica/medical-tts-parquet-2-16khz`
- [ ] Generate additional nursing scenario sentences (discharge, transfer, etc.)
- [ ] Add SNOMED CT terms (requires UMLS API key)
- [ ] Add CPT codes from CMS download
"""

with open(README_FILE, "w") as f:
    f.write(readme)

print(f"README written to {README_FILE}")
print(f"  Sentences: {sentence_count:,}")
print(f"  Audio files: {len(manifest_entries):,}")
print(f"  Duration: {total_duration/3600:.2f} hours")
