#!/usr/bin/env python3
"""
Fix HuggingFace dataset: embed audio bytes into Parquet shards.

The original upload_dataset_16khz.py wrote Parquet files with audio paths
instead of embedded bytes (bytes=None). This script rebuilds each shard
by reading the source WAVs, resampling to 16kHz, and embedding the raw
WAV bytes directly into the Parquet audio column.

Also updates the README with dataset_info YAML for the HF dataset viewer.

Target: intelmedica/medical-tts-parquet-1-16khz
"""

import gc
import io
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, Features, Value
from huggingface_hub import HfApi

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
_REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
MANIFEST_PATH = _REPO / "training/prep/datasets/manifest.jsonl"
AUDIO_DIR = _REPO / "training/prep/datasets/audio"
CANARY_DIR = _REPO / "training/prep/datasets/canary"
HF_REPO = os.environ.get("HF_REPO", "intelmedica/medical-tts-parquet-1-16khz")
TARGET_SR = 16_000
ORIG_SR = 24_000
BATCH_SIZE = 2_000  # rows per Parquet shard

# Working directories
WORK_DIR = Path(tempfile.mkdtemp(prefix="fix_medical_tts_16khz_"))
PARQUET_DIR = WORK_DIR / "parquet_shards"
PARQUET_DIR.mkdir(exist_ok=True)

# Checkpoint
CHECKPOINT_PATH = Path(__file__).parent / ".fix_upload_16khz_checkpoint.json"

# Zero-width characters to strip
ZW_CHARS = re.compile("[\ufeff\u200b\u200c\u200d\u2060]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def strip_watermark(text: str) -> str:
    """Remove zero-width Unicode watermark characters from text."""
    return ZW_CHARS.sub("", text).strip()


def resample_to_bytes(src_path: Path) -> tuple[bytes, float]:
    """Load WAV, resample to 16kHz, return (wav_bytes, duration_seconds).

    Returns WAV bytes in memory -- never writes to disk.
    """
    audio, sr = sf.read(str(src_path))
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    # Ensure mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration = round(len(audio) / TARGET_SR, 3)

    # Write WAV to in-memory buffer
    buf = io.BytesIO()
    sf.write(buf, audio, TARGET_SR, format="WAV")
    wav_bytes = buf.getvalue()
    buf.close()

    return wav_bytes, duration


def resolve_audio_path(manifest_audio_field: str) -> Path | None:
    """Map manifest audio path to actual file on disk."""
    filename = Path(manifest_audio_field).name
    candidate = AUDIO_DIR / filename
    if candidate.exists():
        return candidate
    return None


def save_checkpoint(state: dict):
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(state, f)


def process_batch_to_parquet(
    lines: list[str],
    start_idx: int,
    batch_id: int,
) -> tuple[int, int]:
    """Resample a batch, embed WAV bytes in Parquet shard.

    Returns (kept_count, skipped_count).
    """
    cols = {
        "audio": [],
        "text": [],
        "speaker_id": [],
        "duration": [],
        "category": [],
        "sample_rate": [],
        "is_canary": [],
        "accent": [],
    }
    skipped = 0

    for i, line in enumerate(lines):
        entry = json.loads(line)
        audio_path = resolve_audio_path(entry["audio"])
        if audio_path is None:
            skipped += 1
            continue

        clean_text = strip_watermark(entry.get("text", ""))
        if not clean_text:
            skipped += 1
            continue

        try:
            wav_bytes, duration = resample_to_bytes(audio_path)
        except Exception as e:
            print(f"  WARN [{start_idx + i}]: {e}")
            skipped += 1
            continue

        # Embed audio bytes directly -- this is the fix.
        cols["audio"].append({
            "bytes": wav_bytes,
            "path": f"{start_idx + i:06d}.wav",
        })
        cols["text"].append(clean_text)
        cols["speaker_id"].append(entry.get("voice", "unknown"))
        cols["duration"].append(duration)
        cols["category"].append(entry.get("source", "medical_tts"))
        cols["sample_rate"].append(TARGET_SR)
        cols["is_canary"].append(False)
        cols["accent"].append(entry.get("accent", "en-us"))

    kept = len(cols["text"])
    if kept > 0:
        ds = Dataset.from_dict(cols)
        ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
        parquet_path = PARQUET_DIR / f"train-{batch_id:05d}-of-XXXXX.parquet"
        ds.to_parquet(str(parquet_path))
        del ds

    gc.collect()
    return kept, skipped


def process_canary_to_parquet(batch_id: int) -> int:
    """Resample canary WAVs, embed bytes, write Parquet shard."""
    cols = {
        "audio": [],
        "text": [],
        "speaker_id": [],
        "duration": [],
        "category": [],
        "sample_rate": [],
        "is_canary": [],
        "accent": [],
    }

    canary_files = sorted(CANARY_DIR.glob("*.wav"))
    print(f"Processing {len(canary_files)} canary files...")

    for cpath in canary_files:
        fname = cpath.stem
        parts = fname.split("_")
        speaker = "_".join(parts[2:]) if len(parts) >= 4 else "unknown"

        try:
            wav_bytes, duration = resample_to_bytes(cpath)
        except Exception as e:
            print(f"  WARN canary {cpath.name}: {e}")
            continue

        cols["audio"].append({
            "bytes": wav_bytes,
            "path": cpath.name,
        })
        cols["text"].append(f"[canary] {fname}")
        cols["speaker_id"].append(speaker)
        cols["duration"].append(duration)
        cols["category"].append("canary")
        cols["sample_rate"].append(TARGET_SR)
        cols["is_canary"].append(True)
        cols["accent"].append("en-us")

    kept = len(cols["text"])
    if kept > 0:
        ds = Dataset.from_dict(cols)
        ds = ds.cast_column("audio", Audio(sampling_rate=TARGET_SR))
        parquet_path = PARQUET_DIR / f"train-{batch_id:05d}-of-XXXXX.parquet"
        ds.to_parquet(str(parquet_path))
        del ds

    gc.collect()
    return kept


def generate_readme(total_rows: int) -> str:
    """Generate README with dataset_info YAML frontmatter."""
    return f"""---
license: cc-by-nc-4.0
language:
  - en
task_categories:
  - automatic-speech-recognition
tags:
  - medical
  - nursing
  - clinical
  - synthetic-speech
  - tts
  - healthcare
  - asr
pretty_name: "IntelMedica Medical TTS v1 (16kHz)"
size_categories:
  - 100K<n<1M
dataset_info:
  features:
  - name: audio
    dtype: audio
  - name: text
    dtype: string
  - name: speaker_id
    dtype: string
  - name: duration
    dtype: float64
  - name: category
    dtype: string
  - name: sample_rate
    dtype: int64
  - name: is_canary
    dtype: bool
  - name: accent
    dtype: string
  splits:
  - name: train
    num_examples: {total_rows}
---

# IntelMedica Medical TTS Dataset v1 (16kHz)

## Description
Synthetic medical speech dataset for training medical ASR models. Contains {total_rows:,} audio-text pairs covering clinical terminology including drug names, ICD-10 diagnoses, medical abbreviations, and nursing terminology.

## Dataset Details
- **Samples:** {total_rows:,}
- **Duration:** ~257 hours
- **Sample rate:** 16,000 Hz (mono)
- **Audio format:** WAV embedded in parquet
- **Language:** English (American, British, Indian accents)

## Data Sources
Terms were sourced from:

| Source | Type | License |
|--------|------|---------|
| UMLS (NLM) | Medical concepts, abbreviations | NLM License (derivative work) |
| RxNorm | Drug names, dosages | Public Domain (US Government) |
| FDA NDC | Drug products, ingredients | Public Domain (US Government) |
| ICD-10-CM | Diagnosis codes | Public Domain (CMS) |
| Medical abbreviations | Clinical abbreviations | Public Domain compilation |

## Generation Method
1. **Sentence generation:** Template-based generation wrapping medical terms into natural clinical dictation sentences (~12 templates per category)
2. **TTS synthesis:** Kokoro-82M (Apache 2.0) with 19 voices across 3 accent groups (American, British, Indian English)
3. **Resampling:** Generated at 24kHz, resampled to 16kHz using torchaudio on GPU

## Intended Use
- Fine-tuning ASR models for medical/nursing transcription
- Research in medical speech recognition
- NOT intended for clinical decision support or diagnostic purposes

## Columns

| Column | Type | Description |
|--------|------|-------------|
| audio | Audio (16kHz) | WAV audio |
| text | string | Clean transcription (watermarks stripped) |
| speaker_id | string | Voice identifier |
| duration | float | Audio duration in seconds |
| category | string | Term category |
| sample_rate | int | Always 16000 |
| is_canary | bool | Provenance canary marker |
| accent | string | Speaker accent (en-us, en-gb, en-in) |

## License
CC BY-NC 4.0

**Attribution:** Junaid Farooq, MD / IntelMedica LLC

This dataset is licensed under Creative Commons Attribution-NonCommercial 4.0 International. You may share and adapt this dataset for non-commercial purposes with appropriate attribution.

## Citation
```bibtex
@dataset{{farooq2026intelmedica_medical_tts,
  author = {{Farooq, Junaid}},
  title = {{IntelMedica Medical TTS Dataset v1}},
  year = {{2026}},
  publisher = {{HuggingFace}},
  url = {{https://huggingface.co/datasets/intelmedica/medical-tts-parquet-1-16khz}},
  organization = {{IntelMedica LLC}},
  organization_url = {{https://intelmedica.ai}}
}}
```

## Author
**Junaid Farooq, MD**
[IntelMedica LLC](https://intelmedica.ai)
Physician-Led Open-Source Medical AI

## Disclaimer
This dataset is for research purposes only. It is NOT a medical device, NOT clinical decision support, and NOT intended for direct patient care. All audio is synthetic -- no patient data is included.
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_and_push():
    print("=" * 60)
    print("FIX: Rebuild Parquet shards with embedded audio bytes")
    print("=" * 60)
    print(f"Target HF repo:  {HF_REPO}")
    print(f"Audio dir:       {AUDIO_DIR}")
    print(f"Canary dir:      {CANARY_DIR}")
    print(f"Work dir:        {WORK_DIR}")
    print(f"Target SR:       {TARGET_SR}")
    print(f"Batch size:      {BATCH_SIZE}")
    print("=" * 60)

    t0 = time.time()

    # Read manifest
    print(f"\nReading manifest: {MANIFEST_PATH}")
    with open(MANIFEST_PATH) as f:
        all_lines = f.readlines()
    total = len(all_lines)
    print(f"Manifest entries: {total}")

    # -----------------------------------------------------------------------
    # Phase 1: Resample + write Parquet shards with embedded bytes
    # -----------------------------------------------------------------------
    total_skipped = 0
    total_kept = 0
    batch_id = 0

    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        chunk = all_lines[start:end]

        kept, skipped = process_batch_to_parquet(chunk, start, batch_id)
        total_skipped += skipped
        total_kept += kept

        elapsed = time.time() - t0
        rate = total_kept / elapsed if elapsed > 0 else 0
        print(
            f"  Shard {batch_id:03d}: rows {start:,}-{end:,} | kept={kept:,} skip={skipped} | "
            f"total={total_kept:,} | {rate:.0f} rows/sec | {elapsed:.0f}s"
        )
        save_checkpoint(
            {
                "processed": end,
                "total": total,
                "kept": total_kept,
                "phase": "writing_parquet",
                "shard": batch_id,
            }
        )
        batch_id += 1

    print(f"\nManifest done: {total_kept:,} kept, {total_skipped} skipped")

    # Process canary files as final shard
    canary_count = process_canary_to_parquet(batch_id)
    if canary_count > 0:
        batch_id += 1
    print(f"Canary done: {canary_count} files")

    # Rename Parquet files with correct total shard count
    parquet_files = sorted(PARQUET_DIR.glob("*.parquet"))
    total_shards = len(parquet_files)
    renamed_files = []
    for pf in parquet_files:
        new_name = pf.name.replace("XXXXX", f"{total_shards:05d}")
        new_path = pf.parent / new_name
        pf.rename(new_path)
        renamed_files.append(new_path)
    print(f"\n{total_shards} Parquet shards written to {PARQUET_DIR}")

    grand_total = total_kept + canary_count
    elapsed = time.time() - t0
    print(f"Total rows: {grand_total:,} ({elapsed:.0f}s elapsed)")

    # -----------------------------------------------------------------------
    # Verify first shard has embedded bytes
    # -----------------------------------------------------------------------
    print("\nVerifying first shard has embedded audio bytes...")
    import pyarrow.parquet as pq

    table = pq.read_table(str(renamed_files[0]))
    first_audio = table.column("audio")[0].as_py()
    if first_audio["bytes"] is not None:
        print(f"  OK: bytes present ({len(first_audio['bytes']):,} bytes)")
    else:
        print("  ERROR: bytes is still None! Something is wrong.")
        return
    del table

    save_checkpoint(
        {"phase": "uploading", "rows": grand_total, "shards": total_shards}
    )

    # -----------------------------------------------------------------------
    # Phase 2: Upload Parquet files + updated README to HuggingFace
    # -----------------------------------------------------------------------
    print(f"\nUploading {total_shards} Parquet shards to {HF_REPO} ...")
    t1 = time.time()

    api = HfApi()

    # Upload README first (with dataset_info YAML)
    readme_content = generate_readme(grand_total)
    readme_path = WORK_DIR / "README.md"
    readme_path.write_text(readme_content)
    print("  Uploading updated README.md with dataset_info ...")
    api.upload_file(
        path_or_fileobj=str(readme_path),
        path_in_repo="README.md",
        repo_id=HF_REPO,
        repo_type="dataset",
    )
    print("  README.md uploaded.")

    # Upload all Parquet shards (overwrites existing)
    for i, pf in enumerate(renamed_files):
        hub_path = f"data/{pf.name}"
        size_mb = pf.stat().st_size / (1024 * 1024)
        print(
            f"  Uploading shard {i + 1}/{total_shards}: {pf.name} ({size_mb:.0f} MB) ...",
            end=" ",
            flush=True,
        )
        api.upload_file(
            path_or_fileobj=str(pf),
            path_in_repo=hub_path,
            repo_id=HF_REPO,
            repo_type="dataset",
        )
        print("done")
        save_checkpoint(
            {
                "phase": "uploading",
                "rows": grand_total,
                "shards": total_shards,
                "uploaded": i + 1,
            }
        )

    push_time = time.time() - t1
    total_time = time.time() - t0
    print(f"\nUpload complete in {push_time:.0f}s")
    print(f"Total time: {total_time:.0f}s")
    print(f"Dataset: https://huggingface.co/datasets/{HF_REPO}")

    # Cleanup
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    print(f"Cleaning up temp dir: {WORK_DIR}")
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    build_and_push()
