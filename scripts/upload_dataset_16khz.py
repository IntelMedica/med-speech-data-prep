#!/usr/bin/env python3
"""
Upload local medical TTS dataset to HuggingFace as Parquet at 16kHz.

Reads manifest.jsonl + canary WAVs, strips zero-width Unicode watermarks,
resamples 24kHz -> 16kHz, saves Parquet shards to disk, then uploads to Hub.

Memory-safe: processes and writes one shard at a time, never holds full
dataset in RAM. Uses huggingface_hub API to upload Parquet files directly.

Target: intelmedica/medical-tts-parquet-1-16khz
"""

import gc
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
from datasets import Audio, Dataset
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
BATCH_SIZE = 2_000  # rows per Parquet shard (smaller = less RAM)

# Working directories
RESAMPLE_DIR = Path(tempfile.mkdtemp(prefix="medical_tts_16khz_"))
PARQUET_DIR = RESAMPLE_DIR / "parquet_shards"
PARQUET_DIR.mkdir(exist_ok=True)

# Checkpoint
CHECKPOINT_PATH = Path(__file__).parent / ".upload_16khz_checkpoint.json"

# Zero-width characters to strip
ZW_CHARS = re.compile("[\ufeff\u200b\u200c\u200d\u2060]")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def strip_watermark(text: str) -> str:
    """Remove zero-width Unicode watermark characters from text."""
    return ZW_CHARS.sub("", text).strip()


def resample_to_file(src_path: Path, dst_path: Path) -> float:
    """Load WAV, resample 24kHz->16kHz, save. Returns duration in seconds."""
    audio, sr = sf.read(str(src_path))
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    # Ensure mono (take first channel if stereo)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    sf.write(str(dst_path), audio, TARGET_SR)
    return round(len(audio) / TARGET_SR, 3)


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
    wav_dir: Path,
) -> tuple[int, int]:
    """Resample a chunk, build Dataset, write Parquet shard, free memory.

    Returns (kept_count, skipped_count).
    """
    wav_dir.mkdir(exist_ok=True)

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

        dst = wav_dir / f"{start_idx + i:06d}.wav"
        try:
            duration = resample_to_file(audio_path, dst)
        except Exception as e:
            print(f"  WARN [{start_idx + i}]: {e}")
            skipped += 1
            continue

        # Read WAV bytes directly so they are embedded in the Parquet file.
        # HF datasets Audio feature expects {"bytes": <bytes>, "path": <str>}.
        wav_bytes = dst.read_bytes()
        cols["audio"].append({"bytes": wav_bytes, "path": dst.name})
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

    # Free WAVs from this batch to save disk
    shutil.rmtree(wav_dir, ignore_errors=True)
    gc.collect()

    return kept, skipped


def process_canary_to_parquet(batch_id: int) -> int:
    """Resample all canary WAVs and write as a Parquet shard."""
    wav_dir = RESAMPLE_DIR / "canary"
    wav_dir.mkdir(exist_ok=True)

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

        dst = wav_dir / cpath.name
        try:
            duration = resample_to_file(cpath, dst)
        except Exception as e:
            print(f"  WARN canary {cpath.name}: {e}")
            continue

        # Read WAV bytes directly so they are embedded in the Parquet file.
        wav_bytes = dst.read_bytes()
        cols["audio"].append({"bytes": wav_bytes, "path": dst.name})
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

    shutil.rmtree(wav_dir, ignore_errors=True)
    gc.collect()
    return kept


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_and_push():
    print("=" * 60)
    print(f"Target HF repo:  {HF_REPO}")
    print(f"Audio dir:       {AUDIO_DIR}")
    print(f"Canary dir:      {CANARY_DIR}")
    print(f"Resample tmpdir: {RESAMPLE_DIR}")
    print(f"Parquet dir:     {PARQUET_DIR}")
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
    # Phase 1: Resample + write Parquet shards to disk (one batch at a time)
    # -----------------------------------------------------------------------
    total_skipped = 0
    total_kept = 0
    batch_id = 0

    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        chunk = all_lines[start:end]
        wav_dir = RESAMPLE_DIR / f"batch_{batch_id:04d}"

        kept, skipped = process_batch_to_parquet(chunk, start, batch_id, wav_dir)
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

    save_checkpoint(
        {"phase": "uploading", "rows": grand_total, "shards": total_shards}
    )

    # -----------------------------------------------------------------------
    # Phase 2: Upload Parquet files to HuggingFace Hub
    # -----------------------------------------------------------------------
    print(f"\nUploading {total_shards} Parquet shards to {HF_REPO} ...")
    t1 = time.time()

    api = HfApi()

    # Upload all Parquet files into the data/ folder on the Hub
    for i, pf in enumerate(renamed_files):
        hub_path = f"data/{pf.name}"
        print(f"  Uploading shard {i + 1}/{total_shards}: {pf.name} ...", end=" ", flush=True)
        api.upload_file(
            path_or_fileobj=str(pf),
            path_in_repo=hub_path,
            repo_id=HF_REPO,
            repo_type="dataset",
        )
        size_mb = pf.stat().st_size / (1024 * 1024)
        print(f"done ({size_mb:.0f} MB)")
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

    # Cleanup checkpoint
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    # Cleanup temp dir
    print(f"Cleaning up temp dir: {RESAMPLE_DIR}")
    shutil.rmtree(RESAMPLE_DIR, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    build_and_push()
