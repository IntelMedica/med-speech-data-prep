#!/usr/bin/env python3
"""
Upload fixed Parquet shards to HuggingFace, one at a time with retry.

Shard 0 + README are already uploaded. This uploads shards 1-63.
Uses upload_file (one at a time) with checkpointing for resume.
Requires: pip install hf_transfer
"""

import json
import os
import sys
import time
from pathlib import Path

# Enable hf_transfer for faster uploads (Rust-based multi-part)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from huggingface_hub import HfApi

HF_REPO = os.environ.get("HF_REPO", "intelmedica/medical-tts-parquet-1-16khz")
PARQUET_DIR = Path(os.environ.get("PARQUET_DIR", "/tmp/fix_medical_tts_16khz/parquet_shards"))
CHECKPOINT_PATH = Path(__file__).parent / ".upload_shards_checkpoint.json"
MAX_RETRIES = 3


def load_checkpoint() -> int:
    """Return the last successfully uploaded shard index."""
    if CHECKPOINT_PATH.exists():
        data = json.loads(CHECKPOINT_PATH.read_text())
        return data.get("last_uploaded", -1)
    return 0  # shard 0 already uploaded


def save_checkpoint(shard_idx: int):
    CHECKPOINT_PATH.write_text(json.dumps({"last_uploaded": shard_idx}))


def main():
    api = HfApi()

    # Get all shard files
    shards = sorted(PARQUET_DIR.glob("train-*-of-00064.parquet"))
    if not shards:
        print(f"ERROR: No shards found in {PARQUET_DIR}")
        sys.exit(1)

    print(f"Found {len(shards)} shards in {PARQUET_DIR}")

    # Resume from checkpoint
    last_uploaded = load_checkpoint()
    start_idx = last_uploaded + 1 if last_uploaded >= 0 else 1

    if start_idx > 0:
        print(f"Resuming from shard {start_idx} (shards 0-{last_uploaded} already done)")

    t0 = time.time()
    uploaded_count = 0

    for shard_path in shards:
        # Extract shard index from filename
        shard_name = shard_path.name  # train-00042-of-00064.parquet
        shard_idx = int(shard_name.split("-")[1])

        if shard_idx < start_idx:
            continue

        hub_path = f"data/{shard_name}"
        size_mb = shard_path.stat().st_size / (1024 * 1024)

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                print(
                    f"  [{shard_idx + 1}/64] Uploading {shard_name} ({size_mb:.0f} MB) "
                    f"attempt {attempt}/{MAX_RETRIES} ...",
                    flush=True,
                )
                api.upload_file(
                    path_or_fileobj=str(shard_path),
                    path_in_repo=hub_path,
                    repo_id=HF_REPO,
                    repo_type="dataset",
                    commit_message=f"fix: embed audio bytes in shard {shard_idx:05d}",
                )
                save_checkpoint(shard_idx)
                uploaded_count += 1
                elapsed = time.time() - t0
                rate = uploaded_count * size_mb / elapsed if elapsed > 0 else 0
                remaining = (len(shards) - shard_idx - 1) * size_mb / rate if rate > 0 else 0
                print(
                    f"    done ({elapsed:.0f}s elapsed, ~{remaining/60:.0f}min remaining)",
                    flush=True,
                )
                break
            except Exception as e:
                print(f"    ERROR: {e}")
                if attempt == MAX_RETRIES:
                    print(f"  FAILED after {MAX_RETRIES} attempts. Run again to resume.")
                    sys.exit(1)
                print(f"    Retrying in 10s...")
                time.sleep(10)

    total_time = time.time() - t0
    print(f"\nAll {uploaded_count} shards uploaded in {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"Dataset: https://huggingface.co/datasets/{HF_REPO}")

    # Cleanup checkpoint
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()


if __name__ == "__main__":
    main()
