#!/usr/bin/env python3
"""
Step 6: Upload v2 dataset to HuggingFace as Parquet.

The v2 audio is already 16kHz, so no resampling is needed.
Reads manifest-v2.jsonl, resolves audio paths, and pushes to HF Hub.

Target: intelmedica/medical-tts-parquet-2-16khz (private, gated)

Usage:
  python3 training/scripts/upload_dataset_v2.py
  python3 training/scripts/upload_dataset_v2.py --dry-run  # just show stats
"""
import json
import argparse
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--dry-run", action="store_true", help="Show stats only, don't upload")
parser.add_argument("--repo", default=os.environ.get("HF_REPO", "intelmedica/medical-tts-parquet-2-16khz"), help="HF repo")
parser.add_argument("--batch-size", type=int, default=5000, help="Rows per shard")
args = parser.parse_args()

REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
MANIFEST_FILE = REPO / "training/prep/datasets/manifest-v2.jsonl"
SENTENCES_FILE = REPO / "training/prep/datasets/sentences-v2.jsonl"
AUDIO_DIR = REPO / "training/prep/datasets/audio-v2"
README_FILE = REPO / "training/prep/datasets/README-v2-hf.md"

print(f"Manifest: {MANIFEST_FILE}")
print(f"Sentences: {SENTENCES_FILE}")
print(f"Audio dir: {AUDIO_DIR}")
print(f"HF repo: {args.repo}")

# Load manifest
entries = []
with open(MANIFEST_FILE) as f:
    for line in f:
        entries.append(json.loads(line.strip()))

# Load sentences (for `term` field not in manifest)
sentence_terms = []
with open(SENTENCES_FILE) as f:
    for line in f:
        obj = json.loads(line.strip())
        sentence_terms.append(obj.get("term", ""))

if len(sentence_terms) != len(entries):
    print(f"WARNING: sentences ({len(sentence_terms)}) != manifest ({len(entries)}), term field may be misaligned")
else:
    print(f"Sentences and manifest aligned: {len(entries):,} entries")

print(f"Manifest entries: {len(entries):,}")

# Validate audio files exist
valid_entries = []
missing = 0
for i, e in enumerate(entries):
    audio_path = AUDIO_DIR.parent / e["audio_path"]
    if audio_path.exists():
        term = sentence_terms[i] if i < len(sentence_terms) else ""
        valid_entries.append({**e, "_resolved_path": str(audio_path), "_term": term})
    else:
        missing += 1

print(f"Valid entries: {len(valid_entries):,}")
if missing > 0:
    print(f"Missing audio files: {missing}")

# Stats
total_duration = sum(e["duration"] for e in valid_entries)
from collections import defaultdict
accent_counts = defaultdict(int)
cat_counts = defaultdict(int)
for e in valid_entries:
    accent_counts[e.get("accent", "?")] += 1
    cat_counts[e.get("category", "?")] += 1

print(f"\nTotal duration: {total_duration/3600:.2f} hours")
print(f"\nAccent distribution:")
for ac, cnt in sorted(accent_counts.items()):
    print(f"  {ac}: {cnt:,} ({cnt/len(valid_entries)*100:.1f}%)")
print(f"\nCategory distribution (top 10):")
for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1])[:10]:
    print(f"  {cat:30s}: {cnt:>8,}")

if args.dry_run:
    print("\n--dry-run: Stopping here.")
    exit(0)

# Build HuggingFace dataset
from datasets import Audio, Dataset, concatenate_datasets

t0 = time.time()
all_datasets = []
total_kept = 0

for batch_start in range(0, len(valid_entries), args.batch_size):
    batch = valid_entries[batch_start:batch_start + args.batch_size]

    cols = {
        "audio": [],
        "text": [],
        "term": [],
        "speaker_id": [],
        "duration": [],
        "category": [],
        "source_api": [],
        "accent": [],
        "sample_rate": [],
    }

    for e in batch:
        cols["audio"].append(e["_resolved_path"])
        cols["text"].append(e["text"])
        cols["term"].append(e.get("_term", ""))
        cols["speaker_id"].append(e.get("speaker_id", "unknown"))
        cols["duration"].append(e["duration"])
        cols["category"].append(e.get("category", "unknown"))
        cols["source_api"].append(e.get("source_api", "unknown"))
        cols["accent"].append(e.get("accent", "en-us"))
        cols["sample_rate"].append(16000)

    if cols["audio"]:
        ds = Dataset.from_dict(cols)
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        all_datasets.append(ds)
        total_kept += len(cols["audio"])

    elapsed = time.time() - t0
    rate = total_kept / elapsed if elapsed > 0 else 0
    print(f"  Batch {batch_start//args.batch_size + 1}: "
          f"rows {batch_start:,}-{batch_start+len(batch):,} | "
          f"total={total_kept:,} | {rate:.0f} rows/sec")

# Concatenate
print(f"\nConcatenating {len(all_datasets)} shards...")
dataset = concatenate_datasets(all_datasets)
print(f"Final dataset: {len(dataset):,} rows")
print(f"Columns: {dataset.column_names}")

# Push dataset
print(f"\nPushing to {args.repo}...")
t1 = time.time()
dataset.push_to_hub(
    args.repo,
    private=True,
    max_shard_size="500MB",
)
push_time = time.time() - t1
print(f"Dataset upload complete in {push_time:.0f}s")

# Upload dataset card (README.md)
if README_FILE.exists():
    from huggingface_hub import HfApi
    api = HfApi()
    print(f"\nUploading dataset card from {README_FILE}...")
    api.upload_file(
        path_or_fileobj=str(README_FILE),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="dataset",
    )
    print("Dataset card uploaded.")
else:
    print(f"\nWARNING: No dataset card found at {README_FILE}")
    print("Run create_readme_v2.py first or create README-v2-hf.md manually.")

total_time = time.time() - t0
print(f"\nAll done in {total_time:.0f}s")
print(f"Dataset: https://huggingface.co/datasets/{args.repo}")
