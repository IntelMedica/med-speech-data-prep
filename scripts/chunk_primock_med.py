#!/usr/bin/env python3
"""
Chunk Na0s/Primock_med dataset into ≤30s segments for Whisper training.

Uses Silero VAD to find natural pause points near chunk boundaries so we
don't cut mid-word.  Falls back to simple energy-based splitting if VAD
is unavailable.

Audio is resampled to 16 kHz (GPU-accelerated when CUDA is present).
Transcripts are duplicated per chunk (no word-level timestamps available).

Output:
  - Local: training/prep/datasets/primock-med-chunked/
  - HuggingFace: intelmedica/primock-med-chunked-16khz (private)
"""

from __future__ import annotations

import argparse
import io
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, Dataset, DatasetDict, load_dataset

# ── Constants ────────────────────────────────────────────────────────────────
TARGET_SR = 16_000
MAX_CHUNK_SEC = 30.0
MIN_CHUNK_SEC = 3.0
MAX_CHUNK_SAMPLES = int(MAX_CHUNK_SEC * TARGET_SR)
MIN_CHUNK_SAMPLES = int(MIN_CHUNK_SEC * TARGET_SR)

# How far from the 30s boundary (in seconds) to search for a VAD pause
BOUNDARY_SEARCH_SEC = 5.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Audio helpers ────────────────────────────────────────────────────────────


def bytes_to_waveform(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode audio bytes to numpy array + sample rate using soundfile."""
    buf = io.BytesIO(audio_bytes)
    data, sr = sf.read(buf, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)  # mono
    return data, sr


def resample_gpu(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample using torchaudio on GPU if available."""
    if orig_sr == target_sr:
        return waveform
    tensor = torch.from_numpy(waveform).unsqueeze(0).to(DEVICE)
    resampler = torchaudio.transforms.Resample(orig_sr, target_sr).to(DEVICE)
    resampled = resampler(tensor).squeeze(0).cpu().numpy()
    return resampled


def waveform_to_bytes(waveform: np.ndarray, sr: int) -> bytes:
    """Encode numpy waveform to WAV bytes via soundfile."""
    buf = io.BytesIO()
    sf.write(buf, waveform, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ── VAD ──────────────────────────────────────────────────────────────────────


def load_silero_vad():
    """Load Silero VAD model. Returns (model, get_speech_timestamps) or None."""
    try:
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        get_speech_ts = utils[0]  # get_speech_timestamps
        return model, get_speech_ts
    except Exception as e:
        print(f"[WARN] Could not load Silero VAD: {e}")
        return None


def find_vad_pause_near(
    waveform: np.ndarray,
    sr: int,
    target_sample: int,
    search_window_samples: int,
    vad_model,
    get_speech_ts,
) -> int | None:
    """Find the best silence gap near target_sample using Silero VAD.

    Looks in [target - window, target + window/2] for speech timestamp gaps
    (silence regions).  Returns the midpoint of the best gap closest to
    target_sample, or None if no gap found.
    """
    start = max(0, target_sample - search_window_samples)
    end = min(len(waveform), target_sample + search_window_samples // 2)
    segment = waveform[start:end]

    # Silero VAD is a TorchScript model — its internal conv weights stay
    # on CPU regardless of .to(device), so we always run VAD on CPU.
    tensor = torch.from_numpy(segment).cpu()
    speech_ts = get_speech_ts(tensor, vad_model, sampling_rate=sr)

    if not speech_ts:
        # Entire segment is silence — split at target
        return target_sample

    # Build silence gaps between speech segments
    gaps = []
    # Gap before first speech
    if speech_ts[0]["start"] > 0:
        gaps.append((start, start + speech_ts[0]["start"]))
    # Gaps between speech segments
    for i in range(len(speech_ts) - 1):
        gap_start = start + speech_ts[i]["end"]
        gap_end = start + speech_ts[i + 1]["start"]
        if gap_end > gap_start:
            gaps.append((gap_start, gap_end))
    # Gap after last speech
    if speech_ts[-1]["end"] < len(segment):
        gaps.append((start + speech_ts[-1]["end"], end))

    if not gaps:
        return None

    # Pick the gap whose midpoint is closest to target_sample
    best_gap = min(gaps, key=lambda g: abs((g[0] + g[1]) // 2 - target_sample))
    return (best_gap[0] + best_gap[1]) // 2


def find_energy_pause_near(
    waveform: np.ndarray,
    target_sample: int,
    search_window_samples: int,
    frame_size: int = 320,  # 20ms at 16kHz
) -> int:
    """Simple energy-based pause detection near target_sample."""
    start = max(0, target_sample - search_window_samples)
    end = min(len(waveform), target_sample + search_window_samples // 2)
    segment = waveform[start:end]

    # Compute RMS energy per frame
    n_frames = len(segment) // frame_size
    if n_frames == 0:
        return target_sample

    energies = np.array(
        [np.sqrt(np.mean(segment[i * frame_size : (i + 1) * frame_size] ** 2)) for i in range(n_frames)]
    )

    # Find frames below 25th percentile (quiet frames)
    threshold = np.percentile(energies, 25)
    quiet_frames = np.where(energies < threshold)[0]

    if len(quiet_frames) == 0:
        return target_sample

    # Pick quiet frame closest to where target_sample maps in the segment
    target_frame = (target_sample - start) // frame_size
    best_frame = quiet_frames[np.argmin(np.abs(quiet_frames - target_frame))]
    return start + best_frame * frame_size


# ── Chunking ─────────────────────────────────────────────────────────────────


def chunk_waveform(
    waveform: np.ndarray,
    sr: int,
    vad_model=None,
    get_speech_ts=None,
) -> list[np.ndarray]:
    """Split waveform into chunks of ≤ MAX_CHUNK_SEC.

    Uses VAD (if available) or energy-based splitting to find natural pauses
    near the 30s boundary.
    """
    total_samples = len(waveform)

    if total_samples <= MAX_CHUNK_SAMPLES:
        return [waveform]

    search_window = int(BOUNDARY_SEARCH_SEC * sr)
    chunks = []
    pos = 0

    while pos < total_samples:
        remaining = total_samples - pos
        if remaining <= MAX_CHUNK_SAMPLES:
            # Last piece — keep if long enough, else merge with previous
            if remaining >= MIN_CHUNK_SAMPLES or not chunks:
                chunks.append(waveform[pos:])
            else:
                # Too short — merge with previous chunk
                prev = chunks.pop()
                chunks.append(np.concatenate([prev, waveform[pos:]]))
            break

        # Find best split point near the 30s boundary
        target = pos + MAX_CHUNK_SAMPLES

        if vad_model is not None and get_speech_ts is not None:
            split_point = find_vad_pause_near(
                waveform, sr, target, search_window, vad_model, get_speech_ts
            )
            if split_point is None:
                # VAD found no pause — fall back to energy
                split_point = find_energy_pause_near(waveform, target, search_window)
        else:
            split_point = find_energy_pause_near(waveform, target, search_window)

        # Sanity: don't go backwards past pos, don't exceed 30s from pos,
        # and don't exceed the waveform length
        hard_max = min(pos + MAX_CHUNK_SAMPLES, total_samples)
        split_point = max(pos + MIN_CHUNK_SAMPLES, min(split_point, hard_max))

        chunks.append(waveform[pos:split_point])
        pos = split_point

    return chunks


# ── Main pipeline ────────────────────────────────────────────────────────────


def process_dataset(
    split_name: str,
    ds,
    vad_model,
    get_speech_ts,
) -> dict:
    """Process one split: chunk all samples, return dict for Dataset.from_dict."""
    out = {"audio": [], "sentence": [], "file_name": [], "original_file": [], "chunk_index": []}
    stats = {"original": 0, "chunked": 0, "kept_as_is": 0, "durations": []}

    for idx in range(len(ds)):
        sample = ds[idx]
        stats["original"] += 1

        audio_bytes = sample["audio"]["bytes"]
        sentence = sample["sentence"]
        file_name = sample.get("file_name", f"sample_{idx}")

        # Decode
        waveform, sr = bytes_to_waveform(audio_bytes)

        # Resample to 16kHz on GPU
        waveform = resample_gpu(waveform, sr, TARGET_SR)
        sr = TARGET_SR

        duration = len(waveform) / sr

        # Chunk
        chunks = chunk_waveform(waveform, sr, vad_model, get_speech_ts)

        if len(chunks) == 1:
            stats["kept_as_is"] += 1

        for ci, chunk in enumerate(chunks):
            chunk_dur = len(chunk) / sr
            stats["durations"].append(chunk_dur)
            stats["chunked"] += 1

            chunk_bytes = waveform_to_bytes(chunk, sr)

            stem = Path(file_name).stem
            chunk_name = f"{stem}_chunk{ci:02d}.wav" if len(chunks) > 1 else file_name

            out["audio"].append({"bytes": chunk_bytes, "path": chunk_name})
            out["sentence"].append(sentence)
            out["file_name"].append(chunk_name)
            out["original_file"].append(file_name)
            out["chunk_index"].append(ci)

        if (idx + 1) % 50 == 0:
            print(f"  [{split_name}] Processed {idx + 1}/{len(ds)} samples → {stats['chunked']} chunks so far")

    return out, stats


def main():
    parser = argparse.ArgumentParser(description="Chunk Primock_med dataset for Whisper training")
    parser.add_argument(
        "--local-dir",
        type=str,
        default=str(Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent)) / "training/prep/datasets/primock-med-chunked"),
        help="Local output directory",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        default=False,
        help="Push to HuggingFace Hub as intelmedica/primock-med-chunked-16khz",
    )
    parser.add_argument(
        "--hub-repo",
        type=str,
        default=os.environ.get("HF_REPO", "intelmedica/primock-med-chunked-16khz"),
        help="HuggingFace repo ID",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Primock_med Chunking Pipeline")
    print(f"  Device: {DEVICE}")
    print(f"  Max chunk: {MAX_CHUNK_SEC}s | Min chunk: {MIN_CHUNK_SEC}s")
    print(f"  Target SR: {TARGET_SR} Hz")
    print(f"  Local output: {args.local_dir}")
    print(f"  Push to hub: {args.push_to_hub} ({args.hub_repo})")
    print("=" * 70)

    # Load VAD
    print("\n[1/4] Loading Silero VAD...")
    vad_result = load_silero_vad()
    if vad_result is not None:
        vad_model, get_speech_ts = vad_result
        print("  ✓ Silero VAD loaded on", DEVICE)
    else:
        vad_model, get_speech_ts = None, None
        print("  ⚠ Falling back to energy-based splitting")

    # Load dataset without audio decoding (torchcodec workaround)
    print("\n[2/4] Loading Na0s/Primock_med from HuggingFace...")
    raw = load_dataset("Na0s/Primock_med")
    # Disable auto audio decoding — we decode manually with soundfile
    for split in raw:
        raw[split] = raw[split].cast_column("audio", Audio(decode=False))
    print(f"  Splits: { {s: len(raw[s]) for s in raw} }")

    # Process all splits
    print("\n[3/4] Chunking audio...")
    t0 = time.time()
    all_data = {}
    all_stats = {}

    for split_name in raw:
        print(f"\n  --- {split_name} ({len(raw[split_name])} samples) ---")
        data, stats = process_dataset(split_name, raw[split_name], vad_model, get_speech_ts)
        all_data[split_name] = data
        all_stats[split_name] = stats

    elapsed = time.time() - t0
    print(f"\n  Total processing time: {elapsed:.1f}s")

    # Build HF DatasetDict
    print("\n[4/4] Building dataset and saving...")
    ds_dict = {}
    for split_name, data in all_data.items():
        ds_split = Dataset.from_dict(data)
        ds_split = ds_split.cast_column("audio", Audio(sampling_rate=TARGET_SR))
        ds_dict[split_name] = ds_split

    chunked_ds = DatasetDict(ds_dict)

    # Save locally
    local_path = Path(args.local_dir)
    local_path.mkdir(parents=True, exist_ok=True)
    chunked_ds.save_to_disk(str(local_path))
    print(f"  ✓ Saved locally to {local_path}")

    # Push to hub
    if args.push_to_hub:
        print(f"  Pushing to {args.hub_repo}...")
        chunked_ds.push_to_hub(args.hub_repo, private=True)
        print(f"  ✓ Pushed to hub: {args.hub_repo}")

    # Report
    print("\n" + "=" * 70)
    print("REPORT")
    print("=" * 70)
    for split_name, stats in all_stats.items():
        durations = np.array(stats["durations"])
        print(f"\n  {split_name}:")
        print(f"    Original samples:  {stats['original']}")
        print(f"    Chunked samples:   {stats['chunked']}")
        print(f"    Kept as-is (≤30s): {stats['kept_as_is']}")
        print(f"    Expansion factor:  {stats['chunked'] / max(stats['original'], 1):.2f}x")
        if len(durations) > 0:
            print(f"    Duration stats:")
            print(f"      Min:    {durations.min():.2f}s")
            print(f"      Max:    {durations.max():.2f}s")
            print(f"      Mean:   {durations.mean():.2f}s")
            print(f"      Median: {np.median(durations):.2f}s")
            print(f"      Total:  {durations.sum() / 3600:.2f} hours")

    total_orig = sum(s["original"] for s in all_stats.values())
    total_chunked = sum(s["chunked"] for s in all_stats.values())
    all_durations = np.concatenate([np.array(s["durations"]) for s in all_stats.values()])
    print(f"\n  TOTAL:")
    print(f"    {total_orig} → {total_chunked} samples ({total_chunked / max(total_orig, 1):.2f}x)")
    print(f"    Total duration: {all_durations.sum() / 3600:.2f} hours")
    print(f"    All chunks ≤ {MAX_CHUNK_SEC}s: {(all_durations <= MAX_CHUNK_SEC + 0.1).all()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
