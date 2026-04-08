#!/usr/bin/env python3
"""
Step 5: Synthesize audio from audience-split sentences using Kokoro TTS on GPU.

GPU-accelerated synthesis with:
  - Kokoro-82M loaded on CUDA (4GB VRAM cap — HARD LIMIT)
  - Resumable (skips already-generated files)
  - Multi-accent: American, British, Indian English (19 voices)
  - Output: 16kHz WAV (Whisper training format)
  - Audience splits: nursing, physician, general

Output: training/prep/datasets/audio-{split}/*.wav
        training/prep/datasets/manifest-{split}.jsonl

Usage:
  # Nursing split (40K sentences)
  python3 training/scripts/synthesize_audio_v3.py --split nursing

  # Physician split
  python3 training/scripts/synthesize_audio_v3.py --split physician

  # General split
  python3 training/scripts/synthesize_audio_v3.py --split general

  # Test run — 100 samples
  python3 training/scripts/synthesize_audio_v3.py --split nursing --max 100

  # Resume from where we left off
  python3 training/scripts/synthesize_audio_v3.py --split nursing --resume
"""
import json, argparse, sys, time, os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--split", required=True, choices=["nursing", "physician", "general"],
                    help="Audience split to synthesize")
parser.add_argument("--max", type=int, default=0, help="Max samples (0=all)")
parser.add_argument("--offset", type=int, default=0, help="Start from sentence N")
parser.add_argument("--chunk", type=int, default=500, help="Samples per checkpoint")
parser.add_argument("--speed", type=float, default=0.94, help="Base speech speed")
parser.add_argument("--accents", default="all", help="all | us | br | in")
parser.add_argument("--resume", action="store_true", help="Auto-resume from manifest")
parser.add_argument("--sample-rate", type=int, default=16000, help="Output sample rate (default 16000)")
args = parser.parse_args()

# ── GPU setup (4GB VRAM cap — HARD LIMIT) ───────────────────────────────────
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA not available. This script requires GPU. NO CPU fallback.")
    sys.exit(1)

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU: {gpu_name} ({vram_total:.1f}GB VRAM)")

# 4GB VRAM cap — HARD LIMIT (Kokoro uses ~1.5GB)
torch.cuda.set_per_process_memory_fraction(min(4.0 / vram_total, 0.95))
print(f"VRAM cap: {min(4.0, vram_total * 0.95):.1f}GB")

# ── Paths (split-aware) ────────────────────────────────────────────────────
from pathlib import Path

REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
SENTENCES_FILE = REPO / f"training/prep/datasets/sentences-{args.split}.jsonl"
MANIFEST_FILE = REPO / f"training/prep/datasets/manifest-{args.split}.jsonl"
AUDIO_DIR = REPO / f"training/prep/datasets/audio-{args.split}"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

if not SENTENCES_FILE.exists():
    print(f"ERROR: {SENTENCES_FILE} not found. Run the sentence generation pipeline first.")
    sys.exit(1)

# ── Load sentences ──────────────────────────────────────────────────────────
print(f"Loading {args.split} sentences...")
sentences = []
with open(SENTENCES_FILE) as f:
    for line in f:
        sentences.append(json.loads(line.strip()))

print(f"Loaded {len(sentences):,} sentences")

# ── Kokoro TTS on GPU ──────────────────────────────────────────────────────
print("\nLoading Kokoro TTS on GPU...")
try:
    from kokoro import KPipeline
    print("Kokoro loaded")
except ImportError:
    print("ERROR: pip install kokoro soundfile")
    sys.exit(1)

import soundfile as sf

# Prefer scipy (100x faster than librosa for resampling)
try:
    from scipy.signal import resample_poly
    from math import gcd
    HAS_SCIPY = True
    print("Using scipy for resampling (fast)")
except ImportError:
    HAS_SCIPY = False
    try:
        import librosa
        HAS_LIBROSA = True
        print("Using librosa for resampling (slower)")
    except ImportError:
        HAS_LIBROSA = False
        print("WARNING: No resampling library available.")

# Kokoro native sample rate
KOKORO_SR = 24000
TARGET_SR = args.sample_rate

def resample_audio(audio_np, orig_sr, target_sr):
    """Resample numpy audio array from orig_sr to target_sr."""
    if orig_sr == target_sr:
        return audio_np
    if HAS_SCIPY:
        # scipy is ~100x faster than librosa for this operation
        g = gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        return resample_poly(audio_np, up, down).astype(np.float32)
    elif HAS_LIBROSA:
        return librosa.resample(audio_np, orig_sr=orig_sr, target_sr=target_sr)
    else:
        # Fallback: simple decimation (24000->16000 = keep 2 of every 3)
        ratio = target_sr / orig_sr
        indices = np.arange(0, len(audio_np), orig_sr / target_sr).astype(int)
        indices = indices[indices < len(audio_np)]
        return audio_np[indices].astype(np.float32)

# ── Voice config ────────────────────────────────────────────────────────────
ALL_VOICES = [
    # American English (12 voices)
    ("af_sarah", "a", "en-us", +0.00),
    ("af_nova", "a", "en-us", +0.02),
    ("af_sky", "a", "en-us", -0.01),
    ("af_bella", "a", "en-us", +0.01),
    ("af_jessica", "a", "en-us", +0.00),
    ("af_nicole", "a", "en-us", -0.01),
    ("am_adam", "a", "en-us", -0.02),
    ("am_echo", "a", "en-us", +0.00),
    ("am_eric", "a", "en-us", +0.01),
    ("am_liam", "a", "en-us", -0.01),
    ("am_michael", "a", "en-us", +0.00),
    ("am_onyx", "a", "en-us", -0.02),
    # British English (5 voices)
    ("bf_emma", "b", "en-gb", +0.00),
    ("bf_isabella", "b", "en-gb", +0.01),
    ("bm_george", "b", "en-gb", -0.02),
    ("bm_lewis", "b", "en-gb", +0.00),
    ("bm_daniel", "b", "en-gb", -0.01),
    # Indian English (2 voices)
    ("hf_alpha", "h", "en-in", -0.03),
    ("hm_omega", "h", "en-in", -0.03),
]

ACCENT_FILTER = {
    "us": ["en-us"], "br": ["en-gb"], "in": ["en-in"],
    "all": ["en-us", "en-gb", "en-in"]
}
active_accents = ACCENT_FILTER.get(args.accents, ["en-us", "en-gb", "en-in"])
VOICE_CYCLE = [(v, lc, ac, spd) for v, lc, ac, spd in ALL_VOICES if ac in active_accents]
print(f"Accents: {args.accents} -> {len(VOICE_CYCLE)} voices")

# Cache one pipeline per lang_code
_pipelines = {}
def get_pipeline(lang_code):
    if lang_code not in _pipelines:
        _pipelines[lang_code] = KPipeline(lang_code=lang_code)
    return _pipelines[lang_code]

# ── Resume support ──────────────────────────────────────────────────────────
done_files = set()
manifest_entries = []
if args.resume and MANIFEST_FILE.exists():
    with open(MANIFEST_FILE) as f:
        for line in f:
            entry = json.loads(line.strip())
            fname = Path(entry["audio_path"]).name
            if (AUDIO_DIR / fname).exists():
                manifest_entries.append(entry)
                done_files.add(fname)
    print(f"Resume: {len(done_files):,} files already done")

# ── Determine batch ─────────────────────────────────────────────────────────
start = args.offset
end = len(sentences) if args.max == 0 else min(args.offset + args.max, len(sentences))
batch = sentences[start:end]
total_requested = len(batch)
print(f"Will generate {total_requested:,} samples (index {start} to {end})")

# ── Synthesis loop ──────────────────────────────────────────────────────────
generated = 0
failed = 0
skipped = 0
run_start = time.time()

for chunk_start in range(0, len(batch), args.chunk):
    chunk_items = batch[chunk_start:chunk_start + args.chunk]
    chunk_t0 = time.time()
    chunk_gen = 0

    for i, item in enumerate(chunk_items):
        global_idx = start + chunk_start + i
        wav_name = f"{args.split}_{global_idx:06d}.wav"
        out_path = AUDIO_DIR / wav_name

        if wav_name in done_files:
            skipped += 1
            continue

        text = item["text"]
        voice_id, lang_code, accent, spd_delta = VOICE_CYCLE[global_idx % len(VOICE_CYCLE)]
        speed = max(0.80, min(1.10, args.speed + spd_delta))

        try:
            pipeline = get_pipeline(lang_code)
            # Kokoro generates audio chunks
            chunks = []
            for _, _, audio_chunk in pipeline(text, voice=voice_id, speed=speed):
                if hasattr(audio_chunk, 'numpy'):
                    chunks.append(audio_chunk.numpy())
                elif isinstance(audio_chunk, np.ndarray):
                    chunks.append(audio_chunk)
                else:
                    chunks.append(np.array(audio_chunk, dtype=np.float32))

            if not chunks:
                failed += 1
                continue

            samples = np.concatenate(chunks)

            # Resample from 24kHz to target (16kHz)
            if TARGET_SR != KOKORO_SR:
                samples = resample_audio(samples, KOKORO_SR, TARGET_SR)

            sf.write(str(out_path), samples, TARGET_SR)

            duration = len(samples) / TARGET_SR
            manifest_entries.append({
                "audio_path": f"audio-{args.split}/{wav_name}",
                "text": text,
                "speaker_id": voice_id,
                "category": item.get("category", "unknown"),
                "source_api": item.get("source_api", "unknown"),
                "term": item.get("term", ""),
                "audience": item.get("audience", args.split),
                "accent": accent,
                "duration": round(duration, 2),
            })
            generated += 1
            chunk_gen += 1
            done_files.add(wav_name)

        except Exception as e:
            failed += 1
            if failed <= 10:
                print(f"  FAIL [{global_idx}]: {e!r} -- '{text[:60]}'")

    # ── Checkpoint manifest ─────────────────────────────────────────────
    with open(MANIFEST_FILE, "w") as f:
        for entry in manifest_entries:
            f.write(json.dumps(entry) + "\n")

    # ── Progress ────────────────────────────────────────────────────────
    elapsed = time.time() - run_start
    chunk_dur = time.time() - chunk_t0
    rate_ps = generated / elapsed if elapsed > 0 else 0
    remaining = total_requested - generated - skipped
    eta_min = remaining / rate_ps / 60 if rate_ps > 0 else 0
    vram_used = torch.cuda.memory_allocated() / 1e9

    print(f"  Chunk {chunk_start//args.chunk + 1:4d} | +{chunk_gen:4d} | "
          f"Total: {len(manifest_entries):>7,} | "
          f"Rate: {rate_ps:.1f}/s | "
          f"ETA: {eta_min:.0f}min | "
          f"VRAM: {vram_used:.1f}GB | "
          f"Failed: {failed}")

# ── Summary ─────────────────────────────────────────────────────────────────
elapsed = time.time() - run_start
total_dur = sum(e["duration"] for e in manifest_entries)

# Accent breakdown
accent_counts = {}
for e in manifest_entries:
    ac = e.get("accent", "?")
    accent_counts[ac] = accent_counts.get(ac, 0) + 1

# Category breakdown
cat_counts = {}
for e in manifest_entries:
    cat = e.get("category", "?")
    cat_counts[cat] = cat_counts.get(cat, 0) + 1

print(f"\n{'='*60}")
print(f"SYNTHESIS COMPLETE [{args.split.upper()}] in {elapsed/60:.1f} min")
print(f"{'='*60}")
print(f"  Generated this run: {generated:,}")
print(f"  Skipped (resume):   {skipped:,}")
print(f"  Failed:             {failed:,}")
print(f"  Total in manifest:  {len(manifest_entries):,}")
print(f"  Total audio:        {total_dur/3600:.2f} hours")
print(f"  Sample rate:        {TARGET_SR} Hz")
print(f"  Audio dir:          {AUDIO_DIR}")
print(f"  Manifest:           {MANIFEST_FILE}")

print(f"\n  Accent breakdown:")
for ac, cnt in sorted(accent_counts.items()):
    print(f"    {ac}: {cnt:,}")

print(f"\n  Category breakdown (top 15):")
for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1])[:15]:
    print(f"    {cat:30s}: {cnt:>8,}")

print(f"\nNext splits: physician, general (launch sequentially)")
