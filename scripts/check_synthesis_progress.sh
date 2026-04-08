#!/bin/bash
# Quick check on v2 synthesis progress
AUDIO_DIR="${AUDIO_DIR:-$(dirname "$0")/../prep/datasets/audio-v2}"
MANIFEST="${MANIFEST:-$(dirname "$0")/../prep/datasets/manifest-v2.jsonl}"
TOTAL=101475

# Count files
FILE_COUNT=$(ls "$AUDIO_DIR" 2>/dev/null | wc -l)
MANIFEST_COUNT=$(wc -l < "$MANIFEST" 2>/dev/null || echo 0)

# Calculate progress
PCT=$(python3 -c "print(f'{${FILE_COUNT}/${TOTAL}*100:.1f}')" 2>/dev/null)

# Get rate and ETA
python3 -c "
import os
d = '${AUDIO_DIR}'
files = sorted(os.listdir(d))
if len(files) > 100:
    t_first = os.path.getmtime(os.path.join(d, files[0]))
    t_last = os.path.getmtime(os.path.join(d, files[-1]))
    elapsed = t_last - t_first
    rate = len(files) / elapsed if elapsed > 0 else 0
    remaining = ${TOTAL} - len(files)
    eta_hours = remaining / rate / 3600 if rate > 0 else 0
    eta_min = remaining / rate / 60 if rate > 0 else 0
    print(f'Files: {len(files):,} / ${TOTAL:,} ({len(files)/${TOTAL}*100:.1f}%)')
    print(f'Manifest: ${MANIFEST_COUNT:,}')
    print(f'Rate: {rate:.1f} samples/sec')
    print(f'ETA: {eta_hours:.1f}h ({eta_min:.0f}min)')
    print(f'Elapsed: {elapsed/3600:.1f}h')
else:
    print(f'Files: {len(files)} (still warming up)')
" 2>/dev/null

# GPU status
echo ""
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null

# Process status
echo ""
ps aux | grep synthesize_audio_v2 | grep -v grep | awk '{print "PID:", $2, "CPU:", $3"%", "MEM:", $4"%"}'
