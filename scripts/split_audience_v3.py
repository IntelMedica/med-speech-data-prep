#!/usr/bin/env python3
"""
Phase 4: Split merged sentences into 3 audience-specific files.

Reads:
  - prep/datasets/sentences-v3-merged.jsonl

Writes:
  - prep/datasets/sentences-nursing.jsonl
  - prep/datasets/sentences-physician.jsonl
  - prep/datasets/sentences-general.jsonl
  - prep/datasets/split_report.json

Logic:
  1. Route each sentence by its `audience` field (tagged in Phase 2 and 3)
  2. Multi-label support: if a category appears in multiple audience sets,
     write to all matching files (currently mutually exclusive, but future-proof)
  3. Keyword-based secondary labels for edge cases
  4. Generate detailed split report

Run:  python3 training/scripts/split_audience_v3.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
TRAINING_ROOT = Path(__file__).resolve().parent.parent
PREP = TRAINING_ROOT / "prep" / "datasets"

INPUT = PREP / "sentences-v3-merged.jsonl"
OUT_NURSING = PREP / "sentences-nursing.jsonl"
OUT_PHYSICIAN = PREP / "sentences-physician.jsonl"
OUT_GENERAL = PREP / "sentences-general.jsonl"
REPORT = PREP / "split_report.json"


# ══════════════════════════════════════════════════════════════════════════════
# AUDIENCE MAPPING (same as merge_v2_into_v3.py -- kept in sync)
# ══════════════════════════════════════════════════════════════════════════════

NURSING_CATS = {
    "sbar", "sbar_handoff", "nursing_assessment", "med_admin",
    "medication_admin", "wound_care", "vitals", "vitals_assessment_combo",
    "vital_sign", "pain", "intake_output", "safety", "triage",
    "assessment", "drug_side_effect_combo",
}

PHYSICIAN_CATS = {
    "soap_assessment", "hpi", "ros", "physical_exam", "surgical",
    "radiology", "specialist", "discharge", "consult", "progress_note",
    "emergency", "condition_drug", "drug_discharge", "boxed_warning",
    "contraindication", "indication",
}


def get_audiences_for_sentence(sentence: dict) -> set[str]:
    """
    Determine all audiences a sentence belongs to.

    Primary: use the `audience` field (set in Phase 2/3).
    Multi-label: also check if category appears in multiple sets.
    Secondary: keyword-based edge case labels.

    Returns a set of audience strings, always at least one element.
    """
    audiences = set()
    category = sentence.get("category", "").lower().strip()
    text = sentence.get("text", "")
    text_lower = text.lower()

    # ── Primary: category-based mapping ──────────────────────────────────────
    if category in NURSING_CATS:
        audiences.add("nursing")
    if category in PHYSICIAN_CATS:
        audiences.add("physician")

    # If category didn't match either set, use the pre-tagged audience field
    if not audiences:
        audience_field = sentence.get("audience", "general").lower().strip()
        if audience_field == "nursing":
            audiences.add("nursing")
        elif audience_field == "physician":
            audiences.add("physician")
        else:
            audiences.add("general")

    # ── Secondary: keyword-based edge case labels ────────────────────────────
    # These ADD to existing labels (multi-label), they don't replace
    if any(kw in text_lower for kw in ["sbar", "handoff", "shift report"]):
        audiences.add("nursing")

    if any(kw in text_lower for kw in [
        "assessment and plan",
        "history of present illness",
        "review of systems",
    ]):
        audiences.add("physician")

    return audiences


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if not INPUT.exists():
        print(f"ERROR: Merged input not found: {INPUT}")
        print("  Phase 3 (merge_v2_into_v3.py) must complete first.")
        sys.exit(1)

    print("=" * 60)
    print("PHASE 4: SPLIT BY AUDIENCE")
    print("=" * 60)

    # ── Load merged sentences ────────────────────────────────────────────────
    print(f"\nLoading merged sentences from {INPUT.name}...")
    sentences = []
    with open(INPUT) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                sentences.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    print(f"  Loaded {len(sentences):,} sentences")

    # ── Route to audiences ───────────────────────────────────────────────────
    print("\nRouting sentences to audience files...")

    nursing_records = []
    physician_records = []
    general_records = []

    # Track categories and sources per audience
    nursing_cats = Counter()
    physician_cats = Counter()
    general_cats = Counter()

    nursing_sources = Counter()
    physician_sources = Counter()
    general_sources = Counter()

    # Track overlap
    overlap_counts = Counter()  # e.g., "nursing_physician" -> count
    multi_label_count = 0

    for s in sentences:
        audiences = get_audiences_for_sentence(s)
        category = s.get("category", "unknown")
        source = s.get("source_api", "unknown")

        if len(audiences) > 1:
            multi_label_count += 1
            # Track which pair overlaps
            sorted_auds = sorted(audiences)
            for i in range(len(sorted_auds)):
                for j in range(i + 1, len(sorted_auds)):
                    key = f"{sorted_auds[i]}_{sorted_auds[j]}"
                    overlap_counts[key] += 1

        if "nursing" in audiences:
            nursing_records.append(s)
            nursing_cats[category] += 1
            nursing_sources[source] += 1

        if "physician" in audiences:
            physician_records.append(s)
            physician_cats[category] += 1
            physician_sources[source] += 1

        if "general" in audiences:
            general_records.append(s)
            general_cats[category] += 1
            general_sources[source] += 1

    # ── Print stats ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"SPLIT RESULTS")
    print(f"{'=' * 60}")
    print(f"  Total merged input:   {len(sentences):>8,}")
    print(f"  Nursing:              {len(nursing_records):>8,}")
    print(f"  Physician:            {len(physician_records):>8,}")
    print(f"  General:              {len(general_records):>8,}")
    print(f"  Multi-label (2+ files): {multi_label_count:>6,}")

    if overlap_counts:
        print(f"\n  Overlap breakdown:")
        for pair, cnt in sorted(overlap_counts.items(), key=lambda x: -x[1]):
            print(f"    {pair:30s}: {cnt:>6,}")

    # ── Write output files ───────────────────────────────────────────────────
    print(f"\nWriting output files...")
    for path, records, label in [
        (OUT_NURSING, nursing_records, "nursing"),
        (OUT_PHYSICIAN, physician_records, "physician"),
        (OUT_GENERAL, general_records, "general"),
    ]:
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        print(f"  {label:15s}: {len(records):>8,} -> {path.name}")

    # ── Build report ─────────────────────────────────────────────────────────
    def top_sources(source_counter: Counter, n: int = 10) -> dict:
        return {src: cnt for src, cnt in source_counter.most_common(n)}

    report = {
        "nursing": {
            "count": len(nursing_records),
            "categories": sorted(nursing_cats.keys()),
            "top_sources": top_sources(nursing_sources),
        },
        "physician": {
            "count": len(physician_records),
            "categories": sorted(physician_cats.keys()),
            "top_sources": top_sources(physician_sources),
        },
        "general": {
            "count": len(general_records),
            "categories": sorted(general_cats.keys()),
            "top_sources": top_sources(general_sources),
        },
        "overlap": dict(overlap_counts),
        "multi_label_total": multi_label_count,
        "total_merged": len(sentences),
    }

    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report written to {REPORT.name}")

    print(f"\nDone. Audience-split files ready for TTS synthesis pipeline.")


if __name__ == "__main__":
    main()
