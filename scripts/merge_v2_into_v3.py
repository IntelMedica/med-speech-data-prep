#!/usr/bin/env python3
"""
Phase 3: Merge unique, high-quality v2 sentences into the clean v3 set.

Reads:
  - prep/datasets/sentences-v3.jsonl  (regenerated v3 output from Phase 2)
  - prep/datasets/sentences-v2.jsonl  (101K, 92% drugs)

Writes:
  - prep/datasets/sentences-v3-merged.jsonl

Logic:
  1. Load v3 sentences into a dedup set (case-insensitive)
  2. Load v2 sentences one-by-one
  3. Apply same quality filters as v3 (chemical formulas, experimental codes,
     molecular bio, too short)
  4. Skip duplicates (case-insensitive)
  5. Tag each surviving v2 sentence with an `audience` field
  6. Write merged output with consistent schema

Run:  python3 training/scripts/merge_v2_into_v3.py
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
TRAINING_ROOT = Path(__file__).resolve().parent.parent
PREP = TRAINING_ROOT / "prep" / "datasets"

V3_INPUT = PREP / "sentences-v3.jsonl"
V2_INPUT = PREP / "sentences-v2.jsonl"
OUTPUT = PREP / "sentences-v3-merged.jsonl"


# ══════════════════════════════════════════════════════════════════════════════
# AUDIENCE MAPPING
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


def classify_audience(category: str) -> str:
    """Return audience label based on category."""
    cat = category.lower().strip()
    if cat in NURSING_CATS:
        return "nursing"
    if cat in PHYSICIAN_CATS:
        return "physician"
    return "general"


# ══════════════════════════════════════════════════════════════════════════════
# QUALITY FILTERS (same rules as clean_terms_v3.py, adapted for sentences)
# ══════════════════════════════════════════════════════════════════════════════

# --- Chemical formula patterns ---
_IUPAC_YL = re.compile(r"-yl\)", re.IGNORECASE)
_IUPAC_3Z = re.compile(r"\(\d+[a-z]\)-", re.IGNORECASE)
_BORONIC = re.compile(r"boronic acid", re.IGNORECASE)
_STARTS_DOUBLE_PAREN = re.compile(r"^\(\(|^\[\(")

# --- NCI experimental drug codes ---
_NCI_CODE = re.compile(r"\b[a-z]{2,5}-?\d{3,6}\b", re.IGNORECASE)

# --- Molecular biology blocklist ---
_MOLBIO_BLOCKLIST = [
    "gene mutation", "gene fusion", "lentiviral", "transduced", "plasmid",
    "retroviral", "transfection", "recombinant vector",
    "antisense oligonucleotide", "sirna", "shrna", "crispr",
    "car-t cell", "chimeric antigen", "p.glu", "p.n771", "c.34g>",
    "coding rna", "mrna vaccine construct",
]

# --- Veterinary terms ---
_VET_TERMS = ["veterinary", "equine", "canine", "feline", "porcine", "ovine"]
_VET_BOVINE_KEEP = re.compile(r"bovine\s+heart\s+valve", re.IGNORECASE)


def _paren_depth(text: str) -> int:
    """Return max nested parentheses depth."""
    depth = max_depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth -= 1
    return max_depth


def is_chemical_formula(text: str) -> bool:
    """Check if text contains IUPAC-style chemical formula patterns."""
    if _paren_depth(text) >= 3:
        return True
    if _IUPAC_YL.search(text):
        return True
    if _IUPAC_3Z.search(text):
        return True
    if _BORONIC.search(text):
        return True
    if _STARTS_DOUBLE_PAREN.match(text):
        return True
    # 3+ hyphens AND digits AND parentheses
    if text.count("-") >= 3 and re.search(r"\d", text) and ("(" in text or ")" in text):
        return True
    return False


def is_molecular_bio(text: str) -> bool:
    """Check if text matches molecular biology blocklist."""
    t = text.lower()
    for phrase in _MOLBIO_BLOCKLIST:
        if phrase in t:
            return True
    return False


def is_veterinary(text: str) -> bool:
    """Check if text is about veterinary medicine (non-human)."""
    t = text.lower()
    if "avian influenza" in t:
        return False
    if "bovine" in t:
        return bool(not _VET_BOVINE_KEEP.search(text))
    for vet in _VET_TERMS:
        if vet in t:
            return True
    return False


def is_too_short(text: str) -> bool:
    """Sentence must be at least 15 characters (matching v3 add() threshold)."""
    return len(text.strip()) < 15


def quality_filter(text: str) -> tuple[bool, str]:
    """
    Return (pass, reason).
    pass=True means the sentence is OK to keep.
    pass=False means it should be dropped; reason explains why.
    """
    if is_too_short(text):
        return False, "too_short"
    if is_chemical_formula(text):
        return False, "chemical_formula"
    if is_molecular_bio(text):
        return False, "molecular_biology"
    if is_veterinary(text):
        return False, "veterinary"
    return True, ""


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Verify inputs exist ──────────────────────────────────────────────────
    if not V3_INPUT.exists():
        print(f"ERROR: v3 input not found: {V3_INPUT}")
        print("  Phase 2 (generate_sentences_v3.py) must complete first.")
        sys.exit(1)
    if not V2_INPUT.exists():
        print(f"ERROR: v2 input not found: {V2_INPUT}")
        sys.exit(1)

    # ── Load v3 sentences ────────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE 3: MERGE V2 INTO V3")
    print("=" * 60)

    print(f"\nLoading v3 sentences from {V3_INPUT.name}...")
    v3_sentences = []
    v3_dedup = set()
    with open(V3_INPUT) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                v3_sentences.append(obj)
                v3_dedup.add(obj["text"].lower().strip())
            except (json.JSONDecodeError, KeyError):
                continue
    print(f"  Loaded {len(v3_sentences):,} v3 sentences")
    print(f"  Dedup set: {len(v3_dedup):,} unique texts")

    # ── Tag v3 sentences with audience ───────────────────────────────────────
    print("\nTagging v3 sentences with audience field...")
    for s in v3_sentences:
        if "audience" not in s:
            s["audience"] = classify_audience(s.get("category", ""))
        # Ensure consistent schema
        if "term" not in s:
            s["term"] = ""
        if "source_api" not in s:
            s["source_api"] = s.get("source", "unknown")

    v3_audience_counts = Counter(s["audience"] for s in v3_sentences)
    print(f"  V3 audience distribution:")
    for aud, cnt in sorted(v3_audience_counts.items(), key=lambda x: -x[1]):
        print(f"    {aud:15s}: {cnt:>8,}")

    # ── Process v2 sentences ─────────────────────────────────────────────────
    print(f"\nProcessing v2 sentences from {V2_INPUT.name}...")
    v2_total = 0
    v2_kept = 0
    v2_dup = 0
    v2_filtered = Counter()  # reason -> count

    v2_added = []

    with open(V2_INPUT) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            v2_total += 1
            text = obj.get("text", "").strip()
            if not text:
                v2_filtered["empty"] += 1
                continue

            # Dedup check (case-insensitive)
            text_lower = text.lower().strip()
            if text_lower in v3_dedup:
                v2_dup += 1
                continue

            # Quality filter
            passed, reason = quality_filter(text)
            if not passed:
                v2_filtered[reason] += 1
                continue

            # Build consistent record
            category = obj.get("category", "general")
            source_api = obj.get("source_api", "")
            if not source_api:
                # Map from `source` field if source_api missing
                source_api = obj.get("source", "v2_legacy")
            term = obj.get("term", "")
            audience = classify_audience(category)

            record = {
                "text": text,
                "category": category,
                "source_api": source_api,
                "term": term if term else "",
                "audience": audience,
            }

            v2_added.append(record)
            v3_dedup.add(text_lower)  # prevent intra-v2 dups too
            v2_kept += 1

    print(f"\n  V2 results:")
    print(f"    Total v2 sentences:  {v2_total:>8,}")
    print(f"    Duplicates (in v3):  {v2_dup:>8,}")
    print(f"    Filtered out:        {sum(v2_filtered.values()):>8,}")
    if v2_filtered:
        for reason, cnt in sorted(v2_filtered.items(), key=lambda x: -x[1]):
            print(f"      {reason:25s}: {cnt:>6,}")
    print(f"    Kept (unique+clean): {v2_kept:>8,}")

    v2_audience_counts = Counter(s["audience"] for s in v2_added)
    print(f"\n  V2 kept audience distribution:")
    for aud, cnt in sorted(v2_audience_counts.items(), key=lambda x: -x[1]):
        print(f"    {aud:15s}: {cnt:>8,}")

    # ── Merge ────────────────────────────────────────────────────────────────
    merged = v3_sentences + v2_added
    print(f"\n{'=' * 60}")
    print(f"MERGE RESULTS")
    print(f"{'=' * 60}")
    print(f"  V3 sentences:       {len(v3_sentences):>8,}")
    print(f"  V2 added:           {len(v2_added):>8,}")
    print(f"  Total merged:       {len(merged):>8,}")

    # Final audience breakdown
    final_audience = Counter(s["audience"] for s in merged)
    print(f"\n  Final audience breakdown:")
    for aud, cnt in sorted(final_audience.items(), key=lambda x: -x[1]):
        pct = 100 * cnt / len(merged) if merged else 0
        print(f"    {aud:15s}: {cnt:>8,} ({pct:.1f}%)")

    # Final category breakdown (top 20)
    final_cats = Counter(s["category"] for s in merged)
    print(f"\n  Top 20 categories:")
    for cat, cnt in final_cats.most_common(20):
        print(f"    {cat:30s}: {cnt:>8,}")

    # ── Write output ─────────────────────────────────────────────────────────
    print(f"\nWriting merged output to {OUTPUT.name}...")
    with open(OUTPUT, "w") as f:
        for s in merged:
            f.write(json.dumps(s) + "\n")

    print(f"  Written {len(merged):,} sentences to {OUTPUT}")
    print(f"\nDone. Next: run scripts/split_audience_v3.py (Phase 4)")


if __name__ == "__main__":
    main()
