#!/usr/bin/env python3
"""
Fix known typos in the medical-asr-recordings dataset.

Dataset: Set MEDICAL_ASR_DIR env var or defaults to REPO_ROOT/data/medical-asr-recordings
Applies 37 known typo corrections + Unicode fixes + whitespace cleanup.
Overwrites parquet files in place.

All typo matches use word-boundary regex to avoid corrupting correct words
(e.g. "migrain" must not match inside "migraine").
"""

import os
import re
import pandas as pd
from pathlib import Path
from collections import defaultdict

DATASET_DIR = Path(
    os.environ.get("MEDICAL_ASR_DIR", Path(__file__).resolve().parent.parent / "data" / "medical-asr-recordings")
)

# ── Word-boundary replacements ────────────────────────────────────────────────
# Each entry: (compiled_regex, replacement_string, human_label)
# Using \b word boundaries to avoid substring matches.

_WORD_FIXES_RAW = {
    "throught": "throat",
    "beeing": "being",
    "alot": "a lot",
    "bacause": "because",
    "disterbance": "disturbance",
    "embarassing": "embarrassing",
    "hve": "have",
    "injuried": "injured",
    "medecine": "medicine",
    "migrain": "migraine",      # \bmigrain\b won't match "migraine" (the 'e' prevents boundary)
    "migrainee": "migraine",    # Fix corruption from previous bad run
    "phine": "phone",
    "shouder": "shoulder",
    "stength": "strength",
    "throbing": "throbbing",
    "thrombing": "throbbing",
    "releif": "relief",
    "wich": "which",
    "dwwls": "feels",
    "synosed": "cyanosed",
    "trapes": "trapezius",
    "toget": "to get",
    "abronchial": "a bronchial",
    "Estremidades": "extremities",
    "problema": "problem",
}

WORD_FIXES = []
for typo, correction in _WORD_FIXES_RAW.items():
    WORD_FIXES.append((
        re.compile(r"\b" + re.escape(typo) + r"\b", re.IGNORECASE),
        correction,
        f"{typo} -> {correction}",
    ))

# ── Phrase-level replacements (no word boundary needed, matched as phrases) ───
PHRASE_FIXES = [
    (re.compile(re.escape("It's so read.")), "It's so red.", "It's so read. -> It's so red."),
    (re.compile(re.escape("Mr hair")), "My hair", "Mr hair -> My hair"),
    (re.compile(re.escape("the would")), "the wound", "the would -> the wound"),
    (re.compile(re.escape("take care if my")), "take care of my", "take care if my -> take care of my"),
    (re.compile(re.escape("along time")), "a long time", "along time -> a long time"),
    (re.compile(re.escape("along distance")), "a long distance", "along distance -> a long distance"),
    (re.compile(re.escape("fell skull")), "feel skull", "fell skull -> feel skull"),
    (re.compile(r"\bfor dia\b"), "diarrhea", "for dia -> diarrhea"),
    (re.compile(re.escape("I m feeling")), "I'm feeling", "I m feeling -> I'm feeling"),
]

# ── Context-sensitive regex fixes ─────────────────────────────────────────────
CONTEXT_FIXES = [
    # "kee" as standalone word -> "knee" (word boundary prevents matching "keep", "keen", etc.)
    (re.compile(r"\bkee\b"), "knee", "kee -> knee"),
    # "kee/knee is swallowing" -> "knee is swelling"
    (re.compile(r"\b(kn?ee)\s+(is\s+)swallowing\b"), r"knee \2swelling",
     "kee/knee is swallowing -> knee is swelling"),
    # "feels week" -> "feels weak"
    (re.compile(r"\bfeels\s+week\b"), "feels weak", "feels week -> feels weak"),
]


def fix_sentence(text: str) -> tuple[str, list[str]]:
    """Apply all fixes to a single sentence. Returns (fixed_text, list_of_fix_names)."""
    if not isinstance(text, str):
        return text, []

    all_fixes = []

    # 1. Context-sensitive fixes FIRST
    for pattern, repl, label in CONTEXT_FIXES:
        new_text = pattern.sub(repl, text)
        if new_text != text:
            all_fixes.append(label)
            text = new_text

    # 2. Word-boundary replacements
    for pattern, repl, label in WORD_FIXES:
        new_text = pattern.sub(repl, text)
        if new_text != text:
            all_fixes.append(label)
            text = new_text

    # 3. Phrase-level replacements
    for pattern, repl, label in PHRASE_FIXES:
        new_text = pattern.sub(repl, text)
        if new_text != text:
            all_fixes.append(label)
            text = new_text

    # 4. Unicode encoding corruption: doesn√ïft -> doesn't
    if "\u221a\u00ef" in text or "\u221a\xef" in text:
        text = re.sub(r"doesn\u221a\u00efft", "doesn't", text)
        all_fixes.append("unicode corruption -> doesn't")

    # 5. Backtick apostrophes: can`t -> can't
    if "`" in text:
        text = text.replace("`", "'")
        all_fixes.append("backtick -> apostrophe")

    # 6. Embedded newlines -> space
    if "\n" in text:
        text = text.replace("\n", " ")
        all_fixes.append("embedded newline removed")

    # 7. Collapse double+ spaces
    new_text = re.sub(r"  +", " ", text)
    if new_text != text:
        all_fixes.append("double spaces collapsed")
        text = new_text

    # 8. Strip leading/trailing whitespace
    stripped = text.strip()
    if stripped != text:
        all_fixes.append("leading/trailing whitespace stripped")
        text = stripped

    return text, all_fixes


def main():
    parquet_files = sorted(DATASET_DIR.glob("*.parquet"))
    if not parquet_files:
        print(f"ERROR: No parquet files found in {DATASET_DIR}")
        return

    print(f"Found {len(parquet_files)} parquet files in {DATASET_DIR}")
    print("=" * 80)

    total_sentences = 0
    total_fixed = 0
    fix_counts = defaultdict(int)
    examples = []  # (before, after, fixes) tuples

    for pf in parquet_files:
        df = pd.read_parquet(pf)
        file_fixed = 0
        total_sentences += len(df)

        new_sentences = []
        for idx, row in df.iterrows():
            original = row["sentence"]
            fixed, fixes = fix_sentence(original)
            new_sentences.append(fixed)

            if fixes:
                file_fixed += 1
                for f in fixes:
                    fix_counts[f] += 1
                if len(examples) < 30:
                    examples.append((original, fixed, fixes))

        df["sentence"] = new_sentences
        df.to_parquet(pf, index=False)
        total_fixed += file_fixed

        split = "train" if "train" in pf.name else "test"
        print(f"  [{split}] {pf.name}: {file_fixed}/{len(df)} sentences fixed")

    print("=" * 80)
    print(f"\nSUMMARY")
    print(f"  Total sentences scanned: {total_sentences}")
    print(f"  Total sentences fixed:   {total_fixed}")
    print(f"  Parquet files updated:   {len(parquet_files)}")

    if fix_counts:
        print(f"\nFIX COUNTS (by rule):")
        for fix_name, count in sorted(fix_counts.items(), key=lambda x: -x[1]):
            print(f"  {count:4d}x  {fix_name}")

        print(f"\nBEFORE / AFTER EXAMPLES (up to 30):")
        for i, (before, after, fixes) in enumerate(examples, 1):
            print(f"\n  [{i}] Fixes: {', '.join(fixes)}")
            print(f"      BEFORE: {before!r}")
            print(f"      AFTER:  {after!r}")
    else:
        print("\n  No typos found in dataset (all sentences already clean).")


if __name__ == "__main__":
    main()
