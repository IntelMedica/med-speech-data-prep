#!/usr/bin/env python3
"""
clean_terms_v3.py — Medical term cleaning pipeline for RN Scribe ASR training.

Reads all prep/datasets/terms/<source>/terms.jsonl files, applies 12 cleaning
rules to remove garbage terms (chemical formulas, NCI experimental codes,
molecular biology terms, HCPCS abbreviation soup, etc.), and writes cleaned
output alongside the originals.

Output per source:
  terms_clean.jsonl   — cleaned terms
  terms_removed.jsonl — removed terms (with removal reason)
Output global:
  prep/datasets/cleaning_report.json — per-source stats, per-rule counts, examples
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TRAINING_ROOT = Path(__file__).resolve().parent.parent
TERMS_DIR = TRAINING_ROOT / "prep" / "datasets" / "terms"
REPORT_PATH = TRAINING_ROOT / "prep" / "datasets" / "cleaning_report.json"

# ---------------------------------------------------------------------------
# Rule helpers
# ---------------------------------------------------------------------------

def _paren_depth(text: str) -> int:
    """Return max nested parentheses depth in *text*."""
    depth = max_depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth -= 1
    return max_depth


# Pre-compiled patterns
_IUPAC_YL = re.compile(r"-yl\)", re.IGNORECASE)
_IUPAC_3Z = re.compile(r"\(\d+[a-z]\)-", re.IGNORECASE)
_BORONIC = re.compile(r"boronic acid", re.IGNORECASE)
_STARTS_DOUBLE_PAREN = re.compile(r"^\(\(|^\[\(")
_IUPAC_COMPLEX = re.compile(r".*-.*-.*-.*")  # 3+ hyphens check done inline

_NCI_CODE = re.compile(r"^[a-z]{2,5}-?\d{3,6}$", re.IGNORECASE)

_MOLBIO_BLOCKLIST = [
    "gene mutation", "gene fusion", "lentiviral", "transduced", "plasmid",
    "retroviral", "transfection", "recombinant vector",
    "antisense oligonucleotide", "sirna", "shrna", "crispr",
    "car-t cell", "chimeric antigen", "p.glu", "p.n771", "c.34g>",
    "coding rna", "mrna vaccine construct",
]

_DAILYMED_STARTS = ["warning:", "see full prescribing", "as follows:"]
_DAILYMED_SECTION_REF = re.compile(r"\(\d+\.\d+\)")

_MESH_NON_MEDICAL_TREES = {"L", "K"}
_MESH_BLOCKLIST = [
    "phytoremediation", "computer vision", "deep learning",
    "machine learning", "data mining", "remote sensing",
]

_PRODUCT_CODE_8DIGIT = re.compile(r"\d{8}")
_PRODUCT_CODE_ALPHA = re.compile(r"^[A-Z0-9]{1,10}$")
# Catch short alphanumeric codes like "1-7F9", "2X-121" (≤6 chars, alphanum+hyphens only)
_PRODUCT_CODE_SHORT_ALPHAHYPHEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-]{0,5}$")
# Pattern: digits then letter(s) then optional hyphen then digits, e.g. "2X-121"
_PRODUCT_CODE_DIGIT_ALPHA = re.compile(r"^\d+[A-Z]-?\d+$", re.IGNORECASE)

_VET_TERMS = ["veterinary", "equine", "canine", "feline", "porcine", "ovine"]
_VET_BOVINE_KEEP = re.compile(r"bovine\s+heart\s+valve", re.IGNORECASE)
_VET_HUMAN_DRUG_ALLOWLIST = [
    "heparin", "thrombin", "digoxin", "encephalitis", "methergine", "defencath",
]

_LOINC_SURVEY = ["panel", "survey", "questionnaire", "document"]
_LOINC_SURVEY_REQUIRED = [
    "survey", "questionnaire", "r-outcomes", "pnds", "cms assessment",
    "assessment tool", "screening tool",
]

_TNM_VERSION = re.compile(r"tnm finding v\d|ajcc v\d", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Per-rule functions.  Each returns (remove: bool, rule_name: str | None).
# ---------------------------------------------------------------------------

_COVID_VACCINE_EXEMPT = re.compile(
    r"sars-cov|covid|coronavirus|bnt162", re.IGNORECASE
)


def rule_01_chemical(term: str, entry: dict) -> tuple[bool, str | None]:
    """Chemical formulas (IUPAC) — exempt COVID/SARS-CoV vaccine terms."""
    # COVID vaccine terms often trigger chemical-formula heuristics (CoV-2, BNT162b2)
    if _COVID_VACCINE_EXEMPT.search(term):
        return False, None
    t = term.lower()
    # Nested parens depth ≥ 3
    if _paren_depth(term) >= 3:
        return True, "chemical_formula"
    # Patterns: -yl), (3z)-, boronic acid, starts (( or [(
    if _IUPAC_YL.search(term):
        return True, "chemical_formula"
    if _IUPAC_3Z.search(term):
        return True, "chemical_formula"
    if _BORONIC.search(term):
        return True, "chemical_formula"
    if _STARTS_DOUBLE_PAREN.match(term):
        return True, "chemical_formula"
    # IUPAC: 3+ hyphens AND digits AND parentheses
    if term.count("-") >= 3 and re.search(r"\d", term) and ("(" in term or ")" in term):
        return True, "chemical_formula"
    return False, None


def rule_02_nci_code(term: str, entry: dict, rxnorm_whitelist: set) -> tuple[bool, str | None]:
    """NCI experimental drug codes — but spare real RxNorm drugs."""
    if _NCI_CODE.match(term):
        if term.lower() in rxnorm_whitelist:
            return False, None
        return True, "nci_experimental_code"
    return False, None


def rule_03_molbio(term: str, entry: dict) -> tuple[bool, str | None]:
    """Molecular biology blocklist."""
    t = term.lower()
    for phrase in _MOLBIO_BLOCKLIST:
        if phrase in t:
            return True, "molecular_biology"
    return False, None


def rule_04_hcpcs_abbrev(term: str, entry: dict, source: str) -> tuple[bool, str | None]:
    """HCPCS abbreviation density — only for hcpcs source."""
    if source != "hcpcs":
        return False, None
    words = term.split()
    if len(words) < 3:
        return False, None
    short_words = sum(1 for w in words if len(w) <= 4)
    if short_words / len(words) >= 0.6:
        return True, "hcpcs_abbreviation_density"
    return False, None


def rule_05_dailymed(term: str, entry: dict, source: str) -> tuple[bool, str | None]:
    """DailyMed fragments."""
    if source != "dailymed":
        return False, None
    t = term.lower().strip()
    for prefix in _DAILYMED_STARTS:
        if t.startswith(prefix):
            return True, "dailymed_fragment"
    if _DAILYMED_SECTION_REF.search(term):
        return True, "dailymed_fragment"
    stripped = term.strip()
    # Only remove DailyMed terms that are genuinely garbage short strings:
    #   - Under 5 chars, OR
    #   - Leading/trailing punctuation, OR
    #   - Pure number or code
    if len(stripped) < 5:
        return True, "dailymed_too_short"
    if stripped[0] in ".,;:-–—()[]{}!?" or stripped[-1] in ".,;:-–—()[]{}!?":
        return True, "dailymed_too_short"
    if stripped.replace("-", "").replace(".", "").isdigit():
        return True, "dailymed_too_short"
    return False, None


def rule_06_mesh_nonmedical(term: str, entry: dict, source: str) -> tuple[bool, str | None]:
    """MeSH non-medical (info science L, humanities K trees + blocklist)."""
    if source != "mesh":
        return False, None
    tree_nums = entry.get("metadata", {}).get("tree_numbers", [])
    for tn in tree_nums:
        if tn and tn[0] in _MESH_NON_MEDICAL_TREES:
            return True, "mesh_non_medical_tree"
    t = term.lower()
    for phrase in _MESH_BLOCKLIST:
        if phrase in t:
            return True, "mesh_non_medical_blocklist"
    return False, None


def rule_07_product_code(term: str, entry: dict) -> tuple[bool, str | None]:
    """Product codes: 8-digit sequences, purely alphanumeric short codes,
    and short alphanum-hyphen codes like '1-7F9', '2X-121'."""
    if _PRODUCT_CODE_8DIGIT.search(term):
        return True, "product_code"
    stripped = term.strip()
    if (_PRODUCT_CODE_ALPHA.match(stripped)
            and len(stripped) <= 10
            and re.search(r"\d", stripped)
            and " " not in stripped):
        return True, "product_code"
    # Catch digit-alpha-hyphen codes ≤6 chars (e.g., "1-7F9", "2X-121")
    if _PRODUCT_CODE_DIGIT_ALPHA.match(stripped):
        return True, "product_code"
    # Catch very short alphanum+hyphen strings that have at least one digit
    if (_PRODUCT_CODE_SHORT_ALPHAHYPHEN.match(stripped)
            and len(stripped) <= 6
            and re.search(r"\d", stripped)
            and " " not in stripped):
        return True, "product_code"
    return False, None


def rule_08_too_short(term: str, entry: dict) -> tuple[bool, str | None]:
    """Too short/empty: < 3 chars or pure numbers."""
    stripped = term.strip()
    if len(stripped) < 3:
        return True, "too_short"
    if stripped.isdigit():
        return True, "pure_number"
    return False, None


def rule_09_veterinary(term: str, entry: dict, source: str) -> tuple[bool, str | None]:
    """Veterinary terms — exempt animal-derived human drugs.

    Skip the vet filter when:
      - Source is rxnorm (these are real human drugs)
      - Term contains a brand-name bracket (e.g. [Methergine], [DigiFab])
      - Term matches any word in the human-drug allowlist
    """
    t = term.lower()

    # --- Check if ANY vet keyword is present at all (fast bail-out) ---
    has_vet_keyword = False
    for vet in _VET_TERMS:
        if vet in t:
            has_vet_keyword = True
            break
    if "bovine" in t:
        has_vet_keyword = True
    if not has_vet_keyword:
        return False, None

    # --- Exemptions: keep avian influenza ---
    if "avian influenza" in t:
        return False, None

    # --- Exemptions: RxNorm source = human drug ---
    if source == "rxnorm":
        return False, None

    # --- Exemptions: brand name in brackets → human drug ---
    if re.search(r"\[.+\]", term):
        return False, None

    # --- Exemptions: human-drug allowlist ---
    for allowed in _VET_HUMAN_DRUG_ALLOWLIST:
        if allowed in t:
            return False, None

    # --- Still here → apply vet filter ---
    if "bovine" in t:
        if _VET_BOVINE_KEEP.search(term):
            return False, None
        return True, "veterinary"
    return True, "veterinary"


def rule_10_loinc_survey(term: str, entry: dict, source: str) -> tuple[bool, str | None]:
    """LOINC survey instruments — keep clinical lab panels.

    Only remove if the term contains a survey-type keyword (survey,
    questionnaire, R-Outcomes, PNDS, CMS Assessment, assessment tool,
    screening tool).  "panel" alone is NOT enough — Electrolytes panel,
    Basic metabolic panel, Drug toxicology panel are legitimate.
    """
    if source != "loinc":
        return False, None
    t = term.lower()
    for kw in _LOINC_SURVEY_REQUIRED:
        if kw in t:
            return True, "loinc_survey_instrument"
    return False, None


def rule_12_tnm_version(term: str, entry: dict) -> tuple[bool, str | None]:
    """TNM version references (research metadata, not spoken)."""
    if _TNM_VERSION.search(term):
        return True, "tnm_version_reference"
    return False, None


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_rxnorm_whitelist() -> set[str]:
    """Load all RxNorm terms (lowered) to use as drug name whitelist."""
    rxnorm_path = TERMS_DIR / "rxnorm" / "terms.jsonl"
    whitelist = set()
    if not rxnorm_path.exists():
        print("  [WARN] RxNorm terms.jsonl not found — rule 2 whitelist empty")
        return whitelist
    with open(rxnorm_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            whitelist.add(entry["term"].lower().strip())
    print(f"  Loaded RxNorm whitelist: {len(whitelist):,} terms")
    return whitelist


def process_source(
    source_dir: Path,
    source_name: str,
    rxnorm_whitelist: set[str],
) -> dict:
    """Clean one source. Returns stats dict."""
    input_path = source_dir / "terms.jsonl"
    clean_path = source_dir / "terms_clean.jsonl"
    removed_path = source_dir / "terms_removed.jsonl"

    if not input_path.exists():
        return {"source": source_name, "skipped": True, "reason": "no terms.jsonl"}

    # Read all entries
    entries = []
    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))

    original_count = len(entries)
    clean = []
    removed = []
    rule_counts: dict[str, int] = defaultdict(int)
    rule_examples: dict[str, list[str]] = defaultdict(list)
    seen_lower: set[str] = set()

    for entry in entries:
        term = entry.get("term", "").strip()
        if not term:
            rule_counts["empty"] += 1
            removed.append({**entry, "_removal_rule": "empty"})
            continue

        # --- Rule 11: dedup (checked first so subsequent rules get unique terms) ---
        term_key = term.lower().strip()

        # Apply rules in order 1-10, 12.  Stop at first hit.
        removal_rule = None

        # Rule 8 — too short / pure number (fast, eliminates noise early)
        hit, rule = rule_08_too_short(term, entry)
        if hit:
            removal_rule = rule

        # Rule 1 — chemical formulas
        if not removal_rule:
            hit, rule = rule_01_chemical(term, entry)
            if hit:
                removal_rule = rule

        # Rule 2 — NCI experimental codes
        if not removal_rule:
            hit, rule = rule_02_nci_code(term, entry, rxnorm_whitelist)
            if hit:
                removal_rule = rule

        # Rule 3 — molecular biology
        if not removal_rule:
            hit, rule = rule_03_molbio(term, entry)
            if hit:
                removal_rule = rule

        # Rule 4 — HCPCS abbreviation density
        if not removal_rule:
            hit, rule = rule_04_hcpcs_abbrev(term, entry, source_name)
            if hit:
                removal_rule = rule

        # Rule 5 — DailyMed fragments
        if not removal_rule:
            hit, rule = rule_05_dailymed(term, entry, source_name)
            if hit:
                removal_rule = rule

        # Rule 6 — MeSH non-medical
        if not removal_rule:
            hit, rule = rule_06_mesh_nonmedical(term, entry, source_name)
            if hit:
                removal_rule = rule

        # Rule 7 — product codes
        if not removal_rule:
            hit, rule = rule_07_product_code(term, entry)
            if hit:
                removal_rule = rule

        # Rule 9 — veterinary
        if not removal_rule:
            hit, rule = rule_09_veterinary(term, entry, source_name)
            if hit:
                removal_rule = rule

        # Rule 10 — LOINC survey instruments
        if not removal_rule:
            hit, rule = rule_10_loinc_survey(term, entry, source_name)
            if hit:
                removal_rule = rule

        # Rule 12 — TNM version references
        if not removal_rule:
            hit, rule = rule_12_tnm_version(term, entry)
            if hit:
                removal_rule = rule

        if removal_rule:
            rule_counts[removal_rule] += 1
            if len(rule_examples[removal_rule]) < 5:
                rule_examples[removal_rule].append(term)
            removed.append({**entry, "_removal_rule": removal_rule})
            continue

        # Rule 11 — dedup (after all other rules, so dupes of clean terms are caught)
        if term_key in seen_lower:
            rule_counts["dedup"] += 1
            if len(rule_examples["dedup"]) < 5:
                rule_examples["dedup"].append(term)
            removed.append({**entry, "_removal_rule": "dedup"})
            continue
        seen_lower.add(term_key)

        clean.append(entry)

    # Write outputs
    with open(clean_path, "w") as f:
        for entry in clean:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(removed_path, "w") as f:
        for entry in removed:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    removed_count = original_count - len(clean)
    pct = (removed_count / original_count * 100) if original_count else 0

    stats = {
        "source": source_name,
        "original": original_count,
        "clean": len(clean),
        "removed": removed_count,
        "removed_pct": round(pct, 1),
        "rule_counts": dict(rule_counts),
        "rule_examples": {k: v for k, v in rule_examples.items()},
    }

    print(
        f"  {source_name:20s}  "
        f"orig={original_count:>7,}  "
        f"removed={removed_count:>7,} ({pct:5.1f}%)  "
        f"clean={len(clean):>7,}"
    )

    return stats


def main():
    print("=" * 70)
    print("RN Scribe Term Cleaning Pipeline v3")
    print("=" * 70)

    # Discover sources
    source_dirs = sorted(
        d for d in TERMS_DIR.iterdir()
        if d.is_dir() and (d / "terms.jsonl").exists()
    )
    print(f"\nFound {len(source_dirs)} sources with terms.jsonl\n")

    # Build RxNorm whitelist for rule 2
    print("Loading RxNorm drug whitelist...")
    rxnorm_whitelist = load_rxnorm_whitelist()
    print()

    # Process each source
    print(f"{'Source':20s}  {'Original':>10s}  {'Removed':>16s}  {'Clean':>10s}")
    print("-" * 70)

    all_stats = []
    total_orig = 0
    total_clean = 0
    total_removed = 0

    for source_dir in source_dirs:
        source_name = source_dir.name
        stats = process_source(source_dir, source_name, rxnorm_whitelist)
        all_stats.append(stats)
        if not stats.get("skipped"):
            total_orig += stats["original"]
            total_clean += stats["clean"]
            total_removed += stats["removed"]

    print("-" * 70)
    total_pct = (total_removed / total_orig * 100) if total_orig else 0
    print(
        f"  {'TOTAL':20s}  "
        f"orig={total_orig:>7,}  "
        f"removed={total_removed:>7,} ({total_pct:5.1f}%)  "
        f"clean={total_clean:>7,}"
    )

    # Aggregate rule counts across all sources
    global_rule_counts: dict[str, int] = defaultdict(int)
    global_rule_examples: dict[str, list[str]] = defaultdict(list)
    for stats in all_stats:
        if stats.get("skipped"):
            continue
        for rule, count in stats.get("rule_counts", {}).items():
            global_rule_counts[rule] += count
        for rule, examples in stats.get("rule_examples", {}).items():
            existing = global_rule_examples[rule]
            for ex in examples:
                if len(existing) < 5 and ex not in existing:
                    existing.append(ex)

    # Print per-rule summary
    print("\n\nPer-rule removal summary:")
    print(f"  {'Rule':<35s} {'Count':>8s}")
    print("  " + "-" * 45)
    for rule, count in sorted(global_rule_counts.items(), key=lambda x: -x[1]):
        print(f"  {rule:<35s} {count:>8,}")

    # Write report
    report = {
        "total_original": total_orig,
        "total_clean": total_clean,
        "total_removed": total_removed,
        "total_removed_pct": round(total_pct, 1),
        "global_rule_counts": dict(global_rule_counts),
        "global_rule_examples": dict(global_rule_examples),
        "per_source": all_stats,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport written to: {REPORT_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
