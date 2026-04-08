#!/usr/bin/env python3
"""
Collect HCPCS Level II procedure codes and descriptions for ASR training.

Strategy:
  1. Try NLM Clinical Tables API (FHIR) — iterates through code prefixes A-V
     to get all ~7,500 HCPCS codes with descriptions.
  2. Fallback: CMS annual HCPCS file download (ZIP with pipe-delimited text).

Each HCPCS code has a short description (~28 chars) and a long description
(natural language). We collect both, preferring the long description for ASR.

Output: training/prep/datasets/terms/hcpcs/terms.jsonl
Schema: {"term": "...", "category": "...", "source": "hcpcs", "metadata": {...}}

Resume: Saves checkpoint after each prefix so interrupted runs can resume.

Run: python3 training/scripts/collect_terms_hcpcs.py
"""

import csv
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

# ── Paths ───────────────────────────────────────────────────────────────────
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
OUT_DIR = TERMS_DIR / "hcpcs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "terms.jsonl"
CHECKPOINT_FILE = OUT_DIR / ".checkpoint.json"

# ── NLM Clinical Tables FHIR API ────────────────────────────────────────
# This endpoint allows lookup of HCPCS codes without authentication.
# We'll search by prefix to iterate through all codes.
NLM_AUTOCOMPLETE = "https://clinicaltables.nlm.nih.gov/api/hcpcs/v3/search"

# HCPCS Level II code prefixes: A0000-V9999
# Each letter prefix covers a different category
HCPCS_PREFIXES = {
    "A": "Transport, Medical/Surgical Supplies, Miscellaneous",
    "B": "Enteral and Parenteral Therapy",
    "C": "Outpatient PPS (Temporary)",
    "D": "Dental Procedures",
    "E": "Durable Medical Equipment",
    "G": "Procedures/Professional Services (Temporary)",
    "H": "Alcohol and Drug Abuse Treatment",
    "J": "Drugs Administered Other Than Oral Method",
    "K": "Durable Medical Equipment (Temporary)",
    "L": "Orthotic and Prosthetic Procedures",
    "M": "Medical Services",
    "P": "Pathology and Laboratory Services",
    "Q": "Miscellaneous Services (Temporary)",
    "R": "Diagnostic Radiology Services",
    "S": "Temporary National Codes (Non-Medicare)",
    "T": "State Medicaid Agency Codes",
    "U": "Coronavirus-Related Codes",
    "V": "Vision, Hearing, Speech Services",
}


def api_get(url, retries=3, delay=1.0):
    """Fetch from URL with retries."""
    for attempt in range(retries):
        try:
            req = Request(url, headers={
                "User-Agent": "IntelMedica-Research/1.0 (medical ASR training)",
                "Accept": "application/json",
            })
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except HTTPError as e:
            if e.code == 429:
                wait = delay * (2 ** attempt)
                print(f"    Rate limited, waiting {wait:.0f}s...")
                time.sleep(wait)
            elif e.code == 404:
                return None
            elif attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                return None
        except (URLError, Exception) as e:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                return None


def fetch_raw(url, retries=3, delay=1.0):
    """Fetch raw bytes from URL."""
    for attempt in range(retries):
        try:
            req = Request(url, headers={
                "User-Agent": "IntelMedica-Research/1.0 (medical ASR training)",
            })
            with urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                return None


def load_checkpoint():
    """Load checkpoint to resume from where we left off."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"completed_prefixes": [], "method": None, "terms_count": 0}


def save_checkpoint(checkpoint):
    """Save checkpoint for resume support."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)


def clean_description(desc):
    """Clean up HCPCS description for ASR training."""
    if not desc:
        return ""
    desc = desc.strip()
    # Remove trailing codes in parens
    desc = re.sub(r'\s*\([A-Z]\d{4}\)\s*$', '', desc)
    # Lowercase for consistency with other term files
    desc = desc.lower()
    # Normalize whitespace
    desc = re.sub(r'\s+', ' ', desc).strip()
    return desc


def collect_via_nlm_api():
    """
    Collect HCPCS codes via NLM Clinical Tables autocomplete API.
    The API returns up to 500 results per query. We iterate through
    code prefixes and numeric sub-ranges to get full coverage.
    """
    print("\n  Strategy: NLM Clinical Tables API (autocomplete)")

    checkpoint = load_checkpoint()
    completed = set(checkpoint.get("completed_prefixes", []))

    all_terms = []
    seen_codes = set()

    # Load existing if resuming
    if OUT_FILE.exists() and len(completed) > 0:
        with open(OUT_FILE) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    all_terms.append(obj)
                    seen_codes.add(obj["metadata"]["code"])
                except Exception:
                    continue
        print(f"  Loaded {len(all_terms):,} existing terms from previous run")

    prefixes_todo = [p for p in HCPCS_PREFIXES if p not in completed]
    print(f"  {len(HCPCS_PREFIXES)} prefixes total, {len(completed)} done, {len(prefixes_todo)} remaining")

    for prefix in prefixes_todo:
        category_desc = HCPCS_PREFIXES[prefix]
        print(f"\n  [{prefix}] {category_desc}...")

        prefix_count = 0

        # The NLM autocomplete API: /api/hcpcs/v3/search?terms=A&maxList=500
        # It returns: [total_count, [codes], null, [[code, long_desc, short_desc], ...]]
        # Max 500 per request. Use sub-prefixes for large categories.

        # Try the prefix first to see how many results
        sub_queries = [f"{prefix}"]

        # For prefixes with potentially >500 codes, add numeric sub-ranges
        url = f"{NLM_AUTOCOMPLETE}?terms={prefix}&maxList=1"
        data = api_get(url)
        if data and isinstance(data, list) and len(data) > 0:
            total = data[0] if isinstance(data[0], int) else 0
            if total > 450:
                # Need to split into sub-queries
                sub_queries = [f"{prefix}{d}" for d in range(10)]
                # If still too many, go deeper
                if total > 4500:
                    sub_queries = [f"{prefix}{d1}{d2}" for d1 in range(10) for d2 in range(10)]

        for sq in sub_queries:
            url = f"{NLM_AUTOCOMPLETE}?terms={sq}&maxList=500"
            data = api_get(url)

            if not data or not isinstance(data, list) or len(data) < 4:
                time.sleep(0.3)
                continue

            # data[3] is the detail array: [[code, long_desc, short_desc], ...]
            details = data[3] if len(data) > 3 and isinstance(data[3], list) else []

            for entry in details:
                if not isinstance(entry, list) or len(entry) < 2:
                    continue

                code = str(entry[0]).strip()
                long_desc = entry[1].strip() if len(entry) > 1 and entry[1] else ""
                short_desc = entry[2].strip() if len(entry) > 2 and entry[2] else ""

                if code in seen_codes:
                    continue
                if not code or not long_desc:
                    continue

                seen_codes.add(code)

                # Use the long description (more natural language)
                desc = clean_description(long_desc)
                if not desc or len(desc) < 5:
                    desc = clean_description(short_desc)
                if not desc or len(desc) < 5:
                    continue

                term_obj = {
                    "term": desc,
                    "category": "procedure",
                    "source": "hcpcs",
                    "metadata": {
                        "code": code,
                        "short_desc": clean_description(short_desc),
                        "hcpcs_prefix": prefix,
                        "prefix_category": category_desc,
                    }
                }
                all_terms.append(term_obj)
                prefix_count += 1

            time.sleep(0.3)

        print(f"    {prefix}: {prefix_count} codes collected (total: {len(all_terms):,})")
        completed.add(prefix)

        # Save checkpoint
        with open(OUT_FILE, "w") as f:
            for t in all_terms:
                f.write(json.dumps(t) + "\n")
        save_checkpoint({
            "completed_prefixes": list(completed),
            "method": "nlm_api",
            "terms_count": len(all_terms),
        })

    return all_terms


def collect_via_cms_download():
    """
    Fallback: Download the HCPCS annual file from CMS.
    The file is a ZIP containing pipe-delimited text.
    """
    print("\n  Strategy: CMS HCPCS annual file download (fallback)")

    # CMS HCPCS download URLs (try multiple years)
    cms_urls = [
        "https://www.cms.gov/files/zip/2024-alpha-numeric-hcpcs-file.zip",
        "https://www.cms.gov/files/zip/2023-alpha-numeric-hcpcs-file.zip",
    ]

    zip_data = None
    for url in cms_urls:
        print(f"  Trying: {url}")
        zip_data = fetch_raw(url)
        if zip_data:
            print(f"  Downloaded {len(zip_data):,} bytes")
            break

    if not zip_data:
        print("  ERROR: Could not download CMS HCPCS file")
        return []

    all_terms = []
    seen_codes = set()

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_data))
        # Look for the main HCPCS file (usually named HCPC*.txt or similar)
        txt_files = [n for n in zf.namelist() if n.lower().endswith('.txt')]
        print(f"  ZIP contains: {zf.namelist()}")

        for txt_name in txt_files:
            print(f"  Processing: {txt_name}")
            content = zf.read(txt_name).decode('utf-8', errors='ignore')

            for line in content.split('\n'):
                line = line.strip()
                if not line:
                    continue

                # CMS HCPCS format is pipe-delimited or fixed-width
                # Try pipe-delimited first
                if '|' in line:
                    parts = line.split('|')
                elif '\t' in line:
                    parts = line.split('\t')
                else:
                    # Fixed-width: code is first 5 chars
                    code = line[:5].strip()
                    desc = line[5:].strip()
                    parts = [code, "", desc]  # placeholder

                if len(parts) < 2:
                    continue

                code = parts[0].strip()
                # Validate HCPCS code format: letter + 4 digits
                if not re.match(r'^[A-V]\d{4}$', code):
                    continue

                if code in seen_codes:
                    continue

                # Long description is usually the last substantial field
                long_desc = ""
                short_desc = ""
                for p in parts[1:]:
                    p = p.strip()
                    if len(p) > len(long_desc):
                        short_desc = long_desc
                        long_desc = p
                    elif len(p) > len(short_desc):
                        short_desc = p

                desc = clean_description(long_desc)
                if not desc or len(desc) < 5:
                    desc = clean_description(short_desc)
                if not desc or len(desc) < 5:
                    continue

                seen_codes.add(code)

                prefix = code[0]
                term_obj = {
                    "term": desc,
                    "category": "procedure",
                    "source": "hcpcs",
                    "metadata": {
                        "code": code,
                        "short_desc": clean_description(short_desc),
                        "hcpcs_prefix": prefix,
                        "prefix_category": HCPCS_PREFIXES.get(prefix, "Unknown"),
                    }
                }
                all_terms.append(term_obj)

    except Exception as e:
        print(f"  ERROR processing ZIP: {e}")
        return []

    return all_terms


def main():
    print("\n" + "=" * 70)
    print("HCPCS Level II Term Collector — Procedure Codes & Descriptions")
    print("=" * 70)

    # Try NLM API first (more reliable, no file format parsing)
    all_terms = collect_via_nlm_api()

    # If NLM API gave us fewer than 1000 terms, try CMS download as supplement
    if len(all_terms) < 1000:
        print(f"\n  NLM API returned only {len(all_terms)} terms, trying CMS download...")
        cms_terms = collect_via_cms_download()
        if cms_terms:
            # Merge, dedup by code
            existing_codes = {t["metadata"]["code"] for t in all_terms}
            added = 0
            for t in cms_terms:
                if t["metadata"]["code"] not in existing_codes:
                    all_terms.append(t)
                    existing_codes.add(t["metadata"]["code"])
                    added += 1
            print(f"  Added {added} codes from CMS download")

    # Final save
    with open(OUT_FILE, "w") as f:
        for t in all_terms:
            f.write(json.dumps(t) + "\n")

    # Cleanup checkpoint on completion
    CHECKPOINT_FILE.unlink(missing_ok=True)

    # Stats
    prefix_counts = defaultdict(int)
    for t in all_terms:
        prefix_counts[t["metadata"].get("hcpcs_prefix", "?")] += 1

    print(f"\n{'=' * 70}")
    print(f"HCPCS collection complete!")
    print(f"  Total terms: {len(all_terms):,}")
    print(f"  By prefix:")
    for prefix in sorted(prefix_counts.keys()):
        cat = HCPCS_PREFIXES.get(prefix, "Unknown")
        print(f"    {prefix} ({cat}): {prefix_counts[prefix]:,}")
    print(f"  Output: {OUT_FILE}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
