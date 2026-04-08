#!/usr/bin/env python3
"""
Collect SNOMED CT terms from the UMLS REST API for medical ASR training.

Uses the UMLS REST API to traverse SNOMED CT hierarchies and collect
clinically relevant terms for nursing transcription.

Targets:
  - Clinical findings / disorders (conditions, symptoms, signs)
  - Procedures (nursing procedures, surgical, diagnostic)
  - Body structures (anatomy terms nurses say out loud)
  - Substances (chemicals, drugs not already in RxNorm)
  - Observable entities (vital signs, measurements)

Output: training/prep/datasets/terms/snomed_ct/terms.jsonl
Each line: {"term": "...", "category": "...", "source": "snomed_ct", "metadata": {...}}

Resume: Saves checkpoint to snomed_ct/checkpoint.json. Re-run to resume.

Usage:
  python3 scripts/collect_terms_snomed.py
  UMLS_API_KEY=... python3 scripts/collect_terms_snomed.py   # explicit key
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

# ── Config ────────────────────────────────────────────────────────────────────

REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
OUT_DIR = TERMS_DIR / "snomed_ct"
OUT_FILE = OUT_DIR / "terms.jsonl"
CHECKPOINT_FILE = OUT_DIR / "checkpoint.json"

# UMLS API
UMLS_BASE = "https://uts-ws.nlm.nih.gov/rest"
API_KEY = os.environ.get("UMLS_API_KEY")
if not API_KEY:
    raise ValueError(
        "UMLS_API_KEY environment variable required.\n"
        "Get one at https://uts.nlm.nih.gov/uts/profile\n"
        "Set it in your .env.local file or export it directly."
    )

# SNOMED CT hierarchy roots to traverse
# Each entry: (concept_id, category_name, semantic_tag_hint, max_depth)
#
# Strategy: Use FOCUSED sub-hierarchies instead of the giant top-level roots.
# 404684003 (Clinical finding) has ~100K+ descendants; we pick the most
# nursing-relevant sub-trees at depth 3 to stay fast and targeted.
HIERARCHY_ROOTS = [
    # ── Clinical findings -- focused sub-hierarchies ──
    # Disorder (disease) -- huge, keep depth 2 for breadth
    ("64572001", "condition", "disorder", 2),
    # Signs and symptoms
    ("418799008", "finding", "finding", 2),
    # Vital sign finding
    ("118227000", "vital_sign", "finding", 3),
    # Pain finding
    ("22253000", "finding", "finding", 3),
    # Wound finding
    ("225552003", "finding", "finding", 3),
    # Mental state finding
    ("36456004", "finding", "finding", 3),
    # Neurological finding
    ("102957003", "finding", "finding", 3),
    # Respiratory finding
    ("301282008", "finding", "finding", 3),
    # Cardiovascular finding
    ("106063007", "finding", "finding", 3),
    # Gastrointestinal finding
    ("386617003", "finding", "finding", 3),
    # Skin finding
    ("106076001", "finding", "finding", 3),
    # Musculoskeletal finding
    ("106028002", "finding", "finding", 3),
    # Urinary finding
    ("106098005", "finding", "finding", 3),

    # ── Procedures (nursing-relevant sub-trees) ──
    ("71388002", "procedure", "procedure", 2),

    # ── Body structures ──
    ("123037004", "body_structure", "body structure", 3),

    # ── Substances ──
    ("105590001", "substance", "substance", 2),

    # ── Observable entities (vital signs, measurements) ──
    ("363787002", "observable_entity", "observable entity", 3),
]

# Nursing-relevant search terms for supplemental collection via search API
# These catch terms the hierarchy traversal might miss
NURSING_SEARCH_SEEDS = [
    "assessment", "wound care", "medication administration",
    "vital signs", "blood pressure", "heart rate", "oxygen saturation",
    "respiratory rate", "temperature", "pain scale", "Glasgow coma",
    "Braden scale", "fall risk", "pressure ulcer", "decubitus",
    "catheter", "intravenous", "infusion", "injection", "drainage",
    "suction", "ventilator", "tracheostomy", "nasogastric",
    "foley catheter", "central line", "peripheral IV",
    "dressing change", "wound irrigation", "debridement",
    "ambulation", "range of motion", "transfer", "positioning",
    "intake output", "fluid balance", "electrolyte",
    "sepsis", "shock", "hemorrhage", "edema", "cyanosis",
    "dyspnea", "tachycardia", "bradycardia", "hypertension",
    "hypotension", "hypoglycemia", "hyperglycemia",
    "pneumonia", "urinary tract infection", "cellulitis",
    "deep vein thrombosis", "pulmonary embolism",
    "atrial fibrillation", "congestive heart failure",
    "chronic obstructive pulmonary", "diabetes mellitus",
    "stroke", "seizure", "delirium", "dementia",
    "fracture", "dislocation", "sprain",
    "nausea", "vomiting", "diarrhea", "constipation",
    "incontinence", "retention", "hematuria",
    "anemia", "coagulopathy", "thrombocytopenia",
    "allergic reaction", "anaphylaxis",
    "intubation", "extubation", "chest tube",
    "dialysis", "transfusion", "isolation precaution",
    "restraint", "skin integrity", "nutrition screening",
    "discharge planning", "patient education",
    "hand hygiene", "sterile technique", "specimen collection",
    "blood glucose monitoring", "insulin administration",
    "anticoagulant therapy", "pain management",
    "palliative care", "end of life",
    "postoperative", "preoperative", "perioperative",
    "triage", "rapid response", "code blue",
]

# Rate limiting: UMLS allows ~20 req/sec, we stay at 15
RATE_LIMIT_DELAY = 0.07  # ~14 req/sec
PAGE_SIZE = 25  # UMLS max page size

# Term filters
MIN_TERM_LEN = 3
MAX_TERM_LEN = 200


# ── Utilities ─────────────────────────────────────────────────────────────────

def api_get(url, retries=3, delay=1.0):
    """Fetch JSON from UMLS API with retries and rate limiting."""
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": "IntelMedica-Research/1.0"})
            with urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            time.sleep(RATE_LIMIT_DELAY)
            return data
        except HTTPError as e:
            if e.code == 429:
                # Rate limited -- back off
                wait = delay * (2 ** attempt) + 2
                print(f"  Rate limited, waiting {wait:.1f}s...")
                time.sleep(wait)
            elif e.code == 404:
                return None
            elif attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                print(f"  HTTP {e.code} for {url[:100]}...")
                return None
        except (URLError, Exception) as e:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                print(f"  Error: {e} for {url[:100]}...")
                return None
    return None


def get_children(concept_id):
    """Get all children of a SNOMED CT concept via UMLS API (paginated)."""
    children = []
    page = 1
    while True:
        url = (
            f"{UMLS_BASE}/content/current/source/SNOMEDCT_US/{concept_id}/children"
            f"?apiKey={API_KEY}&pageSize={PAGE_SIZE}&pageNumber={page}"
        )
        data = api_get(url)
        if not data:
            break
        results = data.get("result", [])
        if not results:
            break
        for r in results:
            children.append({
                "ui": r.get("ui", ""),
                "name": r.get("name", ""),
            })
        if len(results) < PAGE_SIZE:
            break
        page += 1
    return children


def get_fsn(concept_id):
    """Get the Fully Specified Name (with semantic tag) for a SNOMED concept."""
    url = (
        f"{UMLS_BASE}/content/current/source/SNOMEDCT_US/{concept_id}/atoms"
        f"?apiKey={API_KEY}&pageSize=10"
    )
    data = api_get(url)
    if not data:
        return None
    for atom in data.get("result", []):
        if atom.get("termType") == "FN":
            return atom.get("name", "")
    return None


def extract_semantic_tag(fsn):
    """Extract semantic tag from FSN like 'Atrial fibrillation (disorder)'."""
    if not fsn:
        return ""
    start = fsn.rfind("(")
    end = fsn.rfind(")")
    if start > 0 and end > start:
        return fsn[start + 1:end].strip()
    return ""


def load_existing_terms():
    """Load all existing v2 terms to build a dedup set."""
    seen = set()
    for source_dir in TERMS_DIR.iterdir():
        if not source_dir.is_dir():
            continue
        terms_file = source_dir / "terms.jsonl"
        if terms_file.exists():
            with open(terms_file) as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        seen.add(obj.get("term", "").lower().strip())
                    except json.JSONDecodeError:
                        pass
    print(f"Loaded {len(seen):,} existing terms for dedup")
    return seen


def load_checkpoint():
    """Load checkpoint for resume support."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {
        "completed_roots": [],
        "current_root": None,
        "visited_concepts": [],
        "terms_count": 0,
    }


def save_checkpoint(checkpoint):
    """Save checkpoint for resume."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f, indent=2)


def save_terms(terms_list):
    """Save/append terms to JSONL file."""
    with open(OUT_FILE, "w") as f:
        for term in terms_list:
            f.write(json.dumps(term) + "\n")


# ── Collection Logic ──────────────────────────────────────────────────────────

def collect_hierarchy(root_id, category, tag_hint, max_depth, seen_terms, visited):
    """
    BFS traversal of a SNOMED CT hierarchy via children endpoint.
    Returns list of term dicts.
    """
    terms = []
    queue = [(root_id, 0)]  # (concept_id, depth)
    processed = 0

    while queue:
        concept_id, depth = queue.pop(0)

        if concept_id in visited:
            continue
        visited.add(concept_id)
        processed += 1

        # Get children for further traversal
        children = get_children(concept_id)

        # Process each child
        for child in children:
            child_id = child["ui"]
            child_name = child["name"]

            if child_id in visited:
                continue

            # Filter: skip too short/long terms
            if not child_name or len(child_name) < MIN_TERM_LEN or len(child_name) > MAX_TERM_LEN:
                continue

            # Dedup against existing terms
            name_lower = child_name.lower().strip()
            if name_lower not in seen_terms:
                seen_terms.add(name_lower)

                # Try to get the semantic tag from FSN (batch in later pass)
                # For now use the category hint
                terms.append({
                    "term": child_name,
                    "category": category,
                    "source": "snomed_ct",
                    "metadata": {
                        "concept_id": child_id,
                        "semantic_tag": tag_hint,
                        "parent_id": concept_id,
                    },
                })

            # Queue children for deeper traversal
            if depth + 1 < max_depth:
                queue.append((child_id, depth + 1))

        if processed % 50 == 0:
            print(f"    Processed {processed} concepts, {len(terms):,} new terms, queue: {len(queue)}")

    return terms


def enrich_semantic_tags(terms, batch_size=200):
    """
    Enrich a subset of terms with actual FSN semantic tags.
    We sample terms since calling atoms/ for every term would take too long.
    """
    # Sample: enrich first batch_size terms to get correct semantic tags
    enriched = 0
    for term in terms[:batch_size]:
        concept_id = term["metadata"].get("concept_id", "")
        if not concept_id:
            continue
        fsn = get_fsn(concept_id)
        if fsn:
            tag = extract_semantic_tag(fsn)
            if tag:
                term["metadata"]["semantic_tag"] = tag
                # Refine category based on actual semantic tag
                tag_lower = tag.lower()
                if "disorder" in tag_lower or "disease" in tag_lower:
                    term["category"] = "condition"
                elif "finding" in tag_lower:
                    term["category"] = "finding"
                elif "procedure" in tag_lower:
                    term["category"] = "procedure"
                elif "body structure" in tag_lower or "morphologic" in tag_lower:
                    term["category"] = "body_structure"
                elif "substance" in tag_lower:
                    term["category"] = "substance"
                elif "observable" in tag_lower:
                    term["category"] = "observable_entity"
                elif "organism" in tag_lower:
                    term["category"] = "organism"
                elif "qualifier" in tag_lower:
                    term["category"] = "qualifier"
                elif "situation" in tag_lower:
                    term["category"] = "situation"
                enriched += 1
    if enriched:
        print(f"    Enriched {enriched} terms with FSN semantic tags")


def collect_search_terms(search_seeds, seen_terms):
    """
    Supplement hierarchy traversal with UMLS search API.
    Searches for nursing-relevant terms directly in SNOMED CT.
    Returns list of term dicts.
    """
    terms = []
    for seed in search_seeds:
        page = 1
        seed_count = 0
        while page <= 10:  # Max 10 pages (250 results) per seed
            url = (
                f"{UMLS_BASE}/search/current"
                f"?string={quote(seed)}"
                f"&sabs=SNOMEDCT_US"
                f"&apiKey={API_KEY}"
                f"&pageSize={PAGE_SIZE}"
                f"&pageNumber={page}"
                f"&returnIdType=sourceUi"
            )
            data = api_get(url)
            if not data:
                break
            results = data.get("result", {}).get("results", [])
            if not results:
                break
            for r in results:
                name = r.get("name", "").strip()
                concept_id = r.get("ui", "")
                if not name or len(name) < MIN_TERM_LEN or len(name) > MAX_TERM_LEN:
                    continue
                name_lower = name.lower().strip()
                if name_lower in seen_terms:
                    continue
                seen_terms.add(name_lower)

                # Infer category from semantic types if available
                sem_types = r.get("semanticTypes", [])
                category = "condition"  # default
                if sem_types:
                    st = sem_types[0].lower() if isinstance(sem_types[0], str) else ""
                    if "procedure" in st or "therapeutic" in st:
                        category = "procedure"
                    elif "body" in st or "structure" in st or "anatomy" in st:
                        category = "body_structure"
                    elif "substance" in st or "chemical" in st:
                        category = "substance"
                    elif "finding" in st:
                        category = "finding"
                    elif "observable" in st:
                        category = "observable_entity"

                terms.append({
                    "term": name,
                    "category": category,
                    "source": "snomed_ct",
                    "metadata": {
                        "concept_id": concept_id,
                        "semantic_tag": "",
                        "search_seed": seed,
                    },
                })
                seed_count += 1

            rec_count = data.get("result", {}).get("recCount", 0)
            if page * PAGE_SIZE >= rec_count:
                break
            page += 1

        if seed_count:
            print(f"    '{seed}': {seed_count} new terms")

    return terms


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SNOMED CT Term Collector for Medical ASR Training")
    print("=" * 70)

    # Verify API key
    print(f"\nAPI Key: {API_KEY[:8]}...{API_KEY[-4:]}")
    test_url = (
        f"{UMLS_BASE}/search/current?string=test&sabs=SNOMEDCT_US"
        f"&apiKey={API_KEY}&pageSize=1"
    )
    test = api_get(test_url)
    if not test or "result" not in test:
        print("ERROR: UMLS API key is invalid or API is unreachable.")
        sys.exit(1)
    print("UMLS API connection verified.\n")

    # Setup output
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing terms for dedup
    seen_terms = load_existing_terms()

    # Load checkpoint
    checkpoint = load_checkpoint()
    completed_roots = set(checkpoint.get("completed_roots", []))
    visited = set(checkpoint.get("visited_concepts", []))
    all_terms = []

    # If we have existing output and are resuming, load it
    if OUT_FILE.exists() and completed_roots:
        with open(OUT_FILE) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    all_terms.append(obj)
                    seen_terms.add(obj["term"].lower().strip())
                except json.JSONDecodeError:
                    pass
        print(f"Resumed: {len(all_terms):,} terms from previous run")
        print(f"  Completed roots: {completed_roots}")
        print(f"  Visited concepts: {len(visited):,}")

    # Traverse each hierarchy root
    for root_id, category, tag_hint, max_depth in HIERARCHY_ROOTS:
        if root_id in completed_roots:
            print(f"\n--- Skipping {category} ({root_id}) -- already completed ---")
            continue

        print(f"\n{'='*60}")
        print(f"  Collecting: {category} (SNOMED {root_id})")
        print(f"  Max depth: {max_depth}")
        print(f"{'='*60}")

        start_time = time.time()
        new_terms = collect_hierarchy(
            root_id, category, tag_hint, max_depth, seen_terms, visited
        )
        elapsed = time.time() - start_time

        print(f"  Collected {len(new_terms):,} new terms in {elapsed:.1f}s")

        # Enrich a sample with actual semantic tags
        if new_terms:
            print("  Enriching semantic tags for sample...")
            enrich_semantic_tags(new_terms, batch_size=min(200, len(new_terms)))

        all_terms.extend(new_terms)

        # Save after each root
        save_terms(all_terms)
        completed_roots.add(root_id)
        checkpoint["completed_roots"] = list(completed_roots)
        checkpoint["visited_concepts"] = list(visited)
        checkpoint["terms_count"] = len(all_terms)
        save_checkpoint(checkpoint)
        print(f"  Total so far: {len(all_terms):,} terms (saved + checkpointed)")

    # ── Phase 2: Search-based supplemental collection ──
    if "search" not in completed_roots:
        print(f"\n{'='*60}")
        print(f"  Supplemental: Search-based nursing term collection")
        print(f"  Seeds: {len(NURSING_SEARCH_SEEDS)} search terms")
        print(f"{'='*60}")

        start_time = time.time()
        search_terms = collect_search_terms(NURSING_SEARCH_SEEDS, seen_terms)
        elapsed = time.time() - start_time

        print(f"  Search collected {len(search_terms):,} new terms in {elapsed:.1f}s")
        all_terms.extend(search_terms)

        # Save
        save_terms(all_terms)
        completed_roots.add("search")
        checkpoint["completed_roots"] = list(completed_roots)
        checkpoint["terms_count"] = len(all_terms)
        save_checkpoint(checkpoint)
        print(f"  Total so far: {len(all_terms):,} terms (saved + checkpointed)")

    # Final stats
    print(f"\n{'='*70}")
    print(f"SNOMED CT Collection Complete")
    print(f"{'='*70}")
    print(f"Total terms: {len(all_terms):,}")
    print(f"Output: {OUT_FILE}")

    # Category breakdown
    cats = defaultdict(int)
    for t in all_terms:
        cats[t["category"]] += 1
    print("\nCategory breakdown:")
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count:,}")

    # Cleanup checkpoint on completion
    all_expected = set(r[0] for r in HIERARCHY_ROOTS) | {"search"}
    if completed_roots >= all_expected:
        if CHECKPOINT_FILE.exists():
            CHECKPOINT_FILE.unlink()
            print("\nCheckpoint cleaned up (all roots completed).")


if __name__ == "__main__":
    main()
