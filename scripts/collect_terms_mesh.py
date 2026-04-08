#!/usr/bin/env python3
"""
Collect medical terms from MeSH (Medical Subject Headings) via SPARQL endpoint.

MeSH provides ~30K descriptors with synonyms (entry terms). We extract:
  - Descriptor preferred names ("Myocardial Infarction")
  - Entry terms / synonyms ("Heart Attack")
  - Tree-number-based category mapping

Output: training/prep/datasets/terms/mesh/terms.jsonl
Schema: {"term": "...", "category": "...", "source": "mesh", "metadata": {...}}

Run: python3 training/scripts/collect_terms_mesh.py [--resume]
"""
import json, time, os, sys, argparse
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from urllib.parse import urlencode, quote
from collections import defaultdict

# ── Paths ────────────────────────────────────────────────────────────────────
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
OUT_DIR = TERMS_DIR / "mesh"
OUT_FILE = OUT_DIR / "terms.jsonl"
CHECKPOINT_FILE = OUT_DIR / ".checkpoint.json"

SPARQL_ENDPOINT = "https://id.nlm.nih.gov/mesh/sparql"

# ── Tree number → category mapping ──────────────────────────────────────────
# MeSH tree numbers start with a letter indicating the top-level category.
TREE_CATEGORY_MAP = {
    "A": "anatomy",
    "B": "organism",          # Organisms — skip most, but some are relevant (bacteria, viruses)
    "C": "condition",         # Diseases
    "D": "substance",         # Chemicals and Drugs (dedup against RxNorm)
    "E": "procedure",         # Analytical, Diagnostic and Therapeutic Techniques
    "F": "psychology",        # Psychiatry and Psychology
    "G": "physiology",        # Phenomena and Processes
    "H": "discipline",        # Disciplines and Occupations — skip
    "I": "social",            # Anthropology, Education, Sociology — skip
    "J": "technology",        # Technology, Industry, Agriculture — skip
    "K": "humanities",        # Humanities — skip
    "L": "information_science",  # skip
    "M": "person_group",      # Named Groups — skip
    "N": "healthcare",        # Health Care — some relevant (nursing terms)
    "V": "publication_type",  # skip
    "Z": "geographic",        # skip
}

# Categories we actually want for ASR training
WANTED_CATEGORIES = {
    "anatomy", "condition", "substance", "procedure",
    "physiology", "psychology", "organism", "healthcare"
}


def sparql_query(query, retries=3, delay=2.0):
    """Execute a SPARQL query against MeSH endpoint."""
    params = urlencode({
        "query": query,
        "format": "JSON",
        "inference": "true",
    })
    url = f"{SPARQL_ENDPOINT}?{params}"

    for attempt in range(retries):
        try:
            req = Request(url, headers={
                "User-Agent": "IntelMedica-Research/1.0",
                "Accept": "application/sparql-results+json",
            })
            with urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except (URLError, HTTPError, Exception) as e:
            print(f"  SPARQL attempt {attempt+1}/{retries} failed: {e}")
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                return None


def get_tree_category(tree_numbers):
    """Determine category from MeSH tree numbers."""
    categories = set()
    for tn in tree_numbers:
        prefix = tn[0] if tn else ""
        cat = TREE_CATEGORY_MAP.get(prefix)
        if cat and cat in WANTED_CATEGORIES:
            categories.add(cat)

    if not categories:
        return None

    # Priority: condition > procedure > substance > anatomy > physiology > organism > healthcare > psychology
    priority = ["condition", "procedure", "substance", "anatomy",
                "physiology", "organism", "healthcare", "psychology"]
    for p in priority:
        if p in categories:
            return p
    return categories.pop()


def load_existing_terms():
    """Load existing v2 terms for dedup."""
    existing = set()
    for source_dir in TERMS_DIR.iterdir():
        if source_dir.is_dir() and source_dir.name != "mesh":
            terms_file = source_dir / "terms.jsonl"
            if terms_file.exists():
                with open(terms_file) as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            existing.add(obj["term"].lower().strip())
                        except (json.JSONDecodeError, KeyError):
                            continue
    return existing


def load_checkpoint():
    """Load checkpoint for resume support."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"completed_offsets": [], "terms_collected": 0}


def save_checkpoint(checkpoint):
    """Save checkpoint."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)


def fetch_descriptors_by_tree_prefix(prefix, offset=0, limit=1000):
    """Fetch MeSH descriptors that have tree numbers starting with a given prefix.

    This works around the SPARQL endpoint's 10K row hard limit by querying
    one tree branch at a time.
    """
    query = f"""
    PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT DISTINCT ?descriptor ?label ?ui ?treeNumber
    WHERE {{
        ?descriptor a meshv:Descriptor .
        ?descriptor rdfs:label ?label .
        ?descriptor meshv:identifier ?ui .
        ?descriptor meshv:treeNumber ?treeNumberRes .
        ?treeNumberRes rdfs:label ?treeNumber .
        FILTER(STRSTARTS(?treeNumber, "{prefix}"))
    }}
    ORDER BY ?ui
    OFFSET {offset}
    LIMIT {limit}
    """
    return sparql_query(query)


def fetch_descriptors_batch(offset, limit=1000):
    """Fetch a batch of MeSH descriptors (without tree numbers for efficiency)."""
    query = f"""
    PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?descriptor ?label ?ui
    WHERE {{
        ?descriptor a meshv:Descriptor .
        ?descriptor rdfs:label ?label .
        ?descriptor meshv:identifier ?ui .
    }}
    ORDER BY ?ui
    OFFSET {offset}
    LIMIT {limit}
    """
    return sparql_query(query)


def fetch_entry_terms_batch(descriptor_uris):
    """Fetch entry terms (synonyms) for a batch of descriptors."""
    if not descriptor_uris:
        return {}

    # Build VALUES clause
    values = " ".join(f"<{uri}>" for uri in descriptor_uris)
    query = f"""
    PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

    SELECT ?descriptor ?conceptLabel
    WHERE {{
        VALUES ?descriptor {{ {values} }}
        ?descriptor meshv:concept ?concept .
        ?concept rdfs:label ?conceptLabel .
    }}
    """
    return sparql_query(query)


def main():
    parser = argparse.ArgumentParser(description="Collect MeSH terms for ASR training")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--batch-size", type=int, default=1000, help="SPARQL batch size")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MeSH Term Collector for Medical ASR Training")
    print("=" * 70)

    # Load existing terms for dedup
    print("\nLoading existing v2 terms for dedup...")
    existing_terms = load_existing_terms()
    print(f"  Loaded {len(existing_terms):,} existing terms")

    # Load checkpoint
    checkpoint = load_checkpoint() if args.resume else {"completed_offsets": [], "terms_collected": 0}
    if args.resume and checkpoint["completed_offsets"]:
        print(f"  Resuming from checkpoint: {checkpoint['terms_collected']:,} terms already collected")

    # ── Phase 1: Fetch descriptors per tree prefix ─────────────────────
    # The SPARQL endpoint has a 10K row hard limit. MeSH has ~30K descriptors.
    # We query per tree-number prefix (A, C, D, E, G, N, etc.) to stay under
    # the limit and only fetch the categories we actually want.
    print("\n--- Phase 1: Fetching MeSH descriptors by tree prefix ---")

    descriptors = {}
    wanted_prefixes = sorted(TREE_CATEGORY_MAP.keys())

    for prefix in wanted_prefixes:
        cat = TREE_CATEGORY_MAP.get(prefix)
        if cat not in WANTED_CATEGORIES:
            print(f"  Skipping tree prefix {prefix} ({cat}) — not wanted")
            continue

        checkpoint_key = f"prefix_{prefix}"
        if args.resume and checkpoint_key in checkpoint.get("completed_offsets", []):
            print(f"  Skipping tree prefix {prefix} — already done (resume)")
            continue

        offset = 0
        batch_size = args.batch_size
        empty_batches = 0
        prefix_count = 0

        while True:
            print(f"  Tree {prefix} ({cat}): offset={offset}...")
            result = fetch_descriptors_by_tree_prefix(prefix, offset, batch_size)

            if not result or not result.get("results", {}).get("bindings"):
                empty_batches += 1
                if empty_batches >= 2:
                    break
                offset += batch_size
                continue

            empty_batches = 0
            bindings = result["results"]["bindings"]

            for b in bindings:
                ui = b.get("ui", {}).get("value", "")
                label = b.get("label", {}).get("value", "")
                tree_num = b.get("treeNumber", {}).get("value", "")
                desc_uri = b.get("descriptor", {}).get("value", "")

                if not ui or not label:
                    continue

                if ui not in descriptors:
                    descriptors[ui] = {
                        "label": label,
                        "tree_numbers": [],
                        "uri": desc_uri,
                    }
                    prefix_count += 1

                if tree_num and tree_num not in descriptors[ui]["tree_numbers"]:
                    descriptors[ui]["tree_numbers"].append(tree_num)

            if len(bindings) < batch_size:
                break  # Last page

            offset += batch_size
            time.sleep(0.5)

        print(f"    Tree {prefix}: {prefix_count:,} new descriptors (total: {len(descriptors):,})")
        checkpoint.setdefault("completed_offsets", []).append(checkpoint_key)
        save_checkpoint(checkpoint)

    print(f"\n  Total descriptors fetched: {len(descriptors):,}")

    # ── Phase 2: Fetch entry terms (synonyms) for each descriptor ────────
    print("\n--- Phase 2: Fetching entry terms (synonyms) ---")

    # Build a map of URI -> UI for lookup
    uri_to_ui = {d["uri"]: ui for ui, d in descriptors.items()}
    all_uris = list(uri_to_ui.keys())

    # Fetch synonyms in batches of 50 URIs
    synonym_batch_size = 50
    synonym_map = defaultdict(set)  # ui -> set of synonyms

    for i in range(0, len(all_uris), synonym_batch_size):
        batch_uris = all_uris[i:i + synonym_batch_size]
        result = fetch_entry_terms_batch(batch_uris)

        if result and result.get("results", {}).get("bindings"):
            for b in result["results"]["bindings"]:
                desc_uri = b.get("descriptor", {}).get("value", "")
                concept_label = b.get("conceptLabel", {}).get("value", "")
                ui = uri_to_ui.get(desc_uri, "")
                if ui and concept_label:
                    synonym_map[ui].add(concept_label)

        if (i // synonym_batch_size + 1) % 20 == 0:
            print(f"    Processed {i + len(batch_uris):,}/{len(all_uris):,} descriptors for synonyms")

        time.sleep(0.3)

    total_synonyms = sum(len(s) for s in synonym_map.values())
    print(f"  Total synonyms found: {total_synonyms:,}")

    # ── Phase 3: Build term list ─────────────────────────────────────────
    print("\n--- Phase 3: Building term list ---")

    mesh_terms = []
    seen = set()
    skipped_category = 0
    skipped_dedup = 0
    skipped_existing = 0

    for ui, desc in descriptors.items():
        label = desc["label"]
        tree_numbers = desc["tree_numbers"]
        category = get_tree_category(tree_numbers)

        if not category:
            skipped_category += 1
            continue

        # Add preferred descriptor term
        label_lower = label.lower().strip()
        if label_lower not in seen and label_lower not in existing_terms:
            seen.add(label_lower)
            mesh_terms.append({
                "term": label,
                "category": category,
                "source": "mesh",
                "metadata": {
                    "descriptor_ui": ui,
                    "tree_numbers": tree_numbers,
                }
            })
        elif label_lower in existing_terms:
            skipped_existing += 1
        else:
            skipped_dedup += 1

        # Add synonyms / entry terms
        synonyms = synonym_map.get(ui, set())
        for syn in synonyms:
            syn_lower = syn.lower().strip()
            # Skip if same as the descriptor label
            if syn_lower == label_lower:
                continue
            if syn_lower in seen:
                skipped_dedup += 1
                continue
            if syn_lower in existing_terms:
                skipped_existing += 1
                continue
            # Filter: length sanity
            if len(syn) < 3 or len(syn) > 200:
                continue
            seen.add(syn_lower)
            mesh_terms.append({
                "term": syn,
                "category": category,
                "source": "mesh",
                "metadata": {
                    "descriptor_ui": ui,
                    "is_synonym": True,
                    "tree_numbers": tree_numbers,
                }
            })

    # ── Save ─────────────────────────────────────────────────────────────
    print(f"\n--- Results ---")
    print(f"  Total terms collected:     {len(mesh_terms):,}")
    print(f"  Skipped (wrong category):  {skipped_category:,}")
    print(f"  Skipped (internal dedup):  {skipped_dedup:,}")
    print(f"  Skipped (exists in v2):    {skipped_existing:,}")

    # Category breakdown
    cat_counts = defaultdict(int)
    for t in mesh_terms:
        cat_counts[t["category"]] += 1
    print(f"\n  Category breakdown:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat:20s}: {count:,}")

    # Save
    with open(OUT_FILE, "w") as f:
        for term in mesh_terms:
            f.write(json.dumps(term) + "\n")
    print(f"\n  Saved {len(mesh_terms):,} terms to {OUT_FILE}")

    # Clean up checkpoint on success
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
    print("\nDone!")


if __name__ == "__main__":
    main()
