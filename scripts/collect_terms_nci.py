#!/usr/bin/env python3
"""
Collect nursing-relevant oncology terms from NCI Thesaurus (NCIt) REST API.

NCI Thesaurus has ~180K concepts. We filter to nursing-relevant oncology:
  - Cancer types, chemotherapy drugs, side effects, staging, procedures,
    lab values, pathology terms

Output: training/prep/datasets/terms/nci_thesaurus/terms.jsonl
Schema: {"term": "...", "category": "...", "source": "nci_thesaurus", "metadata": {...}}

Run: python3 training/scripts/collect_terms_nci.py [--resume]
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
OUT_DIR = TERMS_DIR / "nci_thesaurus"
OUT_FILE = OUT_DIR / "terms.jsonl"
CHECKPOINT_FILE = OUT_DIR / ".checkpoint.json"

API_BASE = "https://api-evsrest.nci.nih.gov/api/v1"

# ── Semantic type → category mapping ─────────────────────────────────────────
# NCIt semantic types that map to our categories
SEMANTIC_TYPE_MAP = {
    # Conditions / Diseases
    "Neoplastic Process": "condition",
    "Disease or Disorder": "condition",
    "Sign or Symptom": "condition",
    "Finding": "condition",
    "Cell or Molecular Dysfunction": "condition",
    "Pathologic Function": "condition",
    "Anatomical Abnormality": "condition",
    "Congenital Abnormality": "condition",
    "Mental or Behavioral Dysfunction": "condition",
    "Injury or Poisoning": "condition",
    "Neoplasm": "condition",

    # Drugs / Substances
    "Pharmacologic Substance": "drug",
    "Clinical Drug": "drug",
    "Antibiotic": "drug",
    "Organic Chemical": "substance",
    "Amino Acid, Peptide, or Protein": "substance",
    "Immunologic Factor": "substance",
    "Biologically Active Substance": "substance",
    "Hormone": "substance",
    "Vitamin": "substance",
    "Enzyme": "substance",
    "Indicator, Reagent, or Diagnostic Aid": "substance",

    # Procedures
    "Therapeutic or Preventive Procedure": "procedure",
    "Diagnostic Procedure": "procedure",
    "Laboratory Procedure": "procedure",
    "Research Activity": "procedure",
    "Molecular Biology Research Technique": "procedure",

    # Anatomy
    "Body Part, Organ, or Organ Component": "anatomy",
    "Tissue": "anatomy",
    "Cell": "anatomy",
    "Cell Component": "anatomy",
    "Body Location or Region": "anatomy",
    "Body Space or Junction": "anatomy",
    "Body System": "anatomy",

    # Lab / Clinical values
    "Laboratory or Test Result": "lab_value",
    "Clinical Attribute": "lab_value",
}

# ── Search terms for nursing-relevant oncology concepts ──────────────────────
# These broad searches pull in the terms nurses would encounter on oncology units
SEARCH_QUERIES = [
    # Cancer types (common)
    "breast cancer", "lung cancer", "colon cancer", "prostate cancer",
    "melanoma", "lymphoma", "leukemia", "myeloma", "sarcoma",
    "pancreatic cancer", "ovarian cancer", "bladder cancer", "kidney cancer",
    "liver cancer", "brain tumor", "glioblastoma", "thyroid cancer",
    "cervical cancer", "endometrial cancer", "gastric cancer", "esophageal cancer",
    "head and neck cancer", "testicular cancer", "colorectal",
    "adenocarcinoma", "squamous cell carcinoma", "carcinoma", "neoplasm",
    "metastasis", "metastatic", "malignant", "benign tumor",
    "non-small cell lung cancer", "small cell lung cancer",

    # Chemo drugs
    "cisplatin", "carboplatin", "doxorubicin", "cyclophosphamide",
    "paclitaxel", "docetaxel", "fluorouracil", "methotrexate",
    "vincristine", "bleomycin", "etoposide", "irinotecan",
    "oxaliplatin", "gemcitabine", "capecitabine", "temozolomide",
    "rituximab", "trastuzumab", "bevacizumab", "pembrolizumab",
    "nivolumab", "atezolizumab", "ipilimumab", "lenalidomide",
    "bortezomib", "imatinib", "erlotinib", "sorafenib",
    "immunotherapy", "chemotherapy", "targeted therapy",
    "checkpoint inhibitor", "monoclonal antibody",

    # Side effects of chemo (nursing-critical)
    "neutropenia", "thrombocytopenia", "anemia", "pancytopenia",
    "mucositis", "stomatitis", "alopecia", "neuropathy",
    "nausea", "emesis", "vomiting", "diarrhea", "constipation",
    "fatigue", "cachexia", "anorexia",
    "febrile neutropenia", "tumor lysis syndrome", "extravasation",
    "hand-foot syndrome", "palmar-plantar erythrodysesthesia",
    "myelosuppression", "immunosuppression",
    "infusion reaction", "cytokine release syndrome",
    "graft versus host disease",

    # Staging
    "tumor staging", "TNM staging", "stage I", "stage II", "stage III", "stage IV",
    "grade", "differentiation", "poorly differentiated", "well differentiated",
    "moderately differentiated", "pathologic staging", "clinical staging",
    "ECOG performance status", "Karnofsky",

    # Procedures (nursing-relevant)
    "bone marrow biopsy", "port placement", "central line",
    "lumbar puncture", "thoracentesis", "paracentesis",
    "radiation therapy", "brachytherapy", "stem cell transplant",
    "bone marrow transplant", "blood transfusion", "platelet transfusion",
    "PICC line", "infusion pump", "chemotherapy administration",
    "intrathecal", "intravenous", "subcutaneous injection",
    "lumpectomy", "mastectomy", "colostomy", "ileostomy",
    "colectomy", "gastrectomy", "nephrectomy", "prostatectomy",
    "sentinel lymph node biopsy", "lymph node dissection",
    "PET scan", "CT scan", "MRI", "mammogram", "colonoscopy",
    "biopsy", "fine needle aspiration", "core needle biopsy",

    # Lab values (nursing-relevant)
    "absolute neutrophil count", "white blood cell count",
    "hemoglobin", "hematocrit", "platelet count",
    "tumor marker", "CA-125", "PSA", "CEA", "AFP",
    "lactate dehydrogenase", "alkaline phosphatase",
    "creatinine", "BUN", "liver function",
    "complete blood count", "comprehensive metabolic panel",
    "blood culture", "urinalysis",
    "PT INR", "partial thromboplastin time",

    # Pathology terms
    "histology", "cytology", "immunohistochemistry",
    "estrogen receptor", "progesterone receptor", "HER2",
    "Ki-67", "PD-L1", "BRCA", "microsatellite instability",
    "tumor mutational burden", "biomarker",
    "pathology report", "frozen section", "surgical margin",

    # Supportive care (nurses manage these)
    "antiemetic", "growth factor", "filgrastim", "pegfilgrastim",
    "ondansetron", "granisetron", "dexamethasone",
    "opioid", "morphine", "hydromorphone", "fentanyl",
    "palliative care", "hospice", "pain management",
    "nutritional support", "total parenteral nutrition",
    "wound care", "pressure injury", "skin assessment",
]


def api_get(url, retries=3, delay=1.5):
    """Fetch JSON from NCI EVS REST API."""
    for attempt in range(retries):
        try:
            req = Request(url, headers={
                "User-Agent": "IntelMedica-Research/1.0",
                "Accept": "application/json",
            })
            with urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except (URLError, HTTPError, Exception) as e:
            if attempt < retries - 1:
                print(f"    API attempt {attempt+1}/{retries} failed: {e}")
                time.sleep(delay * (attempt + 1))
            else:
                return None


def load_existing_terms():
    """Load existing v2 terms for dedup."""
    existing = set()
    for source_dir in TERMS_DIR.iterdir():
        if source_dir.is_dir() and source_dir.name != "nci_thesaurus":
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
    """Load checkpoint for resume."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"completed_queries": [], "collected_codes": []}


def save_checkpoint(checkpoint):
    """Save checkpoint."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)


def classify_concept(concept):
    """Classify an NCI concept into our category system."""
    # Check semantic types from properties (P106 = Semantic_Type)
    properties = concept.get("properties", [])
    for prop in properties:
        if prop.get("type") == "Semantic_Type":
            st_name = prop.get("value", "")
            if st_name in SEMANTIC_TYPE_MAP:
                return SEMANTIC_TYPE_MAP[st_name]

    # Fallback: check old-style semanticTypes field
    semantic_types = concept.get("semanticTypes", [])
    for st in semantic_types:
        st_name = st.get("name", "") if isinstance(st, dict) else str(st)
        if st_name in SEMANTIC_TYPE_MAP:
            return SEMANTIC_TYPE_MAP[st_name]

    # Check definitions and properties for classification hints
    definitions = concept.get("definitions", [])
    for defn in definitions:
        defn_text = defn.get("definition", "").lower() if isinstance(defn, dict) else ""
        if any(w in defn_text for w in ["neoplasm", "cancer", "tumor", "malignant", "carcinoma"]):
            return "condition"
        if any(w in defn_text for w in ["drug", "agent", "inhibitor", "therapy"]):
            return "drug"
        if any(w in defn_text for w in ["procedure", "surgery", "technique"]):
            return "procedure"

    return None


def search_concepts(term, page_size=100, max_pages=5):
    """Search NCI Thesaurus for concepts matching a term."""
    concepts = []
    from_record = 0

    for page in range(max_pages):
        encoded_term = quote(term)
        url = (f"{API_BASE}/concept/ncit/search"
               f"?term={encoded_term}"
               f"&pageSize={page_size}"
               f"&fromRecord={from_record}"
               f"&include=synonyms,definitions,properties")
        data = api_get(url)

        if not data:
            break

        results = data.get("concepts", [])
        if not results:
            break

        concepts.extend(results)
        total = data.get("total", 0)

        if from_record + page_size >= total:
            break

        from_record += page_size
        time.sleep(0.3)

    return concepts


def extract_terms_from_concept(concept, category):
    """Extract the main term and synonyms from a concept."""
    terms = []
    code = concept.get("code", "")
    name = concept.get("name", "")

    # Get semantic type name from properties (P106)
    st_name = ""
    for prop in concept.get("properties", []):
        if prop.get("type") == "Semantic_Type":
            st_name = prop.get("value", "")
            break
    # Fallback to old semanticTypes field
    if not st_name:
        semantic_types = concept.get("semanticTypes", [])
        if semantic_types:
            st = semantic_types[0]
            st_name = st.get("name", "") if isinstance(st, dict) else str(st)

    if not name or len(name) < 2 or len(name) > 200:
        return terms

    # Main term
    terms.append({
        "term": name,
        "category": category,
        "source": "nci_thesaurus",
        "metadata": {
            "concept_code": code,
            "semantic_type": st_name,
        }
    })

    # Synonyms
    synonyms = concept.get("synonyms", [])
    seen_syns = {name.lower()}
    for syn in synonyms:
        if isinstance(syn, dict):
            syn_name = syn.get("name", "")
            syn_type = syn.get("termType", "")
        else:
            syn_name = str(syn)
            syn_type = ""

        if not syn_name or len(syn_name) < 2 or len(syn_name) > 200:
            continue

        syn_lower = syn_name.lower()
        if syn_lower in seen_syns:
            continue
        seen_syns.add(syn_lower)

        # Skip very technical abbreviation-only synonyms
        # but keep common abbreviations nurses use
        if len(syn_name) <= 2 and syn_name.isupper():
            continue

        terms.append({
            "term": syn_name,
            "category": category,
            "source": "nci_thesaurus",
            "metadata": {
                "concept_code": code,
                "semantic_type": st_name,
                "is_synonym": True,
                "synonym_type": syn_type,
            }
        })

    return terms


def main():
    parser = argparse.ArgumentParser(description="Collect NCI Thesaurus terms for ASR training")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("NCI Thesaurus Term Collector for Medical ASR Training")
    print("=" * 70)

    # Load existing terms for dedup
    print("\nLoading existing v2 terms for dedup...")
    existing_terms = load_existing_terms()
    print(f"  Loaded {len(existing_terms):,} existing terms")

    # Load checkpoint
    checkpoint = load_checkpoint() if args.resume else {"completed_queries": [], "collected_codes": []}
    if args.resume and checkpoint["completed_queries"]:
        print(f"  Resuming: {len(checkpoint['completed_queries'])} queries already done")

    collected_codes = set(checkpoint.get("collected_codes", []))

    # ── Search and collect ───────────────────────────────────────────────
    all_terms = []
    seen = set()
    skipped_category = 0
    skipped_dedup = 0
    skipped_existing = 0

    total_queries = len(SEARCH_QUERIES)

    for qi, search_term in enumerate(SEARCH_QUERIES):
        if args.resume and search_term in checkpoint["completed_queries"]:
            continue

        print(f"\n  [{qi+1}/{total_queries}] Searching: \"{search_term}\"")
        concepts = search_concepts(search_term)

        if not concepts:
            print(f"    No results")
            checkpoint["completed_queries"].append(search_term)
            save_checkpoint(checkpoint)
            continue

        batch_new = 0
        for concept in concepts:
            code = concept.get("code", "")
            if code in collected_codes:
                continue

            category = classify_concept(concept)
            if not category:
                skipped_category += 1
                continue

            terms = extract_terms_from_concept(concept, category)
            for t in terms:
                t_lower = t["term"].lower().strip()
                if t_lower in seen:
                    skipped_dedup += 1
                    continue
                if t_lower in existing_terms:
                    skipped_existing += 1
                    continue
                seen.add(t_lower)
                all_terms.append(t)
                batch_new += 1

            collected_codes.add(code)

        print(f"    Found {len(concepts)} concepts, {batch_new} new terms")

        checkpoint["completed_queries"].append(search_term)
        checkpoint["collected_codes"] = list(collected_codes)
        save_checkpoint(checkpoint)

        time.sleep(0.5)  # Be nice to the API

    # ── Also fetch top-level branches for broader coverage ───────────────
    print("\n--- Fetching top-level NCI branches for broader coverage ---")

    # Top-level concept codes for key branches
    branch_codes = {
        "C2991": "Disease or Disorder",       # All diseases
        "C1908": "Drug, Food, Chemical or Biomedical Material",  # Drugs
        "C3262": "Neoplasm",                   # All cancers
        "C25218": "Finding",                   # Clinical findings
        "C25294": "Laboratory Procedure",      # Lab procedures
        "C15329": "Therapeutic Procedure",      # Treatments
    }

    for branch_code, branch_name in branch_codes.items():
        checkpoint_key = f"branch_{branch_code}"
        if args.resume and checkpoint_key in checkpoint["completed_queries"]:
            continue

        print(f"\n  Fetching branch: {branch_name} ({branch_code})")

        # Get children of this branch (first level)
        url = f"{API_BASE}/concept/ncit/{branch_code}/children?include=synonyms,properties"
        data = api_get(url)

        if not data or not isinstance(data, list):
            print(f"    No children found")
            checkpoint["completed_queries"].append(checkpoint_key)
            save_checkpoint(checkpoint)
            continue

        batch_new = 0
        for concept in data:
            code = concept.get("code", "")
            if code in collected_codes:
                continue

            category = classify_concept(concept)
            if not category:
                skipped_category += 1
                continue

            terms = extract_terms_from_concept(concept, category)
            for t in terms:
                t_lower = t["term"].lower().strip()
                if t_lower in seen:
                    skipped_dedup += 1
                    continue
                if t_lower in existing_terms:
                    skipped_existing += 1
                    continue
                seen.add(t_lower)
                all_terms.append(t)
                batch_new += 1

            collected_codes.add(code)

        print(f"    Got {len(data)} children, {batch_new} new terms")

        checkpoint["completed_queries"].append(checkpoint_key)
        checkpoint["collected_codes"] = list(collected_codes)
        save_checkpoint(checkpoint)
        time.sleep(0.5)

    # ── Save ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"--- Results ---")
    print(f"  Total terms collected:     {len(all_terms):,}")
    print(f"  Unique NCI concepts:       {len(collected_codes):,}")
    print(f"  Skipped (no category):     {skipped_category:,}")
    print(f"  Skipped (internal dedup):  {skipped_dedup:,}")
    print(f"  Skipped (exists in v2):    {skipped_existing:,}")

    # Category breakdown
    cat_counts = defaultdict(int)
    for t in all_terms:
        cat_counts[t["category"]] += 1
    print(f"\n  Category breakdown:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat:20s}: {count:,}")

    # Save
    with open(OUT_FILE, "w") as f:
        for term in all_terms:
            f.write(json.dumps(term) + "\n")
    print(f"\n  Saved {len(all_terms):,} terms to {OUT_FILE}")

    # Clean up checkpoint on success
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
    print("\nDone!")


if __name__ == "__main__":
    main()
