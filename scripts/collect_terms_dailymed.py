#!/usr/bin/env python3
"""
Collect natural-language phrases from DailyMed drug labels for ASR training.

DailyMed API (public, no auth): https://dailymed.nlm.nih.gov/dailymed/services/

Extracts from the top ~1000 most-prescribed drugs:
  - Indication phrases   ("for the treatment of hypertension")
  - Side-effect phrases   ("nausea, vomiting, dizziness")
  - Dosage/route phrases  ("administer 25 mg orally twice daily")
  - Contraindications
  - Boxed warnings

Deduplicates against existing RxNorm terms.

Output: training/prep/datasets/terms/dailymed/terms.jsonl
Schema: {"term": "...", "category": "...", "source": "dailymed", "metadata": {...}}

Resume: Saves checkpoint after each drug batch so interrupted runs can resume.

Run: python3 training/scripts/collect_terms_dailymed.py
"""

import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from lxml import etree

# ── Paths ───────────────────────────────────────────────────────────────────
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
OUT_DIR = TERMS_DIR / "dailymed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "terms.jsonl"
CHECKPOINT_FILE = OUT_DIR / ".checkpoint.json"

RXNORM_FILE = TERMS_DIR / "rxnorm/terms.jsonl"

# ── Top prescribed drugs (by US prescription volume, 2024 data) ─────────
# These are the drugs nurses encounter most often. We query DailyMed for
# each one to get rich label text (indications, side effects, dosage, etc.)
TOP_DRUGS = [
    # Cardiovascular
    "lisinopril", "atorvastatin", "amlodipine", "metoprolol",
    "losartan", "hydrochlorothiazide", "furosemide", "carvedilol",
    "spironolactone", "valsartan", "diltiazem", "warfarin",
    "clopidogrel", "apixaban", "rivaroxaban", "digoxin",
    "enalapril", "ramipril", "nifedipine", "hydralazine",
    "isosorbide mononitrate", "nitroglycerin", "amiodarone",
    "metoprolol succinate", "metoprolol tartrate", "propranolol",
    "atenolol", "bisoprolol", "rosuvastatin", "simvastatin",
    "pravastatin", "ezetimibe", "fenofibrate", "gemfibrozil",
    # Diabetes / Endocrine
    "metformin", "insulin glargine", "insulin lispro", "insulin aspart",
    "glipizide", "glyburide", "sitagliptin", "empagliflozin",
    "dapagliflozin", "semaglutide", "liraglutide", "pioglitazone",
    "levothyroxine", "liothyronine", "prednisone", "prednisolone",
    "dexamethasone", "methylprednisolone", "hydrocortisone",
    # Pain / Analgesics
    "acetaminophen", "ibuprofen", "naproxen", "meloxicam",
    "celecoxib", "tramadol", "oxycodone", "hydrocodone",
    "morphine", "fentanyl", "gabapentin", "pregabalin",
    "ketorolac", "lidocaine", "bupivacaine", "diclofenac",
    "cyclobenzaprine", "methocarbamol", "baclofen", "tizanidine",
    # Respiratory
    "albuterol", "fluticasone", "budesonide", "montelukast",
    "tiotropium", "ipratropium", "prednisone", "dexamethasone",
    "guaifenesin", "benzonatate", "theophylline",
    # Psych / Neuro
    "sertraline", "escitalopram", "fluoxetine", "citalopram",
    "venlafaxine", "duloxetine", "bupropion", "mirtazapine",
    "trazodone", "amitriptyline", "quetiapine", "olanzapine",
    "risperidone", "aripiprazole", "haloperidol", "lithium",
    "lorazepam", "diazepam", "alprazolam", "clonazepam",
    "zolpidem", "hydroxyzine", "buspirone", "melatonin",
    "levetiracetam", "lamotrigine", "carbamazepine", "phenytoin",
    "valproic acid", "topiramate", "oxcarbazepine",
    # GI
    "omeprazole", "pantoprazole", "esomeprazole", "famotidine",
    "ondansetron", "promethazine", "metoclopramide", "docusate",
    "polyethylene glycol", "lactulose", "bismuth subsalicylate",
    "sucralfate", "misoprostol",
    # Antibiotics / Anti-infectives
    "amoxicillin", "azithromycin", "cephalexin", "ciprofloxacin",
    "levofloxacin", "doxycycline", "metronidazole", "clindamycin",
    "sulfamethoxazole", "trimethoprim", "nitrofurantoin",
    "vancomycin", "piperacillin", "ceftriaxone", "cefazolin",
    "meropenem", "ampicillin", "gentamicin", "tobramycin",
    "fluconazole", "acyclovir", "oseltamivir",
    # Anticoagulants / Blood
    "heparin", "enoxaparin", "warfarin", "aspirin",
    "clopidogrel", "ticagrelor", "prasugrel",
    "iron sucrose", "ferrous sulfate", "epoetin alfa",
    "filgrastim", "tranexamic acid", "aminocaproic acid",
    # Electrolytes / Fluids
    "potassium chloride", "magnesium oxide", "calcium carbonate",
    "sodium bicarbonate", "sodium chloride", "dextrose",
    "albumin", "lactated ringers",
    # Other common
    "diphenhydramine", "cetirizine", "loratadine", "fexofenadine",
    "montelukast", "epinephrine", "atropine", "naloxone",
    "flumazenil", "dantrolene", "mannitol", "acetylcysteine",
    "alteplase", "tenecteplase", "dopamine", "dobutamine",
    "norepinephrine", "vasopressin", "phenylephrine", "milrinone",
    "nicardipine", "labetalol", "esmolol", "adenosine",
    "amiodarone", "lidocaine", "magnesium sulfate",
    "calcium gluconate", "dextrose 50 percent", "thiamine",
    "folic acid", "vitamin D", "vitamin B12", "multivitamin",
    # Ophth / ENT / Derm
    "ciprofloxacin ophthalmic", "erythromycin ophthalmic",
    "timolol ophthalmic", "latanoprost",
    "mupirocin", "bacitracin", "silver sulfadiazine",
    "triamcinolone", "betamethasone", "clobetasol",
    # Urology
    "tamsulosin", "finasteride", "oxybutynin", "tolterodine",
    # Antiemetics
    "ondansetron", "prochlorperazine", "scopolamine",
    # Sedation / Anesthesia
    "propofol", "midazolam", "ketamine", "etomidate",
    "rocuronium", "succinylcholine", "sugammadex",
    "dexmedetomidine", "remifentanil",
]

# Deduplicate the list
TOP_DRUGS = list(dict.fromkeys(d.lower().strip() for d in TOP_DRUGS))

# ── DailyMed API sections we care about ─────────────────────────────────
# SPL section codes (LOINC) for the data we want
SECTION_MAP = {
    "34067-9": ("indications", "drug_indication"),
    "34084-4": ("adverse_reactions", "side_effect"),
    "34068-7": ("dosage_administration", "dosage_route"),
    "34070-3": ("contraindications", "contraindication"),
    "34066-1": ("boxed_warning", "boxed_warning"),
    "43685-7": ("warnings_precautions", "contraindication"),
}


def api_get(url, retries=3, delay=1.5):
    """Fetch JSON from URL with retries and rate-limit respect."""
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


def load_rxnorm_seen():
    """Load existing RxNorm terms to avoid duplicating bare drug names."""
    seen = set()
    if RXNORM_FILE.exists():
        with open(RXNORM_FILE) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    seen.add(obj["term"].lower().strip())
                except Exception:
                    continue
    print(f"  Loaded {len(seen):,} RxNorm terms for dedup")
    return seen


def load_checkpoint():
    """Load checkpoint to resume from where we left off."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"completed_drugs": [], "terms_count": 0}


def save_checkpoint(checkpoint):
    """Save checkpoint for resume support."""
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)


def extract_phrases(text, category):
    """
    Extract meaningful natural-language phrases from label section text.
    Returns list of cleaned phrases suitable for ASR training.
    """
    if not text:
        return []

    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remove XML entities
    text = re.sub(r'&[a-z]+;', ' ', text)
    # Remove reference markers like [see ...]
    text = re.sub(r'\[see[^\]]*\]', '', text, flags=re.IGNORECASE)
    # Remove section numbers like "5.1", "7.2"
    text = re.sub(r'^\d+\.\d+\s*', '', text, flags=re.MULTILINE)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    phrases = []

    if category == "drug_indication":
        # Look for indication patterns
        patterns = [
            # "indicated for the treatment of X"
            r'(?:is\s+)?indicated\s+for\s+(?:the\s+)?(.+?)(?:\.|;|$)',
            # "for the treatment of X"
            r'for\s+the\s+(?:treatment|management|prevention|prophylaxis|control|relief)\s+of\s+(.+?)(?:\.|;|$)',
            # "to treat X", "to reduce X", "to prevent X"
            r'to\s+(?:treat|reduce|prevent|manage|control|lower|improve)\s+(.+?)(?:\.|;|$)',
            # "used to treat X"
            r'used\s+(?:to\s+)?(?:treat|reduce|prevent|manage|control)\s+(.+?)(?:\.|;|$)',
            # "in patients with X"
            r'in\s+(?:patients?|adults?|children)\s+with\s+(.+?)(?:\.|;|$)',
        ]
        for pat in patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                phrase = match.group(1).strip()
                if 5 < len(phrase) < 200:
                    phrases.append(phrase)

        # Also grab full indication sentences
        for sent in re.split(r'(?<=[.!])\s+', text):
            sent = sent.strip()
            if any(kw in sent.lower() for kw in [
                "indicated", "treatment of", "prevention of",
                "management of", "adjunct", "reduce the risk"
            ]):
                if 15 < len(sent) < 250:
                    phrases.append(sent)

    elif category == "side_effect":
        # Comma-separated side effect lists
        # Look for list patterns: "include X, Y, Z, and W"
        list_pat = r'(?:include|including|such as|were|are|reported)\s*:?\s*(.+?)(?:\.|$)'
        for match in re.finditer(list_pat, text, re.IGNORECASE):
            items_text = match.group(1)
            # Split on commas and "and"
            items = re.split(r',\s*(?:and\s+)?|\s+and\s+', items_text)
            for item in items:
                item = item.strip().strip('.')
                if 3 < len(item) < 80 and not item[0].isdigit():
                    phrases.append(item)

        # Also extract individual side effects from parenthetical percentages
        # "nausea (12%)", "headache (8%)"
        for match in re.finditer(r'([a-zA-Z][a-zA-Z\s]{2,40})\s*\(\d+\.?\d*\s*%\)', text):
            se = match.group(1).strip()
            if 3 < len(se) < 60:
                phrases.append(se)

        # Sentence-level side effects
        for sent in re.split(r'(?<=[.!])\s+', text):
            sent = sent.strip()
            if any(kw in sent.lower() for kw in [
                "adverse", "side effect", "reaction", "reported",
                "common", "frequent", "serious"
            ]):
                if 15 < len(sent) < 200:
                    phrases.append(sent)

    elif category == "dosage_route":
        # Dosage patterns
        patterns = [
            # "25 mg orally twice daily"
            r'(\d+\.?\d*\s*(?:mg|mcg|mL|g|units?|IU)\s+(?:orally|intravenously|subcutaneously|intramuscularly|topically|rectally|sublingually|transdermally|inhaled|nebulized|IV push|IV drip|IM|SC|SQ|PO|PR|SL|TD|INH)(?:\s+(?:once|twice|three times|four times|every|daily|weekly|monthly|hourly|as needed|at bedtime|with meals?|before meals?|after meals?)[\w\s]{0,40})?)',
            # "administer X mg"
            r'(?:administer|give|inject|infuse|take|apply)\s+(.+?)(?:\.|;|$)',
            # "recommended dose is X"
            r'(?:recommended|usual|initial|maximum|starting|maintenance)\s+(?:dose|dosage)\s+(?:is|of)\s+(.+?)(?:\.|;|$)',
        ]
        for pat in patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                phrase = match.group(1).strip() if match.lastindex else match.group(0).strip()
                if 8 < len(phrase) < 200:
                    phrases.append(phrase)

    elif category == "contraindication":
        # Contraindication patterns
        patterns = [
            r'contraindicated\s+in\s+(?:patients?\s+(?:with|who)\s+)?(.+?)(?:\.|;|$)',
            r'(?:should\s+not|must\s+not|do\s+not)\s+(?:be\s+)?(?:used?|administered?|given?)\s+(?:in|to|by)\s+(.+?)(?:\.|;|$)',
            r'(?:hypersensitivity|allergy|allergic)\s+to\s+(.+?)(?:\.|;|$)',
        ]
        for pat in patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                phrase = match.group(1).strip()
                if 5 < len(phrase) < 200:
                    phrases.append(phrase)

        # Full sentences with contraindication keywords
        for sent in re.split(r'(?<=[.!])\s+', text):
            sent = sent.strip()
            if any(kw in sent.lower() for kw in [
                "contraindicated", "should not", "must not",
                "do not use", "hypersensitivity"
            ]):
                if 15 < len(sent) < 250:
                    phrases.append(sent)

    elif category == "boxed_warning":
        # Full sentences from boxed warnings
        for sent in re.split(r'(?<=[.!])\s+', text):
            sent = sent.strip()
            if 15 < len(sent) < 300:
                phrases.append(sent)

    # Clean up all phrases
    cleaned = []
    for p in phrases:
        p = re.sub(r'\s+', ' ', p).strip()
        p = re.sub(r'^[\s,;:]+|[\s,;:]+$', '', p)
        # Skip if too short, too long, or just numbers
        if len(p) < 5 or len(p) > 250:
            continue
        # Skip if mostly non-alpha (tables, numeric data)
        alpha_ratio = sum(c.isalpha() for c in p) / max(len(p), 1)
        if alpha_ratio < 0.5:
            continue
        cleaned.append(p)

    return cleaned


def search_dailymed_drug(drug_name):
    """Search DailyMed for a drug and return its SPL setids."""
    url = (
        f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
        f"?drug_name={quote(drug_name)}&pagesize=5"
    )
    data = api_get(url)
    if not data or "data" not in data:
        return []
    return [item.get("setid") for item in data["data"] if item.get("setid")]


def fetch_xml(url, retries=3, delay=1.5):
    """Fetch raw bytes from URL with retries."""
    for attempt in range(retries):
        try:
            req = Request(url, headers={
                "User-Agent": "IntelMedica-Research/1.0 (medical ASR training)",
            })
            with urlopen(req, timeout=45) as resp:
                return resp.read()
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
        except (URLError, Exception):
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                return None


def get_spl_sections(setid):
    """Get SPL label via XML endpoint and extract relevant sections."""
    url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
    xml_data = fetch_xml(url)
    if not xml_data:
        return {}

    try:
        tree = etree.fromstring(xml_data)
    except Exception:
        return {}

    ns = {"h": "urn:hl7-org:v3"}
    sections = {}

    for sec in tree.iter("{urn:hl7-org:v3}section"):
        code_el = sec.find("h:code", ns)
        if code_el is None:
            continue
        code = code_el.get("code", "")
        if code in SECTION_MAP:
            section_name, _ = SECTION_MAP[code]
            # Get ALL text recursively from section (including sub-sections)
            full_text = etree.tostring(sec, method="text", encoding="unicode")
            full_text = re.sub(r"\s+", " ", full_text).strip()
            if full_text and len(full_text) > 20:
                sections[section_name] = full_text

    return sections


def main():
    print("\n" + "=" * 70)
    print("DailyMed Term Collector — Natural Language Phrases from Drug Labels")
    print("=" * 70)

    # Load dedup sets
    rxnorm_seen = load_rxnorm_seen()
    checkpoint = load_checkpoint()
    completed = set(checkpoint.get("completed_drugs", []))

    remaining = [d for d in TOP_DRUGS if d not in completed]
    print(f"  {len(TOP_DRUGS)} target drugs, {len(completed)} already done, {len(remaining)} remaining")

    # Load existing terms if resuming
    all_terms = []
    seen_terms = set()
    if OUT_FILE.exists() and len(completed) > 0:
        with open(OUT_FILE) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    all_terms.append(obj)
                    seen_terms.add(obj["term"].lower().strip())
                except Exception:
                    continue
        print(f"  Loaded {len(all_terms):,} existing terms from previous run")

    # Section name -> category mapping
    section_to_category = {
        "indications": "drug_indication",
        "adverse_reactions": "side_effect",
        "dosage_administration": "dosage_route",
        "contraindications": "contraindication",
        "boxed_warning": "boxed_warning",
        "warnings_precautions": "contraindication",
    }

    batch_new = 0

    for i, drug in enumerate(remaining):
        print(f"\n  [{i+1}/{len(remaining)}] {drug}...")

        # Search for SPL entries
        setids = search_dailymed_drug(drug)
        if not setids:
            print(f"    No SPLs found, skipping")
            completed.add(drug)
            continue

        drug_terms = 0
        # Process the first (most relevant) SPL
        setid = setids[0]
        sections = get_spl_sections(setid)

        if not sections:
            print(f"    No parseable sections in SPL {setid}")
            completed.add(drug)
            time.sleep(0.5)
            continue

        for section_name, text in sections.items():
            category = section_to_category.get(section_name)
            if not category:
                continue

            phrases = extract_phrases(text, category)
            for phrase in phrases:
                phrase_lower = phrase.lower().strip()
                # Skip if it is just a bare drug name we already have
                if phrase_lower in rxnorm_seen:
                    continue
                if phrase_lower in seen_terms:
                    continue

                seen_terms.add(phrase_lower)
                term_obj = {
                    "term": phrase,
                    "category": category,
                    "source": "dailymed",
                    "metadata": {
                        "setid": setid,
                        "section": section_name,
                        "drug": drug,
                    }
                }
                all_terms.append(term_obj)
                drug_terms += 1

        batch_new += drug_terms
        print(f"    Extracted {drug_terms} phrases from {len(sections)} sections")

        completed.add(drug)

        # Save checkpoint every 25 drugs
        if (i + 1) % 25 == 0:
            # Write all terms
            with open(OUT_FILE, "w") as f:
                for t in all_terms:
                    f.write(json.dumps(t) + "\n")
            save_checkpoint({
                "completed_drugs": list(completed),
                "terms_count": len(all_terms),
            })
            print(f"    --- Checkpoint: {len(all_terms):,} total terms, {len(completed)}/{len(TOP_DRUGS)} drugs ---")

        # Rate limiting: be polite to NLM
        time.sleep(0.8)

    # Final save
    with open(OUT_FILE, "w") as f:
        for t in all_terms:
            f.write(json.dumps(t) + "\n")
    save_checkpoint({
        "completed_drugs": list(completed),
        "terms_count": len(all_terms),
    })

    # Remove checkpoint on completion
    if len(completed) >= len(TOP_DRUGS):
        CHECKPOINT_FILE.unlink(missing_ok=True)

    # Stats
    cat_counts = defaultdict(int)
    for t in all_terms:
        cat_counts[t["category"]] += 1

    print(f"\n{'=' * 70}")
    print(f"DailyMed collection complete!")
    print(f"  Total terms: {len(all_terms):,}")
    print(f"  Drugs processed: {len(completed)}/{len(TOP_DRUGS)}")
    print(f"  By category:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat}: {count:,}")
    print(f"  Output: {OUT_FILE}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
