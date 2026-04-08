#!/usr/bin/env python3
"""
Step 1: Collect medical terms from multiple free APIs and local databases.

Sources:
  1. RxNorm (public API)        — drug names, dosages, generic/brand
  2. FDA openFDA (public API)   — drug labels, adverse events, active ingredients
  3. ICD-10-CM (local files)    — diagnosis codes/descriptions (already have)
  4. LOINC (local JSON)         — lab test names
  5. Medical abbreviations      — clinical abbreviations (local CSV files)
  6. Nursing-specific terms     — vitals, assessments, procedures (hand-curated)
  7. FDA adverse events API     — side effects / adverse reactions

Output: training/prep/datasets/terms/<source>/*.jsonl
Each line: {"term": "...", "category": "...", "source": "...", "metadata": {...}}

Run: python3 training/scripts/collect_terms_v2.py
"""
import json, csv, time, os, sys, re, zipfile
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from collections import defaultdict

# ── Paths ────────────────────────────────────────────────────────────────────
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
TERMS_DIR.mkdir(parents=True, exist_ok=True)

BASE_CODES = Path(os.environ.get("ABBREV_DIR", REPO / "data" / "abbreviations"))
ABBREV_DATA = BASE_CODES / "medical-abbreviations/lisavirginia-clinical-abbreviations-c2530a6/code/data"
ICD_DIR = BASE_CODES / "icd10"
NDC_DIR = BASE_CODES / "fda-ndc"
LOINC_FILE = BASE_CODES / "loinc/loinc-top-500.json"

# Load v1 sentences to avoid duplicating the same terms
V1_SENTENCES = REPO / "training/prep/datasets/sentences.jsonl"
v1_texts = set()
if V1_SENTENCES.exists():
    with open(V1_SENTENCES) as f:
        for line in f:
            obj = json.loads(line)
            v1_texts.add(obj["text"].lower().strip())
    print(f"Loaded {len(v1_texts):,} v1 sentences for dedup")

# Track all collected terms
all_terms = defaultdict(list)
stats = defaultdict(int)


def save_terms(source_name, terms_list):
    """Save terms to JSONL file."""
    out_dir = TERMS_DIR / source_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "terms.jsonl"
    with open(out_file, "w") as f:
        for term in terms_list:
            f.write(json.dumps(term) + "\n")
    print(f"  Saved {len(terms_list):,} terms to {out_file}")
    stats[source_name] = len(terms_list)


def api_get(url, retries=3, delay=1.0):
    """Fetch JSON from URL with retries."""
    from urllib.parse import quote
    # Encode spaces and special chars in the URL path/query
    # Split at ? to handle query params
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": "IntelMedica-Research/1.0"})
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read())
        except (URLError, HTTPError, Exception) as e:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                # Silently fail for non-critical APIs
                return None


# ══════════════════════════════════════════════════════════════════════════════
# 1. RxNorm — Drug names (generic, brand, dosage forms)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== 1. RxNorm API — Drug Names ===")
rxnorm_terms = []
seen_rx = set()

# Get all drug names by term type
# SBD = Semantic Branded Drug, SCD = Semantic Clinical Drug
# IN = Ingredient, BN = Brand Name, DF = Dose Form
for tty in ["IN", "BN", "SCD", "SBD", "DF", "SCDC", "SBDC"]:
    print(f"  Fetching RxNorm tty={tty}...")
    data = api_get(f"https://rxnav.nlm.nih.gov/REST/allconcepts.json?tty={tty}")
    if not data:
        continue
    concepts = data.get("minConceptGroup", {}).get("minConcept", [])
    count = 0
    for c in concepts:
        name = c.get("name", "").strip()
        rxcui = c.get("rxcui", "")
        if not name or len(name) < 3 or len(name) > 200:
            continue
        name_lower = name.lower()
        if name_lower in seen_rx:
            continue
        seen_rx.add(name_lower)
        rxnorm_terms.append({
            "term": name,
            "category": "drug",
            "source": "rxnorm",
            "metadata": {"tty": tty, "rxcui": rxcui}
        })
        count += 1
    print(f"    {tty}: {count:,} unique terms")
    time.sleep(0.5)  # Be nice to the API

# Get drug interactions (common interacting pairs)
print("  Fetching common drug interactions...")
interaction_terms = []
# Sample some common drugs for interaction data
common_rxcuis = []
data = api_get("https://rxnav.nlm.nih.gov/REST/allconcepts.json?tty=IN")
if data:
    concepts = data.get("minConceptGroup", {}).get("minConcept", [])
    # Take first 200 ingredients for interaction lookup
    common_rxcuis = [c["rxcui"] for c in concepts[:200] if c.get("rxcui")]

for i, rxcui in enumerate(common_rxcuis[:50]):  # Limit to 50 lookups
    data = api_get(f"https://rxnav.nlm.nih.gov/REST/interaction/interaction.json?rxcui={rxcui}&sources=DrugBank")
    if not data:
        continue
    groups = data.get("interactionTypeGroup", [])
    for g in groups:
        for itype in g.get("interactionType", []):
            for pair in itype.get("interactionPair", [])[:5]:  # limit per drug
                desc = pair.get("description", "").strip()
                if desc and len(desc) > 10 and len(desc) < 300:
                    if desc.lower() not in seen_rx:
                        seen_rx.add(desc.lower())
                        rxnorm_terms.append({
                            "term": desc,
                            "category": "drug_interaction",
                            "source": "rxnorm",
                            "metadata": {"rxcui": rxcui}
                        })
    if (i + 1) % 10 == 0:
        print(f"    Interactions: processed {i+1}/50 drugs...")
    time.sleep(0.3)

save_terms("rxnorm", rxnorm_terms)

# ══════════════════════════════════════════════════════════════════════════════
# 2. FDA openFDA — Drug labels, adverse events, active ingredients
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== 2. FDA openFDA API — Drug Data ===")
fda_terms = []
seen_fda = set()

# 2a. Drug adverse events — side effects
print("  Fetching FDA adverse event terms...")
for skip in range(0, 5000, 100):
    data = api_get(f"https://api.fda.gov/drug/event.json?limit=100&skip={skip}")
    if not data:
        break
    for result in data.get("results", []):
        # Patient reactions
        for reaction in result.get("patient", {}).get("reaction", []):
            term = reaction.get("reactionmeddrapt", "").strip()
            if term and len(term) > 3 and len(term) < 150:
                term_lower = term.lower()
                if term_lower not in seen_fda:
                    seen_fda.add(term_lower)
                    fda_terms.append({
                        "term": term,
                        "category": "side_effect",
                        "source": "fda_adverse_events",
                        "metadata": {}
                    })
        # Drug names from adverse events
        for drug in result.get("patient", {}).get("drug", []):
            name = drug.get("medicinalproduct", "").strip()
            if name and len(name) > 2 and len(name) < 100:
                name_lower = name.lower()
                if name_lower not in seen_fda:
                    seen_fda.add(name_lower)
                    fda_terms.append({
                        "term": name,
                        "category": "drug",
                        "source": "fda_adverse_events",
                        "metadata": {"indication": drug.get("drugindication", "")}
                    })
    time.sleep(0.3)
    if (skip // 100 + 1) % 10 == 0:
        print(f"    Processed {skip + 100} adverse event records...")

# 2b. Drug labels — indications, warnings, dosage info
print("  Fetching FDA drug label terms...")
for skip in range(0, 3000, 100):
    data = api_get(f"https://api.fda.gov/drug/label.json?limit=100&skip={skip}")
    if not data:
        break
    for result in data.get("results", []):
        openfda = result.get("openfda", {})
        # Brand names
        for name in openfda.get("brand_name", []):
            name = name.strip()
            if name and 2 < len(name) < 100:
                nl = name.lower()
                if nl not in seen_fda:
                    seen_fda.add(nl)
                    fda_terms.append({
                        "term": name,
                        "category": "drug",
                        "source": "fda_labels",
                        "metadata": {}
                    })
        # Generic names
        for name in openfda.get("generic_name", []):
            name = name.strip()
            if name and 2 < len(name) < 100:
                nl = name.lower()
                if nl not in seen_fda:
                    seen_fda.add(nl)
                    fda_terms.append({
                        "term": name,
                        "category": "drug",
                        "source": "fda_labels",
                        "metadata": {}
                    })
        # Active ingredients
        for name in openfda.get("substance_name", []):
            name = name.strip()
            if name and 2 < len(name) < 100:
                nl = name.lower()
                if nl not in seen_fda:
                    seen_fda.add(nl)
                    fda_terms.append({
                        "term": name,
                        "category": "active_ingredient",
                        "source": "fda_labels",
                        "metadata": {}
                    })
        # Routes of administration
        for route in openfda.get("route", []):
            route = route.strip()
            if route and 2 < len(route) < 60:
                rl = route.lower()
                if rl not in seen_fda:
                    seen_fda.add(rl)
                    fda_terms.append({
                        "term": route,
                        "category": "route_of_admin",
                        "source": "fda_labels",
                        "metadata": {}
                    })
        # Warnings (extract key phrases)
        for warning_text in result.get("warnings", []):
            # Extract noun phrases from warnings
            for phrase in re.findall(r'(?:severe|serious|life-threatening|fatal|allergic)\s+[\w\s]{5,40}', warning_text.lower()):
                phrase = phrase.strip()
                if phrase not in seen_fda:
                    seen_fda.add(phrase)
                    fda_terms.append({
                        "term": phrase,
                        "category": "warning",
                        "source": "fda_labels",
                        "metadata": {}
                    })
    time.sleep(0.3)
    if (skip // 100 + 1) % 10 == 0:
        print(f"    Processed {skip + 100} drug labels...")

save_terms("fda", fda_terms)

# ══════════════════════════════════════════════════════════════════════════════
# 3. LOINC — Lab test names (local file)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== 3. LOINC — Lab Tests (local) ===")
loinc_terms = []
seen_loinc = set()

if LOINC_FILE.exists():
    with open(LOINC_FILE) as f:
        data = json.load(f)
    # Structure: [total_count, [code_list], null, [[code, long_name, ?, ?, short_name], ...]]
    details = data[3] if len(data) > 3 else []
    for entry in details:
        if not isinstance(entry, list) or len(entry) < 2:
            continue
        code = entry[0]
        long_name = entry[1].strip() if entry[1] else ""
        short_name = entry[4].strip() if len(entry) > 4 and entry[4] else ""

        for name in [long_name, short_name]:
            if name and len(name) > 5 and len(name) < 150:
                nl = name.lower()
                if nl not in seen_loinc:
                    seen_loinc.add(nl)
                    loinc_terms.append({
                        "term": name,
                        "category": "lab_test",
                        "source": "loinc",
                        "metadata": {"code": code}
                    })
    print(f"  Loaded {len(loinc_terms):,} LOINC terms from local file")

# LOINC FHIR API requires auth -- skip it, local file has enough
print("  (LOINC API requires auth -- using local data only)")

save_terms("loinc", loinc_terms)

# ══════════════════════════════════════════════════════════════════════════════
# 4. Medical Abbreviations (local files — NOT already in v1)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== 4. Medical Abbreviations (local, new terms only) ===")
abbrev_terms = []
seen_abbrev = set()

# Process Train2-Train5 (Train1 was used in v1)
for fname in ["Train2.csv", "Train3.csv", "Train4.csv", "Train5.csv"]:
    fpath = ABBREV_DATA / fname
    if not fpath.exists():
        continue
    try:
        with open(fpath, encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="|")
            for row in reader:
                sf = ""
                lf = ""
                for k, v in row.items():
                    if k and "SF" in k.upper():
                        sf = (v or "").strip()
                    if k and "LF" in k.upper():
                        lf = (v or "").strip()
                if not sf and not lf:
                    # Try positional
                    vals = list(row.values())
                    if len(vals) >= 2:
                        sf = (vals[0] or "").strip()
                        lf = (vals[1] or "").strip()

                if sf and lf and len(lf) > 4 and len(lf) < 120:
                    nl = lf.lower()
                    if nl not in seen_abbrev:
                        seen_abbrev.add(nl)
                        abbrev_terms.append({
                            "term": lf,
                            "category": "abbreviation",
                            "source": "clinical_abbreviations",
                            "metadata": {"short_form": sf, "file": fname}
                        })
    except Exception as e:
        print(f"  Warning: {fname}: {e}")

# Also add common nursing-specific abbreviations not in the dataset
NURSING_ABBREVS = {
    "ADL": "activities of daily living",
    "AMA": "against medical advice",
    "BID": "twice daily",
    "BM": "bowel movement",
    "BRP": "bathroom privileges",
    "BSC": "bedside commode",
    "CBR": "complete bed rest",
    "CNA": "certified nursing assistant",
    "DAT": "diet as tolerated",
    "DNR": "do not resuscitate",
    "DVT": "deep vein thrombosis",
    "EBL": "estimated blood loss",
    "ETOH": "ethanol alcohol",
    "FBS": "fasting blood sugar",
    "GCS": "Glasgow coma scale",
    "HOB": "head of bed",
    "I&O": "intake and output",
    "IS": "incentive spirometry",
    "IV": "intravenous",
    "KVO": "keep vein open",
    "LPN": "licensed practical nurse",
    "MAR": "medication administration record",
    "NAD": "no acute distress",
    "NPO": "nothing by mouth",
    "OOB": "out of bed",
    "PCA": "patient controlled analgesia",
    "PERRLA": "pupils equal round reactive to light and accommodation",
    "PIV": "peripheral intravenous",
    "PO": "by mouth",
    "PRN": "as needed",
    "PT": "physical therapy",
    "QID": "four times daily",
    "RN": "registered nurse",
    "ROM": "range of motion",
    "SBAR": "situation background assessment recommendation",
    "SCD": "sequential compression device",
    "SOAP": "subjective objective assessment plan",
    "SOB": "shortness of breath",
    "STAT": "immediately",
    "TID": "three times daily",
    "TKO": "to keep open",
    "UAP": "unlicensed assistive personnel",
    "URI": "upper respiratory infection",
    "UTI": "urinary tract infection",
    "VS": "vital signs",
    "WNL": "within normal limits",
    "AAOx3": "alert and oriented times three",
    "AAOx4": "alert and oriented times four",
    "CBG": "capillary blood glucose",
    "CHF": "congestive heart failure",
    "COPD": "chronic obstructive pulmonary disease",
    "DM": "diabetes mellitus",
    "HTN": "hypertension",
    "MI": "myocardial infarction",
    "NKDA": "no known drug allergies",
    "NKA": "no known allergies",
    "OT": "occupational therapy",
    "RT": "respiratory therapy",
    "SLP": "speech language pathology",
    "PICC": "peripherally inserted central catheter",
    "CVC": "central venous catheter",
    "NG": "nasogastric",
    "PEG": "percutaneous endoscopic gastrostomy",
    "JP": "Jackson-Pratt drain",
    "CT": "chest tube",
    "Foley": "Foley catheter",
    "SpO2": "oxygen saturation",
    "HR": "heart rate",
    "BP": "blood pressure",
    "RR": "respiratory rate",
    "T": "temperature",
    "BMI": "body mass index",
    "BGL": "blood glucose level",
    "ABG": "arterial blood gas",
    "CBC": "complete blood count",
    "BMP": "basic metabolic panel",
    "CMP": "comprehensive metabolic panel",
    "PT/INR": "prothrombin time and international normalized ratio",
    "BUN": "blood urea nitrogen",
    "WBC": "white blood cell count",
    "RBC": "red blood cell count",
    "Hgb": "hemoglobin",
    "Hct": "hematocrit",
    "PLT": "platelet count",
    "ESR": "erythrocyte sedimentation rate",
    "CRP": "C-reactive protein",
    "HbA1c": "glycated hemoglobin",
    "LDH": "lactate dehydrogenase",
    "CPK": "creatine phosphokinase",
    "AST": "aspartate aminotransferase",
    "ALT": "alanine aminotransferase",
    "ALP": "alkaline phosphatase",
    "GGT": "gamma-glutamyl transferase",
    "TSH": "thyroid stimulating hormone",
    "PSA": "prostate specific antigen",
    "BNP": "brain natriuretic peptide",
    "D-dimer": "D-dimer fibrin degradation product",
    "ABX": "antibiotics",
    "NSAID": "nonsteroidal anti-inflammatory drug",
    "ACE": "angiotensin converting enzyme",
    "ARB": "angiotensin receptor blocker",
    "SSRI": "selective serotonin reuptake inhibitor",
    "PPI": "proton pump inhibitor",
    "TPA": "tissue plasminogen activator",
}

for sf, lf in NURSING_ABBREVS.items():
    nl = lf.lower()
    if nl not in seen_abbrev:
        seen_abbrev.add(nl)
        abbrev_terms.append({
            "term": lf,
            "category": "abbreviation",
            "source": "nursing_abbreviations",
            "metadata": {"short_form": sf}
        })

save_terms("abbreviations", abbrev_terms)

# ══════════════════════════════════════════════════════════════════════════════
# 5. Nursing-Specific Terms (hand-curated)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== 5. Nursing-Specific Terminology ===")
nursing_terms = []

# Vital signs terms
VITALS = [
    "blood pressure one twenty over eighty",
    "blood pressure one forty over ninety",
    "blood pressure ninety over sixty",
    "blood pressure systolic one hundred ten",
    "blood pressure diastolic seventy-five",
    "heart rate seventy-two beats per minute",
    "heart rate one hundred ten beats per minute",
    "heart rate forty-eight beats per minute",
    "respiratory rate eighteen breaths per minute",
    "respiratory rate twenty-four breaths per minute",
    "respiratory rate thirty-two breaths per minute",
    "temperature ninety-eight point six degrees Fahrenheit",
    "temperature one hundred point four degrees Fahrenheit",
    "temperature one hundred two point one degrees Fahrenheit",
    "temperature thirty-seven degrees Celsius",
    "temperature thirty-nine point two degrees Celsius",
    "oxygen saturation ninety-eight percent on room air",
    "oxygen saturation ninety-two percent on two liters nasal cannula",
    "oxygen saturation eighty-eight percent on four liters",
    "oxygen saturation ninety-five percent on high flow nasal cannula",
    "pain level seven out of ten",
    "pain level three out of ten",
    "pain level zero out of ten",
    "blood glucose one hundred twenty milligrams per deciliter",
    "blood glucose two hundred fifty milligrams per deciliter",
    "blood glucose sixty-five milligrams per deciliter",
    "blood glucose forty-two milligrams per deciliter",
    "weight seventy-five kilograms",
    "weight one hundred sixty-five pounds",
    "height five feet ten inches",
    "body mass index twenty-four point five",
    "intake one thousand two hundred milliliters",
    "output eight hundred milliliters",
    "Glasgow coma scale fifteen",
    "Glasgow coma scale eight",
    "Braden scale score sixteen",
    "Morse fall risk score forty-five",
    "NIHSS score four",
    "APGAR score eight at one minute",
    "APGAR score nine at five minutes",
]

for v in VITALS:
    nursing_terms.append({
        "term": v,
        "category": "vitals",
        "source": "nursing_curated",
        "metadata": {}
    })

# Assessment terms
ASSESSMENTS = [
    "alert and oriented times four",
    "alert and oriented times three",
    "lethargic but arousable to voice",
    "obtunded responding to painful stimuli only",
    "pupils equal round and reactive to light and accommodation",
    "right pupil four millimeters reactive",
    "left pupil three millimeters sluggish",
    "bilateral pupil dilation fixed",
    "lungs clear to auscultation bilaterally",
    "lungs diminished breath sounds bilateral bases",
    "coarse crackles in the right lower lobe",
    "wheezing bilateral upper lobes",
    "rhonchi cleared with coughing",
    "stridor on inspiration",
    "regular rate and rhythm",
    "irregular rhythm with occasional premature ventricular contractions",
    "S1 S2 heart sounds present no murmur",
    "grade two out of six systolic murmur at the apex",
    "tachycardic at one hundred twenty beats per minute",
    "bradycardic at forty-five beats per minute",
    "abdomen soft non-tender non-distended",
    "abdomen distended with positive bowel sounds in all four quadrants",
    "abdomen rigid and guarding in the right lower quadrant",
    "rebound tenderness in the left lower quadrant",
    "bowel sounds hypoactive",
    "bowel sounds absent in all four quadrants",
    "skin warm dry and intact",
    "skin cool and diaphoretic",
    "skin pale and mottled",
    "skin jaundiced",
    "skin tenting present indicating dehydration",
    "capillary refill less than two seconds",
    "capillary refill greater than three seconds",
    "peripheral pulses two plus bilateral",
    "dorsalis pedis pulse one plus on the left",
    "posterior tibial pulse absent on the right",
    "two plus pitting edema bilateral lower extremities",
    "three plus pitting edema right lower extremity",
    "no edema noted",
    "surgical incision clean dry and intact",
    "wound bed is granulating with pink tissue",
    "wound has yellow slough at the base",
    "wound has necrotic tissue requiring debridement",
    "stage two pressure injury to the sacrum measuring three by four centimeters",
    "stage three pressure injury to the right heel",
    "unstageable pressure injury to the left trochanter",
    "deep tissue injury suspected",
    "wound tunneling two centimeters at the twelve o'clock position",
    "wound undermining one centimeter at the three o'clock position",
    "serosanguineous drainage moderate amount on dressing",
    "purulent drainage noted from the wound",
    "Jackson-Pratt drain output thirty milliliters serous fluid",
    "chest tube to suction at negative twenty centimeters water",
    "chest tube draining one hundred milliliters serosanguineous",
    "nasogastric tube to low intermittent suction",
    "Foley catheter patent draining clear yellow urine",
    "Foley catheter output two hundred fifty milliliters this shift",
    "intravenous site right forearm no redness or swelling",
    "PICC line right upper arm dressing clean dry intact",
    "central line triple lumen right internal jugular",
    "patient ambulated fifty feet with physical therapy",
    "patient transferred from bed to chair with moderate assist times two",
    "patient on strict bed rest per physician order",
    "patient using incentive spirometer reaching one thousand milliliters",
    "sequential compression devices applied bilateral lower extremities",
    "fall risk precautions in place bed alarm activated",
    "restraints applied per physician order bilateral wrist soft",
    "one to one sitter at bedside for patient safety",
    "suicide precautions initiated per psychiatry consult",
]

for a in ASSESSMENTS:
    nursing_terms.append({
        "term": a,
        "category": "assessment",
        "source": "nursing_curated",
        "metadata": {}
    })

# Procedures
PROCEDURES = [
    "inserted eighteen gauge peripheral intravenous catheter in the right antecubital fossa",
    "inserted twenty gauge peripheral intravenous catheter in the left hand",
    "flushed intravenous line with ten milliliters normal saline",
    "initiated normal saline infusion at one hundred twenty-five milliliters per hour",
    "hung lactated Ringer's solution at two hundred milliliters per hour",
    "administered one unit packed red blood cells over four hours",
    "performed blood glucose check via fingerstick",
    "administered insulin per sliding scale",
    "inserted Foley catheter size sixteen French without difficulty",
    "performed straight catheterization obtained three hundred milliliters clear yellow urine",
    "performed nasogastric tube insertion and confirmed placement by x-ray",
    "performed nasopharyngeal suctioning clearing moderate amount thick yellow secretions",
    "performed oral suctioning",
    "performed endotracheal suctioning at twelve centimeters",
    "repositioned endotracheal tube and secured at twenty-two centimeters at the lip",
    "performed wound care with normal saline irrigation and applied wound vac",
    "changed dressing on central line using sterile technique",
    "performed tracheostomy care and replaced inner cannula",
    "applied oxygen via nasal cannula at two liters per minute",
    "applied high flow nasal cannula at forty liters per minute with FiO2 sixty percent",
    "placed patient on non-rebreather mask at fifteen liters per minute",
    "initiated continuous pulse oximetry monitoring",
    "initiated cardiac telemetry monitoring",
    "placed patient on twelve lead electrocardiogram",
    "performed chest compressions as part of code blue response",
    "administered epinephrine one milligram intravenous push during code",
    "performed bag valve mask ventilation",
    "assisted with intubation size seven point five endotracheal tube",
    "verified endotracheal tube placement by end-tidal CO2 and bilateral breath sounds",
    "performed bladder scan with result of four hundred fifty milliliters",
    "obtained blood cultures times two from peripheral sites",
    "obtained arterial blood gas from left radial artery",
    "applied sequential compression devices for DVT prophylaxis",
    "administered subcutaneous heparin five thousand units for DVT prophylaxis",
    "applied cold compress to right ankle for swelling",
    "elevated right lower extremity on two pillows",
    "turned and repositioned patient every two hours",
    "performed passive range of motion exercises to bilateral upper extremities",
    "applied pressure ulcer prevention mattress",
]

for p in PROCEDURES:
    nursing_terms.append({
        "term": p,
        "category": "procedure",
        "source": "nursing_curated",
        "metadata": {}
    })

# Medication administration phrases
MED_ADMIN = [
    "metoprolol twenty-five milligrams by mouth twice daily",
    "lisinopril ten milligrams by mouth once daily",
    "amlodipine five milligrams by mouth at bedtime",
    "metformin five hundred milligrams by mouth twice daily with meals",
    "insulin glargine twenty units subcutaneous at bedtime",
    "insulin lispro four units subcutaneous before meals",
    "heparin drip at eight hundred units per hour titrate to aPTT",
    "warfarin five milligrams by mouth daily",
    "enoxaparin forty milligrams subcutaneous once daily",
    "aspirin eighty-one milligrams by mouth daily",
    "clopidogrel seventy-five milligrams by mouth daily",
    "atorvastatin forty milligrams by mouth at bedtime",
    "omeprazole twenty milligrams by mouth before breakfast",
    "pantoprazole forty milligrams intravenous every twelve hours",
    "ondansetron four milligrams intravenous every six hours as needed for nausea",
    "morphine two milligrams intravenous push every four hours as needed for pain",
    "hydromorphone naught point five milligrams intravenous every three hours",
    "acetaminophen six hundred fifty milligrams by mouth every six hours",
    "ibuprofen four hundred milligrams by mouth every eight hours with food",
    "ketorolac fifteen milligrams intravenous every six hours for forty-eight hours maximum",
    "vancomycin one gram intravenous every twelve hours",
    "ceftriaxone two grams intravenous once daily",
    "piperacillin tazobactam three point three seven five grams intravenous every eight hours",
    "azithromycin five hundred milligrams intravenous once daily",
    "meropenem one gram intravenous every eight hours",
    "fluconazole two hundred milligrams intravenous once daily",
    "furosemide forty milligrams intravenous push",
    "potassium chloride twenty milliequivalents by mouth twice daily",
    "magnesium sulfate two grams intravenous over two hours",
    "calcium gluconate one gram intravenous over thirty minutes",
    "normal saline one liter intravenous bolus over one hour",
    "dextrose five percent in half normal saline at seventy-five milliliters per hour",
    "albumin twenty-five percent one hundred milliliters intravenous over four hours",
    "propofol infusion at twenty micrograms per kilogram per minute",
    "midazolam two milligrams intravenous for procedural sedation",
    "fentanyl fifty micrograms intravenous push for pain",
    "hydrochlorothiazide twenty-five milligrams by mouth daily",
    "gabapentin three hundred milligrams by mouth three times daily",
    "duloxetine sixty milligrams by mouth daily",
    "sertraline one hundred milligrams by mouth daily",
    "lorazepam naught point five milligrams by mouth every eight hours as needed for anxiety",
    "diphenhydramine twenty-five milligrams by mouth at bedtime for sleep",
    "docusate sodium one hundred milligrams by mouth twice daily",
    "bisacodyl ten milligrams rectal suppository as needed for constipation",
    "albuterol two point five milligrams via nebulizer every four hours as needed",
    "ipratropium naught point five milligrams via nebulizer every six hours",
    "prednisone forty milligrams by mouth daily taper over five days",
    "methylprednisolone one hundred twenty-five milligrams intravenous once",
    "norepinephrine infusion titrating to mean arterial pressure greater than sixty-five",
    "vasopressin naught point zero four units per minute continuous infusion",
]

for m in MED_ADMIN:
    nursing_terms.append({
        "term": m,
        "category": "medication_admin",
        "source": "nursing_curated",
        "metadata": {}
    })

# SBAR handoff phrases
SBAR_PHRASES = [
    "This is nurse Johnson calling from four west about patient in room four twelve.",
    "The situation is the patient is experiencing acute onset chest pain radiating to the left arm.",
    "The situation is the patient's blood pressure has dropped to eighty over fifty.",
    "The situation is the patient is febrile with a temperature of one hundred three point two.",
    "Background: patient is a sixty-seven year old male admitted for community-acquired pneumonia.",
    "Background: patient is a forty-two year old female post-operative day one from total knee replacement.",
    "Background: patient has a history of congestive heart failure, diabetes type two, and chronic kidney disease stage three.",
    "Background: patient was admitted two days ago for acute exacerbation of COPD.",
    "Assessment: I believe the patient is developing sepsis based on elevated lactate and white blood cell count.",
    "Assessment: the patient's pain is not adequately controlled despite current regimen.",
    "Assessment: the patient appears to be in fluid overload with increasing crackles and peripheral edema.",
    "Assessment: I am concerned about a possible pulmonary embolism given the acute onset dyspnea and tachycardia.",
    "Recommendation: I recommend an urgent bedside echocardiogram.",
    "Recommendation: I would like to increase the pain medication frequency.",
    "Recommendation: I suggest we obtain a stat CT angiogram of the chest.",
    "Recommendation: patient needs to be transferred to the intensive care unit for closer monitoring.",
    "I am requesting a rapid response for this patient.",
    "The patient meets criteria for early sepsis intervention bundle.",
    "The patient's condition has changed significantly in the last hour.",
    "I need a physician at bedside to assess the patient.",
]

for s in SBAR_PHRASES:
    nursing_terms.append({
        "term": s,
        "category": "sbar_handoff",
        "source": "nursing_curated",
        "metadata": {}
    })

# Wound care documentation
WOUND_CARE = [
    "wound measured three by four by one point five centimeters",
    "wound bed is one hundred percent granulation tissue",
    "wound bed is seventy percent granulation thirty percent slough",
    "wound bed is fifty percent necrotic tissue",
    "periwound skin is intact with mild erythema",
    "periwound skin is macerated",
    "wound irrigated with normal saline",
    "wound packed with iodoform gauze",
    "wound vac applied at negative one hundred twenty-five millimeters of mercury",
    "wound vac canister changed output one hundred milliliters serosanguineous",
    "silver alginate dressing applied to wound bed",
    "hydrocolloid dressing applied over wound",
    "foam dressing secured with tape",
    "wound drainage moderate amount serous",
    "wound drainage scant purulent with odor",
    "staples intact along incision line",
    "steri-strips in place edges approximated",
    "wound closed with surgical glue edges well approximated",
    "drain site clean and dry with suture intact",
    "negative pressure wound therapy discontinued per surgeon",
]

for w in WOUND_CARE:
    nursing_terms.append({
        "term": w,
        "category": "wound_care",
        "source": "nursing_curated",
        "metadata": {}
    })

# Triage / Emergency phrases
TRIAGE = [
    "patient presents to the emergency department with chief complaint of chest pain",
    "patient presents with acute onset shortness of breath and wheezing",
    "patient arrived by ambulance after a motor vehicle collision",
    "patient walked in complaining of abdominal pain for three days",
    "triage acuity level two emergent",
    "triage acuity level three urgent",
    "triage acuity level four less urgent",
    "patient triaged as emergency severity index level one",
    "patient is hemodynamically unstable requiring immediate intervention",
    "trauma alert activated for a gunshot wound to the abdomen",
    "stroke alert activated for sudden onset right-sided weakness and aphasia",
    "STEMI alert activated for ST elevation in leads two three and aVF",
    "patient found unresponsive and pulseless in the field",
    "return of spontaneous circulation achieved after fifteen minutes of CPR",
    "patient intubated in the field by paramedics",
    "patient has a GCS of six and is being emergently intubated",
    "patient presents with altered mental status and blood glucose of thirty-two",
    "patient presents with anaphylaxis after bee sting epinephrine administered",
    "patient presents with active gastrointestinal bleeding bright red blood per rectum",
    "patient presents with overdose of acetaminophen ingested approximately forty tablets",
]

for t in TRIAGE:
    nursing_terms.append({
        "term": t,
        "category": "triage",
        "source": "nursing_curated",
        "metadata": {}
    })

save_terms("nursing", nursing_terms)

# ══════════════════════════════════════════════════════════════════════════════
# 6. CMS HCPCS codes (public)
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== 6. CMS/HCPCS — Procedure Codes ===")
cms_terms = []
seen_cms = set()

# CMS doesn't have a great public API, but we can get some from public files
# Try NLM's HCPCS value set API
from urllib.parse import quote
for search in ["nursing", "physical+therapy", "wound+care", "infusion",
               "catheter", "ventilator", "oxygen", "dialysis", "radiology",
               "laboratory", "emergency", "critical+care", "surgery"]:
    data = api_get(f"https://cts.nlm.nih.gov/fhir/ValueSet/$expand?url=http://www.ama-assn.org/go/cpt&filter={search}&count=100")
    if not data:
        continue
    expansion = data.get("expansion", {})
    for item in expansion.get("contains", []):
        display = item.get("display", "").strip()
        code = item.get("code", "")
        if display and 5 < len(display) < 200:
            dl = display.lower()
            if dl not in seen_cms:
                seen_cms.add(dl)
                cms_terms.append({
                    "term": display,
                    "category": "procedure_code",
                    "source": "cms_hcpcs",
                    "metadata": {"code": code}
                })
    time.sleep(0.3)

# Add common nursing procedure descriptions manually
NURSING_PROCEDURES = [
    "administration of flu vaccine intramuscular",
    "administration of pneumococcal vaccine",
    "administration of COVID-19 vaccine",
    "phlebotomy venipuncture for blood draw",
    "arterial puncture for blood gas analysis",
    "placement of peripheral intravenous access",
    "central venous catheter insertion",
    "peripherally inserted central catheter placement",
    "urinary catheterization male patient",
    "urinary catheterization female patient",
    "nasogastric tube insertion for decompression",
    "nasogastric tube insertion for feeding",
    "orogastric tube insertion",
    "endotracheal intubation",
    "tracheostomy care and cleaning",
    "wound debridement sharp",
    "wound debridement enzymatic",
    "negative pressure wound therapy application",
    "skin graft care and dressing change",
    "chest tube insertion for pneumothorax",
    "chest tube insertion for pleural effusion",
    "thoracentesis performed at bedside",
    "paracentesis performed at bedside",
    "lumbar puncture performed by physician",
    "bone marrow biopsy assisted",
    "electrocardiogram twelve lead",
    "continuous cardiac monitoring",
    "arterial line insertion",
    "arterial line monitoring and zeroing",
    "pulse oximetry continuous monitoring",
    "capnography end-tidal CO2 monitoring",
    "blood transfusion packed red blood cells",
    "blood transfusion fresh frozen plasma",
    "blood transfusion platelets",
    "intravenous push medication administration",
    "intravenous piggyback infusion",
    "continuous intravenous infusion management",
    "patient controlled analgesia pump management",
    "epidural catheter monitoring",
    "total parenteral nutrition administration",
]

for proc in NURSING_PROCEDURES:
    if proc.lower() not in seen_cms:
        seen_cms.add(proc.lower())
        cms_terms.append({
            "term": proc,
            "category": "procedure",
            "source": "nursing_procedures_curated",
            "metadata": {}
        })

save_terms("cms", cms_terms)

# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TERM COLLECTION COMPLETE")
print("=" * 60)
total_terms = sum(stats.values())
print(f"\nTotal terms collected: {total_terms:,}")
for source, count in sorted(stats.items(), key=lambda x: -x[1]):
    print(f"  {source:25s}: {count:>8,}")
print(f"\nTerms saved to: {TERMS_DIR}")
print(f"\nNext: run generate_sentences_v2.py")
