#!/usr/bin/env python3
"""
Step 2: Generate clinical sentences from collected terms.

Reads terms from training/prep/datasets/terms/<source>/terms.jsonl
Generates nursing-specific clinical sentences using many templates.
Deduplicates against v1 sentences.

Output: training/prep/datasets/sentences-v2.jsonl
Each line: {"text": "...", "category": "...", "source_api": "...", "term": "..."}

Run: python3 training/scripts/generate_sentences_v2.py
"""
import json, random, os, re
from pathlib import Path
from collections import defaultdict

random.seed(42)

# ── Paths ────────────────────────────────────────────────────────────────────
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
V1_SENTENCES = REPO / "training/prep/datasets/sentences.jsonl"
OUTPUT = REPO / "training/prep/datasets/sentences-v2.jsonl"

# ── Load v1 for dedup ───────────────────────────────────────────────────────
v1_texts = set()
if V1_SENTENCES.exists():
    with open(V1_SENTENCES) as f:
        for line in f:
            obj = json.loads(line)
            v1_texts.add(obj["text"].lower().strip())
    print(f"Loaded {len(v1_texts):,} v1 sentences for dedup")

# ── Load all collected terms ─────────────────────────────────────────────────
all_terms = defaultdict(list)
for term_file in TERMS_DIR.rglob("terms.jsonl"):
    source = term_file.parent.name
    with open(term_file) as f:
        for line in f:
            obj = json.loads(line)
            all_terms[source].append(obj)
    print(f"  Loaded {len(all_terms[source]):,} terms from {source}")

# ── Templates ────────────────────────────────────────────────────────────────

TIMES = [
    "oh six hundred", "oh seven hundred", "oh eight hundred", "oh nine hundred",
    "ten hundred", "eleven hundred", "twelve hundred", "thirteen hundred",
    "fourteen hundred", "fifteen hundred", "sixteen hundred", "seventeen hundred",
    "eighteen hundred", "nineteen hundred", "twenty hundred", "twenty-one hundred",
    "twenty-two hundred", "twenty-three hundred", "midnight", "noon",
]

UNITS = [
    "milligrams", "grams", "micrograms", "milliliters", "liters",
    "milliequivalents", "units", "international units",
]

ROUTES = [
    "by mouth", "intravenous", "intramuscular", "subcutaneous",
    "sublingual", "rectal", "topical", "inhaled", "via nebulizer",
    "intravenous push", "intravenous piggyback",
]

ROOMS = [f"room {n}" for n in range(101, 150)] + [f"bed {c}" for c in "ABCD"]

# ── Drug templates (for RxNorm + FDA drug terms) ─────────────────────────────
DRUG_TEMPLATES = [
    "Administer {drug} as ordered.",
    "Patient is currently taking {drug}.",
    "Medication reconciliation includes {drug}.",
    "Hold {drug} prior to the procedure.",
    "{drug} given at {time}.",
    "Patient reports allergy to {drug}.",
    "Dose of {drug} adjusted per physician order.",
    "Dispense {drug} per discharge instructions.",
    "Patient states compliance with {drug}.",
    "Monitor for side effects of {drug}.",
    "Pharmacy verification completed for {drug}.",
    "{drug} ordered by the attending physician.",
    "New order received for {drug}.",
    "Patient was started on {drug} this morning.",
    "Discontinue {drug} per physician order.",
    "{drug} infusion rate changed to {dose} per hour.",
    "The patient has been on {drug} for three days without adverse effects.",
    "Patient tolerated the first dose of {drug} well.",
    "Nurse administered {drug} at {time}.",
    "Confirmed patient identity before administering {drug}.",
    "Two nurse verification completed for {drug}.",
    "Patient educated on the side effects of {drug}.",
    "Pharmacy called regarding {drug} availability.",
    "The patient refused {drug} this morning; physician notified.",
    "Restarting {drug} after temporary hold.",
    "Patient's home medication {drug} was continued.",
    "Automatic substitution approved for {drug}.",
    "Overnight nurse documented last dose of {drug} at {time}.",
    "Peak and trough levels needed for {drug}.",
    "Therapeutic drug monitoring ordered for {drug}.",
    "Patient education handout provided for {drug}.",
    "The patient asked about the purpose of {drug}.",
    "{drug} was reconciled with the pharmacy on discharge.",
    "Patient advised not to take {drug} with grapefruit juice.",
    "Insulin and {drug} were both administered at {time}.",
    "PRN {drug} administered for breakthrough pain.",
    "Scheduled {drug} given with meals.",
    "Patient experienced mild nausea after {drug}.",
    "No adverse reaction to {drug} observed.",
]

# ── Side effect templates ─────────────────────────────────────────────────────
SIDE_EFFECT_TEMPLATES = [
    "Patient reported {effect} after taking the medication.",
    "Adverse reaction noted: {effect}.",
    "Monitor for {effect} as a potential side effect.",
    "Patient developed {effect} requiring intervention.",
    "Nursing assessment revealed {effect}.",
    "Physician notified of {effect}.",
    "Document {effect} in the adverse reaction section.",
    "The patient is experiencing {effect}.",
    "New onset {effect} since starting the medication.",
    "The {effect} resolved after discontinuing the drug.",
    "Mild {effect} noted; will continue to monitor.",
    "Severe {effect} requiring emergency treatment.",
    "Patient counseled regarding risk of {effect}.",
    "Report filed for {effect} as an adverse drug event.",
    "Patient denies {effect} at this time.",
]

# ── Lab / LOINC templates ────────────────────────────────────────────────────
LAB_TEMPLATES = [
    "Lab results show {test}.",
    "Ordered {test} for this patient.",
    "The {test} came back abnormal.",
    "The {test} result is within normal limits.",
    "Repeat {test} ordered for tomorrow morning.",
    "Critical value reported for {test}.",
    "Nurse notified physician of abnormal {test}.",
    "Fasting required for {test}.",
    "Specimen collected for {test} at {time}.",
    "Point of care {test} performed at bedside.",
    "Results pending for {test}.",
    "The {test} was elevated at twice the normal range.",
    "Trending {test} over the past three days shows improvement.",
    "The {test} was ordered as part of the sepsis workup.",
    "Morning labs include {test}.",
    "Patient's {test} is critically low.",
]

# ── Abbreviation templates ───────────────────────────────────────────────────
ABBREV_TEMPLATES = [
    "Patient has a history of {term}.",
    "Assessment: {term}.",
    "The patient was diagnosed with {term}.",
    "We are monitoring the patient for {term}.",
    "Orders placed for {term} evaluation.",
    "{term} noted on examination.",
    "Nursing note: patient reports symptoms consistent with {term}.",
    "Plan includes treatment for {term}.",
    "Following up on {term} management.",
    "Discussed {term} with patient and family.",
    "Physical therapy referral for {term}.",
    "Vital signs stable despite {term}.",
    "Consult requested for {term}.",
    "Patient admitted with acute {term}.",
    "Chronic {term} managed with current medications.",
    "New diagnosis of {term} documented.",
    "Discharge planning includes follow-up for {term}.",
    "Patient educated on signs and symptoms of {term}.",
    "Risk assessment completed for {term}.",
    "Screening positive for {term}.",
]

# ── ICD-10 templates ─────────────────────────────────────────────────────────
ICD_TEMPLATES = [
    "Primary diagnosis: {desc}.",
    "Secondary diagnosis of {desc}.",
    "Patient admitted for {desc}.",
    "Discharge diagnosis: {desc}.",
    "Coding for {desc} per physician documentation.",
    "Clinical finding consistent with {desc}.",
    "Patient presenting with {desc}.",
    "Physician documents {desc} as principal diagnosis.",
    "Encounter for {desc}.",
    "Follow-up for {desc}.",
    "History of {desc}.",
    "Differential diagnosis includes {desc}.",
    "The patient was transferred for management of {desc}.",
    "New onset {desc} identified during this visit.",
    "Chronic {desc} with acute exacerbation.",
    "Rule out {desc} pending further workup.",
    "Patient screened for {desc}.",
    "Family history significant for {desc}.",
]

# ── Procedure code templates ─────────────────────────────────────────────────
PROCEDURE_TEMPLATES = [
    "Performed {procedure}.",
    "Patient underwent {procedure}.",
    "Assisted with {procedure}.",
    "Preparing patient for {procedure}.",
    "Consent obtained for {procedure}.",
    "Post-procedure assessment after {procedure} is stable.",
    "Patient tolerated {procedure} well.",
    "Complication noted during {procedure}.",
    "Documentation completed for {procedure}.",
    "Time out performed before {procedure}.",
    "Nurse set up equipment for {procedure}.",
    "The physician performed {procedure} at bedside.",
    "Patient education completed for {procedure}.",
    "Patient's family present during {procedure}.",
]

# ── Warning / route of admin templates ───────────────────────────────────────
WARNING_TEMPLATES = [
    "Alert: {warning}.",
    "Warning documented: {warning}.",
    "Patient informed of risk of {warning}.",
    "Nursing alert for {warning}.",
    "Monitoring closely for {warning}.",
]

ROUTE_TEMPLATES = [
    "Medication administered via the {route} route.",
    "Drug given {route}.",
    "The {route} route was selected for this medication.",
    "Nurse confirmed {route} administration.",
    "Patient received the dose {route}.",
]

# ── Nursing-specific full sentence templates ─────────────────────────────────
# These use the curated nursing terms directly (already full sentences)
# We also create variations by combining terms with templates

SBAR_OPENER_TEMPLATES = [
    "SBAR report: {sentence}",
    "Handoff communication: {sentence}",
    "Charge nurse notified: {sentence}",
    "Physician called: {sentence}",
    "Night shift report: {sentence}",
    "Day shift report: {sentence}",
]

DOCUMENTATION_TEMPLATES = [
    "Nursing documentation: {sentence}",
    "Charted in the electronic health record: {sentence}",
    "Documented in the nursing assessment: {sentence}",
    "Progress note: {sentence}",
    "Shift assessment: {sentence}",
]

# ══════════════════════════════════════════════════════════════════════════════
# Generate sentences
# ══════════════════════════════════════════════════════════════════════════════

sentences = []
seen = set()


def add(text, category, source_api, term=""):
    """Add a sentence if it's unique and not in v1."""
    text = text.strip()
    if not text or len(text) < 10:
        return False
    text_lower = text.lower()
    if text_lower in seen or text_lower in v1_texts:
        return False
    seen.add(text_lower)
    sentences.append({
        "text": text,
        "category": category,
        "source_api": source_api,
        "term": term[:100] if term else "",
    })
    return True


# ── 1. Generate from RxNorm drug terms ───────────────────────────────────────
print("\nGenerating drug sentences from RxNorm...")
rx_count = 0
for item in all_terms.get("rxnorm", []):
    term = item["term"]
    cat = item.get("category", "drug")
    tty = item.get("metadata", {}).get("tty", "")

    if cat == "drug_interaction":
        # Use interaction description directly in a template
        templates = [
            "Drug interaction alert: {term}.",
            "Pharmacy flagged interaction: {term}.",
            "Nurse verified no contraindication: {term}.",
            "The pharmacist counseled the patient: {term}.",
            "Interaction check revealed: {term}.",
        ]
        tmpl = random.choice(templates)
        if add(tmpl.format(term=term.lower()), "drug_interaction", "rxnorm", term):
            rx_count += 1
    else:
        # Regular drug — generate 1-2 sentences per term to manage volume
        num_sentences = 1 if tty in ("SBD", "SCD", "SCDC", "SBDC") else 2
        for _ in range(num_sentences):
            tmpl = random.choice(DRUG_TEMPLATES)
            text = tmpl.format(
                drug=term.lower(),
                time=random.choice(TIMES),
                dose=f"{random.choice([50, 100, 125, 200, 250, 500, 1000])} {random.choice(UNITS[:3])}",
            )
            if add(text, "drug", "rxnorm", term):
                rx_count += 1

print(f"  Generated {rx_count:,} drug sentences from RxNorm")

# ── 2. Generate from FDA terms ───────────────────────────────────────────────
print("Generating sentences from FDA data...")
fda_count = 0
for item in all_terms.get("fda", []):
    term = item["term"]
    cat = item.get("category", "drug")

    if cat == "side_effect":
        tmpl = random.choice(SIDE_EFFECT_TEMPLATES)
        if add(tmpl.format(effect=term.lower()), "side_effect", "fda", term):
            fda_count += 1
    elif cat == "drug" or cat == "active_ingredient":
        tmpl = random.choice(DRUG_TEMPLATES)
        text = tmpl.format(
            drug=term.lower(),
            time=random.choice(TIMES),
            dose=f"{random.choice([50, 100, 250, 500])} {random.choice(UNITS[:3])}",
        )
        if add(text, cat, "fda", term):
            fda_count += 1
    elif cat == "route_of_admin":
        tmpl = random.choice(ROUTE_TEMPLATES)
        if add(tmpl.format(route=term.lower()), "route", "fda", term):
            fda_count += 1
    elif cat == "warning":
        tmpl = random.choice(WARNING_TEMPLATES)
        if add(tmpl.format(warning=term.lower()), "warning", "fda", term):
            fda_count += 1

print(f"  Generated {fda_count:,} sentences from FDA")

# ── 3. Generate from LOINC lab terms ─────────────────────────────────────────
print("Generating lab sentences from LOINC...")
loinc_count = 0
for item in all_terms.get("loinc", []):
    term = item["term"]
    # Generate 2 sentences per lab test
    for _ in range(2):
        tmpl = random.choice(LAB_TEMPLATES)
        text = tmpl.format(test=term.lower(), time=random.choice(TIMES))
        if add(text, "lab_test", "loinc", term):
            loinc_count += 1

print(f"  Generated {loinc_count:,} lab sentences from LOINC")

# ── 4. Generate from abbreviations ──────────────────────────────────────────
print("Generating abbreviation sentences...")
abbrev_count = 0
for item in all_terms.get("abbreviations", []):
    term = item["term"]
    sf = item.get("metadata", {}).get("short_form", "")

    # Use the full expansion in templates
    tmpl = random.choice(ABBREV_TEMPLATES)
    if add(tmpl.format(term=term.lower()), "abbreviation", "abbreviations", term):
        abbrev_count += 1

    # Also add the abbreviation with its expansion
    if sf and len(sf) <= 8:
        text = f"Patient has a history of {sf}, that is {term.lower()}."
        if add(text, "abbreviation", "abbreviations", term):
            abbrev_count += 1

print(f"  Generated {abbrev_count:,} abbreviation sentences")

# ── 5. Generate from nursing curated terms ────────────────────────────────────
print("Generating nursing-specific sentences...")
nursing_count = 0
for item in all_terms.get("nursing", []):
    term = item["term"]
    cat = item.get("category", "nursing")

    # The curated nursing terms ARE full sentences — use them directly
    if add(term, cat, "nursing_curated", term):
        nursing_count += 1

    # Also wrap some in documentation or SBAR templates
    if cat == "sbar_handoff":
        tmpl = random.choice(SBAR_OPENER_TEMPLATES)
        if add(tmpl.format(sentence=term), cat, "nursing_curated", term):
            nursing_count += 1
    elif cat in ("assessment", "procedure", "wound_care", "vitals"):
        tmpl = random.choice(DOCUMENTATION_TEMPLATES)
        if add(tmpl.format(sentence=term), cat, "nursing_curated", term):
            nursing_count += 1

print(f"  Generated {nursing_count:,} nursing sentences")

# ── 6. Generate from CMS procedure codes ────────────────────────────────────
print("Generating procedure sentences from CMS...")
cms_count = 0
for item in all_terms.get("cms", []):
    term = item["term"]
    tmpl = random.choice(PROCEDURE_TEMPLATES)
    if add(tmpl.format(procedure=term.lower()), "procedure", "cms", term):
        cms_count += 1

print(f"  Generated {cms_count:,} procedure sentences from CMS")

# ── 7. Generate combination sentences (cross-category) ──────────────────────
print("Generating combination sentences...")
combo_count = 0

# Combine drugs with side effects
drugs = [t["term"] for t in all_terms.get("rxnorm", []) if t.get("category") == "drug"][:500]
side_effects = [t["term"] for t in all_terms.get("fda", []) if t.get("category") == "side_effect"][:200]

COMBO_DRUG_SE_TEMPLATES = [
    "Patient developed {effect} after receiving {drug}.",
    "Monitor for {effect} while patient is on {drug}.",
    "The {effect} may be related to {drug} administration.",
    "Nurse reported {effect} possibly associated with {drug}.",
    "Hold {drug} due to {effect}.",
]

for _ in range(min(5000, len(drugs) * 2)):
    drug = random.choice(drugs).lower()
    effect = random.choice(side_effects).lower() if side_effects else "nausea"
    tmpl = random.choice(COMBO_DRUG_SE_TEMPLATES)
    if add(tmpl.format(drug=drug, effect=effect), "drug_side_effect_combo", "combined", f"{drug} + {effect}"):
        combo_count += 1

# Combine vitals with assessments
vitals = [t["term"] for t in all_terms.get("nursing", []) if t.get("category") == "vitals"]
assessments = [t["term"] for t in all_terms.get("nursing", []) if t.get("category") == "assessment"]

if vitals and assessments:
    for _ in range(min(2000, len(vitals) * len(assessments))):
        v = random.choice(vitals)
        a = random.choice(assessments)
        text = f"Vital signs: {v}. Assessment: {a}."
        if add(text, "vitals_assessment_combo", "combined", ""):
            combo_count += 1

print(f"  Generated {combo_count:,} combination sentences")

# ── Shuffle + write ──────────────────────────────────────────────────────────
random.shuffle(sentences)
with open(OUTPUT, "w") as f:
    for s in sentences:
        f.write(json.dumps(s) + "\n")

# ── Stats ────────────────────────────────────────────────────────────────────
by_category = defaultdict(int)
by_source = defaultdict(int)
for s in sentences:
    by_category[s["category"]] += 1
    by_source[s["source_api"]] += 1

print(f"\n{'='*60}")
print(f"SENTENCE GENERATION COMPLETE")
print(f"{'='*60}")
print(f"\nTotal v2 sentences: {len(sentences):,}")

print(f"\nBy category:")
for cat, count in sorted(by_category.items(), key=lambda x: -x[1]):
    print(f"  {cat:30s}: {count:>8,}")

print(f"\nBy source API:")
for src, count in sorted(by_source.items(), key=lambda x: -x[1]):
    print(f"  {src:30s}: {count:>8,}")

print(f"\nOutput: {OUTPUT}")
print(f"Next: run synthesize_audio_v2.py")
