#!/usr/bin/env python3
"""
Step 2 (v3): Generate clinical sentences from ALL collected terms.

Reads terms from training/prep/datasets/terms/<source>/terms_clean.jsonl
Generates physician + nursing + general clinical sentences.
Deduplicates against v1 + v2 sentences.
Checkpoints progress every 10,000 sentences.

Supports optional LLM generation (Qwen 0.5B / SmolLM) with HARD 4GB VRAM cap.
Falls back to template-only if no suitable GPU model fits.

Output: training/prep/datasets/sentences-v3.jsonl
Each line: {"text": "...", "category": "...", "source_api": "...", "term": "...", "audience": "nursing|physician|general"}

Run: CUDA_VISIBLE_DEVICES=0 python3 training/scripts/generate_sentences_v3.py
"""
import json
import os
import random
import re
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

# ── Hard GPU cap enforcement ────────────────────────────────────────────────
GPU_VRAM_CAP_GB = 4.0
USE_LLM = False  # Will be set True only if a model fits in 4GB
llm_pipeline = None

def enforce_gpu_cap():
    """Check GPU availability and enforce 4GB VRAM cap. NO CPU fallback."""
    global USE_LLM, llm_pipeline
    try:
        import torch
        if not torch.cuda.is_available():
            print("WARNING: No CUDA GPU detected. Running template-only mode.")
            print("  (LLM generation disabled — NO CPU fallback per policy)")
            return

        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {torch.cuda.get_device_properties(0).name}")
        print(f"Total VRAM: {gpu_mem:.1f} GB")
        print(f"VRAM cap: {GPU_VRAM_CAP_GB} GB (hard limit)")

        # Set memory fraction to cap at 4GB
        fraction = GPU_VRAM_CAP_GB / gpu_mem
        if fraction > 1.0:
            fraction = 1.0
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        print(f"CUDA memory fraction set to {fraction:.3f} ({GPU_VRAM_CAP_GB}GB / {gpu_mem:.1f}GB)")

        # Try loading a small model that fits in 4GB
        # Qwen3-0.6B instruct would be ~1.2GB in FP16 — perfect
        # SmolLM-135M would be ~0.3GB — also works
        # Qwen3-4B is ~8GB FP16 — TOO BIG, won't try
        small_models = [
            ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
            ("HuggingFaceTB/SmolLM2-135M-Instruct", "SmolLM2-135M"),
        ]

        for model_id, label in small_models:
            try:
                print(f"\nAttempting to load {label} ({model_id})...")
                from transformers import pipeline as hf_pipeline
                llm_pipeline = hf_pipeline(
                    "text-generation",
                    model=model_id,
                    device_map={"": 0},
                    torch_dtype=torch.float16,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.9,
                )
                # Verify it actually fits
                allocated = torch.cuda.memory_allocated(0) / (1024**3)
                print(f"  Loaded {label}. GPU memory used: {allocated:.2f} GB")
                if allocated > GPU_VRAM_CAP_GB:
                    print(f"  EXCEEDS {GPU_VRAM_CAP_GB}GB cap! Unloading.")
                    del llm_pipeline
                    llm_pipeline = None
                    torch.cuda.empty_cache()
                    continue
                USE_LLM = True
                print(f"  SUCCESS: {label} loaded within {GPU_VRAM_CAP_GB}GB cap.")
                return
            except Exception as e:
                print(f"  Failed to load {label}: {e}")
                if llm_pipeline is not None:
                    del llm_pipeline
                    llm_pipeline = None
                torch.cuda.empty_cache()
                continue

        print("\nNo LLM fits within 4GB VRAM cap. Running template-only mode.")
        print("  (This is expected — NOT falling back to CPU per policy)")

    except ImportError:
        print("PyTorch not installed. Running template-only mode.")


# GPU/LLM disabled — CEO directive: template-only, no model loading
# enforce_gpu_cap()
print("Running in TEMPLATE-ONLY mode (no LLM, no GPU for sentence generation)")

# ── Config ──────────────────────────────────────────────────────────────────
random.seed(42)
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parent.parent))
TERMS_DIR = REPO / "training/prep/datasets/terms"
V1_SENTENCES = REPO / "training/prep/datasets/sentences.jsonl"
V2_SENTENCES = REPO / "training/prep/datasets/sentences-v2.jsonl"
OUTPUT = REPO / "training/prep/datasets/sentences-v3.jsonl"
CHECKPOINT = REPO / "training/prep/datasets/.sentences-v3-checkpoint.jsonl"

# ── Load v1 + v2 for dedup ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("LOADING EXISTING SENTENCES FOR DEDUP")
print("=" * 60)

existing_texts = set()
for path in [V1_SENTENCES, V2_SENTENCES]:
    if path.exists():
        count = 0
        with open(path) as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    existing_texts.add(obj["text"].lower().strip())
                    count += 1
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"  Loaded {count:,} sentences from {path.name}")

print(f"  Total existing sentences for dedup: {len(existing_texts):,}")

# ── Force fresh start (delete old checkpoint) ──────────────────────────────
if CHECKPOINT.exists():
    CHECKPOINT.unlink()
    print("  Deleted old checkpoint — starting fresh regeneration")

# ── Load checkpoint if resuming ─────────────────────────────────────────────
sentences = []
seen = set()
checkpoint_sources_done = set()

if CHECKPOINT.exists():
    print(f"\n  Resuming from checkpoint: {CHECKPOINT}")
    with open(CHECKPOINT) as f:
        for line in f:
            try:
                obj = json.loads(line)
                text_lower = obj["text"].lower().strip()
                seen.add(text_lower)
                sentences.append(obj)
                checkpoint_sources_done.add(obj.get("_source_stage", ""))
            except (json.JSONDecodeError, KeyError):
                continue
    print(f"  Restored {len(sentences):,} sentences from checkpoint")
    print(f"  Stages completed: {checkpoint_sources_done}")

# ── Load all terms ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("LOADING TERMS FROM ALL SOURCES")
print("=" * 60)

all_terms = defaultdict(list)
for term_file in sorted(TERMS_DIR.rglob("terms_clean.jsonl")):
    source = term_file.parent.name
    with open(term_file) as f:
        for line in f:
            try:
                obj = json.loads(line)
                all_terms[source].append(obj)
            except json.JSONDecodeError:
                continue
    print(f"  {source:20s}: {len(all_terms[source]):>8,} terms")

total_terms = sum(len(v) for v in all_terms.values())
print(f"  {'TOTAL':20s}: {total_terms:>8,} terms")

# ── Helper ──────────────────────────────────────────────────────────────────
start_time = time.time()
checkpoint_counter = 0


NURSING_CATS = {"sbar", "sbar_handoff", "nursing_assessment", "med_admin", "medication_admin",
                "wound_care", "vitals", "vitals_assessment_combo", "vital_sign", "pain",
                "intake_output", "safety", "triage", "assessment", "drug_side_effect_combo"}
PHYSICIAN_CATS = {"soap_assessment", "hpi", "ros", "physical_exam", "surgical", "radiology",
                  "specialist", "discharge", "consult", "progress_note", "emergency",
                  "condition_drug", "drug_discharge", "boxed_warning", "contraindication", "indication"}


def add(text, category, source_api, term="", source_stage=""):
    """Add a sentence if unique and not in v1/v2."""
    global checkpoint_counter
    text = text.strip()
    if not text or len(text) < 15:
        return False
    # Remove trailing double periods
    text = text.replace("..", ".")
    text_lower = text.lower()
    if text_lower in seen or text_lower in existing_texts:
        return False
    # ── Quality safety nets (reject garbage that slipped through term cleaning) ──
    # Reject chemical formulas
    if re.search(r'\(\d+[a-z]\)-|\(\([a-z]', text_lower):
        return False
    # Reject experimental codes in sentence
    if re.search(r'(?<![a-z])[a-z]{2,5}\d{4,6}(?![a-z\d])', text_lower):
        return False
    # Reject molecular biology terms
    MOLBIO = ['gene mutation', 'lentiviral', 'transduced', 'plasmid', 'chimeric antigen', 'crispr']
    if any(m in text_lower for m in MOLBIO):
        return False
    # Reject too-short output
    if len(text.split()) <= 3:
        return False
    # Determine audience from category
    if category in NURSING_CATS:
        audience = "nursing"
    elif category in PHYSICIAN_CATS:
        audience = "physician"
    else:
        audience = "general"
    seen.add(text_lower)
    sentences.append({
        "text": text,
        "category": category,
        "source_api": source_api,
        "term": term[:120] if term else "",
        "audience": audience,
    })
    checkpoint_counter += 1
    if checkpoint_counter % 10000 == 0:
        save_checkpoint(source_stage)
        elapsed = time.time() - start_time
        rate = len(sentences) / elapsed if elapsed > 0 else 0
        print(f"    [{len(sentences):,} sentences, {rate:.0f}/sec]")
    return True


def save_checkpoint(stage=""):
    """Save progress to checkpoint file."""
    with open(CHECKPOINT, "w") as f:
        for s in sentences:
            obj = {**s, "_source_stage": stage}
            f.write(json.dumps(obj) + "\n")


def llm_generate(prompt, num_sentences=5):
    """Generate sentences using LLM if available. Returns list of strings."""
    if not USE_LLM or llm_pipeline is None:
        return []
    try:
        result = llm_pipeline(prompt, max_new_tokens=256, num_return_sequences=1)
        text = result[0]["generated_text"]
        # Extract the generated part (after the prompt)
        if prompt in text:
            text = text[len(prompt):]
        # Split into sentences
        lines = [l.strip().strip("-•*0123456789.") for l in text.split("\n") if l.strip()]
        return [l for l in lines if len(l) > 15 and len(l) < 300][:num_sentences]
    except Exception as e:
        return []


# ══════════════════════════════════════════════════════════════════════════════
# TEMPLATE LIBRARIES
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared data ─────────────────────────────────────────────────────────────
TIMES = [
    "oh six hundred", "oh seven hundred", "oh eight hundred", "oh nine hundred",
    "ten hundred", "eleven hundred", "twelve hundred", "thirteen hundred",
    "fourteen hundred", "fifteen hundred", "sixteen hundred", "seventeen hundred",
    "eighteen hundred", "nineteen hundred", "twenty hundred", "twenty-one hundred",
    "twenty-two hundred", "twenty-three hundred", "midnight", "noon",
    "six AM", "seven AM", "eight AM", "nine AM", "ten AM", "eleven AM",
    "twelve PM", "one PM", "two PM", "three PM", "four PM", "five PM",
    "six PM", "seven PM", "eight PM", "nine PM", "ten PM", "eleven PM",
]

UNITS = [
    "milligrams", "grams", "micrograms", "milliliters", "liters",
    "milliequivalents", "units", "international units", "milligrams per kilogram",
    "micrograms per minute", "milligrams per hour",
]

ROUTES = [
    "by mouth", "intravenous", "intramuscular", "subcutaneous",
    "sublingual", "rectal", "topical", "inhaled", "via nebulizer",
    "intravenous push", "intravenous piggyback", "per NG tube",
    "per G-tube", "transdermal", "ophthalmic", "otic",
]

ROOMS = [f"room {n}" for n in range(101, 160)] + [f"bed {c}" for c in "ABCDEF"]

AGES = [
    "18-year-old", "23-year-old", "34-year-old", "42-year-old", "48-year-old",
    "52-year-old", "55-year-old", "58-year-old", "62-year-old", "65-year-old",
    "68-year-old", "71-year-old", "74-year-old", "78-year-old", "82-year-old",
    "85-year-old", "89-year-old", "92-year-old",
]

GENDERS = ["male", "female"]

DURATIONS = [
    "two-day", "three-day", "one-week", "two-week", "three-week",
    "one-month", "two-month", "three-month", "six-month",
    "one-year", "two-year", "five-year", "ten-year",
    "acute onset", "gradual onset", "sudden onset", "progressive",
]

SEVERITIES = [
    "mild", "moderate", "severe", "mild-to-moderate", "moderate-to-severe",
    "intermittent", "constant", "waxing and waning", "improving", "worsening",
]

DIRECTIONS = ["improving", "worsening", "stable", "trending up", "trending down", "normalizing"]

LAB_VALUES = [
    "elevated", "decreased", "critically low", "critically high",
    "within normal limits", "slightly above normal", "slightly below normal",
    "markedly elevated", "borderline", "pending",
]

MEASUREMENTS = [
    "2 by 3 centimeters", "1.5 centimeters", "3 by 4 centimeters",
    "0.5 centimeters", "4 by 6 centimeters", "2 centimeters in diameter",
    "1 by 2 centimeters", "5 millimeters", "8 millimeters",
]

WOUND_DESCRIPTIONS = [
    "clean and dry", "erythematous", "well-approximated", "draining serosanguinous fluid",
    "with granulation tissue", "necrotic tissue present", "slough noted",
    "undermining present", "tunneling noted", "healing by secondary intention",
    "wound edges well-approximated", "no signs of infection",
    "purulent drainage noted", "periwound erythema",
]

SPECIALTIES = [
    "cardiology", "neurology", "orthopedics", "gastroenterology", "pulmonology",
    "nephrology", "endocrinology", "hematology", "oncology", "infectious disease",
    "rheumatology", "urology", "general surgery", "vascular surgery",
    "psychiatry", "dermatology", "ophthalmology", "otolaryngology",
    "physical therapy", "occupational therapy", "speech therapy",
    "palliative care", "pain management", "wound care",
]

VITAL_SIGNS = [
    "blood pressure", "heart rate", "respiratory rate", "temperature",
    "oxygen saturation", "pulse oximetry", "mean arterial pressure",
]

VITAL_VALUES = {
    "blood pressure": ["120 over 80", "138 over 90", "150 over 95", "90 over 60", "110 over 70", "165 over 100", "88 over 55"],
    "heart rate": ["72 beats per minute", "88 beats per minute", "102 beats per minute", "56 beats per minute", "110 beats per minute", "130 beats per minute"],
    "respiratory rate": ["16 breaths per minute", "20 breaths per minute", "24 breaths per minute", "28 breaths per minute", "12 breaths per minute"],
    "temperature": ["98.6 degrees Fahrenheit", "99.2 degrees Fahrenheit", "100.4 degrees Fahrenheit", "101.3 degrees Fahrenheit", "102.1 degrees Fahrenheit", "97.8 degrees Fahrenheit"],
    "oxygen saturation": ["98 percent on room air", "94 percent on room air", "92 percent on 2 liters nasal cannula", "88 percent on room air", "96 percent on room air", "90 percent on 4 liters"],
    "pulse oximetry": ["97 percent", "95 percent", "91 percent", "88 percent", "99 percent"],
    "mean arterial pressure": ["85 millimeters of mercury", "70 millimeters of mercury", "65 millimeters of mercury", "95 millimeters of mercury"],
}

# ══════════════════════════════════════════════════════════════════════════════
# A. PHYSICIAN DICTATION TEMPLATES
# ══════════════════════════════════════════════════════════════════════════════

# -- SOAP Assessment --
SOAP_ASSESSMENT_TEMPLATES = [
    "Assessment: {age} {gender} with {condition}, likely secondary to {condition2}.",
    "Assessment: {condition} in a {age} {gender}, currently stable on medical management.",
    "Assessment and plan: {age} {gender} with {condition}, will continue current treatment.",
    "Clinical impression: {condition} with possible {condition2}.",
    "Working diagnosis: {condition}. Differential includes {condition2}.",
    "Primary assessment: acute {condition} in the setting of chronic {condition2}.",
    "Impression: {age} {gender} presenting with {severity} {condition}.",
    "Assessment: {condition} exacerbation, likely triggered by noncompliance with medications.",
    "Problem list: number one, {condition}; number two, {condition2}.",
    "Assessment: decompensated {condition} requiring inpatient management.",
]

# -- HPI Narratives --
HPI_TEMPLATES = [
    "Patient reports {duration} history of {condition} with associated {condition2}.",
    "The patient is a {age} {gender} who presents with {condition} for the past {duration}.",
    "Chief complaint: {condition}. History of present illness: {age} {gender} with {duration} of {condition}.",
    "Patient states the {condition} began {duration} ago and has been {severity}.",
    "The patient describes {severity} {condition} that radiates to the {body_part}.",
    "History of present illness: {age} {gender} presents to the emergency department with acute onset {condition}.",
    "Patient reports worsening {condition} over the past {duration}, associated with {condition2}.",
    "The patient was in their usual state of health until {duration} ago when they developed {condition}.",
    "Patient has had {condition} for approximately {duration}, initially {severity} but now worsening.",
    "The patient denies any prior episodes of {condition} but has a history of {condition2}.",
]

# -- Review of Systems --
ROS_TEMPLATES = [
    "Review of systems: positive for {condition}. Negative for {condition2}.",
    "Denies {condition}. Positive for {condition2}.",
    "Constitutional: no fever, chills, or weight loss. {system}: positive for {condition}.",
    "Review of systems is negative except for {condition} and {condition2}.",
    "Patient denies chest pain, shortness of breath. Reports {condition}.",
    "ROS: positive for {condition}, denies {condition2}, denies nausea or vomiting.",
    "All other review of systems are negative. Pertinent positive: {condition}.",
    "Patient endorses {condition} but denies {condition2} or any bleeding.",
]

# -- Physical Exam --
PHYSICAL_EXAM_TEMPLATES = [
    "Physical exam: {body_part} reveals {finding}.",
    "On examination, the {body_part} demonstrates {finding}.",
    "Lungs: {finding}. Heart: {finding2}. Abdomen: {finding3}.",
    "Examination of the {body_part} is notable for {finding}.",
    "Cardiovascular: regular rate and rhythm, no murmurs. Pulmonary: {finding}.",
    "Neurologic: cranial nerves two through twelve intact. {body_part}: {finding}.",
    "Musculoskeletal: {body_part} with {finding}, range of motion is {severity}.",
    "Skin: {body_part} with {finding}. No rashes or lesions elsewhere.",
    "HEENT: normocephalic, atraumatic. Neck: supple, no lymphadenopathy. {body_part}: {finding}.",
    "Abdomen: soft, non-tender, non-distended. {body_part}: {finding}.",
]

# -- Surgical / Op Notes --
SURGICAL_TEMPLATES = [
    "The {body_part} was identified and {procedure} was performed without complications.",
    "Procedure note: {procedure} performed on the {body_part} under general anesthesia.",
    "The {body_part} was carefully dissected and {procedure} was carried out successfully.",
    "Operative findings: the {body_part} appeared {finding}. {procedure} was performed.",
    "Intraoperative findings: {finding} of the {body_part}. Proceeded with {procedure}.",
    "The patient tolerated the {procedure} well with estimated blood loss of minimal.",
    "Post-procedure: the {body_part} was inspected and found to be intact following {procedure}.",
    "Surgical site was prepped and draped in sterile fashion. {procedure} of the {body_part} commenced.",
]

# -- Radiology Dictation --
RADIOLOGY_TEMPLATES = [
    "CT of the {body_part} demonstrates {finding} measuring {measurement}.",
    "MRI of the {body_part} shows {finding}.",
    "Chest X-ray reveals {finding}. No acute cardiopulmonary process.",
    "Ultrasound of the {body_part} demonstrates {finding}.",
    "Imaging impression: {finding} of the {body_part}, recommend clinical correlation.",
    "Comparison: prior imaging from six months ago. Interval change: {finding} of the {body_part}.",
    "CT abdomen and pelvis with contrast: {finding}. The {body_part} appears {severity}.",
    "Plain film of the {body_part}: {finding}. No fracture or dislocation identified.",
    "Nuclear medicine bone scan: {finding} in the region of the {body_part}.",
    "Doppler ultrasound of the {body_part}: {finding}. No evidence of deep vein thrombosis.",
]

# -- Specialist Assessments --
SPECIALIST_TEMPLATES = [
    "{specialty} consultation for {condition}. Assessment: {severity} {condition} in a {age} {gender}.",
    "Thank you for the {specialty} consult. We evaluated the patient for {condition}.",
    "{specialty} assessment: {age} {gender} with {condition}, recommend {procedure}.",
    "As discussed with {specialty}, the patient will undergo {procedure} for {condition}.",
    "The {specialty} team recommends continued monitoring of {condition}.",
    "{specialty} follow-up: patient's {condition} is {severity} and {direction}.",
    "Per {specialty} recommendations, starting treatment for {condition}.",
]

# -- Discharge Summaries --
DISCHARGE_TEMPLATES = [
    "Patient admitted for {condition}, treated with {drug}, discharged on {drug2}.",
    "Discharge summary: {age} {gender} admitted with {condition}, hospital course uncomplicated.",
    "Discharge diagnosis: {condition}. Discharge medications include {drug}.",
    "Patient is being discharged with follow-up in {specialty} clinic for {condition}.",
    "The patient's {condition} has improved and they are stable for discharge.",
    "Discharge instructions: continue {drug}, follow up with {specialty} in one week.",
    "Hospital course: admitted for {condition}, underwent {procedure}, recovering well.",
    "Patient discharged to home with home health services for management of {condition}.",
    "Discharge plan: {drug} as prescribed, activity as tolerated, return to ED if {condition} worsens.",
]

# -- Progress Notes --
PROGRESS_TEMPLATES = [
    "Patient continues to improve. {lab_test} trending {direction}.",
    "Day three of admission for {condition}. Patient clinically improving.",
    "Progress note: {condition} is {direction}. Continue current management.",
    "The patient is afebrile, hemodynamically stable. {lab_test} is {lab_value}.",
    "Overnight: patient had an uneventful night. {condition} remains stable.",
    "Patient ambulating in the hallway with assistance. {condition} improving.",
    "No new complaints this morning. {lab_test} {lab_value}. Continue plan.",
    "The patient reports feeling better today. {condition} is {direction}.",
]

# ══════════════════════════════════════════════════════════════════════════════
# B. NURSING TEMPLATES
# ══════════════════════════════════════════════════════════════════════════════

# -- SBAR Handoffs --
SBAR_TEMPLATES = [
    "Situation: patient in {room} with {condition}. Background: {age} {gender} admitted for {condition2}.",
    "SBAR report: Situation, the patient has developed {condition}. Background, they were admitted for {condition2}.",
    "Handing off patient in {room}: {age} {gender} with {condition}, currently on {drug}.",
    "Night shift report: patient in {room} with {condition}, vitals stable overnight.",
    "Charge nurse notified: patient in {room} showing signs of {condition}.",
    "SBAR to physician: Situation, patient is {severity} {condition}. Background, history of {condition2}. Assessment, {finding}. Recommendation, requesting orders for {procedure}.",
    "Bedside handoff: {age} {gender} in {room}, primary diagnosis {condition}, on {drug}.",
]

# -- Medication Administration --
MED_ADMIN_TEMPLATES = [
    "Administered {drug} at {time} via {route}.",
    "Medication given: {drug} {dose} {route} at {time} as ordered.",
    "Patient received {drug} without adverse reaction.",
    "Two nurse verification completed for {drug}. Administered at {time}.",
    "PRN {drug} given for {condition}. Patient reports relief.",
    "Held {drug} this morning due to {condition}. Physician notified.",
    "Insulin and {drug} both administered at {time} with meals.",
    "Patient refused {drug} at {time}. Physician notified.",
    "Restarted {drug} per physician order after temporary hold.",
    "Pain reassessment: {drug} given {time}, pain now {severity}.",
    "{drug} infusion running at {dose} per hour. Site clean and intact.",
    "Confirmed patient identity before administering {drug}.",
    "Patient educated on purpose and side effects of {drug}.",
    "Scheduled {drug} given with meals per pharmacy instructions.",
    "Peak and trough levels ordered for {drug}.",
]

# -- Vitals Documentation --
VITALS_TEMPLATES = [
    "Vital signs: {vital1} {val1}, {vital2} {val2}.",
    "Vitals obtained at {time}: {vital1} {val1}, {vital2} {val2}.",
    "Blood pressure {val1}, heart rate {val2}. Patient resting comfortably.",
    "Vital signs stable: {vital1} {val1}, {vital2} {val2}, oxygen saturation {val3}.",
    "Orthostatic vital signs: lying {val1}, sitting {val2}, standing {val3}.",
    "Continuous telemetry monitoring in place. Heart rate {val1}, rhythm normal sinus.",
    "Vitals trending {direction} since admission.",
]

# -- Wound Care --
WOUND_TEMPLATES = [
    "Wound assessment: {body_part} wound measuring {measurement}, {wound_desc}.",
    "Wound care performed on {body_part}: cleansed with normal saline, {wound_desc}.",
    "Incision site on {body_part}: {wound_desc}, staples intact.",
    "Pressure injury stage two on {body_part}, {measurement}, {wound_desc}.",
    "Dressing change completed on {body_part}. Wound bed {wound_desc}.",
    "Wound vac in place on {body_part}, running at 125 millimeters of mercury. Output {wound_desc}.",
    "Drain from {body_part} site: {wound_desc}. Drain secured.",
]

# -- Assessment Findings --
ASSESSMENT_TEMPLATES = [
    "Patient alert and oriented times four. {finding} noted on assessment.",
    "Head-to-toe assessment completed: {finding}.",
    "Neurological check: pupils equal, round, reactive to light. {finding}.",
    "Respiratory assessment: lungs {finding}. Patient on {route} oxygen.",
    "Cardiovascular: heart sounds regular, {finding}.",
    "GI assessment: abdomen soft, bowel sounds present. {finding}.",
    "Skin assessment: {body_part} {finding}. No new skin breakdown.",
    "Pain assessment: patient reports {severity} pain in {body_part}.",
    "Fall risk assessment completed: score {severity}. Bed alarm activated.",
    "Braden scale assessment: score {severity}. Repositioning every two hours.",
]

# -- Pain Assessment --
PAIN_TEMPLATES = [
    "Patient reports pain in {body_part}, {severity} out of ten.",
    "Pain assessment: {severity} out of ten in {body_part}, described as {finding}.",
    "Pain reassessment thirty minutes post medication: now {severity} out of ten.",
    "Patient denies pain at this time. Last pain medication {drug} at {time}.",
    "Nonverbal pain assessment: patient grimacing, guarding {body_part}.",
    "Patient requesting pain medication for {body_part} pain, rated {severity} out of ten.",
]

# -- Intake / Output --
IO_TEMPLATES = [
    "Intake: {amount} milliliters PO. Output: {amount2} milliliters via Foley.",
    "Strict intake and output monitoring in place.",
    "Foley catheter draining clear yellow urine. Output {amount} milliliters this shift.",
    "IV fluids running: normal saline at {amount} milliliters per hour.",
    "Patient tolerating clear liquids. Intake {amount} milliliters this shift.",
    "NPO status maintained for upcoming {procedure}.",
    "Emesis noted: approximately {amount} milliliters. Patient repositioned.",
    "Jackson-Pratt drain output: {amount} milliliters of serosanguinous fluid.",
]

# -- Safety / Falls --
SAFETY_TEMPLATES = [
    "Fall precautions in place. Bed in lowest position, call light within reach.",
    "Restraint assessment: patient attempting to remove {finding}. Least restrictive measures applied.",
    "One-to-one sitter in place for patient safety.",
    "Patient found on floor. No apparent injury. Physician notified.",
    "Bed alarm activated. Side rails up times two. Patient reminded to call for assistance.",
    "Seizure precautions in place for history of {condition}.",
    "Suicide precautions: patient on every fifteen minute checks.",
]

# ══════════════════════════════════════════════════════════════════════════════
# C. GENERAL CLINICAL TEMPLATES
# ══════════════════════════════════════════════════════════════════════════════

# -- Lab Results --
LAB_RESULT_TEMPLATES = [
    "{lab_test} resulted at {lab_value}.",
    "Critical lab value: {lab_test} is {lab_value}. Physician notified.",
    "Morning labs: {lab_test} {lab_value}. Repeat ordered.",
    "Trending {lab_test} over the past three days shows {direction}.",
    "{lab_test} is {lab_value}, consistent with {condition}.",
    "Point of care {lab_test} performed at bedside: {lab_value}.",
    "Specimen collected for {lab_test} at {time}.",
    "Fasting {lab_test} ordered for tomorrow morning.",
    "Results pending for {lab_test}.",
    "{lab_test} drawn, sent to lab. Awaiting results.",
]

# -- Consult Requests --
CONSULT_TEMPLATES = [
    "Requesting {specialty} consult for {condition}.",
    "{specialty} consult placed for evaluation of {condition}.",
    "{specialty} team notified and will see the patient today.",
    "Urgent {specialty} consult for {severity} {condition}.",
    "Follow-up {specialty} evaluation recommended for {condition}.",
    "Multidisciplinary meeting requested: {specialty} and primary team to discuss {condition}.",
]

# -- Code / Emergency --
CODE_TEMPLATES = [
    "Code blue called at {time}. CPR initiated.",
    "Rapid response called for {condition}. Patient stabilized.",
    "Code stroke activated. Last known well at {time}.",
    "Patient found unresponsive. Code blue team at bedside.",
    "Rapid response: patient with acute {condition}. Transferred to ICU.",
    "Emergency intubation performed for respiratory failure secondary to {condition}.",
    "Code sepsis activated: {condition} with hemodynamic instability.",
]

# -- Procedure Documentation --
PROCEDURE_DOC_TEMPLATES = [
    "{procedure} performed by the attending physician. Patient tolerated well.",
    "Consent obtained for {procedure}. Risks and benefits explained.",
    "Time out performed before {procedure}. Correct patient, correct site confirmed.",
    "Post-procedure: patient stable. Monitoring for complications.",
    "{procedure} completed at {time}. No immediate complications.",
    "Bedside {procedure} performed under local anesthesia.",
    "Patient prepped for {procedure}. Site marked and verified.",
]

# -- Condition-specific multi-slot templates --
CONDITION_DRUG_TEMPLATES = [
    "Patient with {condition} started on {drug} for management.",
    "Continue {drug} for {condition}. Monitor for improvement.",
    "{condition} managed with {drug}. Patient tolerating well.",
    "New diagnosis of {condition}. Initiated {drug} per protocol.",
    "Adjust {drug} dosing for worsening {condition}.",
    "Hold {drug} due to {condition}. Reassess tomorrow.",
    "Patient admitted with {condition}, currently on {drug} and {drug2}.",
    "Tapering {drug} as {condition} improves.",
]

# -- DailyMed-specific templates --
DAILYMED_WARNING_TEMPLATES = [
    "Boxed warning for this medication: {warning}.",
    "Nursing alert: {warning}.",
    "Patient counseled on drug warning: {warning}.",
    "Pharmacist flagged: {warning}.",
    "Documentation note: {warning}.",
]

DAILYMED_CONTRAINDICATION_TEMPLATES = [
    "Contraindication identified: {contraindication}.",
    "This medication is contraindicated in patients with {contraindication}.",
    "Pharmacy alert: contraindication noted, {contraindication}.",
    "Physician aware of contraindication: {contraindication}.",
    "Chart reviewed for contraindications: {contraindication} identified.",
]

DAILYMED_INDICATION_TEMPLATES = [
    "Indicated for {indication}.",
    "This medication is prescribed for {indication}.",
    "Drug indication: {indication}.",
    "Per prescribing information, indicated for {indication}.",
]

DAILYMED_SIDE_EFFECT_TEMPLATES = [
    "Common side effects include {effect}.",
    "Patient developed {effect} after starting the medication.",
    "Monitoring for {effect} as listed side effect.",
    "Adverse reaction: {effect}. Physician notified.",
    "Patient reports {effect} since starting new medication.",
    "Side effect profile includes {effect}.",
]

# -- HCPCS procedure templates --
HCPCS_TEMPLATES = [
    "HCPCS procedure: {procedure}. Order placed.",
    "Billing code documented for {procedure}.",
    "Patient received {procedure} as part of treatment plan.",
    "Authorization obtained for {procedure}.",
    "Completed {procedure}. Documentation filed.",
    "Prior authorization approved for {procedure}.",
    "{procedure} scheduled for this admission.",
    "Patient underwent {procedure} without complications.",
    "Order entry: {procedure}.",
    "Insurance pre-certification for {procedure} confirmed.",
]

# -- SNOMED CT condition templates --
SNOMED_CONDITION_TEMPLATES = [
    "Diagnosis: {condition}.",
    "Patient presents with {condition}.",
    "History significant for {condition}.",
    "Active problem: {condition}.",
    "Assessment: {severity} {condition}.",
    "{condition} identified on clinical evaluation.",
    "Differential diagnosis includes {condition}.",
    "Patient being treated for {condition}.",
    "Chronic {condition} with acute exacerbation.",
    "New onset {condition} documented this encounter.",
    "Follow-up for previously diagnosed {condition}.",
    "Resolved: {condition}. No further treatment needed.",
    "Rule out {condition} pending further workup.",
    "Family history notable for {condition}.",
]

SNOMED_FINDING_TEMPLATES = [
    "Clinical finding: {finding}.",
    "On examination: {finding}.",
    "Noted on assessment: {finding}.",
    "Patient exhibiting {finding}.",
    "{finding} observed during examination.",
    "Pertinent positive: {finding}.",
    "Pertinent negative: no {finding}.",
    "Interval change: {finding} since last visit.",
]

SNOMED_PROCEDURE_TEMPLATES = [
    "Patient underwent {procedure}.",
    "{procedure} performed as planned.",
    "Scheduled for {procedure}.",
    "Post {procedure}: patient stable.",
    "Consent obtained for {procedure}.",
    "Referral placed for {procedure}.",
    "{procedure} completed without complications.",
]

SNOMED_OBSERVABLE_TEMPLATES = [
    "{observable} measured and documented.",
    "Monitoring {observable} closely.",
    "{observable} is {lab_value}.",
    "Trend in {observable} shows {direction}.",
    "Abnormal {observable} noted. Physician notified.",
]

SNOMED_VITALSIGN_TEMPLATES = [
    "{vital} recorded as {value}.",
    "Latest {vital}: {value}.",
    "{vital} trending {direction}.",
    "Abnormal {vital}: {value}. Provider notified.",
]

SNOMED_SUBSTANCE_TEMPLATES = [
    "Patient reports exposure to {substance}.",
    "Allergy documented: {substance}.",
    "No known allergy to {substance}.",
    "Environmental exposure to {substance} noted.",
    "Patient has sensitivity to {substance}.",
]

SNOMED_BODYSTRUCTURE_TEMPLATES = [
    "Examination of {structure} performed.",
    "Imaging ordered for {structure}.",
    "{structure} palpated and assessed.",
    "Tenderness noted over {structure}.",
    "{structure} appears normal on examination.",
    "Swelling of {structure} observed.",
]

# -- NCI Thesaurus templates --
NCI_CONDITION_TEMPLATES = [
    "Oncology assessment: {condition}.",
    "Patient diagnosed with {condition}.",
    "Staging workup for {condition} in progress.",
    "Treatment plan discussed for {condition}.",
    "{condition} confirmed on pathology.",
    "Patient undergoing treatment for {condition}.",
    "History of {condition}, currently in remission.",
    "{condition}: chemotherapy cycle {cycle} of {total}.",
    "Tumor board review for {condition}.",
    "New diagnosis: {condition}. Referral to oncology.",
]

NCI_DRUG_TEMPLATES = [
    "Chemotherapy agent: {drug}. Infusion started.",
    "Patient receiving {drug} for treatment.",
    "Pre-medications given before {drug} infusion.",
    "Post-infusion monitoring after {drug}.",
    "{drug} administered per protocol.",
    "Dose adjustment of {drug} due to {condition}.",
    "Patient tolerated {drug} infusion without reaction.",
]

NCI_PROCEDURE_TEMPLATES = [
    "Procedure: {procedure}. Pathology pending.",
    "Biopsy of {body_part}: {procedure}.",
    "{procedure} performed for diagnostic evaluation.",
    "Results from {procedure} to be reviewed at tumor board.",
    "Staging {procedure} completed.",
]

NCI_ANATOMY_TEMPLATES = [
    "Examination of {anatomy} unremarkable.",
    "Imaging focused on {anatomy}.",
    "Mass identified in {anatomy}.",
    "Biopsy of {anatomy} performed.",
    "{anatomy} assessed: no abnormalities.",
    "Tenderness localized to {anatomy}.",
]

NCI_LAB_TEMPLATES = [
    "Lab: {lab} is {lab_value}.",
    "{lab} ordered for monitoring.",
    "Trending {lab}: {direction}.",
    "Abnormal {lab}: {lab_value}. Repeat ordered.",
    "{lab} consistent with {condition}.",
]

NCI_SUBSTANCE_TEMPLATES = [
    "Patient exposed to {substance}.",
    "Allergy: {substance}. Documented in chart.",
    "Medication includes {substance}-based therapy.",
    "{substance} used in treatment protocol.",
]

# -- MeSH templates --
MESH_ANATOMY_TEMPLATES = [
    "Anatomy: {anatomy}.",
    "Examination of the {anatomy}.",
    "Imaging of the {anatomy} ordered.",
    "Patient reports pain in the {anatomy}.",
    "The {anatomy} was assessed and found to be normal.",
    "Tenderness noted over the {anatomy}.",
    "Palpation of the {anatomy} reveals {finding}.",
    "The {anatomy} appears {severity} on imaging.",
]

MESH_CONDITION_TEMPLATES = [
    "Diagnosis: {condition}.",
    "Patient treated for {condition}.",
    "{condition} documented as active problem.",
    "Assessment: {condition}. Plan: continue management.",
    "History of {condition}.",
    "New diagnosis of {condition} this visit.",
    "{condition} stable on current therapy.",
    "Referral for management of {condition}.",
]

MESH_PROCEDURE_TEMPLATES = [
    "{procedure} performed.",
    "Planned {procedure} discussed with patient.",
    "Post {procedure}: stable, no complications.",
    "Consent for {procedure} obtained.",
    "Undergoing {procedure} evaluation.",
]

MESH_PHYSIOLOGY_TEMPLATES = [
    "Physiological assessment: {term} within normal limits.",
    "Monitoring {term} closely.",
    "Abnormal {term} noted.",
    "{term} trending {direction}.",
]

MESH_SUBSTANCE_TEMPLATES = [
    "Patient reports history of {substance} use.",
    "Exposure to {substance} documented.",
    "No allergy to {substance}.",
    "Treatment involves {substance}.",
]

MESH_PSYCHOLOGY_TEMPLATES = [
    "Psychiatric assessment: {term}.",
    "Patient evaluated for {term}.",
    "Behavioral health consult for {term}.",
    "Screening positive for {term}.",
    "Mental health history includes {term}.",
]

MESH_HEALTHCARE_TEMPLATES = [
    "Healthcare service: {term}.",
    "Patient referred for {term}.",
    "Documentation: {term} provided.",
    "Insurance authorization for {term}.",
]

# ══════════════════════════════════════════════════════════════════════════════
# GENERATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("GENERATING V3 SENTENCES")
print("=" * 60)


def pick(lst, n=1):
    """Pick n random items from list."""
    if not lst:
        return ["unknown"] * n
    return [random.choice(lst) for _ in range(n)]


def get_terms_by_cat(source, category):
    """Get term strings for a given source and category."""
    return [t["term"] for t in all_terms.get(source, []) if t.get("category") == category]


# Pre-build category lookups for efficiency
print("\nBuilding category indexes...")
snomed_conditions = get_terms_by_cat("snomed_ct", "condition")
snomed_findings = get_terms_by_cat("snomed_ct", "finding")
snomed_procedures = get_terms_by_cat("snomed_ct", "procedure")
snomed_observables = get_terms_by_cat("snomed_ct", "observable_entity")
snomed_vitalsigns = get_terms_by_cat("snomed_ct", "vital_sign")
snomed_substances = get_terms_by_cat("snomed_ct", "substance")
snomed_bodystructures = get_terms_by_cat("snomed_ct", "body_structure")

nci_conditions = get_terms_by_cat("nci_thesaurus", "condition")
nci_drugs = get_terms_by_cat("nci_thesaurus", "drug")
nci_procedures = get_terms_by_cat("nci_thesaurus", "procedure")
nci_anatomy = get_terms_by_cat("nci_thesaurus", "anatomy")
nci_labs = get_terms_by_cat("nci_thesaurus", "lab_value")
nci_substances = get_terms_by_cat("nci_thesaurus", "substance")

dailymed_warnings = [t for t in all_terms.get("dailymed", []) if t.get("category") == "boxed_warning"]
dailymed_contraindications = [t for t in all_terms.get("dailymed", []) if t.get("category") == "contraindication"]
dailymed_indications = [t for t in all_terms.get("dailymed", []) if t.get("category") == "drug_indication"]
dailymed_side_effects = [t for t in all_terms.get("dailymed", []) if t.get("category") == "side_effect"]
dailymed_routes = [t for t in all_terms.get("dailymed", []) if t.get("category") == "dosage_route"]

hcpcs_procedures = [t["term"] for t in all_terms.get("hcpcs", [])]

mesh_anatomy = get_terms_by_cat("mesh", "anatomy")
mesh_conditions = get_terms_by_cat("mesh", "condition")
mesh_procedures = get_terms_by_cat("mesh", "procedure")
mesh_physiology = get_terms_by_cat("mesh", "physiology")
mesh_substances = get_terms_by_cat("mesh", "substance")
mesh_psychology = get_terms_by_cat("mesh", "psychology")
mesh_healthcare = get_terms_by_cat("mesh", "healthcare")
mesh_organisms = get_terms_by_cat("mesh", "organism")

# Also bring in v2 sources for cross-reference
rxnorm_drugs = [t["term"] for t in all_terms.get("rxnorm", []) if t.get("category") == "drug"][:2000]
fda_side_effects = [t["term"] for t in all_terms.get("fda", []) if t.get("category") == "side_effect"][:500]
loinc_tests = [t["term"] for t in all_terms.get("loinc", [])]

# Combine all conditions, drugs, findings, anatomy, procedures for cross-source templates
ALL_CONDITIONS = snomed_conditions + nci_conditions + mesh_conditions
ALL_DRUGS = nci_drugs + rxnorm_drugs
ALL_ANATOMY = nci_anatomy + mesh_anatomy + snomed_bodystructures
ALL_PROCEDURES = snomed_procedures + nci_procedures + mesh_procedures + hcpcs_procedures
ALL_FINDINGS = snomed_findings
ALL_LABS = nci_labs + loinc_tests

print(f"  Conditions: {len(ALL_CONDITIONS):,}")
print(f"  Drugs:      {len(ALL_DRUGS):,}")
print(f"  Anatomy:    {len(ALL_ANATOMY):,}")
print(f"  Procedures: {len(ALL_PROCEDURES):,}")
print(f"  Findings:   {len(ALL_FINDINGS):,}")
print(f"  Labs:       {len(ALL_LABS):,}")


# ── Stage 1: SNOMED CT sentences ───────────────────────────────────────────
STAGE = "snomed_ct"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 1] SNOMED CT sentences...")
    stage_count = 0

    # Conditions
    for item in all_terms.get("snomed_ct", []):
        term = item["term"]
        cat = item.get("category", "condition")
        tl = term.lower()

        if cat == "condition":
            # 2 templates per condition
            for _ in range(2):
                tmpl = random.choice(SNOMED_CONDITION_TEMPLATES)
                text = tmpl.format(
                    condition=tl,
                    severity=random.choice(SEVERITIES),
                )
                if add(text, "condition", "snomed_ct", term, STAGE):
                    stage_count += 1

            # Also use in physician templates (SOAP, HPI, etc.) — 1 per condition
            tmpl = random.choice(SOAP_ASSESSMENT_TEMPLATES + HPI_TEMPLATES)
            c2 = random.choice(snomed_conditions) if snomed_conditions else "unknown"
            text = tmpl.format(
                condition=tl, condition2=c2.lower(),
                age=random.choice(AGES), gender=random.choice(GENDERS),
                severity=random.choice(SEVERITIES), duration=random.choice(DURATIONS),
                body_part=random.choice(ALL_ANATOMY).lower() if ALL_ANATOMY else "chest",
                system="Cardiovascular",
            )
            if add(text, "condition", "snomed_ct", term, STAGE):
                stage_count += 1

        elif cat == "finding":
            tmpl = random.choice(SNOMED_FINDING_TEMPLATES)
            text = tmpl.format(finding=tl)
            if add(text, "finding", "snomed_ct", term, STAGE):
                stage_count += 1

        elif cat == "procedure":
            tmpl = random.choice(SNOMED_PROCEDURE_TEMPLATES)
            text = tmpl.format(procedure=tl)
            if add(text, "procedure", "snomed_ct", term, STAGE):
                stage_count += 1

        elif cat == "observable_entity":
            tmpl = random.choice(SNOMED_OBSERVABLE_TEMPLATES)
            text = tmpl.format(
                observable=tl,
                lab_value=random.choice(LAB_VALUES),
                direction=random.choice(DIRECTIONS),
            )
            if add(text, "observable", "snomed_ct", term, STAGE):
                stage_count += 1

        elif cat == "vital_sign":
            vs = random.choice(VITAL_SIGNS)
            val = random.choice(VITAL_VALUES.get(vs, ["within normal limits"]))
            tmpl = random.choice(SNOMED_VITALSIGN_TEMPLATES)
            text = tmpl.format(vital=tl, value=val, direction=random.choice(DIRECTIONS))
            if add(text, "vital_sign", "snomed_ct", term, STAGE):
                stage_count += 1

        elif cat == "substance":
            tmpl = random.choice(SNOMED_SUBSTANCE_TEMPLATES)
            text = tmpl.format(substance=tl)
            if add(text, "substance", "snomed_ct", term, STAGE):
                stage_count += 1

        elif cat == "body_structure":
            tmpl = random.choice(SNOMED_BODYSTRUCTURE_TEMPLATES)
            text = tmpl.format(
                structure=tl,
                finding=random.choice(["normal", "tender", "swollen", "unremarkable"]),
            )
            if add(text, "body_structure", "snomed_ct", term, STAGE):
                stage_count += 1

    print(f"  Generated {stage_count:,} SNOMED CT sentences")
    save_checkpoint(STAGE)


# ── Stage 2: NCI Thesaurus sentences ───────────────────────────────────────
STAGE = "nci_thesaurus"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 2] NCI Thesaurus sentences...")
    stage_count = 0

    for item in all_terms.get("nci_thesaurus", []):
        term = item["term"]
        cat = item.get("category", "condition")
        tl = term.lower()

        if cat == "condition":
            # 1 NCI template + 1 physician template
            tmpl = random.choice(NCI_CONDITION_TEMPLATES)
            text = tmpl.format(
                condition=tl,
                cycle=random.randint(1, 6), total=random.choice([4, 6, 8, 12]),
            )
            if add(text, "condition", "nci_thesaurus", term, STAGE):
                stage_count += 1

            # Also physician assessment
            tmpl = random.choice(SPECIALIST_TEMPLATES)
            text = tmpl.format(
                condition=tl,
                specialty=random.choice(["oncology", "hematology", "radiation oncology", "surgical oncology"]),
                age=random.choice(AGES), gender=random.choice(GENDERS),
                severity=random.choice(SEVERITIES),
                procedure=random.choice(nci_procedures).lower() if nci_procedures else "biopsy",
                direction=random.choice(DIRECTIONS),
            )
            if add(text, "condition", "nci_thesaurus", term, STAGE):
                stage_count += 1

        elif cat == "drug":
            tmpl = random.choice(NCI_DRUG_TEMPLATES)
            c = random.choice(nci_conditions).lower() if nci_conditions else "malignancy"
            text = tmpl.format(drug=tl, condition=c)
            if add(text, "drug", "nci_thesaurus", term, STAGE):
                stage_count += 1

        elif cat == "procedure":
            tmpl = random.choice(NCI_PROCEDURE_TEMPLATES)
            bp = random.choice(nci_anatomy).lower() if nci_anatomy else "tissue"
            text = tmpl.format(procedure=tl, body_part=bp)
            if add(text, "procedure", "nci_thesaurus", term, STAGE):
                stage_count += 1

        elif cat == "anatomy":
            tmpl = random.choice(NCI_ANATOMY_TEMPLATES)
            text = tmpl.format(anatomy=tl)
            if add(text, "anatomy", "nci_thesaurus", term, STAGE):
                stage_count += 1

        elif cat == "lab_value":
            tmpl = random.choice(NCI_LAB_TEMPLATES)
            c = random.choice(nci_conditions).lower() if nci_conditions else "malignancy"
            text = tmpl.format(
                lab=tl, lab_value=random.choice(LAB_VALUES),
                direction=random.choice(DIRECTIONS), condition=c,
            )
            if add(text, "lab_value", "nci_thesaurus", term, STAGE):
                stage_count += 1

        elif cat == "substance":
            tmpl = random.choice(NCI_SUBSTANCE_TEMPLATES)
            text = tmpl.format(substance=tl)
            if add(text, "substance", "nci_thesaurus", term, STAGE):
                stage_count += 1

    print(f"  Generated {stage_count:,} NCI Thesaurus sentences")
    save_checkpoint(STAGE)


# ── Stage 3: DailyMed sentences ────────────────────────────────────────────
STAGE = "dailymed"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 3] DailyMed sentences...")
    stage_count = 0

    for item in dailymed_warnings:
        term = item["term"]
        drug = item.get("metadata", {}).get("drug", "")
        # Many DailyMed warnings are already full sentences — use directly
        if len(term) > 20 and len(term) < 300:
            if add(term, "boxed_warning", "dailymed", drug, STAGE):
                stage_count += 1
        # Also wrap in template
        tmpl = random.choice(DAILYMED_WARNING_TEMPLATES)
        text = tmpl.format(warning=term.lower()[:200])
        if add(text, "boxed_warning", "dailymed", drug, STAGE):
            stage_count += 1

    for item in dailymed_contraindications:
        term = item["term"]
        drug = item.get("metadata", {}).get("drug", "")
        tmpl = random.choice(DAILYMED_CONTRAINDICATION_TEMPLATES)
        text = tmpl.format(contraindication=term.lower()[:200])
        if add(text, "contraindication", "dailymed", drug, STAGE):
            stage_count += 1

    for item in dailymed_indications:
        term = item["term"]
        drug = item.get("metadata", {}).get("drug", "")
        tmpl = random.choice(DAILYMED_INDICATION_TEMPLATES)
        text = tmpl.format(indication=term.lower()[:200])
        if add(text, "indication", "dailymed", drug, STAGE):
            stage_count += 1

    for item in dailymed_side_effects:
        term = item["term"]
        drug = item.get("metadata", {}).get("drug", "")
        tmpl = random.choice(DAILYMED_SIDE_EFFECT_TEMPLATES)
        text = tmpl.format(effect=term.lower()[:200])
        if add(text, "side_effect", "dailymed", drug, STAGE):
            stage_count += 1

    for item in dailymed_routes:
        term = item["term"]
        drug = item.get("metadata", {}).get("drug", "")
        text = f"Medication administered via {term.lower()} route."
        if add(text, "dosage_route", "dailymed", drug, STAGE):
            stage_count += 1

    print(f"  Generated {stage_count:,} DailyMed sentences")
    save_checkpoint(STAGE)


# ── Stage 4: HCPCS procedure sentences ─────────────────────────────────────
STAGE = "hcpcs"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 4] HCPCS procedure sentences...")
    stage_count = 0

    for item in all_terms.get("hcpcs", []):
        term = item["term"]
        code = item.get("metadata", {}).get("code", "")
        tl = term.lower()

        # 2 templates per procedure
        for _ in range(2):
            tmpl = random.choice(HCPCS_TEMPLATES)
            text = tmpl.format(procedure=tl)
            if add(text, "procedure", "hcpcs", f"{code}: {term}", STAGE):
                stage_count += 1

        # Also use in physician and nursing templates
        tmpl = random.choice(PROCEDURE_DOC_TEMPLATES)
        text = tmpl.format(procedure=tl, time=random.choice(TIMES))
        if add(text, "procedure", "hcpcs", f"{code}: {term}", STAGE):
            stage_count += 1

    print(f"  Generated {stage_count:,} HCPCS sentences")
    save_checkpoint(STAGE)


# ── Stage 5: MeSH sentences ────────────────────────────────────────────────
STAGE = "mesh"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 5] MeSH sentences...")
    stage_count = 0

    for item in all_terms.get("mesh", []):
        term = item["term"]
        cat = item.get("category", "condition")
        tl = term.lower()

        if cat == "anatomy":
            for tmpl_list in [MESH_ANATOMY_TEMPLATES, PHYSICAL_EXAM_TEMPLATES[:3]]:
                tmpl = random.choice(tmpl_list)
                text = tmpl.format(
                    anatomy=tl, body_part=tl,
                    finding=random.choice(["unremarkable", "tender to palpation", "normal", "within normal limits"]),
                    finding2=random.choice(["regular rate and rhythm", "no murmurs"]),
                    finding3=random.choice(["soft, non-tender", "bowel sounds present"]),
                    severity=random.choice(SEVERITIES),
                    measurement=random.choice(MEASUREMENTS),
                )
                if add(text, "anatomy", "mesh", term, STAGE):
                    stage_count += 1

        elif cat == "condition":
            for _ in range(2):
                tmpl = random.choice(MESH_CONDITION_TEMPLATES)
                text = tmpl.format(condition=tl)
                if add(text, "condition", "mesh", term, STAGE):
                    stage_count += 1

        elif cat == "procedure":
            tmpl = random.choice(MESH_PROCEDURE_TEMPLATES)
            text = tmpl.format(procedure=tl)
            if add(text, "procedure", "mesh", term, STAGE):
                stage_count += 1

        elif cat == "physiology":
            tmpl = random.choice(MESH_PHYSIOLOGY_TEMPLATES)
            text = tmpl.format(term=tl, direction=random.choice(DIRECTIONS))
            if add(text, "physiology", "mesh", term, STAGE):
                stage_count += 1

        elif cat == "substance":
            tmpl = random.choice(MESH_SUBSTANCE_TEMPLATES)
            text = tmpl.format(substance=tl)
            if add(text, "substance", "mesh", term, STAGE):
                stage_count += 1

        elif cat == "psychology":
            tmpl = random.choice(MESH_PSYCHOLOGY_TEMPLATES)
            text = tmpl.format(term=tl)
            if add(text, "psychology", "mesh", term, STAGE):
                stage_count += 1

        elif cat == "healthcare":
            tmpl = random.choice(MESH_HEALTHCARE_TEMPLATES)
            text = tmpl.format(term=tl)
            if add(text, "healthcare", "mesh", term, STAGE):
                stage_count += 1

        elif cat == "organism":
            # Organisms in clinical context
            templates = [
                "Culture positive for {organism}.",
                "Infection due to {organism} identified.",
                "Sensitivity testing ordered for {organism}.",
                "Patient treated for {organism} infection.",
                "Isolation precautions for {organism}.",
            ]
            tmpl = random.choice(templates)
            text = tmpl.format(organism=tl)
            if add(text, "organism", "mesh", term, STAGE):
                stage_count += 1

    print(f"  Generated {stage_count:,} MeSH sentences")
    save_checkpoint(STAGE)


# ── Stage 6: Cross-source physician scenarios ──────────────────────────────
STAGE = "physician_cross"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 6] Cross-source physician scenarios...")
    stage_count = 0

    # SOAP assessments combining conditions from different sources
    for _ in range(min(20000, len(ALL_CONDITIONS))):
        c1 = random.choice(ALL_CONDITIONS).lower()
        c2 = random.choice(ALL_CONDITIONS).lower()
        if c1 == c2:
            continue
        tmpl = random.choice(SOAP_ASSESSMENT_TEMPLATES)
        text = tmpl.format(
            condition=c1, condition2=c2,
            age=random.choice(AGES), gender=random.choice(GENDERS),
            severity=random.choice(SEVERITIES),
        )
        if add(text, "soap_assessment", "cross_source", f"{c1} + {c2}", STAGE):
            stage_count += 1

    # HPI narratives
    for _ in range(min(15000, len(ALL_CONDITIONS))):
        c1 = random.choice(ALL_CONDITIONS).lower()
        c2 = random.choice(ALL_CONDITIONS).lower()
        tmpl = random.choice(HPI_TEMPLATES)
        text = tmpl.format(
            condition=c1, condition2=c2,
            age=random.choice(AGES), gender=random.choice(GENDERS),
            severity=random.choice(SEVERITIES), duration=random.choice(DURATIONS),
            body_part=random.choice(ALL_ANATOMY).lower() if ALL_ANATOMY else "chest",
            system="Cardiovascular",
        )
        if add(text, "hpi", "cross_source", c1, STAGE):
            stage_count += 1

    # Review of Systems
    for _ in range(min(10000, len(ALL_CONDITIONS))):
        c1 = random.choice(ALL_CONDITIONS).lower()
        c2 = random.choice(ALL_CONDITIONS).lower()
        tmpl = random.choice(ROS_TEMPLATES)
        text = tmpl.format(
            condition=c1, condition2=c2,
            system=random.choice(["Constitutional", "Cardiovascular", "Respiratory", "GI", "Neurologic", "Musculoskeletal"]),
        )
        if add(text, "ros", "cross_source", c1, STAGE):
            stage_count += 1

    # Physical exam
    for _ in range(min(10000, len(ALL_ANATOMY))):
        bp = random.choice(ALL_ANATOMY).lower()
        f1 = random.choice(ALL_FINDINGS).lower() if ALL_FINDINGS else "unremarkable"
        tmpl = random.choice(PHYSICAL_EXAM_TEMPLATES)
        text = tmpl.format(
            body_part=bp, finding=f1,
            finding2=random.choice(["regular rate and rhythm", "no murmurs", "normal S1 S2"]),
            finding3=random.choice(["soft, non-tender", "bowel sounds present", "no organomegaly"]),
            severity=random.choice(["limited", "full", "reduced"]),
        )
        if add(text, "physical_exam", "cross_source", bp, STAGE):
            stage_count += 1

    # Radiology
    for _ in range(min(8000, len(ALL_ANATOMY))):
        bp = random.choice(ALL_ANATOMY).lower()
        f = random.choice(ALL_FINDINGS).lower() if ALL_FINDINGS else "no acute abnormality"
        tmpl = random.choice(RADIOLOGY_TEMPLATES)
        text = tmpl.format(
            body_part=bp, finding=f,
            measurement=random.choice(MEASUREMENTS),
            severity=random.choice(["normal", "abnormal", "unremarkable"]),
        )
        if add(text, "radiology", "cross_source", bp, STAGE):
            stage_count += 1

    # Surgical/op notes
    for _ in range(min(8000, len(ALL_PROCEDURES))):
        proc = random.choice(ALL_PROCEDURES).lower()
        bp = random.choice(ALL_ANATOMY).lower() if ALL_ANATOMY else "tissue"
        f = random.choice(ALL_FINDINGS).lower() if ALL_FINDINGS else "normal"
        tmpl = random.choice(SURGICAL_TEMPLATES)
        text = tmpl.format(
            procedure=proc, body_part=bp, finding=f,
        )
        if add(text, "surgical", "cross_source", proc, STAGE):
            stage_count += 1

    # Discharge summaries
    for _ in range(min(10000, len(ALL_CONDITIONS))):
        c = random.choice(ALL_CONDITIONS).lower()
        d1 = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "medications"
        d2 = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "discharge medications"
        tmpl = random.choice(DISCHARGE_TEMPLATES)
        text = tmpl.format(
            condition=c, drug=d1, drug2=d2,
            age=random.choice(AGES), gender=random.choice(GENDERS),
            specialty=random.choice(SPECIALTIES),
            procedure=random.choice(ALL_PROCEDURES).lower() if ALL_PROCEDURES else "treatment",
        )
        if add(text, "discharge", "cross_source", c, STAGE):
            stage_count += 1

    # Progress notes
    for _ in range(min(8000, len(ALL_LABS) if ALL_LABS else 1)):
        lab = random.choice(ALL_LABS).lower() if ALL_LABS else "CBC"
        c = random.choice(ALL_CONDITIONS).lower()
        tmpl = random.choice(PROGRESS_TEMPLATES)
        text = tmpl.format(
            condition=c, lab_test=lab,
            direction=random.choice(DIRECTIONS),
            lab_value=random.choice(LAB_VALUES),
        )
        if add(text, "progress_note", "cross_source", lab, STAGE):
            stage_count += 1

    # Specialist assessments
    for _ in range(min(8000, len(ALL_CONDITIONS))):
        c = random.choice(ALL_CONDITIONS).lower()
        tmpl = random.choice(SPECIALIST_TEMPLATES)
        text = tmpl.format(
            condition=c,
            specialty=random.choice(SPECIALTIES),
            age=random.choice(AGES), gender=random.choice(GENDERS),
            severity=random.choice(SEVERITIES),
            procedure=random.choice(ALL_PROCEDURES).lower() if ALL_PROCEDURES else "evaluation",
            direction=random.choice(DIRECTIONS),
        )
        if add(text, "specialist", "cross_source", c, STAGE):
            stage_count += 1

    print(f"  Generated {stage_count:,} cross-source physician sentences")
    save_checkpoint(STAGE)


# ── Stage 7: Cross-source nursing scenarios ────────────────────────────────
STAGE = "nursing_cross"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 7] Cross-source nursing scenarios...")
    stage_count = 0

    # SBAR handoffs
    for _ in range(min(10000, len(ALL_CONDITIONS))):
        c1 = random.choice(ALL_CONDITIONS).lower()
        c2 = random.choice(ALL_CONDITIONS).lower()
        d = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "current medications"
        tmpl = random.choice(SBAR_TEMPLATES)
        text = tmpl.format(
            condition=c1, condition2=c2,
            room=random.choice(ROOMS),
            age=random.choice(AGES), gender=random.choice(GENDERS),
            drug=d, severity=random.choice(SEVERITIES),
            finding=random.choice(ALL_FINDINGS).lower() if ALL_FINDINGS else "stable",
            procedure=random.choice(ALL_PROCEDURES).lower() if ALL_PROCEDURES else "evaluation",
        )
        if add(text, "sbar", "cross_source", c1, STAGE):
            stage_count += 1

    # Medication administration
    for _ in range(min(15000, len(ALL_DRUGS) if ALL_DRUGS else 1)):
        d = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "medication"
        tmpl = random.choice(MED_ADMIN_TEMPLATES)
        text = tmpl.format(
            drug=d,
            time=random.choice(TIMES),
            route=random.choice(ROUTES),
            dose=f"{random.choice([25, 50, 100, 125, 200, 250, 500, 1000])} {random.choice(UNITS[:4])}",
            condition=random.choice(ALL_CONDITIONS).lower() if ALL_CONDITIONS else "pain",
            severity=f"{random.randint(1,10)}",
        )
        if add(text, "med_admin", "cross_source", d, STAGE):
            stage_count += 1

    # Vitals
    for _ in range(min(5000, 5000)):
        vs1 = random.choice(VITAL_SIGNS)
        vs2 = random.choice(VITAL_SIGNS)
        while vs2 == vs1:
            vs2 = random.choice(VITAL_SIGNS)
        v1 = random.choice(VITAL_VALUES.get(vs1, ["within normal limits"]))
        v2 = random.choice(VITAL_VALUES.get(vs2, ["within normal limits"]))
        v3 = random.choice(VITAL_VALUES.get("oxygen saturation", ["96 percent"]))
        tmpl = random.choice(VITALS_TEMPLATES)
        text = tmpl.format(
            vital1=vs1, val1=v1,
            vital2=vs2, val2=v2,
            val3=v3,
            time=random.choice(TIMES),
            direction=random.choice(DIRECTIONS),
        )
        if add(text, "vitals", "cross_source", vs1, STAGE):
            stage_count += 1

    # Wound care
    for _ in range(min(5000, len(ALL_ANATOMY) if ALL_ANATOMY else 1)):
        bp = random.choice(ALL_ANATOMY).lower() if ALL_ANATOMY else "left lower extremity"
        tmpl = random.choice(WOUND_TEMPLATES)
        text = tmpl.format(
            body_part=bp,
            measurement=random.choice(MEASUREMENTS),
            wound_desc=random.choice(WOUND_DESCRIPTIONS),
        )
        if add(text, "wound_care", "cross_source", bp, STAGE):
            stage_count += 1

    # Assessment findings
    for _ in range(min(8000, len(ALL_FINDINGS) if ALL_FINDINGS else 1)):
        f = random.choice(ALL_FINDINGS).lower() if ALL_FINDINGS else "alert and oriented"
        bp = random.choice(ALL_ANATOMY).lower() if ALL_ANATOMY else "chest"
        tmpl = random.choice(ASSESSMENT_TEMPLATES)
        text = tmpl.format(
            finding=f, body_part=bp,
            severity=random.choice(SEVERITIES + [str(i) for i in range(1, 11)]),
            route=random.choice(["nasal cannula", "face mask", "room air", "high flow"]),
        )
        if add(text, "nursing_assessment", "cross_source", f, STAGE):
            stage_count += 1

    # Pain assessment
    for _ in range(min(5000, len(ALL_ANATOMY) if ALL_ANATOMY else 1)):
        bp = random.choice(ALL_ANATOMY).lower() if ALL_ANATOMY else "abdomen"
        d = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "pain medication"
        tmpl = random.choice(PAIN_TEMPLATES)
        text = tmpl.format(
            body_part=bp, drug=d,
            severity=str(random.randint(1, 10)),
            finding=random.choice(["sharp", "dull", "aching", "throbbing", "burning", "stabbing", "pressure"]),
            time=random.choice(TIMES),
        )
        if add(text, "pain", "cross_source", bp, STAGE):
            stage_count += 1

    # I&O
    for _ in range(min(3000, 3000)):
        tmpl = random.choice(IO_TEMPLATES)
        text = tmpl.format(
            amount=random.choice([100, 150, 200, 250, 300, 500, 750, 1000, 1200, 1500]),
            amount2=random.choice([100, 200, 300, 400, 500, 600, 800, 1000]),
            procedure=random.choice(ALL_PROCEDURES).lower() if ALL_PROCEDURES else "surgery",
        )
        if add(text, "intake_output", "cross_source", "", STAGE):
            stage_count += 1

    # Safety
    for _ in range(min(3000, len(ALL_CONDITIONS) if ALL_CONDITIONS else 1)):
        c = random.choice(ALL_CONDITIONS).lower() if ALL_CONDITIONS else "seizures"
        tmpl = random.choice(SAFETY_TEMPLATES)
        text = tmpl.format(
            condition=c,
            finding=random.choice(["IV line", "NG tube", "Foley catheter", "oxygen tubing", "telemetry leads"]),
        )
        if add(text, "safety", "cross_source", c, STAGE):
            stage_count += 1

    print(f"  Generated {stage_count:,} cross-source nursing sentences")
    save_checkpoint(STAGE)


# ── Stage 8: Cross-source general clinical ─────────────────────────────────
STAGE = "general_cross"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 8] Cross-source general clinical sentences...")
    stage_count = 0

    # Lab results with conditions
    for _ in range(min(10000, len(ALL_LABS) if ALL_LABS else 1)):
        lab = random.choice(ALL_LABS).lower() if ALL_LABS else "CBC"
        c = random.choice(ALL_CONDITIONS).lower() if ALL_CONDITIONS else "anemia"
        tmpl = random.choice(LAB_RESULT_TEMPLATES)
        text = tmpl.format(
            lab_test=lab, lab_value=random.choice(LAB_VALUES),
            condition=c, direction=random.choice(DIRECTIONS),
            time=random.choice(TIMES),
        )
        if add(text, "lab_result", "cross_source", lab, STAGE):
            stage_count += 1

    # Consults
    for _ in range(min(5000, len(ALL_CONDITIONS))):
        c = random.choice(ALL_CONDITIONS).lower()
        tmpl = random.choice(CONSULT_TEMPLATES)
        text = tmpl.format(
            condition=c,
            specialty=random.choice(SPECIALTIES),
            severity=random.choice(SEVERITIES),
        )
        if add(text, "consult", "cross_source", c, STAGE):
            stage_count += 1

    # Code/emergency
    for _ in range(min(3000, len(ALL_CONDITIONS))):
        c = random.choice(ALL_CONDITIONS).lower()
        tmpl = random.choice(CODE_TEMPLATES)
        text = tmpl.format(
            condition=c, time=random.choice(TIMES),
        )
        if add(text, "emergency", "cross_source", c, STAGE):
            stage_count += 1

    # Procedure documentation
    for _ in range(min(8000, len(ALL_PROCEDURES))):
        proc = random.choice(ALL_PROCEDURES).lower()
        tmpl = random.choice(PROCEDURE_DOC_TEMPLATES)
        text = tmpl.format(procedure=proc, time=random.choice(TIMES))
        if add(text, "procedure_doc", "cross_source", proc, STAGE):
            stage_count += 1

    # Condition + drug combos
    for _ in range(min(15000, len(ALL_CONDITIONS))):
        c = random.choice(ALL_CONDITIONS).lower()
        d1 = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "medications"
        d2 = random.choice(ALL_DRUGS).lower() if ALL_DRUGS else "discharge meds"
        tmpl = random.choice(CONDITION_DRUG_TEMPLATES)
        text = tmpl.format(condition=c, drug=d1, drug2=d2)
        if add(text, "condition_drug", "cross_source", f"{c} + {d1}", STAGE):
            stage_count += 1

    print(f"  Generated {stage_count:,} cross-source general sentences")
    save_checkpoint(STAGE)


# ── Stage 9: LLM-augmented sentences (if available) ───────────────────────
STAGE = "llm_augmented"
if STAGE not in checkpoint_sources_done and USE_LLM and llm_pipeline is not None:
    print(f"\n[Stage 9] LLM-augmented sentence generation...")
    stage_count = 0

    # Sample conditions for LLM prompting
    sample_conditions = random.sample(ALL_CONDITIONS, min(500, len(ALL_CONDITIONS)))

    for condition in sample_conditions:
        prompt = f"Generate a realistic clinical sentence about a patient with {condition.lower()}:\n-"
        generated = llm_generate(prompt, num_sentences=3)
        for sent in generated:
            if add(sent, "llm_generated", "llm_augmented", condition, STAGE):
                stage_count += 1

    print(f"  Generated {stage_count:,} LLM-augmented sentences")
    save_checkpoint(STAGE)
elif STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 9] Skipped — no LLM available within 4GB VRAM cap")


# ── Stage 10: V2 source re-generation (new templates for existing sources) ─
STAGE = "v2_sources_extended"
if STAGE not in checkpoint_sources_done:
    print(f"\n[Stage 10] Extended templates for v2 sources (RxNorm, FDA, LOINC, etc.)...")
    stage_count = 0

    # RxNorm drugs in physician templates (SOAP, discharge, progress)
    for item in all_terms.get("rxnorm", [])[:3000]:
        term = item["term"]
        cat = item.get("category", "drug")
        if cat != "drug":
            continue
        tl = term.lower()

        # Discharge template
        c = random.choice(ALL_CONDITIONS).lower() if ALL_CONDITIONS else "the primary diagnosis"
        tmpl = random.choice(DISCHARGE_TEMPLATES)
        d2 = random.choice(rxnorm_drugs).lower() if rxnorm_drugs else "discharge medications"
        text = tmpl.format(
            condition=c, drug=tl, drug2=d2,
            age=random.choice(AGES), gender=random.choice(GENDERS),
            specialty=random.choice(SPECIALTIES),
            procedure=random.choice(ALL_PROCEDURES).lower() if ALL_PROCEDURES else "treatment",
        )
        if add(text, "drug_discharge", "rxnorm", term, STAGE):
            stage_count += 1

    # LOINC labs in physician templates
    for item in all_terms.get("loinc", []):
        term = item["term"]
        tl = term.lower()

        tmpl = random.choice(PROGRESS_TEMPLATES)
        text = tmpl.format(
            condition=random.choice(ALL_CONDITIONS).lower() if ALL_CONDITIONS else "the underlying condition",
            lab_test=tl,
            direction=random.choice(DIRECTIONS),
            lab_value=random.choice(LAB_VALUES),
        )
        if add(text, "lab_progress", "loinc", term, STAGE):
            stage_count += 1

    # FDA side effects in physician context
    for item in all_terms.get("fda", []):
        term = item["term"]
        cat = item.get("category", "")
        if cat == "side_effect":
            tmpl = random.choice(DAILYMED_SIDE_EFFECT_TEMPLATES)
            text = tmpl.format(effect=term.lower())
            if add(text, "side_effect", "fda", term, STAGE):
                stage_count += 1

    # Nursing curated in physician context
    for item in all_terms.get("nursing", []):
        term = item["term"]
        cat = item.get("category", "nursing")
        # Wrap nursing terms in physician templates
        tmpl = random.choice(PROGRESS_TEMPLATES[:3])
        text = tmpl.format(
            condition=term if len(term) < 60 else term[:60],
            lab_test=random.choice(ALL_LABS).lower() if ALL_LABS else "labs",
            direction=random.choice(DIRECTIONS),
            lab_value=random.choice(LAB_VALUES),
        )
        if add(text, cat, "nursing_physician", term, STAGE):
            stage_count += 1

    # Abbreviations in physician context
    for item in all_terms.get("abbreviations", []):
        term = item["term"]
        sf = item.get("metadata", {}).get("short_form", "")
        if sf:
            templates = [
                f"Assessment: {sf}, that is {term.lower()}, noted on evaluation.",
                f"The patient's history includes {sf}, also known as {term.lower()}.",
                f"Physician documented {sf}, which stands for {term.lower()}.",
            ]
            tmpl = random.choice(templates)
            if add(tmpl, "abbreviation", "abbreviations", term, STAGE):
                stage_count += 1

    print(f"  Generated {stage_count:,} extended v2-source sentences")
    save_checkpoint(STAGE)


# ══════════════════════════════════════════════════════════════════════════════
# FINAL OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("WRITING FINAL OUTPUT")
print("=" * 60)

# Remove internal checkpoint metadata
for s in sentences:
    s.pop("_source_stage", None)

# Shuffle
random.shuffle(sentences)

# Write
with open(OUTPUT, "w") as f:
    for s in sentences:
        f.write(json.dumps(s) + "\n")

# Clean up checkpoint
if CHECKPOINT.exists():
    CHECKPOINT.unlink()

# ── Stats ────────────────────────────────────────────────────────────────────
elapsed = time.time() - start_time
by_category = defaultdict(int)
by_source = defaultdict(int)
for s in sentences:
    by_category[s["category"]] += 1
    by_source[s["source_api"]] += 1

print(f"\n{'=' * 60}")
print(f"V3 SENTENCE GENERATION COMPLETE")
print(f"{'=' * 60}")
print(f"\nTotal v3 sentences: {len(sentences):,}")
print(f"Deduped against: {len(existing_texts):,} existing (v1+v2)")
print(f"Time elapsed: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
print(f"Rate: {len(sentences)/elapsed:.0f} sentences/sec")
print(f"LLM used: {'Yes' if USE_LLM else 'No (template-only)'}")

print(f"\nBy category:")
for cat, count in sorted(by_category.items(), key=lambda x: -x[1]):
    print(f"  {cat:30s}: {count:>8,}")

print(f"\nBy source API:")
for src, count in sorted(by_source.items(), key=lambda x: -x[1]):
    print(f"  {src:30s}: {count:>8,}")

print(f"\nOutput: {OUTPUT}")
print(f"Next: run synthesize_audio_v3.py or similar TTS pipeline")
