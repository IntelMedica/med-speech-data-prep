#!/usr/bin/env python3
"""
Split each audience sentence dataset into 70/15/15 train/val/test splits,
delete old HuggingFace repos, and re-upload with proper splits and dataset cards.

Input files:
  - prep/datasets/sentences-nursing.jsonl   (40,247)
  - prep/datasets/sentences-physician.jsonl (107,906)
  - prep/datasets/sentences-general.jsonl   (313,447)

Output per audience:
  - prep/datasets/sentences-{audience}-train.jsonl (70%)
  - prep/datasets/sentences-{audience}-val.jsonl   (15%)
  - prep/datasets/sentences-{audience}-test.jsonl  (15%)

HuggingFace repos:
  - jfmdai/nursing-sentences
  - jfmdai/physician-sentences
  - jfmdai/general-medical-sentences

Run:  python3 training/scripts/split_train_val_test.py
"""

import json
import os
import sys
import textwrap
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi

# ── Paths ────────────────────────────────────────────────────────────────────
TRAINING_ROOT = Path(__file__).resolve().parent.parent
PREP = TRAINING_ROOT / "prep" / "datasets"

SEED = 42

AUDIENCES = [
    {
        "name": "nursing",
        "input": PREP / "sentences-nursing.jsonl",
        "repo": os.environ.get("HF_REPO_NURSING", "jfmdai/nursing-sentences"),
        "pretty_name": "Nursing Clinical Sentences",
        "description": "Synthetic nursing documentation sentences for medical ASR fine-tuning. Covers SBAR handoffs, medication administration, nursing assessments, wound care, vitals, pain assessment, triage, and more.",
    },
    {
        "name": "physician",
        "input": PREP / "sentences-physician.jsonl",
        "repo": os.environ.get("HF_REPO_PHYSICIAN", "jfmdai/physician-sentences"),
        "pretty_name": "Physician Clinical Sentences",
        "description": "Synthetic physician documentation sentences for medical ASR fine-tuning. Covers SOAP notes, HPI, ROS, physical exam, surgical notes, radiology, discharge summaries, consults, and more.",
    },
    {
        "name": "general",
        "input": PREP / "sentences-general.jsonl",
        "repo": os.environ.get("HF_REPO_GENERAL", "jfmdai/general-medical-sentences"),
        "pretty_name": "General Medical Sentences",
        "description": "Synthetic general medical sentences for medical ASR fine-tuning. Covers conditions, drugs, procedures, lab results, anatomy, side effects, dosage routes, and more.",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def load_jsonl(path: Path) -> list[dict]:
    """Load all records from a JSONL file."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def stratified_split(records: list[dict], seed: int = SEED) -> tuple[list, list, list]:
    """
    Stratified split by `category` field: 70% train, 15% val, 15% test.

    For categories with fewer than 3 samples (can't stratify into 3 splits),
    those get placed into train directly.
    """
    categories = [r.get("category", "unknown") for r in records]
    cat_counts = Counter(categories)

    # Separate rare categories (< 3 samples) -- can't stratify these
    rare_indices = []
    normal_indices = []
    for i, cat in enumerate(categories):
        if cat_counts[cat] < 3:
            rare_indices.append(i)
        else:
            normal_indices.append(i)

    normal_records = [records[i] for i in normal_indices]
    normal_cats = [categories[i] for i in normal_indices]
    rare_records = [records[i] for i in rare_indices]

    # First split: 70% train / 30% temp
    train_recs, temp_recs, train_cats, temp_cats = train_test_split(
        normal_records, normal_cats,
        test_size=0.30,
        random_state=seed,
        stratify=normal_cats,
    )

    # Second split: temp -> 50/50 val/test (= 15%/15% of total)
    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=0.50,
        random_state=seed,
        stratify=temp_cats,
    )

    # Add rare records to train
    train_recs.extend(rare_records)

    return train_recs, val_recs, test_recs


def write_jsonl(records: list[dict], path: Path):
    """Write records to a JSONL file."""
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def print_split_stats(name: str, train: list, val: list, test: list):
    """Print split statistics with category distribution."""
    total = len(train) + len(val) + len(test)
    print(f"\n{'─' * 60}")
    print(f"  {name.upper()}")
    print(f"{'─' * 60}")
    print(f"  Total:      {total:>8,}")
    print(f"  Train:      {len(train):>8,}  ({len(train)/total*100:.1f}%)")
    print(f"  Validation: {len(val):>8,}  ({len(val)/total*100:.1f}%)")
    print(f"  Test:       {len(test):>8,}  ({len(test)/total*100:.1f}%)")

    # Category distribution per split
    print(f"\n  Category distribution:")
    all_cats = sorted(set(
        r.get("category", "unknown") for r in train + val + test
    ))
    train_cats = Counter(r.get("category", "unknown") for r in train)
    val_cats = Counter(r.get("category", "unknown") for r in val)
    test_cats = Counter(r.get("category", "unknown") for r in test)

    print(f"  {'Category':<35s} {'Train':>8s} {'Val':>8s} {'Test':>8s} {'Total':>8s}")
    print(f"  {'─' * 35} {'─' * 8} {'─' * 8} {'─' * 8} {'─' * 8}")
    for cat in all_cats:
        t = train_cats[cat]
        v = val_cats[cat]
        te = test_cats[cat]
        print(f"  {cat:<35s} {t:>8,} {v:>8,} {te:>8,} {t+v+te:>8,}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: DELETE OLD HF REPOS
# ══════════════════════════════════════════════════════════════════════════════

def delete_old_repos(api: HfApi, audiences: list[dict]):
    """Delete existing HF dataset repos."""
    print(f"\n{'=' * 60}")
    print("STEP 2: DELETE OLD HF REPOS")
    print(f"{'=' * 60}")

    for aud in audiences:
        repo = aud["repo"]
        try:
            api.delete_repo(repo, repo_type="dataset")
            print(f"  Deleted {repo}")
        except Exception as e:
            print(f"  Skip {repo}: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: UPLOAD WITH PROPER SPLITS
# ══════════════════════════════════════════════════════════════════════════════

def build_readme(aud: dict, train: list, val: list, test: list) -> str:
    """Build a HuggingFace dataset card README."""
    total = len(train) + len(val) + len(test)

    # Category distribution table
    all_cats = sorted(set(
        r.get("category", "unknown") for r in train + val + test
    ))
    train_cats = Counter(r.get("category", "unknown") for r in train)
    val_cats = Counter(r.get("category", "unknown") for r in val)
    test_cats = Counter(r.get("category", "unknown") for r in test)

    cat_rows = []
    for cat in all_cats:
        t = train_cats[cat]
        v = val_cats[cat]
        te = test_cats[cat]
        cat_rows.append(f"| {cat} | {t:,} | {v:,} | {te:,} | {t+v+te:,} |")

    cat_table = "\n".join(cat_rows)

    # Size category
    if total < 10_000:
        size_cat = "1K<n<10K"
    elif total < 100_000:
        size_cat = "10K<n<100K"
    elif total < 1_000_000:
        size_cat = "100K<n<1M"
    else:
        size_cat = "1M<n<10M"

    readme = textwrap.dedent(f"""\
    ---
    license: cc-by-nc-4.0
    language:
    - en
    task_categories:
    - automatic-speech-recognition
    - text-generation
    tags:
    - medical
    - nursing
    - physician
    - clinical
    - asr
    - healthcare
    - synthetic
    - nlp
    pretty_name: "{aud['pretty_name']}"
    size_categories:
    - {size_cat}
    ---

    # {aud['pretty_name']}

    {aud['description']}

    ## Dataset Structure

    ### Splits

    | Split | Count | Percentage |
    |-------|------:|----------:|
    | train | {len(train):,} | {len(train)/total*100:.1f}% |
    | validation | {len(val):,} | {len(val)/total*100:.1f}% |
    | test | {len(test):,} | {len(test)/total*100:.1f}% |
    | **Total** | **{total:,}** | **100%** |

    ### Fields

    | Field | Type | Description |
    |-------|------|-------------|
    | `text` | string | The sentence text |
    | `category` | string | Clinical category (e.g., sbar, med_admin, soap_assessment) |
    | `source_api` | string | Source terminology API used for generation |
    | `term` | string | Source medical term (may be empty) |
    | `audience` | string | Target audience ({aud['name']}) |

    ### Category Distribution

    | Category | Train | Validation | Test | Total |
    |----------|------:|-----------:|-----:|------:|
    {cat_table}

    ## Generation Pipeline

    1. Medical terms collected from UMLS (RxNorm, MeSH, SNOMED CT), DailyMed, HCPCS, NCI Thesaurus
    2. Sentences generated using Qwen 3.5 2B with clinical context prompts
    3. Post-processed: medical typo correction, deduplication, quality filtering
    4. Stratified 70/15/15 split by category (seed=42)

    ## Intended Use

    - Fine-tuning ASR models (Whisper, MedASR) for medical transcription
    - Training medical NLP models
    - Benchmarking medical speech recognition

    ## Limitations

    - Synthetic data only (not from real clinical encounters)
    - English language only
    - Generated by LLM -- may contain occasional errors

    ## License

    CC BY-NC 4.0

    ## Author

    Junaid Farooq, MD / [IntelMedica LLC](https://intelmedica.ai) / Physician-Led Open-Source Medical AI
    """)

    return readme


def upload_dataset(api: HfApi, aud: dict, train: list, val: list, test: list):
    """Upload a dataset with proper train/val/test splits."""
    repo = aud["repo"]
    print(f"\n  Uploading {repo}...")

    # Convert to HF Datasets
    train_ds = Dataset.from_list(train)
    val_ds = Dataset.from_list(val)
    test_ds = Dataset.from_list(test)

    ds_dict = DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": test_ds,
    })

    # Push dataset
    ds_dict.push_to_hub(repo, private=True)
    print(f"    Dataset pushed: {len(train):,} train / {len(val):,} val / {len(test):,} test")

    # Upload README
    readme_content = build_readme(aud, train, val, test)
    api.upload_file(
        path_or_fileobj=readme_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
    )
    print(f"    README uploaded")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("SPLIT + UPLOAD: 70/15/15 Train/Val/Test")
    print("=" * 60)

    api = HfApi()
    all_splits = {}  # name -> (train, val, test)

    # ── Step 1: Split each audience ─────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("STEP 1: STRATIFIED SPLIT (70/15/15)")
    print(f"{'=' * 60}")

    for aud in AUDIENCES:
        name = aud["name"]
        input_path = aud["input"]

        if not input_path.exists():
            print(f"\n  ERROR: {input_path} not found, skipping {name}")
            continue

        print(f"\n  Loading {name} from {input_path.name}...")
        records = load_jsonl(input_path)
        print(f"    Loaded {len(records):,} records")

        train, val, test = stratified_split(records)

        # Write split files
        for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
            out_path = PREP / f"sentences-{name}-{split_name}.jsonl"
            write_jsonl(split_data, out_path)

        print_split_stats(name, train, val, test)
        all_splits[name] = (train, val, test)

    # ── Step 2: Delete old HF repos ────────────────────────────────────────
    delete_old_repos(api, AUDIENCES)

    # ── Step 3: Upload with proper splits ───────────────────────────────────
    print(f"\n{'=' * 60}")
    print("STEP 3: UPLOAD TO HUGGINGFACE")
    print(f"{'=' * 60}")

    for aud in AUDIENCES:
        name = aud["name"]
        if name not in all_splits:
            continue
        train, val, test = all_splits[name]
        upload_dataset(api, aud, train, val, test)

    # ── Final Summary ───────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("FINAL SUMMARY")
    print(f"{'=' * 60}")
    for aud in AUDIENCES:
        name = aud["name"]
        if name not in all_splits:
            continue
        train, val, test = all_splits[name]
        total = len(train) + len(val) + len(test)
        print(f"  {name:15s}: {total:>8,} total | {len(train):>8,} train | {len(val):>7,} val | {len(test):>7,} test | repo: {aud['repo']}")

    print(f"\nDone. All 3 repos uploaded with train/validation/test splits.")


if __name__ == "__main__":
    main()
