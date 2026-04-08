# Data Quality

Why quality matters for ASR training, and the 12 cleaning rules applied by `clean_terms_v3.py`.

---

## Why Quality Matters

ASR models learn from examples. If you train on garbage, the model learns garbage. Medical ASR has specific quality risks:

- **Chemical formulas** (IUPAC names) are not pronounceable -- they add noise
- **Experimental drug codes** (NCI phase-0 identifiers) are never spoken in clinical settings
- **Molecular biology terms** (gene fusion, CRISPR constructs) are lab vocabulary, not bedside vocabulary
- **Abbreviation soup** (HCPCS short descriptions) sounds robotic when synthesized
- **Survey instruments** (LOINC questionnaire names) are administrative, not clinical
- **Veterinary terms** waste training compute on non-human medical vocabulary

The cleaning pipeline catches these while preserving legitimate medical terminology through false-positive protections.

---

## The 12 Cleaning Rules

### Rule 1: Chemical Formulas

**What it removes:** IUPAC chemical names, nested parentheses, boronic acid compounds.

| Trigger | Example (removed) |
|---------|-------------------|
| Nested parens depth >= 3 | `((1R,2S)-1-amino-2-indanol)phosphate` |
| `-yl)` pattern | `(3-methylbutanoyl)-CoA dehydrogenase` |
| `(3z)-` stereochemistry | `(3Z)-3-decenoyl-CoA` |
| `boronic acid` | `2-thiopheneboronic acid` |
| Starts with `((` or `[(` | `((2S)-piperidin-2-yl)methanol` |
| 3+ hyphens + digits + parens | `2-(4-chloro-3-nitro-phenyl)-acetic acid` |

**False-positive protection:** COVID/SARS-CoV vaccine terms are exempted (e.g., "BNT162b2" triggers the formula heuristic but is kept because it matches the COVID exemption).

---

### Rule 2: NCI Experimental Codes

**What it removes:** Short alphanumeric codes from NCI Thesaurus that represent experimental drug candidates.

| Pattern | Example (removed) |
|---------|-------------------|
| `^[a-z]{2,5}-?\d{3,6}$` | `fac00109`, `abt-263`, `pha-793887` |

**False-positive protection:** Codes that exist in the RxNorm drug database are kept (they are real approved drugs).

---

### Rule 3: Molecular Biology

**What it removes:** Gene therapy constructs, CRISPR terms, research-only molecular biology.

| Blocklist term | Example (removed) |
|----------------|-------------------|
| gene mutation | `BRCA1 gene mutation analysis` |
| lentiviral | `lentiviral transduced CAR-T cells` |
| plasmid | `plasmid DNA construct` |
| transfection | `lipofection transfection reagent` |
| antisense oligonucleotide | `phosphorothioate antisense oligonucleotide` |
| sirna, shrna, crispr | `CRISPR-Cas9 gene editing` |
| chimeric antigen | `anti-CD19 chimeric antigen receptor` |

---

### Rule 4: HCPCS Abbreviation Density

**What it removes:** HCPCS descriptions where 60%+ of words are 4 characters or fewer (abbreviation soup that sounds unnatural when spoken).

| Example (removed) | Why |
|-------------------|-----|
| `insrt atril pm w/l vent lead` | 6/6 words <= 4 chars (100%) |
| `rep tot shld arthrp comp w/o` | 5/6 words <= 4 chars (83%) |
| `trnscath plmt ivs sept def` | 5/5 words <= 4 chars (100%) |

**Only applied to HCPCS source.** Other sources are not affected.

---

### Rule 5: DailyMed Fragments

**What it removes:** Boilerplate text and section fragments from drug labels.

| Trigger | Example (removed) |
|---------|-------------------|
| Starts with "warning:" | `Warning: see full prescribing information` |
| Starts with "see full prescribing" | `See full prescribing information for complete...` |
| Contains section reference `(5.1)` | `Hepatotoxicity (5.1) may occur` |
| Under 5 characters | `and` (extracted as fragment) |
| Leading/trailing punctuation | `, nausea, and` |

**Only applied to DailyMed source.**

---

### Rule 6: MeSH Non-Medical

**What it removes:** MeSH descriptors from information science (tree L) and humanities (tree K), plus a blocklist of non-medical terms.

| Trigger | Example (removed) |
|---------|-------------------|
| Tree prefix L (info science) | `Machine Learning`, `Data Mining` |
| Tree prefix K (humanities) | `Moral Obligations`, `Existentialism` |
| Blocklist | `phytoremediation`, `remote sensing`, `computer vision` |

---

### Rule 7: Product Codes

**What it removes:** NDC codes, short alphanumeric identifiers, and product codes.

| Pattern | Example (removed) |
|---------|-------------------|
| 8-digit number | `12345678` |
| Short alphanum (no spaces, has digits) | `A1234`, `1-7F9`, `2X-121` |

---

### Rule 8: Too Short

**What it removes:** Terms under 3 characters or pure numbers.

| Example (removed) | Reason |
|-------------------|--------|
| `AB` | Under 3 chars |
| `42` | Pure number |
| (empty string) | Empty |

---

### Rule 9: Veterinary

**What it removes:** Veterinary-specific terms (equine, canine, feline, porcine, ovine, bovine).

| Example (removed) | Example (kept) |
|-------------------|----------------|
| `canine distemper vaccine` | `heparin sodium (bovine)` -- drug allowlist |
| `equine influenza` | `avian influenza` -- human disease |
| `feline leukemia virus` | `bovine heart valve prosthesis` -- human surgery |
| `porcine circovirus` | RxNorm source terms -- all kept |

**False-positive protections:**
- RxNorm source terms are always kept (real human drugs)
- Brand names in brackets are kept (e.g., `[Methergine]`)
- Human-drug allowlist: heparin, thrombin, digoxin, encephalitis, etc.
- "avian influenza" is always kept (human disease concern)

---

### Rule 10: LOINC Survey Instruments

**What it removes:** LOINC entries that are survey/questionnaire instruments rather than clinical lab tests.

| Example (removed) | Example (kept) |
|-------------------|----------------|
| `PHQ-9 Depression Screening survey` | `Basic metabolic panel` |
| `CMS Assessment tool` | `Drug toxicology panel` |
| `PNDS nursing data set questionnaire` | `Electrolytes panel` |

**Key distinction:** The word "panel" alone does NOT trigger removal. Only terms containing survey-specific keywords (survey, questionnaire, R-Outcomes, PNDS, CMS Assessment, assessment tool, screening tool) are removed.

---

### Rule 11: Deduplication

**What it removes:** Duplicate terms (case-insensitive, after all other rules have been applied).

Applied last to ensure only clean terms are deduplicated against each other.

---

### Rule 12: TNM Version References

**What it removes:** TNM staging version metadata (e.g., "v7", "v8") that is not spoken clinically.

| Example (removed) |
|-------------------|
| `TNM finding v8` |
| `AJCC v7 staging` |

---

## Before/After Summary

Typical results when running on the full term set:

| Source | Before | After | Removed | % Removed |
|--------|--------|-------|---------|-----------|
| rxnorm | ~45K | ~43K | ~2K | 4.7% |
| snomed_ct | ~28K | ~25K | ~3K | 11.2% |
| dailymed | ~15K | ~13K | ~2K | 13.3% |
| mesh | ~25K | ~22K | ~3K | 12.0% |
| nci_thesaurus | ~20K | ~15K | ~5K | 25.0% |
| hcpcs | ~7K | ~5K | ~2K | 28.6% |
| fda | ~12K | ~11K | ~1K | 8.3% |
| loinc | ~2K | ~1.8K | ~200 | 10.0% |
| **TOTAL** | **~187K** | **~155K** | **~32K** | **17.5%** |

---

## Sentence-Level Quality Filters

The merge script (`merge_v2_into_v3.py`) applies additional quality filters at the sentence level:

- **Minimum length:** 15 characters
- **Chemical formula check:** Same as term-level rule 1
- **Molecular biology check:** Same as term-level rule 3
- **Veterinary check:** Same as term-level rule 9

---

## Template Deduplication

Sentence generation uses deterministic seeds (`random.seed(42)`) and case-insensitive dedup sets to prevent template collision. Each sentence is checked against:

1. The current generation's dedup set
2. Previous version sentences (v1, v2)
3. The merged output (v3)
