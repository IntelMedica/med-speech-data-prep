# API Access Guide

Step-by-step instructions for obtaining API keys and access to each medical terminology source.

---

## UMLS / SNOMED CT

**Required for:** `collect_terms_snomed.py`

The Unified Medical Language System (UMLS) provides access to SNOMED CT, RxNorm, MeSH, and many other medical terminologies through a single REST API.

### Steps

1. Go to [https://uts.nlm.nih.gov/uts/signup-login](https://uts.nlm.nih.gov/uts/signup-login)
2. Create a free NLM account (institutional email recommended but not required)
3. Accept the UMLS Metathesaurus License Agreement
4. Go to your profile: [https://uts.nlm.nih.gov/uts/profile](https://uts.nlm.nih.gov/uts/profile)
5. Under "API Key", click "Generate" to create your key
6. Copy the key

### Configure

Add to your `.env.local`:
```bash
export UMLS_API_KEY="your-key-here"
```

### Verify

```bash
source .env.local
curl -s "https://uts-ws.nlm.nih.gov/rest/search/current?string=test&apiKey=$UMLS_API_KEY" | python3 -m json.tool | head -5
```

You should see a JSON response with search results.

### Rate Limits

- ~20 requests/second (the scripts are set to 14 req/sec to stay safe)
- No monthly quota for academic/research use

---

## HuggingFace

**Required for:** `upload_dataset_v2.py`, `upload_dataset_16khz.py`, `upload_fixed_shards.py`, `split_train_val_test.py`

Only needed if you want to upload datasets to HuggingFace Hub.

### Steps

1. Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Click "New token"
3. Name it (e.g., "med-speech-data-prep")
4. Select **Write** access
5. Click "Generate"
6. Copy the token

### Configure

Add to your `.env.local`:
```bash
export HF_TOKEN="hf_your-token-here"
```

For faster uploads, also install:
```bash
pip install hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
```

---

## DailyMed

**Required for:** `collect_terms_dailymed.py`

**No authentication needed.** DailyMed provides free public API access.

- API documentation: [https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm](https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm)
- Base URL: `https://dailymed.nlm.nih.gov/dailymed/services/v2/`
- Rate limit: Be polite -- the scripts add 0.8s delay between requests

---

## openFDA

**Required for:** `collect_terms_v2.py` (FDA section)

**Authentication is optional.** Without a key you get 240 requests/minute. With a key you get 120,000 requests/day.

### Steps (optional, for higher rate limits)

1. Go to [https://open.fda.gov/apis/authentication/](https://open.fda.gov/apis/authentication/)
2. Enter your email
3. Receive an API key via email
4. Add to `.env.local`:

```bash
export FDA_API_KEY="your-key-here"
```

---

## RxNorm

**Required for:** `collect_terms_v2.py` (RxNorm section)

**No authentication needed.** RxNorm provides free public API access.

- API documentation: [https://lhncbc.nlm.nih.gov/RxNav/APIs/](https://lhncbc.nlm.nih.gov/RxNav/APIs/)
- Base URL: `https://rxnav.nlm.nih.gov/REST/`
- Rate limit: Reasonable use (the scripts add delays between requests)

---

## MeSH (Medical Subject Headings)

**Required for:** `collect_terms_mesh.py`

**No authentication needed.** MeSH data is accessible via a public SPARQL endpoint.

- SPARQL endpoint: `https://id.nlm.nih.gov/mesh/sparql`
- Documentation: [https://id.nlm.nih.gov/mesh/](https://id.nlm.nih.gov/mesh/)
- Limitation: 10,000 row hard limit per SPARQL query (the script queries per tree branch to work around this)

---

## NCI Thesaurus

**Required for:** `collect_terms_nci.py`

**No authentication needed.** The NCI EVS REST API is publicly accessible.

- API documentation: [https://api-evsrest.nci.nih.gov/swagger-ui.html](https://api-evsrest.nci.nih.gov/swagger-ui.html)
- Base URL: `https://api-evsrest.nci.nih.gov/api/v1/`
- ~180,000 concepts available, filtered to nursing-relevant oncology

---

## HCPCS (Healthcare Common Procedure Coding System)

**Required for:** `collect_terms_hcpcs.py`

**No authentication needed.** Two data sources are used:

1. **NLM Clinical Tables API** (primary): `https://clinicaltables.nlm.nih.gov/api/hcpcs/v3/search`
2. **CMS Annual File** (fallback): Downloaded from CMS.gov if the API returns insufficient results

---

## LOINC (Logical Observation Identifiers Names and Codes)

**Required for:** `collect_terms_v2.py` (LOINC section)

LOINC data is included via the NLM Clinical Tables API (no auth) and optionally via local LOINC files.

### For local LOINC files (optional, for more comprehensive coverage)

1. Go to [https://loinc.org/downloads/](https://loinc.org/downloads/)
2. Create a free account
3. Download the LOINC table (CSV format)
4. Place in `data/loinc/`

---

## CMS / ICD-10-CM

**Required for:** `collect_terms_v2.py` (ICD-10 section)

ICD-10-CM files can be downloaded from CMS:
- [https://www.cms.gov/medicare/coding-billing/icd-10-codes](https://www.cms.gov/medicare/coding-billing/icd-10-codes)
- No authentication required for download
- The script reads local ICD-10 files from `data/icd10/`

---

## Summary

| API | Auth | Cost | Setup Time |
|-----|------|------|-----------|
| UMLS/SNOMED CT | API key | Free | 5-10 min (account + license) |
| HuggingFace | Write token | Free | 2 min |
| DailyMed | None | Free | 0 min |
| openFDA | Optional | Free | 2 min |
| RxNorm | None | Free | 0 min |
| MeSH | None | Free | 0 min |
| NCI Thesaurus | None | Free | 0 min |
| HCPCS | None | Free | 0 min |
| LOINC | Download account | Free | 5 min |
| ICD-10-CM | Download | Free | 5 min |
