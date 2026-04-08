# Pre-Publish Checklist

Run through this checklist before any release or push to `main`.

---

## Security

- [ ] **Leak scanner passed** -- No `/home/`, no IP addresses, no API keys in any script
  ```bash
  grep -rn '/home/' scripts/ && echo "FAIL: hardcoded home paths" || echo "PASS"
  grep -rn '100\.\|192\.168\.\|10\.0\.' scripts/ && echo "FAIL: hardcoded IPs" || echo "PASS"
  grep -rn 'api_key=\|token=\|password=' scripts/ && echo "FAIL: hardcoded secrets" || echo "PASS"
  ```

- [ ] **`.env.example` has all required vars documented**
- [ ] **`.env.local` is gitignored** -- verify with `git check-ignore .env.local`
- [ ] **No `.env` files are tracked** -- `git ls-files | grep -i env` should return nothing

## Code Quality

- [ ] **All scripts pass syntax check**
  ```bash
  for f in scripts/*.py; do python3 -c "import ast; ast.parse(open('$f').read())" && echo "OK: $f" || echo "FAIL: $f"; done
  ```

- [ ] **All imports resolve** -- run each script with `--help` or a dry-run flag if available
- [ ] **No TODO/FIXME/HACK comments** that reference internal systems

## Documentation

- [ ] **README.md links work** -- click every link in the README
- [ ] **docs/ links work** -- verify cross-references between doc files
- [ ] **HuggingFace dataset links work** -- verify links to `huggingface.co/intelmedica/`
- [ ] **Script docstrings are accurate** -- each script's docstring matches its current behavior

## Repository

- [ ] **License file present** -- `LICENSE` exists and contains CC BY-NC 4.0
- [ ] **`.gitignore` is comprehensive** -- covers data files, env files, models, caches
- [ ] **`requirements.txt` is complete** -- all imported packages are listed
- [ ] **No data files committed** -- `git ls-files | grep -E '\.(wav|mp3|parquet|jsonl|csv)$'` should return nothing
- [ ] **No model files committed** -- `git ls-files | grep -E '\.(bin|safetensors|gguf|pt|onnx)$'` should return nothing

## Final Verification

- [ ] **Fresh clone test** -- clone the repo to a new directory, follow the Getting Started guide, and verify DailyMed collection works
- [ ] **`configs/sources.json` is up to date** -- all API URLs are current
- [ ] **`configs/env.example` matches `.env.example`** -- both files have the same variables
