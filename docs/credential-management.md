# Credential Management

How we manage secrets and API keys for this project.

---

## For Contributors

If you are contributing to this project and do not have access to our internal Vault instance, use the `.env.local` pattern:

1. Copy the example file:
   ```bash
   cp .env.example .env.local
   ```

2. Edit `.env.local` with your API keys:
   ```bash
   export UMLS_API_KEY="your-umls-api-key"
   export HF_TOKEN="hf_your-huggingface-token"
   export FDA_API_KEY="your-optional-fda-key"
   ```

3. Source it before running scripts:
   ```bash
   source .env.local
   ```

**`.env.local` is gitignored.** It will never be committed to the repository.

---

## Internal Credential Storage

IntelMedica uses [HashiCorp Vault](https://www.vaultproject.io/) for secret management and [Vaultwarden](https://github.com/dani-garcia/vaultwarden) (Bitwarden-compatible) as a backup/cross-reference.

### Vault Secret Paths

| Secret | Vault Path |
|--------|-----------|
| UMLS API Key | `secret/intelmedica/umls` |
| HuggingFace Token | `secret/intelmedica/huggingface` |

### Credential Protocol

Our internal protocol for any secret:

1. **Store FIRST** -- Save to Vault and Vaultwarden before deploying anywhere
2. **Then deploy** -- Set environment variables, CI secrets, etc.
3. **Verify** -- Read back from both stores to confirm
4. **Never hardcode** -- Secrets live in Vault and `.env.local`, never in source code

### Retrieving from Vault (internal only)

```bash
# UMLS API key
export UMLS_API_KEY=$(vault kv get -field=api_key secret/intelmedica/umls)

# HuggingFace token
export HF_TOKEN=$(vault kv get -field=token secret/intelmedica/huggingface)
```

---

## Security Rules

- **Never commit `.env.local`** or any file containing API keys
- **Never hardcode secrets** in scripts (use `os.environ.get()`)
- **Rotate keys** if you suspect they have been exposed
- **Use the minimum access level** -- read-only tokens where possible, write tokens only for upload scripts
- The `.gitignore` file blocks `.env`, `.env.local`, and common secret file patterns
