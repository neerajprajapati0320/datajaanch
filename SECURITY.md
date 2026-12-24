# Security & privacy

## Privacy model (stated accurately)

- The browser uploads the file to the Streamlit server, which processes it
  **in memory only**. The app never writes the dataset to disk and never
  sends it to any third party or LLM.
- On **localhost**, that server is your own computer — data never leaves it.
- On a **cloud deployment**, the file travels to that server. Do not upload
  sensitive data to a deployment you do not control.
- Original PII never enters the audit trail for ANY fix (masking, trim, category, duplicate removal all redact), and report examples mask PII values.
- Exported Excel/CSV cells are sanitised against spreadsheet formula
  injection (`=`, `+`, `-`, `@` prefixes).

## Upload guards

- 50 MB upload cap (`.streamlit/config.toml` + server-side check).
- File-signature validation: `.xlsx` must be a readable ZIP package,
  legacy `.xls` must carry the OLE signature, `.csv` must be text
  (NUL bytes anywhere are rejected).
- Zip-bomb guard: an `.xlsx` expanding beyond 250 MB uncompressed is
  rejected from the ZIP directory before any parser decompresses it.
- Malformed files produce a clean error message, never a crash
  (see `benchmarks/fuzz_malformed.py`, 106 hostile cases).

## Deploying safely

1. **Set a password** before exposing the app beyond localhost:
   copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
   with a long random `app_password`, or set the
   `DATAJAANCH_PASSWORD` environment variable. Without one, anyone who
   can reach the URL can use the app. The example file's placeholder
   password is never accepted, and 5 wrong attempts lock the gate
   for a minute (per session).
2. Serve over HTTPS (your host / reverse proxy terminates TLS).
3. Never commit `.streamlit/secrets.toml` — it is in `.gitignore`.
4. Keep dependencies updated: `pip install -U -r requirements.txt`.

## Reporting a problem

Open a GitHub issue with steps to reproduce. Do not include real personal
data in the report — a small synthetic example is enough.

## SQL and LLM boundaries (v2/v3)

- SQL access is read-only: single SELECT/WITH statement, write/DDL
  keywords rejected, row limit applied. Database credentials come
  only from the `DATAJAANCH_DATABASE_URL` environment variable —
  never from the UI or chat.
- The optional LLM narrative is off unless `DATAJAANCH_LLM_URL` and
  `DATAJAANCH_LLM_MODEL` are set AND the user clicks the opt-in
  button. It receives only aggregate scores, issue counts and column
  names/roles — no cell values, no PII, no sample rows.
