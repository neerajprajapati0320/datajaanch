# Changelog

## v4.4.0 — 2026-12-24 (Polish: premium UI, evidence, case study)
- Premium professional UI: theme, hero banner, metric cards, score
  band with severity chips, styled tabs/sidebar/expanders.
- Before / After comparison: score delta, category before-vs-after
  table, resolved vs remaining issues, changed-cell samples,
  side-by-side original/cleaned data.
- Evidence-based AI insights: every claim carries evidence counts,
  method and confidence; no evidence, no claim.
- README rewritten for GitHub with real UI screenshots
  (docs/screenshots/: dashboard, before-after, ai-insights).
- Real-world case study on UCI Adult Census Income (48,842 records,
  no planted errors) with reproducible script: core 97.79 -> 97.82
  after approved duplicate removal, fairness disparity 0.36 flagged,
  ML train/test contamination detected.
- ML readiness contamination penalty no longer rounds to zero.
- Fail-closed quality gates: --min-score now evaluated on file,
  SQLite and batch paths; DuckDB/chunked profiling exits 2 rather
  than silently passing a gate it cannot compute; empty contracts
  and empty datasets never PASS; API ?min_score= returns 422 on
  failure; UI warns instead of success when issues remain.
- Claims clarified across README/release notes (localhost vs cloud
  privacy, likely cause = hypothesis, score 100 = rules found
  nothing, test/fuzz scope, certificate integrity vs identity).
- 134 tests PASS; ruff clean.

## v4.3.0 — 2026-12-24 (Reliability: real-data audit)
- Audit found silent wrong results: JSON files crashed; mixed-type
  columns, infinite values, mixed boolean styles and invisible
  zero-width characters all scored a clean 100.
- JSON/JSONL/NDJSON/TSV reading with nested flattening
  (addr.city); duplicate/blank headers renamed clearly and flagged.
- New validity checks: mixed_types, infinite_values,
  boolean_variants, hidden_characters, bad_header — with approved
  fixes for hidden characters and boolean standardisation.
- Property fuzz: 200 random datasets, zero crashes, scores always
  in 0-100, every issue carries cause + impact. Fix idempotency
  and preview-count-equals-applied-count tested. Clean data still
  scores exactly 100; sample unchanged (86.21).
- 125 tests PASS; malformed fuzz 106/0; ruff clean.

## v4.2.0 — 2026-12-24 (Advanced-English report + important additions)
- Report is Advanced English only (Basic level removed on owner's
  order).
- Row-level diff by key: added/removed/changed/unchanged.
- Time-series checks: gaps, duplicate timestamps, ordering.
- Fairness check: group outcome-rate disparity (four-fifths rule).
- k-anonymity re-identification risk from quasi-identifiers.
- Hash-signed quality certificate + tamper verification
  (optional HMAC secret).
- Batch folder analysis (`cli --batch`) with CI exit code and
  optional webhook alert via DATAJAANCH_WEBHOOK_URL.
- 119 tests PASS; ruff clean.

## v4.1.0 — 2026-12-24 (English-only product language)
- All product text is now English: tabs renamed to Unique Features
  and Advanced Features; Q&A takes plain-English questions.

## v4.0.0 — 2026-12-24 (Advanced features)
- ML Readiness: leakage (correlation > 0.98, target copies,
  post-outcome names), class imbalance, train/test contamination
  from duplicate rows, weak features, small-data warning.
- Join Doctor: key match rate, orphan keys both sides, predicted
  join rows, explosion factor, many-to-many verdict.
- English Q&A: deterministic answers to plain-English
  questions (score, biggest problem, duplicates, missing,
  outliers, PII, column name); unknown questions get a clear
  "did not understand", never a guess.
- Best-plan optimizer: every fix combination simulated, best
  score gain at lowest risk recommended (sample: 86.21 -> 88.92).
- Score history: local SQLite run store with trend vs last run.
- India checks: GSTIN format + checksum, PIN zone vs state.
- 113 tests PASS; ruff clean.

## v3.1.0 — 2026-12-24 (Unique features)
- What-if simulator: each fix applied on a copy, score gain shown
  before approval (sample: city spelling fix +1.93 points).
- Fix-to-code: approved fixes exported as a standalone pandas
  script (cleaning_steps.py) for the user's own pipeline.
- Auto data contract: generate JSON contract from trusted data
  (columns, roles, required, allowed categories, ranges) and
  validate later files against it.
- DPDP readiness score + checklist (personal-data columns, consent
  presence; readiness only, not legal advice).
- Cost of bad data: bad-record count x per-record cost.
- English narrative + WhatsApp-ready manager summary
  (aggregate numbers only).
- 107 tests PASS; ruff clean.

## v3.0.0 — 2026-12-24 (v2.0 Scalability + v3.0 AI-assisted)
- DuckDB large-file engine: SQL-aggregated profile, missing/unique/
  numeric stats, exact + key duplicate counts for CSV/Parquet
  (measured 1M rows: CSV 2.47s, Parquet 0.61s). CLI `--engine duckdb`.
- Chunked streaming CSV analysis (missing/invalid/key duplicates)
  without loading the whole file. CLI `--engine chunked`.
- Parquet upload; SQLite profiling + table/read-only-SELECT reading
  in UI and CLI; PostgreSQL/MySQL via optional SQLAlchemy with the
  URL from DATAJAANCH_DATABASE_URL only (never UI/chat credentials).
- AI Insights tab: local narrative report, root-cause concentration
  suggestions, fix recommendations by impact/risk, anomaly-row
  z-score explanation, column relationships (correlations +
  functional dependencies), data-drift comparison (PSI, mean shift,
  missing-rate, new categories).
- Optional LLM narrative: explicit opt-in via DATAJAANCH_LLM_URL /
  MODEL / KEY env vars; sends ONLY aggregate scores/counts/roles —
  never raw values. Deterministic engine remains source of truth;
  AI suggestions still need user approval.
- 102 tests PASS; fuzz 106 cases 0 crashes; ruff clean.

## v1.3.0 — 2026-12-20 (deep code-review fixes)
- Correctness: token-based column roles, most-unique key detection,
  "no key" respected, uniqueness as union, placeholders applied to
  every check, optional columns + cell completeness, allow-future /
  allow-negative columns, date-format auto-detection, business-rule
  and password config validation (non-ASCII safe).
- Outliers: binary/low-cardinality and ID columns excluded,
  IsolationForest robust threshold instead of forced contamination,
  log-scale for skewed amounts. Clean 1000-row data: anomaly 98.0
  (was 74.7 in review).
- Privacy: audit trail redacts PII for every fix, report examples
  masked, Verhoeff checksum for Aadhaar, PII-in-free-text detection,
  smarter formula sanitiser (+91 phones and @handles preserved),
  raw + Excel-safe downloads, example password rejected, lockout.
- File reading: dtype=str + safe inference (phones/leading zeros/
  placeholders preserved), cp1252, delimiter sniffing, Excel sheet
  and header-row options.
- Performance: cached analysis/previews, on-demand reports, capped
  preview audit materialisation (100K preview 23s -> ~3s).
- Product: full affected-row + flagged-row downloads, impact metrics
  table, replay-history UI, reports include cleaning impact.
- Engineering: pyproject, ruff clean, Dockerfile, CLI mode,
  requirements floor streamlit>=1.49 + lockfile + CI minimum-version
  job, feature-named tests, session config refreshed on apply.
- 90 tests PASS (84 + 6 UI in venv).

## v1.2.4 — 2026-12-20 (release-ready)
- Renamed to **DataJaanch** (name verified free on PyPI + GitHub;
  working title was DataSentinel AI).
- Malformed-file fuzz suite: 106 hostile cases, 0 crashes; fixed a
  mutated-ZIP crash in upload validation; zip-bomb guard; `xlrd`
  declared so legacy `.xls` actually reads.
- Deployment security: optional password gate (Streamlit secrets or
  `DATAJAANCH_PASSWORD`), hardened `.streamlit/config.toml`,
  SECURITY.md with deployment checklist.
- GitHub-ready: MIT license, CI workflow, .gitignore.

## v1.2.3 — 2026-12-20
- Streamlit UI end-to-end tests (AppTest) + real-server smoke check.
- Fixed Anomaly Explorer histogram crash, Apply success message wiped
  by rerun, anomaly score showing "None / 100".

## v1.2.2 — 2026-12-20
- Pandas string/categorical dtype support via shared `is_text_series()`
  (pandas 3 reads text as `str` dtype, not object).

## v1.2.1 — 2026-12-20
- Legacy `.xls` OLE signature, numeric PII detection, formula-injection
  sanitisation for string/categorical dtypes, reproducible cleaning
  history with replay + fingerprint verification, fuzzy-duplicate
  blocking with comparison budget, expanded benchmarks.

## v1.2.0 — 2026-12-20
- Reliability: fuzzy near-duplicates, composite keys, locale dates,
  Indian mobile validation, business rules, custom placeholders,
  user-chosen category spelling, PII masking, undo/rollback, impact
  analysis, dashboard tabs.

## v1.1.1 / v1.1 / v1.0 — 2026-12-20
- Approval reset across uploads, accurate privacy statement,
  spreadsheet row numbers, core vs anomaly score separation,
  sequential fix previews, audit trail, HTML/Excel/PDF reports.
