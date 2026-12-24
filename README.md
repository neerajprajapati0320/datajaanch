# DataJaanch — Intelligent Data Quality & Anomaly Detection

> **Data quality — problem, cause, impact, fix.**

Most data-quality tools only **detect** problems. DataJaanch also explains:

1. **What** is wrong — with exact affected rows
2. **Why** it likely happened — a likely-cause hypothesis with
   the evidence behind it (not a proven root cause)
3. **What impact** it has on the business — per column role
4. **What fix** is safe — applied only after your approval, with a full
   audit trail and a Before / After comparison

![DataJaanch dashboard](docs/screenshots/dashboard.png)

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV, Excel, Parquet, JSON/JSONL, TSV or SQLite file — or click
the sample dataset button. Run it on localhost and your data never
leaves your machine; on a cloud deployment the file is uploaded to
that server (see Safety & privacy below).

Also available without the UI:

```bash
python -m cli data.csv --min-score 80        # CI quality gate
python -m cli --batch ./incoming --min-score 90
python -m cli big.csv --engine duckdb        # large-file profiling
# (profiling only, no core score — a --min-score gate fails
#  closed with exit 2 instead of silently passing)
```

## Real-world case study

Run end-to-end on the **UCI Adult Census Income** dataset — 48,842 real
census records, no planted errors
([full case study](case_study/CASE_STUDY.md), reproducible with
`python case_study/run_case_study.py`):

- Core quality score **97.79/100**; completeness 92.59 (known census
  non-response in workclass/occupation), 52 exact duplicate rows found
- Evidence-based insights with counts, rates, method and confidence
- Approved duplicate removal: 48,842 → 48,790 rows, score 97.79 → 97.82,
  uniqueness 99.89 → 100
- Fairness check: income-outcome disparity ratio 0.36 (flagged for
  investigation before any decision use)
- ML readiness flagged train/test contamination from the duplicates

![Before / After comparison](docs/screenshots/before-after.png)

## What it checks

- **Completeness** — missing values and placeholders (`N/A`, `?`, `-999`
  only when you configure it), empty rows/columns, optional columns
- **Uniqueness** — exact duplicates, duplicate keys (composite too),
  fuzzy near-duplicates (review-only)
- **Validity** — invalid emails, Indian mobile numbers, impossible
  values, invalid/future dates, mixed date formats, numbers stored as
  text, **mixed-type columns, infinite values, invisible zero-width
  characters, duplicate/blank headers**, business rules you define,
  GSTIN checksum and PIN-code/state consistency
- **Consistency** — category spellings (`Mumbai` / `mumbai ` / `MUMBAI`),
  mixed boolean styles (`yes`/`TRUE`/`0`/`No`), constant columns
- **Anomalies (review-only)** — IQR outliers, IsolationForest row
  anomalies. A genuine high-value transaction is not bad data, so
  outliers never lower the core score and are never auto-deleted
- **Privacy** — PII detection (email, phone, PAN, Aadhaar with Verhoeff
  checksum, including PII embedded in free text), approved masking,
  DPDP readiness, k-anonymity re-identification risk. Original PII is
  redacted before it reaches the audit trail or reports
  (masked examples only, never the original value)

## Cleaning you can trust

- **Nothing changes without your approval** of that specific fix
- Sequential previews: previewed change counts are tested to
  equal the applied change counts
- **Before / After comparison** — score movement, category table,
  resolved vs remaining issues, changed-cell samples, side-by-side data
- Audit trail for every change: unique audit ID, operation ID, original
  and updated value (PII-redacted), reason, approval, timestamp
- Undo/rollback, and a reproducible cleaning history (JSON) that
  replays on the original file and verifies the final fingerprint
- What-if simulator (score gain per fix before approval), best-plan
  optimizer, and export of approved fixes as a ready pandas script
- Reports in Advanced English: HTML, Excel, PDF, WhatsApp-ready summary,
  tamper-evident quality certificate (hash; HMAC when you
  supply a secret — without a secret it proves integrity,
  not who issued it)

![Evidence-based AI insights](docs/screenshots/ai-insights.png)

## Evidence-based AI insights

Every insight carries its **evidence** (counts, rates, example rows),
the **method** that produced it, and a **confidence** level derived from
sample size. No evidence, no claim. These are deterministic,
rule-based insights with evidence attached — not a generative AI
opinion, and the likely cause is a hypothesis to verify, not a proven
root cause. The deterministic engine is the source of truth; the
optional LLM narrative is explicit opt-in and receives only aggregate
scores and counts, not raw values or PII.

## Quality score (transparent, mathematically consistent)

Two scores, kept separate on purpose: the **Core Data Quality Score**
(completeness 25, uniqueness 20, validity 25, consistency 15) and the
**Anomaly Review Score** (outliers only).

```
category_score = 100 x (1 - affected_rows / applicable_rows)
core_score     = sum(weight_i x score_i) / sum(weight_i for applicable categories)
```

If a category does not apply (e.g. no text columns), its score is not
zero — it is excluded and its weight redistributed proportionally.
Data that passes every applicable core check scores 100
(that means these rules found nothing — not that the data
is guaranteed correct); the sample dataset scores 86.21.

## Scale

- DuckDB engine profiles 1M-row CSV in ~2.5s and Parquet in ~0.6s
  (measured) without loading the file into memory
- Chunked streaming analysis, SQLite/PostgreSQL/MySQL profiling with
  read-only queries, batch folder checks with webhook alerts
- ML readiness (leakage, imbalance, train/test contamination), Join
  Doctor (match/orphan/explosion prediction), row-level diff, drift
  detection (PSI), time-series checks, fairness disparity, data
  contracts generated from good data

## Safety & privacy

- 50 MB upload limit, extension + file-signature validation,
  malformed-file fuzzing (106 hostile cases in the test set,
  0 crashes), zip-bomb guard
- Formula-injection protection on exported CSV/Excel
- Privacy, stated accurately: the browser uploads the file to the
  Streamlit server, which processes it in memory. On localhost that
  server is your own computer. On a cloud deployment the file travels
  to that server — do not upload sensitive data there. The app never
  stores your dataset or sends it to any third party.
- Optional password gate for hosted deployments (see
  [SECURITY.md](SECURITY.md))

## Tests

134 tests — known-error verification of the detection rules, the score
formula, weight redistribution, audit behaviour, preview-equals-apply,
fix idempotency, fail-closed quality gates, 200-dataset property
fuzzing (no crashes and scores within 0–100 in that test set),
malformed-file fuzz, and Streamlit UI end-to-end. Passing tests are
evidence, not a production guarantee — validate on your own data:

```bash
python -m unittest discover -s tests -v
```

## Project structure

```
datajaanch/
├── app.py                  # Streamlit UI (premium theme)
├── engine/                 # analyzer, checks, DuckDB/chunked/SQL,
│                           # drift, unique, advanced, reliability
├── explanations/           # cause/impact engine, evidence insights
├── cleaning/               # fix preview/approval, session, history
├── reports/                # HTML / Excel / PDF reports
├── case_study/             # UCI Adult real-world case study
├── sample_data/            # synthetic sales data, planted errors
└── tests/                  # 134 tests
```

## Known limitations

- The full fix/approval workflow is in-memory pandas; for very large
  files use DuckDB/chunked profiling first, then clean a filtered extract.
- Detection rules are tuned on synthetic, sample and census data;
  validate scores against your own datasets before operational decisions.
- The password gate is a single shared password for personal/small-team
  hosting — not multi-user access control.
- DPDP readiness is a checklist, not legal advice; cost estimates depend
  on your per-record figure. Fairness disparity is a statistical
  signal to investigate, not proof of discrimination. The quality
  score measures the rules above, not universal correctness.

## License

MIT — see [LICENSE](LICENSE).

*Developed under the working title "DataSentinel AI"; renamed after
verifying "DataJaanch" was free on PyPI and GitHub (20 Dec 2026).*
