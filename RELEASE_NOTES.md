# DataJaanch v4.4.0 — Release Notes

**Data quality — problem, cause, impact, fix.**

DataJaanch does not just detect data problems. It explains why they
likely happened, what business impact they have, and lets you approve
every fix with a full audit trail and a Before / After comparison.

## Highlights

- **Premium Streamlit dashboard** — quality score cards, severity
  chips, Cleaning Studio, Anomaly Explorer, Column Profiler,
  AI Insights, Unique and Advanced feature tabs
- **Evidence-based AI insights** — every claim carries evidence
  counts, method and confidence; no evidence, no claim
- **Before / After comparison** — score delta, category table,
  resolved vs remaining issues, changed cells, side-by-side data
- **Approval-gated cleaning** — sequential previews, audit trail with
  PII redaction, undo, reproducible replayable history
- **Reliability-audited** — mixed types, infinite values, boolean
  variants, hidden characters and bad headers are caught instead of
  silently scoring 100; 200-dataset property fuzz, 106 malformed-file
  fuzz cases with zero crashes in that test set
- **Scale** — DuckDB large-file profiling (1M rows CSV ~2.5s),
  chunked streaming, SQLite/PostgreSQL/MySQL read-only profiling,
  batch CI mode with webhook alerts
- **India-aware checks** — mobile numbers, PAN, Aadhaar (Verhoeff),
  GSTIN checksum, PIN/state consistency, DPDP readiness
- **Real-world case study** — UCI Adult Census, 48,842 records:
  core score 97.79 → 97.82 after approved duplicate removal,
  fairness disparity and ML train/test contamination flagged
  (see `case_study/CASE_STUDY.md`)

## Install and run

```bash
pip install -r requirements.txt
streamlit run app.py
# or: python -m cli data.csv --min-score 80
```

## Verification

- 134 tests PASS in the full dependency environment
  (evidence, not a production guarantee)
  (Streamlit, DuckDB, scikit-learn, PyArrow installed)
- Ruff lint clean
- Data passing every applicable core check scores 100
  (these rules found nothing — not a correctness guarantee);
  sample dataset 86.21 → 88.92
  after approved fixes

## Fail-closed quality gates

- CLI `--min-score` gate is evaluated on every path that computes a
  score (file, SQLite, batch); profiling engines that cannot compute
  the score exit 2 instead of silently succeeding
- Empty/malformed data contracts and empty datasets never PASS
- UI shows a warning, not success, when fixes leave issues remaining

## Known limitations

- Full fix/approval flow is in-memory; profile very large files with
  DuckDB first, then clean a filtered extract
- Password gate is a single shared password for small-team hosting
- DPDP readiness is a checklist, not legal advice; fairness
  disparity is a signal to investigate, not proof of
  discrimination; likely causes are hypotheses, not proven
  root causes
