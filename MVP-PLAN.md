# DataJaanch — MVP Plan (historical)

Upload a CSV/Excel file — the tool does not only report errors, it
explains: **what the problem is, why it likely happened, what impact
it can have, and what the fix is.**

## Decisions
- Working title was DataSentinel AI; renamed to DataJaanch after a
  name check showed the old name was already in use.
- Detection alone is not unique. The differentiator is
  Detect → Explain cause → Impact → Fix preview/approval → Report.
- The deterministic Python engine is the source of truth; AI only
  suggests, and raw data is never sent to a model by default.
- Outliers are review flags, never auto-deleted.
- Every approved fix writes a reproducible audit trail.

## Score
Transparent 100-point score: Completeness 25, Uniqueness 20,
Validity 25, Consistency 15, with proportional weight redistribution
when a check does not apply. Anomaly score is separate.

## Roadmap (delivered)
- v1.x Reliability, v2.0 Scalability (DuckDB/SQL/chunked),
  v3.0 AI-assisted, v3.1 Unique features, v4.0 Advanced features,
  v4.1 English-only product language (Basic + Advanced English).
