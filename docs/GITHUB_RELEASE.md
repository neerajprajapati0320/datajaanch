# GitHub Release Checklist — DataJaanch

Status: documentation final; publishing waits for the owner's
explicit "public karo".

## Repository settings

- **Name:** `datajaanch`
- **Description:** Explainable data-quality tool — problem, cause,
  impact, fix. Approval-gated cleaning with audit trail, evidence-
  based AI insights, DuckDB scale, India-aware checks.
- **Topics:** `data-quality`, `data-cleaning`, `pandas`, `streamlit`,
  `python`, `anomaly-detection`, `data-validation`, `audit-trail`,
  `duckdb`, `data-profiling`
- **Visibility:** public (only on owner's explicit order)

## Release

- **Tag:** `v4.4.0`
- **Title:** DataJaanch v4.4.0 — problem, cause, impact, fix
- **Notes:** use `RELEASE_NOTES.md` as the release body
- **Assets:** `datajaanch-v4.4.0.zip` (built by
  `scripts/make_release_zip.py` from git-tracked files only)

## Pre-publish verification (done 2026-12-24)

- [x] Full test suite in full dependency environment: 134 PASS
- [x] Ruff lint clean
- [x] Wheel builds and installs; CLI runs from the installed package
- [x] Release ZIP contains only git-tracked files (no caches,
      databases or secrets)
- [x] README screenshots are real UI captures
- [x] Commits under owner's name with GitHub noreply email
- [x] No secrets or assistant names in the repository
- [ ] Owner says "public karo" → create repo, push, verify
      logged-out view, set description/topics, publish release
