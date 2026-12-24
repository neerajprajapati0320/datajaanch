# Case Study — UCI Adult Census Income (real-world data)

Dataset: 48,842 real census records, 15 columns (UCI Adult / Census Income, via OpenML). No planted errors —
every finding below is in the data as published.

## 1. First scan

- Core quality score: **97.79/100**
- Anomaly review score: 67.5/100 (review flags, not asserted errors)
- Issues found: 11

| Severity | Check | Column | Affected | Rate |
|---|---|---|---:|---:|
| medium | missing_values | occupation | 2,809 | 5.8% |
| medium | missing_values | workclass | 2,799 | 5.7% |
| review | fuzzy_duplicate_values | sex | 48,842 | 100.0% |
| review | outlier | hours-per-week | 13,496 | 27.6% |
| review | outlier | education-num | 1,794 | 3.7% |
| review | outlier | fnlwgt | 1,453 | 3.0% |
| review | fuzzy_duplicate_values | education | 917 | 1.9% |
| review | outlier | age | 216 | 0.4% |
| review | row_anomaly | (row pattern) | 38 | 0.1% |
| low | missing_values | native-country | 857 | 1.8% |
| low | duplicate_rows | (all columns) | 52 | 0.1% |

Missing workclass/occupation/native-country values are the known census non-response pattern (encoded `?` in the raw UCI files). Exact duplicate census rows are also present.

## 2. Evidence-based insights (sample)

- **2809 missing/placeholder values in 'occupation' (5.8% of rows).**
  - Evidence: 2,809 of 48,842 checked values (5.8%); spreadsheet rows [6, 8, 15, 24, 37]
  - Method: deterministic rule: missing_values · Confidence: high
- **2799 missing/placeholder values in 'workclass' (5.7% of rows).**
  - Evidence: 2,799 of 48,842 checked values (5.7%); spreadsheet rows [6, 8, 15, 24, 37]
  - Method: deterministic rule: missing_values · Confidence: high
- **Missing 'workclass' is concentrated in occupation='' (100% missing vs 6% overall) — check that source/form/feed first.**
  - Evidence: group_column=occupation, group=, group_missing_rate=0.996, overall_missing_rate=0.057
  - Method: grouped missing-rate comparison · Confidence: medium

## 3. Approved fixes and Before / After

Approved fixes: drop_exact_duplicates

- Rows: 48,842 -> 48,790 (52 exact duplicates removed)
- Values changed: 0
- Core score: 97.79 -> 97.82 (+0.03)
- Issues: 11 -> 10

| Category | Before | After |
|---|---:|---:|
| Completeness | 92.59 | 92.59 |
| Uniqueness | 99.89 | 100.0 |
| Validity | 100.0 | 100.0 |
| Consistency | 100.0 | 100.0 |
| Outlier | 67.5 | 67.49 |

Honest note: the missing census values cannot be invented away — completeness stays where it is until the source captures them. The score movement here comes only from removing exact duplicates, which is the safe, provable fix.

## 4. Fairness check (sex vs income >50K)

- Outcome rates: {'Female': {'outcome_rate': 0.109, 'records': 16192}, 'Male': {'outcome_rate': 0.304, 'records': 32650}}
- Disparity ratio: 0.36 — disparity detected — investigate before using this outcome for decisions

## 5. ML readiness (target: income >50K)

- Score: 98/100
- {'check': 'train_test_contamination', 'severity': 'medium', 'detail': '52 exact duplicate rows — a random split puts the same row in train and test, inflating the score. Deduplicate first.'}

## 6. What the review flags mean

Outlier and fuzzy-duplicate flags on this dataset are mostly legitimate census patterns (long working hours, similar category labels such as Male/Female). They are review items by design — DataJaanch never auto-deletes them, and they do not lower the core score.

Reproduce: `python case_study/run_case_study.py`
