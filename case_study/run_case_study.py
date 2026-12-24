"""Real-world case study: UCI Adult Census Income dataset.

Downloads the dataset via scikit-learn's OpenML mirror (48,842 real
census records), runs the full DataJaanch flow — analyse, evidence
insights, approved fixes, before/after, fairness, ML readiness —
and writes CASE_STUDY.md with the measured numbers.

Run:  python case_study/run_case_study.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import apply_fixes, preview_fix, propose_fixes
from cleaning.session import compare_datasets
from engine.advanced import ml_readiness
from engine.analyzer import analyze
from engine.important import fairness_check
from engine.io import read_dataset
from explanations.ai_assist import evidence_insights


def main():
    from sklearn.datasets import fetch_openml
    frame = fetch_openml("adult", version=2, as_frame=True,
                         parser="auto").frame
    csv_bytes = frame.to_csv(index=False).encode()
    df = read_dataset("adult.csv", csv_bytes)
    result = analyze(df)
    scores = result["scores"]

    fixes = [f for f in propose_fixes(df, result["issues"])
             if preview_fix(df, f)["affected"] > 0]
    approved = [f["id"] for f in fixes]
    cleaned, audit = apply_fixes(df, fixes, approved)
    after = analyze(cleaned)
    impact = compare_datasets(df, cleaned, result, after,
                              audit_trail=audit)
    insights = evidence_insights(df, result)
    fair_df = df.copy()
    fair_df["high_income"] = (fair_df["class"].astype(str)
                              .str.contains(">50K")).astype(int)
    fairness = fairness_check(fair_df, "sex", "high_income")
    ml = ml_readiness(
        df.assign(target=fair_df["high_income"]), "target")

    lines = [
        "# Case Study — UCI Adult Census Income (real-world data)",
        "",
        "Dataset: 48,842 real census records, 15 columns "
        "(UCI Adult / Census Income, via OpenML). No planted errors —",
        "every finding below is in the data as published.",
        "",
        "## 1. First scan",
        "",
        f"- Core quality score: **{scores['core_quality_score']}/100**",
        f"- Anomaly review score: {scores['anomaly_review_score']}/100 "
        "(review flags, not asserted errors)",
        f"- Issues found: {len(result['issues'])}",
        "",
        "| Severity | Check | Column | Affected | Rate |",
        "|---|---|---|---:|---:|",
    ]
    for issue in result["issues"]:
        lines.append(
            f"| {issue['severity']} | {issue['check']} | "
            f"{issue['column']} | {issue['count']:,} | "
            f"{issue['rate']:.1%} |")
    lines += [
        "",
        "Missing workclass/occupation/native-country values are the "
        "known census non-response pattern (encoded `?` in the raw "
        "UCI files). Exact duplicate census rows are also present.",
        "",
        "## 2. Evidence-based insights (sample)",
        "",
    ]
    for insight in insights[:3]:
        lines += [f"- **{insight['insight']}**",
                  f"  - Evidence: {insight['evidence']}",
                  f"  - Method: {insight['method']} · "
                  f"Confidence: {insight['confidence']}"]
    lines += [
        "",
        "## 3. Approved fixes and Before / After",
        "",
        f"Approved fixes: {', '.join(approved)}",
        "",
        f"- Rows: {impact['rows_before']:,} -> "
        f"{impact['rows_after']:,} "
        f"({impact['rows_removed']} exact duplicates removed)",
        f"- Values changed: {impact['values_changed']:,}",
        f"- Core score: {impact['core_score_before']} -> "
        f"{impact['core_score_after']} "
        f"({impact['core_score_change']:+.2f})",
        f"- Issues: {impact['issues_before']} -> "
        f"{impact['issues_after']}",
        "",
        "| Category | Before | After |",
        "|---|---:|---:|",
    ]
    for category in impact["categories"]:
        lines.append(f"| {category['category']} | "
                     f"{category['before']} | {category['after']} |")
    lines += [
        "",
        "Honest note: the missing census values cannot be invented "
        "away — completeness stays where it is until the source "
        "captures them. The score movement here comes only from "
        "removing exact duplicates, which is the safe, provable fix.",
        "",
        "## 4. Fairness check (sex vs income >50K)",
        "",
        f"- Outcome rates: {fairness['groups']}",
        f"- Disparity ratio: {fairness['disparity_ratio']} — "
        f"{fairness['verdict']}",
        "",
        "## 5. ML readiness (target: income >50K)",
        "",
        f"- Score: {ml['ml_readiness_score']}/100",
    ]
    for finding in ml["findings"]:
        lines.append(f"- {finding}")
    lines += [
        "",
        "## 6. What the review flags mean",
        "",
        "Outlier and fuzzy-duplicate flags on this dataset are "
        "mostly legitimate census patterns (long working hours, "
        "similar category labels such as Male/Female). They are "
        "review items by design — DataJaanch never auto-deletes "
        "them, and they do not lower the core score.",
        "",
        "Reproduce: `python case_study/run_case_study.py`",
        "",
    ]
    out = os.path.join(os.path.dirname(__file__), "CASE_STUDY.md")
    with open(out, "w") as handle:
        handle.write("\n".join(lines))
    print(f"Wrote {out}")
    print(f"Core {scores['core_quality_score']} -> "
          f"{impact['core_score_after']}, rows "
          f"{impact['rows_before']} -> {impact['rows_after']}")


if __name__ == "__main__":
    main()
