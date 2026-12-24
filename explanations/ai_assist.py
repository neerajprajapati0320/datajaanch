"""AI-assisted layer (v3.0) — suggestions on top of the deterministic
engine, never a replacement for it.

Hard rules (Neeraj, 2026-12-20):
- Detection, scoring and cleaning stay deterministic Python. AI is
  never the source of truth.
- Raw user data is NEVER sent to a model. The optional LLM receives
  only an aggregate summary: scores, issue types/counts, column names
  and roles — no cell values, no PII, no sample rows.
- AI cleaning suggestions still need explicit user approval.
- Everything works without an LLM: a local narrative/root-cause/
  recommendation engine is the default.
"""
import json
import os
import urllib.request

import pandas as pd

from engine.common import column_role, is_missing_series


def privacy_safe_summary(result: dict) -> dict:
    """Aggregate-only payload. Safe to show or (with explicit opt-in)
    send to an LLM: no raw values anywhere."""
    return {
        "rows": result["profile"]["rows"],
        "columns": result["profile"]["columns"],
        "core_quality_score": result["scores"]["core_quality_score"],
        "anomaly_review_score": result["scores"]["anomaly_review_score"],
        "categories": {
            name: {"score": c["score"], "affected": c["affected"],
                   "checked": c["applicable"]}
            for name, c in result["scores"]["categories"].items()},
        "issues": [
            {"check": i["check"], "column": i["column"],
             "role": column_role(i["column"]),
             "severity": i["severity"], "count": i["count"],
             "rate": i["rate"]}
            for i in result["issues"]],
        "column_roles": {
            c["name"]: column_role(c["name"])
            for c in result["profile"]["column_profiles"]},
    }


def narrative_report(result: dict) -> str:
    """Natural-language summary generated locally from aggregates."""
    scores = result["scores"]
    profile = result["profile"]
    core = scores["core_quality_score"]
    verdict = ("excellent" if core is not None and core >= 95 else
               "good" if core is not None and core >= 85 else
               "needs attention" if core is not None and core >= 70
               else "poor — fix before trusting reports from it")
    lines = [
        f"This dataset has {profile['rows']:,} rows and "
        f"{profile['columns']} columns. Its core data quality is "
        f"{core}/100 ({verdict}); the separate anomaly review score is "
        f"{scores['anomaly_review_score']}/100.",
    ]
    worst = sorted(
        ((name, c) for name, c in scores["categories"].items()
         if c["score"] is not None and c["in_core_score"]),
        key=lambda item: item[1]["score"])
    if worst and worst[0][1]["score"] < 100:
        name, cat = worst[0]
        lines.append(
            f"The weakest area is {name} ({cat['score']}/100, "
            f"{cat['affected']} of {cat['applicable']} checked rows "
            f"affected). Start there for the biggest score gain.")
    top = [i for i in result["issues"]
           if i["severity"] in ("high", "medium")][:3]
    for issue in top:
        lines.append(
            f"- {issue['column']}: {issue['count']} affected "
            f"({issue['rate']:.1%}). Likely cause: {issue['cause']} "
            f"Impact: {issue['impact']}")
    if not result["issues"]:
        lines.append("No issues were detected. Keep the current "
                     "validation rules as a regression gate.")
    lines.append("Outliers are flagged for review only — a genuine "
                 "high-value record is not bad data, and nothing here "
                 "changes without your approval.")
    return "\n".join(lines)


def root_cause_suggestions(df: pd.DataFrame, result: dict) -> list:
    """Statistical root-cause hints: where are problems concentrated?
    Suggestions with evidence counts, labelled as hypotheses."""
    suggestions = []
    text_cols = [c for c in df.columns
                 if df[c].dtype == object
                 or pd.api.types.is_string_dtype(df[c])]
    for col in df.columns:
        missing = is_missing_series(df[col])
        if missing.sum() < 5 or missing.all():
            continue
        for group_col in text_cols:
            if group_col == col or df[group_col].nunique() > 20:
                continue
            rates = missing.groupby(df[group_col].astype(str)).mean()
            if len(rates) < 2:
                continue
            worst_group, worst_rate = rates.idxmax(), float(rates.max())
            overall = float(missing.mean())
            if worst_rate > 0.3 and worst_rate > overall + 0.25:
                suggestions.append({
                    "column": str(col),
                    "hypothesis": (
                        f"Missing '{col}' is concentrated in "
                        f"{group_col}='{worst_group}' "
                        f"({worst_rate:.0%} missing vs {overall:.0%} "
                        f"overall) — check that source/form/feed first."),
                    "confidence": "medium",
                    "evidence": {"group_column": str(group_col),
                                 "group": worst_group,
                                 "group_missing_rate": round(worst_rate, 3),
                                 "overall_missing_rate": round(overall, 3)},
                })
                break
    checks = {i["check"] for i in result["issues"]}
    if "duplicate_key" in checks and "duplicate_rows" not in checks:
        suggestions.append({
            "column": result.get("key_column") or "(key)",
            "hypothesis": "Keys repeat but rows differ — likely repeated "
                          "submissions or updates appended instead of "
                          "merged, not simple copy-paste duplicates.",
            "confidence": "medium", "evidence": {}})
    if "mixed_date_format" in checks:
        suggestions.append({
            "column": "(dates)",
            "hypothesis": "Mixed date formats usually mean two systems "
                          "or locales write into the same table.",
            "confidence": "high", "evidence": {}})
    return suggestions


def recommend_fixes(fixes: list, previews: dict) -> list:
    """Rank proposed fixes by impact vs risk. Recommendation only —
    the user still approves each fix explicitly."""
    risk = {"drop_exact_duplicates": 2, "placeholders_to_missing": 1,
            "trim_whitespace": 1, "normalize_category": 2,
            "numeric_text_to_number": 3, "mask_pii": 1}
    ranked = []
    for fix in fixes:
        kind = fix["id"].split("::")[0]
        affected = previews.get(fix["id"], {}).get("affected", 0)
        ranked.append({
            "fix_id": fix["id"], "title": fix["title"],
            "affected": affected,
            "risk": risk.get(kind, 2),
            "priority_score": round(affected / risk.get(kind, 2), 1),
            "recommendation": (
                "Safe, high impact — approve first."
                if risk.get(kind, 2) == 1 and affected else
                "Review the preview, then approve."
                if affected else "No changes — skip."),
        })
    return sorted(ranked, key=lambda r: -r["priority_score"])


def explain_anomaly_row(df: pd.DataFrame, row_index) -> dict:
    """Why is this row unusual? Per-column z-score contribution
    (built-in, SHAP-style attribution without the SHAP dependency;
    if shap is installed it can be layered later)."""
    contributions = []
    for col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() < 8 or pd.isna(numeric.get(row_index)):
            continue
        mean, std = float(numeric.mean()), float(numeric.std() or 0)
        if std == 0:
            continue
        z = (float(numeric[row_index]) - mean) / std
        contributions.append({"column": str(col), "z_score": round(z, 2),
                              "contribution": round(abs(z), 2)})
    contributions.sort(key=lambda c: -c["contribution"])
    return {"row_index": row_index, "contributions": contributions[:5]}


def llm_narrative(result: dict, timeout: int = 30) -> str:
    """Optional LLM rewrite of the narrative. Explicit opt-in only:
    requires DATAJAANCH_LLM_URL + DATAJAANCH_LLM_MODEL (+ optional
    DATAJAANCH_LLM_KEY) in the environment. Sends ONLY the aggregate
    privacy-safe summary — never raw values."""
    url = os.environ.get("DATAJAANCH_LLM_URL")
    model = os.environ.get("DATAJAANCH_LLM_MODEL")
    if not url or not model:
        raise RuntimeError(
            "LLM is not configured. Set DATAJAANCH_LLM_URL and "
            "DATAJAANCH_LLM_MODEL in the environment to opt in. "
            "The local narrative needs no LLM.")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content":
             "You explain data-quality results in simple language. "
             "Use only the aggregate numbers given; invent nothing."},
            {"role": "user", "content": json.dumps(
                privacy_safe_summary(result))},
        ],
    }
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization":
                     f"Bearer {os.environ['DATAJAANCH_LLM_KEY']}"}
                    if os.environ.get("DATAJAANCH_LLM_KEY") else {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read())
    return body["choices"][0]["message"]["content"]


def evidence_insights(df: pd.DataFrame, result: dict) -> list:
    """Evidence-based insights (v4.4): every claim carries the numbers
    behind it, the method that produced it, and a confidence level
    derived from sample size and effect size — never a bare opinion.
    A claim without evidence is not emitted."""
    insights = []
    rows = result["profile"]["rows"]
    for issue in result["issues"]:
        if issue["severity"] not in ("high", "medium"):
            continue
        confidence = ("high" if issue["count"] >= 20
                      else "medium" if issue["count"] >= 5 else "low")
        insights.append({
            "insight": issue["message"],
            "evidence": (f"{issue['count']:,} of {issue['total']:,} "
                         f"checked values ({issue['rate']:.1%}); "
                         f"spreadsheet rows "
                         f"{[int(r) + 2 for r in issue['rows_sample'][:5]]}"),
            "method": f"deterministic rule: {issue['check']}",
            "confidence": confidence,
            "likely_cause": issue["cause"],
            "business_impact": issue["impact"],
            "recommended_action": issue["fix"],
        })
    for suggestion in root_cause_suggestions(df, result):
        insights.append({
            "insight": suggestion["hypothesis"],
            "evidence": (", ".join(
                f"{k}={v}" for k, v in
                suggestion.get("evidence", {}).items())
                or "pattern detected by rule combination; see "
                   "hypothesis for the counts"),
            "method": "grouped missing-rate comparison",
            "confidence": suggestion["confidence"],
            "likely_cause": "pattern is concentrated, not random",
            "business_impact": "Fixing the source group removes most "
                               "of the problem at once.",
            "recommended_action": "Inspect the named group in the "
                                  "source system first.",
        })
    if not insights:
        insights.append({
            "insight": "No material quality problem detected.",
            "evidence": f"{rows:,} rows checked; core score "
                        f"{result['scores']['core_quality_score']}/100; "
                        "zero high/medium-severity issues.",
            "method": "full deterministic rule set",
            "confidence": "high" if rows >= 100 else "medium",
            "likely_cause": "source validation is working",
            "business_impact": "Reports from this data can be trusted "
                               "within the checked rules.",
            "recommended_action": "Keep this file as a regression "
                                  "baseline (data contract).",
        })
    return insights
