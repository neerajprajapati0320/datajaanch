"""DataJaanch unique features (v3.1) — things the big validation
tools do not do for a small team:

1. What-if simulator: score gain of each fix BEFORE approving it.
2. Fix-to-code: approved fixes exported as a reusable pandas script.
3. Data contract: auto-generated from good data, validate the next
   file against it (no YAML rules to hand-write).
4. DPDP/PII risk score: India DPDP-Act-oriented personal-data risk.
5. Cost of bad data: estimated rupee cost of bad records.
6. Advanced-English report + WhatsApp-ready manager summary.
"""
import json

import pandas as pd

from cleaning.fix_preview import apply_fixes
from engine.analyzer import analyze
from engine.common import column_role, is_missing_series
from engine.pii import check_pii


# 1 -----------------------------------------------------------------
def simulate_fix_scores(df, fixes, base_result, config=None,
                        key_columns=None) -> list:
    """Apply each fix alone on a copy, re-analyse, report score delta.
    Nothing is changed in the real data — simulation only."""
    base = base_result["scores"]["core_quality_score"] or 0
    rows = []
    for fix in fixes:
        try:
            cleaned, _audit = apply_fixes(df, fixes, [fix["id"]])
            simulated = analyze(cleaned, config=config,
                                key_columns=key_columns)
            score = simulated["scores"]["core_quality_score"] or 0
            rows.append({
                "fix_id": fix["id"], "title": fix["title"],
                "score_now": base, "score_after": score,
                "gain": round(score - base, 2),
                "rows_after": int(len(cleaned)),
            })
        except Exception as exc:  # simulation must never crash the UI
            rows.append({"fix_id": fix["id"], "title": fix["title"],
                         "score_now": base, "score_after": None,
                         "gain": None, "error": type(exc).__name__})
    return sorted(rows, key=lambda r: -(r["gain"] or -999))


# 2 -----------------------------------------------------------------
def fixes_to_python_code(fixes, approved_ids) -> str:
    """Turn approved fixes into a standalone pandas script the user
    can drop into their own pipeline — the cleaning becomes code."""
    lines = [
        '"""Cleaning steps exported from DataJaanch.',
        "Review before running on production data.\"\"\"",
        "import pandas as pd",
        "",
        'df = pd.read_csv("your_file.csv", dtype=str, keep_default_na=False)',
        "",
    ]
    approved = [f for f in fixes if f["id"] in set(approved_ids)]
    if not approved:
        lines.append("# No fixes approved yet — approve fixes in "
                     "DataJaanch, then export again.")
    for fix in approved:
        kind, _, col = fix["id"].partition("::")
        lines.append(f"# {fix['title']}")
        if kind == "drop_exact_duplicates":
            lines.append("df = df.drop_duplicates(keep='first')")
        elif kind == "placeholders_to_missing":
            lines.append("PLACEHOLDERS = ['N/A', 'NA', '?', '-', 'null', "
                         "'None', 'unknown']")
            lines.append("df = df.replace(PLACEHOLDERS, pd.NA)")
        elif kind == "trim_whitespace":
            lines.append(f"df[{col!r}] = df[{col!r}].astype(str).str.strip()")
        elif kind == "normalize_category":
            mapping = {}
            for group in fix.get("groups", []):
                spellings = list(group.get("spellings", {}))
                canonical = group.get("canonical") or (
                    spellings[0] if spellings else None)
                for variant in spellings:
                    if variant != canonical:
                        mapping[variant] = canonical
            lines.append(f"df[{col!r}] = df[{col!r}].replace({mapping!r})")
        elif kind == "numeric_text_to_number":
            lines.append(
                f"df[{col!r}] = pd.to_numeric("
                f"df[{col!r}].astype(str).str.replace(r'[,₹$%\\s]', '', "
                f"regex=True), errors='coerce')")
        elif kind == "mask_pii":
            lines.append(
                f"# Mask {col}: keep only last 4 characters visible")
            lines.append(
                f"df[{col!r}] = df[{col!r}].astype(str).apply("
                f"lambda v: '******' + v[-4:] if len(v) > 4 else '******')")
        else:
            lines.append(f"# (manual step: {fix['id']})")
        lines.append("")
    lines.append('df.to_csv("cleaned.csv", index=False)')
    lines.append('print("cleaned rows:", len(df))')
    return "\n".join(lines) + "\n"


# 3 -----------------------------------------------------------------
def generate_contract(df, result=None) -> dict:
    """Auto data contract from a dataset the user trusts: columns,
    roles, required-ness, allowed categories, numeric ranges."""
    columns = {}
    for col in df.columns:
        missing_rate = float(is_missing_series(df[col]).mean())
        entry = {"role": column_role(col),
                 "required": missing_rate == 0,
                 "max_missing_rate": round(max(missing_rate, 0.01), 3)}
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().mean() > 0.9 and numeric.nunique() > 5:
            entry["min"] = float(numeric.min())
            entry["max"] = float(numeric.max())
        elif df[col].nunique() <= 20:
            entry["allowed_values"] = sorted(
                {str(v) for v in df[col].dropna().unique()
                 if str(v).strip()})[:20]
        columns[str(col)] = entry
    return {"contract_version": 1,
            "key_column": (result or {}).get("key_column"),
            "columns": columns}


def validate_contract(df, contract: dict) -> dict:
    violations = []
    columns = (contract or {}).get("columns") or {}
    if not columns:
        # An empty/malformed contract must never report PASS.
        return {"passed": False,
                "violations": [{"column": "(contract)",
                                "violation": "empty_contract",
                                "detail": "contract defines no columns; "
                                          "nothing was checked"}],
                "checked_columns": 0}
    if len(df) == 0:
        return {"passed": False,
                "violations": [{"column": "(dataset)",
                                "violation": "empty_dataset",
                                "detail": "dataset has 0 rows; quality "
                                          "cannot be verified"}],
                "checked_columns": len(columns)}
    for col, rule in contract.get("columns", {}).items():
        if col not in df.columns:
            violations.append({"column": col, "violation": "missing_column",
                               "detail": f"'{col}' is absent"})
            continue
        missing_rate = float(is_missing_series(df[col]).mean())
        if missing_rate > rule.get("max_missing_rate", 1) + 0.001:
            violations.append({
                "column": col, "violation": "missing_rate",
                "detail": f"{missing_rate:.1%} missing, contract allows "
                          f"{rule['max_missing_rate']:.1%}"})
        if "allowed_values" in rule:
            present = {str(v) for v in df[col].dropna().unique()
                       if str(v).strip()}
            new_values = sorted(present - set(rule["allowed_values"]))
            if new_values:
                violations.append({
                    "column": col, "violation": "new_categories",
                    "detail": f"new values: {new_values[:5]}"})
        if "min" in rule:
            numeric = pd.to_numeric(df[col], errors="coerce")
            below = int((numeric < rule["min"]).sum())
            above = int((numeric > rule["max"]).sum())
            if below or above:
                violations.append({
                    "column": col, "violation": "out_of_range",
                    "detail": f"{below} below {rule['min']}, "
                              f"{above} above {rule['max']}"})
    return {"passed": not violations, "violations": violations,
            "checked_columns": len(contract.get("columns", {}))}


def contract_to_json(contract: dict) -> str:
    return json.dumps(contract, indent=2, ensure_ascii=False)


# 4 -----------------------------------------------------------------
def dpdp_risk(df) -> dict:
    """Personal-data risk oriented to India's DPDP Act: which columns
    hold personal data, how exposed, and what to do. A readiness
    checklist, not legal advice."""
    findings = check_pii(df)
    by_column = {}
    for finding in findings:
        by_column.setdefault(finding["column"], []).append(finding)
    risk_points = 0
    columns = []
    for col, col_findings in by_column.items():
        types = sorted({
            kind for f in col_findings
            for kind in ("aadhaar", "pan", "email", "phone")
            if kind in f["message"].lower()} or {"personal"})
        exposed = sum(f["count"] for f in col_findings)
        weight = 30 if any("aadhaar" in t or "pan" in t for t in types) \
            else 15
        risk_points += weight
        columns.append({"column": col, "personal_data": types,
                        "exposed_values": exposed,
                        "action": "Mask before sharing; collect only "
                                  "with consent and a stated purpose."})
    has_consent = any("consent" in str(c).lower() for c in df.columns)
    if columns and not has_consent:
        risk_points += 20
    score = max(0, 100 - risk_points)
    return {
        "dpdp_readiness_score": score,
        "level": ("good" if score >= 80 else
                  "needs work" if score >= 50 else "high risk"),
        "personal_data_columns": columns,
        "consent_column_present": has_consent,
        "checklist": [
            "Keep personal data only with consent and a stated purpose.",
            "Mask personal data before sharing (fix is ready in DataJaanch).",
            "Delete old personal data on time (retention policy).",
            "On a breach, inform the Data Protection Board and users.",
        ],
        "note": "Readiness checklist only, not legal advice.",
    }


# 5 -----------------------------------------------------------------
def cost_estimate(result, cost_per_bad_record: float = 50.0) -> dict:
    """Cost of bad data: what bad records may be costing, using the
    user's own per-record cost (rework, failed delivery, support)."""
    bad_rows = set()
    for issue in result["issues"]:
        if issue["severity"] in ("high", "medium") \
                and issue["check"] != "pii_detected":
            bad_rows.update(issue["rows"])
    count = len(bad_rows)
    return {
        "bad_records": count,
        "cost_per_bad_record": cost_per_bad_record,
        "estimated_monthly_cost": round(count * cost_per_bad_record, 2),
        "note": "This is an estimate — enter your real per-record "
                "cost (rework, failed delivery, support call).",
    }


# 6 -----------------------------------------------------------------
def english_narrative(result) -> str:
    """Advanced-English report: detailed, technical, precise.
    (Basic-English level removed on the owner's order, 2026-12-24.)"""
    scores = result["scores"]
    core = scores["core_quality_score"]
    rows = result["profile"]["rows"]
    top = [i for i in result["issues"]
           if i["severity"] in ("high", "medium")
           and i["check"] != "pii_detected"][:5]
    lines = [
        f"Core data quality stands at {core}/100 across {rows:,} "
        f"records, with a separate anomaly review score of "
        f"{scores['anomaly_review_score']}/100. Category scores use "
        "proportional weight redistribution for non-applicable "
        "checks, so the composite remains mathematically consistent "
        "rather than penalising checks that do not apply.",
    ]
    worst = sorted(
        ((name, c) for name, c in scores["categories"].items()
         if c["score"] is not None and c["in_core_score"]),
        key=lambda item: item[1]["score"])
    if worst and worst[0][1]["score"] < 100:
        name, cat = worst[0]
        lines.append(
            f"The weakest dimension is {name} ({cat['score']}/100; "
            f"{cat['affected']} of {cat['applicable']} applicable "
            "records affected), which offers the highest marginal "
            "gain per remediation effort.")
    for issue in top:
        lines.append(
            f"- {issue['column']}: {issue['count']} affected records "
            f"({issue['rate']:.1%}, severity {issue['severity']}). "
            f"Probable cause: {issue['cause']} Business impact: "
            f"{issue['impact']}")
    if not result["issues"]:
        lines.append("No quality violations were detected under the "
                     "current rule set; retain these rules as a "
                     "regression gate for future deliveries.")
    lines.append(
        "All remediation remains approval-gated with a reproducible, "
        "PII-redacted audit trail. Outliers are review flags rather "
        "than asserted errors, and no raw data leaves the process "
        "unless the operator explicitly opts in to the aggregate-only "
        "LLM narrative.")
    return "\n".join(lines)


def whatsapp_summary(result, cost: dict = None) -> str:
    """Short manager summary — copy, paste, send. Aggregate numbers
    only, no personal data."""
    scores = result["scores"]
    lines = [
        "*DataJaanch Report*",
        f"Score: {scores['core_quality_score']}/100 "
        f"(anomaly review: {scores['anomaly_review_score']}/100)",
        f"Rows checked: {result['profile']['rows']:,}",
    ]
    top = [i for i in result["issues"]
           if i["severity"] in ("high", "medium")
           and i["check"] != "pii_detected"][:3]
    if top:
        lines.append("Biggest problems:")
        for issue in top:
            lines.append(f"- {issue['column']}: {issue['count']} "
                         f"({issue['rate']:.1%})")
    else:
        lines.append("No major problems found.")
    if cost:
        lines.append(f"Estimated cost of bad records: "
                     f"Rs {cost['estimated_monthly_cost']:,.0f}")
    lines.append("Fixes apply only after approval. — DataJaanch")
    return "\n".join(lines)
