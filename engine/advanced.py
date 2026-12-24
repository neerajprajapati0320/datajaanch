"""Advanced features (v4.0) — platform-level additions:

1. ML Readiness: target leakage, class imbalance, train/test
   contamination, feature quality — is the data ready for a model?
2. Join Doctor: before joining two tables, match rate, orphans and
   many-to-many row-explosion prediction.
3. English Q&A: ask in plain English, deterministic answers
   from the analysis (no LLM, no raw-data sharing).
4. Best-plan optimizer: search fix combinations for the best score
   gain at the lowest risk; user still approves.
5. Score history: local SQLite trend of every run.
6. India checks: GSTIN checksum, PIN-code vs state mismatch.
"""
import itertools
import os
import re
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from cleaning.fix_preview import apply_fixes
from engine.analyzer import analyze
from engine.common import column_role, is_missing_series


# 1 -----------------------------------------------------------------
def ml_readiness(df, target: str) -> dict:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    y = df[target]
    findings = []
    score = 100

    # Class imbalance (classification targets)
    if y.nunique() <= 20:
        dist = y.value_counts(normalize=True)
        minority = float(dist.min())
        if minority < 0.05:
            score -= 25
            findings.append({
                "check": "class_imbalance", "severity": "high",
                "detail": f"The smallest class is only {minority:.1%} — "
                          "the model will learn the majority class. "
                          "Use a stratified split and class_weight."})
        elif minority < 0.15:
            score -= 10
            findings.append({
                "check": "class_imbalance", "severity": "medium",
                "detail": f"Minority class is {minority:.1%} — "
                          "watch the imbalance."})

    # Leakage: near-perfect predictors / target copies / post-outcome names
    leakage_words = ("result", "outcome", "final", "approved_amount",
                     "closed", "resolved", "paid_amount", "refund")
    y_numeric = pd.to_numeric(y, errors="coerce")
    for col in df.columns:
        if col == target:
            continue
        name = str(col).lower()
        if any(word in name for word in leakage_words):
            findings.append({
                "check": "possible_leakage_name", "severity": "medium",
                "column": str(col),
                "detail": f"'{col}' looks like post-outcome information "
                          "— using it in training would leak the target."})
            score -= 5
        x = pd.to_numeric(df[col], errors="coerce")
        if x.notna().sum() > 20 and y_numeric.notna().sum() > 20:
            pair = pd.concat([x, y_numeric], axis=1).dropna()
            if len(pair) > 20 and pair.iloc[:, 0].std() > 0:
                corr = abs(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])))
                if corr > 0.98:
                    score -= 30
                    findings.append({
                        "check": "target_leakage", "severity": "high",
                        "column": str(col),
                        "detail": f"'{col}' correlates {corr:.2f} with the target "
                                  "— likely leakage; the model will "
                                  "look falsely perfect."})
        if df[col].equals(y):
            score -= 30
            findings.append({
                "check": "target_copy", "severity": "high",
                "column": str(col),
                "detail": f"'{col}' is a copy of the target — remove it."})

    # Train/test contamination: exact duplicate rows leak across split
    duplicates = int(df.duplicated().sum())
    if duplicates:
        penalty = max(2, min(20, int(duplicates / max(len(df), 1) * 100)))
        score -= penalty
        findings.append({
            "check": "train_test_contamination", "severity": "medium",
            "detail": f"{duplicates} exact duplicate rows — a random "
                      "split puts the same row in train and test, "
                      "inflating the score. Deduplicate first."})

    # Feature quality
    weak = []
    for col in df.columns:
        if col == target:
            continue
        missing_rate = float(is_missing_series(df[col]).mean())
        if missing_rate > 0.5:
            weak.append(str(col))
        elif df[col].nunique() <= 1:
            weak.append(str(col))
    if weak:
        score -= min(15, 5 * len(weak))
        findings.append({
            "check": "weak_features", "severity": "low",
            "detail": f"Weak features (mostly missing or constant): "
                      f"{', '.join(weak[:8])}"})
    if len(df) < 100:
        score -= 10
        findings.append({
            "check": "small_data", "severity": "medium",
            "detail": f"Only {len(df)} rows — little data for a model; "
                      "do not over-trust the results."})
    score = max(0, score)
    return {"ml_readiness_score": score, "target": str(target),
            "verdict": ("ready" if score >= 85 else
                        "usable with care" if score >= 65 else
                        "not ready"),
            "findings": findings}


# 2 -----------------------------------------------------------------
def join_doctor(left: pd.DataFrame, right: pd.DataFrame,
                left_key: str, right_key: str = None) -> dict:
    right_key = right_key or left_key
    for frame, key, side in ((left, left_key, "left"),
                             (right, right_key, "right")):
        if key not in frame.columns:
            raise ValueError(f"The {side} table has no '{key}' column.")
    left_keys = left[left_key].astype(str)
    right_keys = right[right_key].astype(str)
    left_set, right_set = set(left_keys), set(right_keys)
    matched = left_set & right_set
    left_counts = left_keys.value_counts()
    right_counts = right_keys.value_counts()
    predicted_rows = int(sum(
        left_counts[k] * right_counts[k] for k in matched))
    many_to_many = [k for k in matched
                    if left_counts[k] > 1 and right_counts[k] > 1]
    verdict = ("safe" if not many_to_many
               and len(matched) / max(len(left_set), 1) > 0.9 else
               "use care" if not many_to_many else
               "danger: many-to-many explosion")
    return {
        "left_rows": int(len(left)), "right_rows": int(len(right)),
        "left_unique_keys": len(left_set),
        "right_unique_keys": len(right_set),
        "matched_keys": len(matched),
        "left_match_rate": round(len(matched) / max(len(left_set), 1), 3),
        "orphan_left_keys": len(left_set - right_set),
        "orphan_right_keys": len(right_set - left_set),
        "predicted_join_rows": predicted_rows,
        "explosion_factor": round(
            predicted_rows / max(len(left), 1), 2),
        "many_to_many_keys": len(many_to_many),
        "verdict": verdict,
        "advice": ("The join looks safe." if verdict == "safe" else
                   "Clean orphan and duplicate keys first, or rows "
                   "will multiply and totals will be wrong."),
    }


# 3 -----------------------------------------------------------------
def english_answer(question: str, df, result) -> str:
    """Deterministic English Q&A over the analysis. If a question is
    not understood, it says so clearly — it never guesses."""
    q = str(question).lower().strip()
    scores = result["scores"]
    issues = result["issues"]
    if "score" in q or "quality" in q or "health" in q:
        return (f"Core data quality is {scores['core_quality_score']}/100; "
                f"the anomaly review score is "
                f"{scores['anomaly_review_score']}/100. "
                f"{result['profile']['rows']:,} rows were checked.")
    if any(w in q for w in ("biggest", "worst", "top problem",
                            "main problem")):
        real = [i for i in issues if i["check"] != "pii_detected"]
        if not real:
            return "No major problem found — the data is clean."
        top = max(real, key=lambda i: i["count"])
        return (f"The biggest problem is in '{top['column']}': "
                f"{top['count']} affected records ({top['rate']:.1%}). "
                f"Likely cause: {top['cause']}")
    if "duplicate" in q:
        dup = [i for i in issues if "duplicate" in i["check"]]
        if not dup:
            return "No duplicates found."
        return "; ".join(
            f"{i['count']} duplicates in '{i['column']}'" for i in dup)
    if any(w in q for w in ("missing", "blank", "empty")):
        miss = [i for i in issues if i["check"] == "missing_values"]
        if not miss:
            return "No missing values found."
        return "; ".join(
            f"{i['count']} missing in '{i['column']}'" for i in miss)
    if any(w in q for w in ("outlier", "anomaly", "unusual")):
        out = [i for i in issues
               if i["check"] in ("outlier", "row_anomaly")]
        if not out:
            return "No outliers found."
        return ("; ".join(
            f"{i['count']} unusual values in '{i['column']}'"
            for i in out)
            + ". These are review flags, not confirmed errors.")
    if any(w in q for w in ("pii", "personal", "privacy", "aadhaar",
                            "pan", "phone", "email")):
        pii = [i for i in issues if i["check"] == "pii_detected"]
        if not pii:
            return "No personal data (PII) found."
        return ("; ".join(
            f"{i['count']} personal values in '{i['column']}'"
            for i in pii)
            + ". Mask them before sharing.")
    for col in df.columns:
        if str(col).lower() in q:
            col_issues = [i for i in issues
                          if i["column"] == str(col)]
            if not col_issues:
                return f"The '{col}' column is clean — no problems found."
            return "; ".join(
                f"'{col}': {i['count']} ({i['check']})"
                for i in col_issues)
    return ("I did not understand that question. Try: 'what is the "
            "score', 'what is the biggest problem', 'how many "
            "duplicates', 'how many missing values', or name a column.")


# 4 -----------------------------------------------------------------
_FIX_RISK = {"drop_exact_duplicates": 2, "placeholders_to_missing": 1,
             "trim_whitespace": 1, "normalize_category": 2,
             "numeric_text_to_number": 3, "mask_pii": 1}


def best_plan(df, fixes, base_result, config=None, key_columns=None,
              max_fixes: int = 8) -> dict:
    """Search fix combinations (simulation) for best score gain with
    least risk. Recommendation only — user approves the plan."""
    candidates = fixes[:max_fixes]
    base = base_result["scores"]["core_quality_score"] or 0
    best = {"fix_ids": [], "score_after": base, "gain": 0.0, "risk": 0}
    for size in range(1, len(candidates) + 1):
        for combo in itertools.combinations(candidates, size):
            ids = [f["id"] for f in combo]
            risk = sum(_FIX_RISK.get(i.split("::")[0], 2) for i in ids)
            try:
                cleaned, _ = apply_fixes(df, fixes, ids)
                score = analyze(cleaned, config=config,
                                key_columns=key_columns
                                )["scores"]["core_quality_score"] or 0
            except Exception:
                continue
            gain = round(score - base, 2)
            value = gain - 0.05 * risk
            if value > best["gain"] - 0.05 * best["risk"]:
                best = {"fix_ids": ids, "score_after": score,
                        "gain": gain, "risk": risk,
                        "rows_after": int(len(cleaned))}
    best["titles"] = [f["title"] for f in fixes
                      if f["id"] in best["fix_ids"]]
    best["score_now"] = base
    return best


# 5 -----------------------------------------------------------------
def record_run(result, fingerprint: str, db_path: str = None) -> dict:
    db_path = db_path or os.environ.get(
        "DATAJAANCH_HISTORY_DB", "datajaanch_history.db")
    parent = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(parent, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS runs ("
            "id INTEGER PRIMARY KEY, ts TEXT, fingerprint TEXT, "
            "rows INTEGER, core_score REAL, anomaly_score REAL, "
            "issues INTEGER)")
        con.execute(
            "INSERT INTO runs (ts, fingerprint, rows, core_score, "
            "anomaly_score, issues) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), fingerprint,
             result["profile"]["rows"],
             result["scores"]["core_quality_score"],
             result["scores"]["anomaly_review_score"],
             len(result["issues"])))
        con.commit()
        history = con.execute(
            "SELECT ts, rows, core_score, anomaly_score, issues "
            "FROM runs ORDER BY id DESC LIMIT 20").fetchall()
    finally:
        con.close()
    trend = None
    if len(history) >= 2 and history[0][2] is not None \
            and history[1][2] is not None:
        trend = round(history[0][2] - history[1][2], 2)
    return {"history": [
        {"time": h[0], "rows": h[1], "core_score": h[2],
         "anomaly_score": h[3], "issues": h[4]} for h in history],
        "score_change_vs_last": trend}


# 6 -----------------------------------------------------------------
_GSTIN_RE = re.compile(
    r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_valid(value: str) -> bool:
    text = str(value).strip().upper()
    if not _GSTIN_RE.match(text):
        return False
    factor, total = 1, 0
    for char in text[:14]:
        product = factor * _GSTIN_CHARS.index(char)
        total += product // 36 + product % 36
        factor = 2 if factor == 1 else 1
    check = (36 - total % 36) % 36
    return _GSTIN_CHARS[check] == text[14]


_PIN_ZONES = {
    "1": {"delhi", "haryana", "punjab", "himachal pradesh",
          "jammu and kashmir", "ladakh", "chandigarh"},
    "2": {"uttar pradesh", "uttarakhand"},
    "3": {"rajasthan", "gujarat", "goa", "daman and diu",
          "dadra and nagar haveli"},
    "4": {"maharashtra", "madhya pradesh", "chhattisgarh"},
    "5": {"andhra pradesh", "telangana", "karnataka"},
    "6": {"tamil nadu", "kerala", "puducherry"},
    "7": {"west bengal", "odisha", "assam", "arunachal pradesh",
          "manipur", "meghalaya", "mizoram", "nagaland", "tripura",
          "sikkim", "andaman and nicobar islands"},
    "8": {"bihar", "jharkhand"},
    "9": set(),  # Army Postal Service
}


def india_checks(df) -> list:
    findings = []
    for col in df.columns:
        name = str(col).lower()
        if "gst" in name:
            values = df[col].astype(str).str.strip()
            present = values[~is_missing_series(df[col])]
            invalid = [v for v in present if not gstin_valid(v)]
            if invalid:
                findings.append({
                    "check": "invalid_gstin", "column": str(col),
                    "count": len(invalid),
                    "detail": f"'{col}' has {len(invalid)} invalid GSTIN values "
                              "(format or checksum failed) — this will "
                              "break invoicing and tax filing."})
    pin_cols = [c for c in df.columns
                if column_role(c) == "zip"
                or "pin" in str(c).lower()]
    state_cols = [c for c in df.columns if "state" in str(c).lower()]
    if pin_cols and state_cols:
        pin_col, state_col = pin_cols[0], state_cols[0]
        mismatches = 0
        for pin, state in zip(df[pin_col].astype(str),
                              df[state_col].astype(str)):
            pin = pin.strip()
            zone = _PIN_ZONES.get(pin[:1], set())
            if len(pin) == 6 and pin.isdigit() and zone \
                    and state.strip().lower() not in zone:
                mismatches += 1
        if mismatches:
            findings.append({
                "check": "pin_state_mismatch", "column": str(pin_col),
                "count": mismatches,
                "detail": f"In {mismatches} rows the PIN-code zone does not "
                          "match the state — the address may be wrong."})
    return findings
