"""Important additions (v4.2):

1. Row-level diff between two versions of a dataset (by key).
2. Time-series checks: gaps, duplicate timestamps, ordering.
3. Fairness check: outcome-rate disparity across groups.
4. k-anonymity: re-identification risk from quasi-identifiers.
5. Hash-signed quality certificate + verification.
6. Batch folder analysis + optional webhook alert below a threshold.
"""
import hashlib
import hmac
import json
import os
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from engine.analyzer import analyze
from engine.io import read_dataset


# 1 -----------------------------------------------------------------
def row_diff(old: pd.DataFrame, new: pd.DataFrame, key: str) -> dict:
    for frame, side in ((old, "old"), (new, "new")):
        if key not in frame.columns:
            raise ValueError(f"The {side} dataset has no '{key}' column.")
    old_idx = old.drop_duplicates(subset=[key]).set_index(key)
    new_idx = new.drop_duplicates(subset=[key]).set_index(key)
    added = [str(k) for k in new_idx.index.difference(old_idx.index)]
    removed = [str(k) for k in old_idx.index.difference(new_idx.index)]
    common = old_idx.index.intersection(new_idx.index)
    shared_cols = [c for c in old.columns
                   if c in new.columns and c != key]
    changed = []
    for k in common:
        diffs = {}
        for col in shared_cols:
            before, after = str(old_idx.at[k, col]), str(new_idx.at[k, col])
            if before != after:
                diffs[str(col)] = {"before": before, "after": after}
        if diffs:
            changed.append({"key": str(k), "changes": diffs})
    return {"key": key, "added": added[:100], "added_count": len(added),
            "removed": removed[:100], "removed_count": len(removed),
            "changed": changed[:100], "changed_count": len(changed),
            "unchanged_count": int(len(common) - len(changed))}


# 2 -----------------------------------------------------------------
def time_series_checks(df, date_column: str) -> dict:
    if date_column not in df.columns:
        raise ValueError(f"No '{date_column}' column.")
    dates = pd.to_datetime(df[date_column], errors="coerce")
    valid = dates.dropna().sort_values()
    findings = []
    invalid = int(dates.isna().sum() - df[date_column].isna().sum())
    if invalid > 0:
        findings.append(f"{invalid} values are not valid dates.")
    duplicates = int(valid.duplicated().sum())
    if duplicates:
        findings.append(f"{duplicates} duplicate timestamps — "
                        "aggregation may double-count.")
    if not dates.dropna().is_monotonic_increasing:
        findings.append("Rows are not in date order — sorting is "
                        "required before rolling calculations.")
    gaps = []
    if len(valid) > 2:
        deltas = valid.diff().dropna()
        typical = deltas.median()
        if typical and typical.total_seconds() > 0:
            big = deltas[deltas > typical * 3]
            gaps = [str(valid.loc[i].date()) for i in big.index[:10]]
            if len(big):
                findings.append(
                    f"{len(big)} time gaps larger than 3x the typical "
                    f"interval ({typical}) — missing periods suspected.")
    return {"date_column": date_column, "valid_dates": int(len(valid)),
            "duplicate_timestamps": duplicates,
            "range": [str(valid.min()) if len(valid) else None,
                      str(valid.max()) if len(valid) else None],
            "gap_starts": gaps, "findings": findings}


# 3 -----------------------------------------------------------------
def fairness_check(df, group_column: str, outcome_column: str) -> dict:
    for col in (group_column, outcome_column):
        if col not in df.columns:
            raise ValueError(f"No '{col}' column.")
    outcome = pd.to_numeric(df[outcome_column], errors="coerce")
    if outcome.dropna().isin([0, 1]).mean() < 0.9:
        # Treat the most common value as the positive outcome.
        positive = df[outcome_column].mode().iloc[0]
        outcome = (df[outcome_column] == positive).astype(float)
    rates = outcome.groupby(df[group_column].astype(str)).agg(
        ["mean", "count"])
    rates = rates[rates["count"] >= 10]
    if len(rates) < 2:
        return {"groups": {}, "disparity_ratio": None,
                "verdict": "not enough groups with 10+ records"}
    ratio = float(rates["mean"].min() / rates["mean"].max()) \
        if rates["mean"].max() > 0 else 1.0
    return {
        "groups": {str(g): {"outcome_rate": round(float(r["mean"]), 3),
                            "records": int(r["count"])}
                   for g, r in rates.iterrows()},
        "disparity_ratio": round(ratio, 3),
        "verdict": ("acceptable (four-fifths rule)" if ratio >= 0.8
                    else "disparity detected — investigate before "
                         "using this outcome for decisions"),
        "note": "Statistical signal only; disparity is not proof of "
                "discrimination.",
    }


# 4 -----------------------------------------------------------------
def k_anonymity(df, quasi_identifiers: list) -> dict:
    cols = [c for c in quasi_identifiers if c in df.columns]
    if not cols:
        raise ValueError("Choose at least one quasi-identifier column.")
    group_sizes = df.groupby(cols, dropna=False).size()
    k = int(group_sizes.min())
    unique_records = int((group_sizes == 1).sum())
    return {"quasi_identifiers": cols, "k": k,
            "unique_combination_records": unique_records,
            "risk": ("high" if k == 1 else
                     "medium" if k < 5 else "low"),
            "advice": ("Some records are uniquely identifiable from "
                       "these columns alone — generalise or suppress "
                       "before sharing." if k < 5 else
                       "Each combination covers at least 5 records.")}


# 5 -----------------------------------------------------------------
def make_certificate(result, fingerprint: str,
                     secret: str = None) -> dict:
    """Hash-signed quality certificate. Anyone can verify it was not
    edited after issue; with a secret it is also unforgeable."""
    body = {
        "tool": "DataJaanch",
        "issued_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": fingerprint,
        "rows": result["profile"]["rows"],
        "columns": result["profile"]["columns"],
        "core_quality_score": result["scores"]["core_quality_score"],
        "anomaly_review_score": result["scores"]["anomaly_review_score"],
        "issues_found": len(result["issues"]),
    }
    payload = json.dumps(body, sort_keys=True).encode()
    if secret:
        body["signature"] = hmac.new(
            secret.encode(), payload, hashlib.sha256).hexdigest()
        body["signed_with_secret"] = True
    else:
        body["signature"] = hashlib.sha256(payload).hexdigest()
        body["signed_with_secret"] = False
    return body


def verify_certificate(certificate: dict, secret: str = None) -> bool:
    body = {k: v for k, v in certificate.items()
            if k not in ("signature", "signed_with_secret")}
    payload = json.dumps(body, sort_keys=True).encode()
    if certificate.get("signed_with_secret"):
        if not secret:
            return False
        expected = hmac.new(secret.encode(), payload,
                            hashlib.sha256).hexdigest()
    else:
        expected = hashlib.sha256(payload).hexdigest()
    return hmac.compare_digest(expected,
                               str(certificate.get("signature", "")))


# 6 -----------------------------------------------------------------
def batch_analyze(folder: str, min_score: float = 80.0) -> dict:
    """Analyse every CSV/Excel/Parquet file in a folder (CI/monitoring)."""
    results = []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(
                (".csv", ".xlsx", ".xls", ".parquet")):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, "rb") as handle:
                df = read_dataset(name, handle.read())
            result = analyze(df)
            score = result["scores"]["core_quality_score"]
            results.append({"file": name, "rows": len(df),
                            "core_score": score,
                            "issues": len(result["issues"]),
                            "passed": score is not None
                            and score >= min_score})
        except Exception as exc:
            results.append({"file": name, "error": type(exc).__name__,
                            "passed": False})
    return {"folder": folder, "min_score": min_score,
            "files": results,
            "all_passed": all(r["passed"] for r in results)
            if results else False}


def webhook_alert(message: str, url: str = None,
                  timeout: int = 10) -> bool:
    """Optional alert (Slack/Teams/generic JSON webhook). URL comes
    from DATAJAANCH_WEBHOOK_URL — never hard-coded, never in chat."""
    url = url or os.environ.get("DATAJAANCH_WEBHOOK_URL")
    if not url:
        return False
    request = urllib.request.Request(
        url, data=json.dumps({"text": message}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return 200 <= response.status < 300
