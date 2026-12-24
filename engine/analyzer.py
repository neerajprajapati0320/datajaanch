"""Orchestrates the full analysis: profile -> 7 checks -> explanations -> score.

Privacy boundary: this engine only receives an in-memory DataFrame and
writes nothing to disk. How the data reached the server (browser upload
to the Streamlit server; localhost vs cloud) is the UI layer's concern —
see app.py for the accurate user-facing statement.
"""
import pandas as pd

from explanations.impact_engine import explain_all

from .common import column_role, is_missing_series
from .consistency import check_consistency
from .duplicates import check_duplicates
from .missing_values import check_missing
from .outliers import check_outliers
from .pii import check_pii
from .profiler import profile_dataframe
from .quality_score import compute_scores
from .reliability import check_reliability
from .type_validation import check_types

SEVERITY_ORDER = {"high": 0, "medium": 1, "review": 2, "low": 3}


def detect_key_column(df: pd.DataFrame):
    """Most-unique id-like column. A repeating customer_id must not win
    over a unique order_id just because it appears first."""
    best, best_ratio = None, -1.0
    for col in df.columns:
        if column_role(col) != "id" or not len(df):
            continue
        present = df[col].notna()
        if not present.any():
            continue
        ratio = df.loc[present, col].nunique() / int(present.sum())
        if ratio > best_ratio:
            best, best_ratio = col, ratio
    return best


def _apply_placeholders(df, placeholders):
    """One place where custom placeholders take effect: cells matching a
    configured placeholder become missing for EVERY check (validity,
    outliers, profile), not just completeness. Built-in text
    placeholders stay visible so the cleanup fix can act on them."""
    if not placeholders:
        return df
    out = df.copy()
    for col in out.columns:
        extra = placeholders.get(col, placeholders.get("*", [])) \
            if isinstance(placeholders, dict) else placeholders
        if not extra:
            continue
        mask = is_missing_series(out[col], extra) & out[col].notna()
        builtin = is_missing_series(out[col]) & out[col].notna()
        mask = mask & ~builtin
        if mask.any():
            out.loc[mask, col] = None
    return out


def analyze(df: pd.DataFrame, key_column=None, key_columns=None,
            config=None) -> dict:
    """config (all optional): placeholders {column: [values]},
    phone_country ("IN"/"generic"), date_dayfirst (bool),
    business_rules {column: {"min": x, "max": y, "allowed": [...]}},
    fuzzy_threshold (0-1)."""
    config = config or {}
    # Key semantics: key_columns=None auto-detects; key_columns=[] means
    # NO key — the user's explicit choice, never overridden.
    if key_columns is None and key_column is None:
        key_column = detect_key_column(df)
        key_columns = [key_column] if key_column else []
    elif key_columns is None:
        key_columns = [key_column] if key_column else []
    key_column = key_columns[0] if len(key_columns) == 1 else None
    placeholders = config.get("placeholders")
    df = _apply_placeholders(df, placeholders)

    issues = []
    metrics = {}

    found, metrics["completeness"] = check_missing(
        df, placeholders, optional_columns=config.get("optional_columns"))
    issues += found
    found, metrics["uniqueness"] = check_duplicates(
        df, key_column, key_columns,
        fuzzy_threshold=config.get("fuzzy_threshold", 0.92),
        fuzzy_max_comparisons=config.get("fuzzy_max_comparisons", 200_000))
    issues += found
    found, metrics["validity"] = check_types(
        df, phone_country=config.get("phone_country", "IN"),
        date_dayfirst=config.get("date_dayfirst"),
        business_rules=config.get("business_rules"),
        allow_future_columns=config.get("allow_future_columns"),
        allow_negative_columns=config.get("allow_negative_columns"),
        column_roles=config.get("column_roles"))
    issues += found
    # Reliability traps (mixed types, inf, boolean variants, hidden
    # characters, bad headers) count against validity: the row is
    # not clean and the score must not claim otherwise.
    found, reliability = check_reliability(df)
    issues += found
    validity_bad = metrics["validity"].get("bad_mask")
    if validity_bad is None:
        validity_bad = pd.DataFrame(False, index=df.index,
                                    columns=df.columns)
    combined_bad = validity_bad | reliability["bad_mask"]
    metrics["validity"]["bad_mask"] = combined_bad
    metrics["validity"]["affected"] = int(
        combined_bad.any(axis=1).sum())
    metrics["validity"]["applicable"] = max(
        metrics["validity"]["applicable"],
        int(reliability["applicable_rows"].sum()))
    found, metrics["consistency"] = check_consistency(
        df, column_roles=config.get("column_roles"))
    issues += found
    found, metrics["outlier"] = check_outliers(
        df, column_roles=config.get("column_roles"))
    issues += found
    issues += check_pii(df)  # privacy warnings, not scored

    # Per-column quality score: % of rows with no detected problem in
    # that column (missing, invalid, inconsistent spelling, or outlier).
    bad = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        extra = placeholders.get(col, placeholders.get("*", [])) \
            if isinstance(placeholders, dict) else placeholders
        bad[col] = is_missing_series(df[col], extra)
    for category in ("validity", "consistency", "outlier"):
        mask = metrics[category].pop("bad_mask", None)
        if mask is not None:
            bad = bad | mask.reindex(index=df.index, columns=df.columns).fillna(False)
    for key in key_columns:
        if key in df.columns:
            dup_key = df.duplicated(subset=[key], keep=False) & df[key].notna()
            bad.loc[dup_key, key] = True
    per_column_scores = {}
    for col in df.columns:
        affected = int(bad[col].sum())
        per_column_scores[str(col)] = {
            "score": round(100.0 * (1 - affected / len(df)), 2) if len(df) else None,
            "affected_rows": affected,
            "rows": int(len(df)),
        }

    issues = explain_all(issues)
    issues.sort(key=lambda i: (SEVERITY_ORDER.get(i["severity"], 9), -i["count"]))

    return {
        "profile": profile_dataframe(df, placeholders),
        "key_column": key_column,
        "key_columns": list(key_columns),
        "issues": issues,
        "metrics": metrics,
        "scores": compute_scores(metrics),
        "per_column_scores": per_column_scores,
    }
