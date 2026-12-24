"""Shared helpers for the detection engine."""
import re

import pandas as pd


def is_text_series(s: pd.Series) -> bool:
    """True for text columns on every pandas version (object, string, pandas-3 str)."""
    return bool(s.dtype == object or pd.api.types.is_string_dtype(s))

# Text placeholders only. Numeric sentinels like -999 are NOT missing by
# default — in some datasets -999 is a real value. Users can add them as
# custom placeholders per column when they know their data.
PLACEHOLDERS = {"", "na", "n/a", "null", "none", "nan", "?", "-", "--"}


def is_missing_series(s: pd.Series, extra_placeholders=None) -> pd.Series:
    """True where a cell is empty, a text placeholder like 'N/A', or one of
    the user's custom placeholders for this column (e.g. -999, 'UNKNOWN')."""
    missing = s.isna()
    placeholders = set(PLACEHOLDERS)
    numeric_placeholders = []
    for value in extra_placeholders or []:
        placeholders.add(str(value).strip().lower())
        try:
            numeric_placeholders.append(float(value))
        except (TypeError, ValueError):
            pass
    if is_text_series(s):
        text = s.astype(str).str.strip().str.lower()
        missing = missing | text.isin(placeholders)
    if pd.api.types.is_numeric_dtype(s) and numeric_placeholders:
        missing = missing | s.isin(numeric_placeholders)
    return missing


def severity_for(rate: float) -> str:
    if rate >= 0.20:
        return "high"
    if rate >= 0.05:
        return "medium"
    return "low"


def make_issue(check, category, column, count, total, message, rows=None, severity=None):
    rate = (count / total) if total else 0.0
    return {
        "check": check,
        "category": category,
        "column": column,
        "severity": severity or severity_for(rate),
        "count": int(count),
        "total": int(total),
        "rate": round(rate, 4),
        "message": message,
        # Full affected-row list (a data-quality tool must not hide rows);
        # rows_sample is what reports/UI print inline.
        "rows": [int(r) for r in (rows or [])],
        "rows_sample": [int(r) for r in (rows or [])][:10],
        "cause": "",
        "impact": "",
        "fix": "",
    }


def name_tokens(name: str) -> list:
    """Split a column name into word tokens: snake_case, kebab, spaces
    and camelCase. Role detection matches whole tokens only, so
    'usage' is not age, 'paid' is not id, 'contact_name' is not phone
    and 'updated_by' is not a date."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def column_role(name: str, overrides: dict = None) -> str:
    if overrides and str(name) in overrides:
        return overrides[str(name)]
    tokens = name_tokens(name)
    token_set = set(tokens)
    if token_set & {"email", "mail"}:
        return "email"
    if token_set & {"phone", "mobile", "telephone", "whatsapp"} or \
            ({"contact", "number"} <= token_set):
        return "phone"
    if token_set & {"zip", "zipcode", "pincode", "postal"}:
        return "zip"
    if token_set & {"id", "uuid", "guid"}:
        return "id"
    if token_set & {"amount", "price", "revenue", "sales", "salary",
                    "cost", "total", "fee", "balance", "mrp"}:
        return "amount"
    if token_set & {"date", "datetime", "timestamp", "dob"} or \
            tokens[-1:] == ["at"]:
        return "date"
    if "age" in token_set:
        return "age"
    if token_set & {"qty", "quantity", "count", "units"}:
        return "quantity"
    if token_set & {"city", "state", "country", "region", "district"}:
        return "location"
    if "name" in token_set:
        return "name"
    return "other"
