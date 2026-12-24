"""Missing value checks, including text placeholders and user-defined
custom placeholders per column (e.g. -999 only when the user says so)."""
import pandas as pd

from .common import is_missing_series, make_issue


def check_missing(df: pd.DataFrame, placeholders=None,
                  optional_columns=None):
    placeholders = placeholders or {}
    issues = []
    optional = {str(c) for c in (optional_columns or [])}
    missing_cells = 0
    rows_with_missing = pd.Series(False, index=df.index)
    required_missing_cells = 0
    required_cells = 0

    for col in df.columns:
        extra = placeholders.get(col, placeholders.get('*', [])) \
            if isinstance(placeholders, dict) else placeholders
        mask = is_missing_series(df[col], extra)
        count = int(mask.sum())
        missing_cells += count
        if str(col) not in optional:
            # Optional columns (e.g. notes) do not drag completeness:
            # an empty optional field is not an incomplete record.
            rows_with_missing = rows_with_missing | mask
            required_missing_cells += count
            required_cells += len(df)
        if len(df) and count == len(df):
            issues.append(make_issue(
                "empty_column", "completeness", str(col), count, len(df),
                f"Column '{col}' is completely empty — every value is missing.",
                severity="high"))
        elif count:
            issues.append(make_issue(
                "missing_values", "completeness", str(col), count, len(df),
                f"{count} missing/placeholder values in '{col}' "
                f"({count / max(len(df), 1):.1%} of rows).",
                rows=list(df.index[mask]),
            ))

    if len(df):
        empty_rows = rows_with_missing.copy()
        for col in df.columns:
            empty_rows = empty_rows & is_missing_series(df[col])
        if int(empty_rows.sum()):
            issues.append(make_issue(
                "empty_rows", "completeness", "(all columns)",
                int(empty_rows.sum()), len(df),
                f"{int(empty_rows.sum())} completely empty rows.",
                rows=list(df.index[empty_rows]),
            ))

    # Row-based: a row with any missing REQUIRED value is incomplete.
    # Cell-based completeness is reported alongside for context.
    metrics = {"affected": int(rows_with_missing.sum()), "applicable": len(df),
               "missing_cells": missing_cells,
               "cell_completeness": round(
                   100.0 * (1 - required_missing_cells / required_cells), 2)
               if required_cells else None}
    return issues, metrics
