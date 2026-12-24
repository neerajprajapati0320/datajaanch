"""Consistency checks: the same category written several ways
('Mumbai' / 'mumbai ' / 'MUMBAI'), constant columns, near-unique columns."""
import pandas as pd

from .common import column_role, is_missing_series, is_text_series, make_issue
from .pii import mask_value

MAX_CATEGORY_UNIQUE = 5000  # above this it is not a category column


def _spelling_counts(s: pd.Series):
    """{(normalised, raw): count} for present values, or None when the
    column has too many distinct values to be a category."""
    present = ~is_missing_series(s)
    if not present.any() or int(s[present].nunique()) > MAX_CATEGORY_UNIQUE:
        return None, present
    raw = s[present].astype(str)
    normalised = raw.str.strip().str.lower()
    counts = pd.DataFrame({"norm": normalised, "raw": raw}).value_counts()
    return counts, present


def category_variants(s: pd.Series):
    """Return (inconsistent_mask, variant_map) for a text column.
    Cells whose raw value differs from the most common spelling of the
    same normalised value are inconsistent."""
    counts, present = _spelling_counts(s)
    inconsistent = pd.Series(False, index=s.index)
    variant_map = {}
    if counts is None:
        return inconsistent, variant_map
    raw_all = s.astype(str)
    for norm_value, group in counts.groupby(level=0):
        if len(group) > 1:
            spellings = group.droplevel(0).sort_values(ascending=False)
            canonical = spellings.index[0]
            for spelling in spellings.index[1:]:
                variant_map[spelling] = canonical
                inconsistent.loc[present & (raw_all == spelling)] = True
    return inconsistent, variant_map


def category_groups(s: pd.Series):
    """Groups of spellings that mean the same category, with the proposed
    canonical (most common) spelling. The user can choose a different one."""
    counts, _ = _spelling_counts(s)
    groups = []
    if counts is None:
        return groups
    for norm_value, group in counts.groupby(level=0):
        if len(group) > 1:
            spellings = group.droplevel(0).sort_values(ascending=False)
            groups.append({
                "normalised": norm_value,
                "canonical": spellings.index[0],
                "spellings": {str(k): int(v) for k, v in spellings.items()},
            })
    return groups


def check_consistency(df: pd.DataFrame, column_roles=None):
    issues = []
    rows_inconsistent = pd.Series(False, index=df.index)
    rows_with_text = pd.Series(False, index=df.index)
    inconsistent_mask = pd.DataFrame(False, index=df.index, columns=df.columns)

    for col in df.columns:
        s = df[col]
        # Constant columns of ANY type (numeric 100,100,100 counts too).
        present_any = ~is_missing_series(s)
        if len(df) > 1 and present_any.any() and int(s[present_any].nunique()) == 1:
            issues.append(make_issue(
                "constant_column", "consistency", str(col), 0, int(present_any.sum()),
                f"'{col}' has the same value in every row — it carries no information.",
                severity="low"))
        if not is_text_series(s):
            continue
        present = ~is_missing_series(s)
        rows_with_text = rows_with_text | present
        if not present.any():
            continue

        mask, variant_map = category_variants(s)
        count = int(mask.sum())
        rows_inconsistent = rows_inconsistent | mask
        inconsistent_mask.loc[mask, col] = True
        if count:
            sensitive = column_role(col, column_roles) in ("email", "phone") \
                or any("@" in str(k) for k in variant_map)
            show = (lambda v: mask_value(v)) if sensitive else (lambda v: v)
            examples = ", ".join(
                f"'{show(k)}' -> '{show(v)}'"
                for k, v in list(variant_map.items())[:3])
            issues.append(make_issue(
                "inconsistent_category", "consistency", str(col), count, int(present.sum()),
                f"'{col}' writes the same value in different ways ({examples}). "
                f"{count} cells use a non-standard spelling.",
                rows=list(df.index[mask])))

        unique = int(s[present].nunique())
        if (len(df) > 20 and unique / max(int(present.sum()), 1) > 0.9
              and column_role(col, column_roles) not in ("id", "email", "phone", "name", "zip")):
            issues.append(make_issue(
                "high_cardinality", "consistency", str(col), 0, int(present.sum()),
                f"'{col}' is almost unique per row ({unique} distinct values) — "
                f"check whether it is really a category.",
                severity="low"))

    # Row-based: rows with any inconsistent spelling, of rows with text.
    metrics = {"affected": int(rows_inconsistent.sum()),
               "applicable": int(rows_with_text.sum()),
               "bad_mask": inconsistent_mask}
    return issues, metrics
