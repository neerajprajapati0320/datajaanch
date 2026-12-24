"""Fix preview + user-approved cleaning with a full audit trail.

Rules:
- Nothing changes without explicit user approval of that specific fix.
- Outliers and missing rows are NEVER offered as auto-fixes.
- Every approved change is recorded: original value, updated value,
  reason, approval flag and timestamp.
"""
import uuid
from datetime import datetime, timezone

import pandas as pd

from engine.common import column_role, is_missing_series, is_text_series
from engine.consistency import category_groups
from engine.pii import check_pii, mask_value


def parse_numeric_text(series: pd.Series) -> pd.Series:
    """Parse numbers stored as text, including Indian/international
    grouping and currency: '1,200', '₹1,200', '$ 99.50', '(500)'.
    Unparseable values become NaN (listed in the audit trail)."""
    text = series.astype(str).str.strip()
    cleaned = (text.str.replace(r"[₹$€£,\s]", "", regex=True)
               .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
               .str.rstrip("%"))
    return pd.to_numeric(cleaned, errors="coerce")


def pii_columns(df: pd.DataFrame) -> set:
    """Columns whose values must never appear raw in the audit trail:
    anything PII detection flags, plus email/phone-role columns."""
    cols = {i["column"] for i in check_pii(df)}
    cols |= {str(c) for c in df.columns
             if column_role(c) in ("email", "phone")}
    return cols


def propose_fixes(df: pd.DataFrame, issues, placeholders=None) -> list:
    fixes = []
    checks = {i["check"] for i in issues}

    if "duplicate_rows" in checks:
        fixes.append({
            "id": "drop_exact_duplicates",
            "title": "Remove exact duplicate rows",
            "description": "Keep the first copy of each identical row, remove extra copies.",
            "column": None,
        })
    if "missing_values" in checks:
        fixes.append({
            "id": "placeholders_to_missing",
            "title": "Turn placeholders (N/A, ? and your custom ones) into proper missing values",
            "description": "So averages and counts stop treating placeholders as real data. "
                           "Numeric sentinels like -999 are only included if you configured them.",
            "column": None,
        })
    for issue in issues:
        if issue["check"] == "hidden_characters":
            fixes.append({
                "id": f"clean_hidden_characters::{issue['column']}",
                "title": f"Remove invisible characters in "
                         f"'{issue['column']}'",
                "description": "Zero-width/control characters that "
                               "break matching and grouping.",
                "column": issue["column"],
            })
        if issue["check"] == "boolean_variants":
            fixes.append({
                "id": f"normalize_boolean::{issue['column']}",
                "title": f"Standardise yes/no values in "
                         f"'{issue['column']}'",
                "description": "Convert every variant to true/false.",
                "column": issue["column"],
            })
        if issue["check"] == "pii_detected":
            fixes.append({
                "id": f"mask_pii::{issue['column']}",
                "title": f"Mask personal values in '{issue['column']}'",
                "description": "For safe sharing. Original values are not written to the audit trail.",
                "column": issue["column"],
            })

    for col in df.columns:
        if not is_text_series(df[col]):
            continue
        present = ~is_missing_series(df[col])
        text = df[col].astype(str)
        if present.any() and (text[present] != text[present].str.strip()).any():
            fixes.append({
                "id": f"trim_whitespace::{col}",
                "title": f"Trim extra spaces in '{col}'",
                "description": "Remove leading/trailing spaces that split categories.",
                "column": col,
            })
        groups = category_groups(df[col])
        if groups:
            fixes.append({
                "id": f"normalize_category::{col}",
                "title": f"Standardise spellings in '{col}'",
                "description": "Proposed mapping is shown before approval; "
                               "you choose the final spelling per group.",
                "column": col,
                "groups": groups,
            })
        # Never convert identifiers: zip 02134 and SKU 00123 would lose
        # their leading zeros; phone/id columns are not quantities.
        if column_role(col) in ("id", "phone", "zip", "email", "date"):
            continue
        values = df.loc[present, col].astype(str).str.strip()
        if float(values.str.match(r"^0\d+$").mean() or 0) > 0.1:
            continue  # leading zeros carry meaning here
        numeric = parse_numeric_text(df[col])
        if present.any() and float(numeric[present].notna().mean()) >= 0.8:
            fixes.append({
                "id": f"numeric_text_to_number::{col}",
                "title": f"Convert '{col}' from text to numbers",
                "description": "Commas/currency (1,200, ₹1,200) are parsed. "
                           "Non-numeric leftovers become missing and are listed in the audit trail.",
                "column": col,
            })
    return fixes


def _audit_entry(fix_id, row, column, original, updated, reason,
                 operation_id=None, redact=False):
    if redact:
        # Privacy: original/updated PII never enters the audit trail,
        # for ANY fix (trim, category, duplicate removal, masking).
        original = mask_value(original) if str(original) else original
        updated = mask_value(updated) if str(updated) else updated
    return {
        "audit_id": uuid.uuid4().hex[:12],
        "operation_id": operation_id or "",
        "fix_id": fix_id,
        "operation": fix_id.split("::")[0],
        "approved_by": "user",
        "row_index": row,
        "column": column,
        "original_value": "" if original is None else str(original),
        "updated_value": "" if updated is None else str(updated),
        "reason": reason,
        "approved": True,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _apply_one(df: pd.DataFrame, fix: dict, operation_id=None,
               category_choices=None, placeholders=None, redact_cols=None,
               audit_limit=None):
    """Apply a single approved fix.

    Returns (new_df, audit_entries, total_changes). With audit_limit,
    only that many entries are materialised (previews on 100K rows
    must not build 100K audit dicts) while total_changes stays exact.
    """
    redact_cols = redact_cols if redact_cols is not None else pii_columns(df)
    audit = []
    total = [0]

    def record(entry):
        if audit_limit is None or len(audit) < audit_limit:
            audit.append(entry)

    def capped(index_values):
        """Count every change; materialise only audit_limit entries."""
        values = list(index_values)
        total[0] += len(values)
        if audit_limit is None:
            return values
        return values[:max(0, audit_limit - len(audit))]
    fix_id = fix["id"]
    kind, _, column = fix_id.partition("::")
    out = df.copy()

    if kind == "drop_exact_duplicates":
        mask = out.duplicated(keep="first")
        for idx in capped(out.index[mask]):
            record(_audit_entry(
                fix_id, idx, "(entire row)",
                str({k: (mask_value(v) if str(k) in redact_cols else v)
                     for k, v in out.loc[idx].to_dict().items()})[:200],
                "(row removed)",
                "Exact duplicate of an earlier row", operation_id))
        out = out.loc[~mask].copy()

    elif kind == "placeholders_to_missing":
        placeholders = placeholders or {}
        for col in out.columns:
            s = out[col]
            extra = placeholders.get(col, placeholders.get("*", [])) \
                if isinstance(placeholders, dict) else placeholders
            mask = is_missing_series(s, extra) & s.notna()
            # Only placeholder cells, not genuinely empty ones already NaN.
            if is_text_series(s):
                mask = mask & (s.astype(str).str.strip() != "")
            for idx in capped(out.index[mask]):
                record(_audit_entry(
                    fix_id, idx, col, out.at[idx, col], "(missing)",
                    "Placeholder value, not real data", operation_id,
                    redact=str(col) in redact_cols))
            out.loc[mask, col] = None

    elif kind == "trim_whitespace":
        s = out[column]
        trimmed = s.astype(str).str.strip()
        mask = s.notna() & (s.astype(str) != trimmed)
        for idx in capped(out.index[mask]):
            record(_audit_entry(
                fix_id, idx, column, out.at[idx, column], trimmed.at[idx],
                "Leading/trailing spaces", operation_id,
                redact=str(column) in redact_cols))
        out.loc[mask, column] = trimmed[mask]

    elif kind == "normalize_category":
        choices = (category_choices or {}).get(column, {})
        for group in category_groups(out[column]):
            canonical = choices.get(group["normalised"], group["canonical"])
            for raw_value in group["spellings"]:
                if raw_value == canonical:
                    continue
                mask = out[column] == raw_value
                for idx in capped(out.index[mask]):
                    record(_audit_entry(
                        fix_id, idx, column, raw_value, canonical,
                        "Same category written in a non-standard way",
                        operation_id, redact=str(column) in redact_cols))
                out.loc[mask, column] = canonical

    elif kind == "numeric_text_to_number":
        numeric = parse_numeric_text(out[column])
        changed = out[column].notna() & (out[column].astype(str) != numeric.astype(str))
        for idx in capped(out.index[changed]):
            record(_audit_entry(
                fix_id, idx, column, out.at[idx, column],
                "(missing)" if pd.isna(numeric.at[idx]) else numeric.at[idx],
                "Number stored as text" if pd.notna(numeric.at[idx])
                else "Text that cannot be read as a number", operation_id,
                redact=str(column) in redact_cols))
        out[column] = numeric

    elif kind == "clean_hidden_characters":
        import re as _re
        hidden = _re.compile(
            "[\u200b-\u200f\u202a-\u202e\u2060\ufeff"
            "\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
        s = out[column]
        cleaned = s.astype(str).str.replace(hidden, "", regex=True)
        mask = s.notna() & (s.astype(str) != cleaned)
        for idx in capped(out.index[mask]):
            record(_audit_entry(
                fix_id, idx, column, out.at[idx, column],
                cleaned.at[idx], "Invisible characters removed",
                operation_id, redact=str(column) in redact_cols))
        out.loc[mask, column] = cleaned[mask]

    elif kind == "normalize_boolean":
        variants = {"true": "true", "t": "true", "yes": "true",
                    "y": "true", "1": "true", "false": "false",
                    "f": "false", "no": "false", "n": "false",
                    "0": "false"}
        s = out[column]
        mapped = s.astype(str).str.strip().str.lower().map(variants)
        mask = s.notna() & mapped.notna() & (s.astype(str) != mapped)
        for idx in capped(out.index[mask]):
            record(_audit_entry(
                fix_id, idx, column, out.at[idx, column],
                mapped.at[idx], "Boolean style standardised",
                operation_id, redact=str(column) in redact_cols))
        out.loc[mask, column] = mapped[mask]

    elif kind == "mask_pii":
        out[column] = out[column].astype(object)  # numeric IDs become text
        s = out[column]
        present = ~is_missing_series(s)
        # Mask each distinct value once, then map (100K rows, few uniques).
        mapping = {value: mask_value(value)
                   for value in s[present].unique()}
        changed = present & s.map(
            lambda v: mapping.get(v, v) != str(v))
        for idx in capped(out.index[changed]):
            masked = mapping[out.at[idx, column]]
            record(_audit_entry(
                fix_id, idx, column, masked, masked,
                "Personal value masked for safe sharing "
                "(original intentionally not recorded)", operation_id))
        out.loc[changed, column] = s[changed].map(mapping)

    return out, audit, total[0]


def ordered_fixes(fixes: list) -> list:
    """Application order: cell-level fixes first, duplicate removal last
    (cleaning can reveal duplicates that raw spellings were hiding)."""
    return sorted(fixes, key=lambda f: f["id"] == "drop_exact_duplicates")


def preview_fix(df: pd.DataFrame, fix: dict, limit=10,
                category_choices=None, placeholders=None,
                redact_cols=None) -> dict:
    """Show what a fix WOULD change, without changing the user's data."""
    _, audit, total = _apply_one(
        df, fix, category_choices=category_choices,
        placeholders=placeholders, redact_cols=redact_cols,
        audit_limit=limit)
    return {"affected": total, "sample_changes": audit[:limit]}


def preview_sequence(df: pd.DataFrame, fixes: list, approved_ids, limit=10,
                     category_choices=None, placeholders=None) -> dict:
    """Preview every fix in application order, on the dataset as it will
    actually look at that step: each approved fix is applied before the
    next preview is computed. This matters when cleaning creates new
    duplicates — the duplicate-removal preview then shows the real
    final count, not the count on the raw data."""
    approved = set(approved_ids)
    state = df.copy()
    previews = {}
    redact_cols = pii_columns(df)  # once, not per fix
    for fix in ordered_fixes(fixes):
        previews[fix["id"]] = preview_fix(
            state, fix, limit=limit, category_choices=category_choices,
            placeholders=placeholders, redact_cols=redact_cols)
        if fix["id"] in approved:
            state, _, _ = _apply_one(
                state, fix, category_choices=category_choices,
                placeholders=placeholders, redact_cols=redact_cols,
                audit_limit=0)
    return previews


def apply_fixes(df: pd.DataFrame, fixes: list, approved_ids,
                category_choices=None, placeholders=None) -> tuple:
    """Apply only the fixes the user approved. Returns (cleaned_df, audit_trail)."""
    approved = set(approved_ids)
    operation_id = uuid.uuid4().hex[:12]
    cleaned = df.copy()
    audit_trail = []
    ordered = ordered_fixes(fixes)
    redact_cols = pii_columns(df)
    for fix in ordered:
        if fix["id"] in approved:
            cleaned, entries, _ = _apply_one(
                cleaned, fix, operation_id=operation_id,
                category_choices=category_choices, placeholders=placeholders,
                redact_cols=redact_cols)
            audit_trail.extend(entries)
    return cleaned, audit_trail
