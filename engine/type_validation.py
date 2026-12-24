"""Validity checks: invalid emails/phones, negative values where they cannot
exist, invalid/future dates, and numbers stored as text.

Scoring uses masks: a cell checked by several rules is counted once in both
the numerator (invalid cells) and the denominator (applicable cells).
"""
import re

import pandas as pd

from .common import column_role, is_missing_series, is_text_series, make_issue, name_tokens

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DATE_PATTERNS = [
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}")),
    ("DD/MM/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}")),
    ("DD-MM-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}")),
    ("DD.MM.YYYY", re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}")),
    ("DD Mon YYYY", re.compile(r"^\d{1,2}[ -][A-Za-z]{3,9}[ -]\d{4}")),
]
NON_NEGATIVE_ROLES = {"amount", "age", "quantity"}


def _valid_indian_mobile(value) -> bool:
    digits = re.sub(r"\D", "", str(value))
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    return bool(re.fullmatch(r"[6-9]\d{9}", digits))


def validate_business_rules(rules):
    """Return (clean_rules, errors). Sidebar JSON is user input: a list,
    a string, {"min": "0"} or {"allowed": 5} must produce a clear error,
    never an AttributeError/TypeError crash."""
    if rules is None:
        return None, []
    if not isinstance(rules, dict):
        return None, ["Business rules must be a JSON object like "
                      '{"amount": {"min": 0, "max": 100000}}.']
    clean, errors = {}, []
    for col, rule in rules.items():
        if not isinstance(rule, dict):
            errors.append(f"Rule for '{col}' must be an object.")
            continue
        entry = {}
        for bound in ("min", "max"):
            if bound in rule:
                try:
                    entry[bound] = float(rule[bound])
                except (TypeError, ValueError):
                    errors.append(f"'{col}' {bound} must be a number.")
        if "allowed" in rule:
            if isinstance(rule["allowed"], (list, tuple)):
                entry["allowed"] = [str(v) for v in rule["allowed"]]
            else:
                errors.append(f"'{col}' allowed must be a list.")
        if entry:
            clean[str(col)] = entry
    return clean or None, errors


def _detect_dayfirst(values) -> bool:
    """If any slash/dash date's first part is > 12 it can only be
    DD/MM; if the second part is > 12 it can only be MM/DD."""
    first_big = second_big = False
    for value in values:
        match = re.match(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.]\d{2,4}",
                         str(value).strip())
        if match:
            first_big = first_big or int(match.group(1)) > 12
            second_big = second_big or int(match.group(2)) > 12
    return first_big and not second_big


def check_types(df: pd.DataFrame, phone_country="IN", date_dayfirst=None,
                business_rules=None, allow_future_columns=None,
                allow_negative_columns=None, column_roles=None):
    issues = []
    applicable = pd.DataFrame(False, index=df.index, columns=df.columns)
    invalid = pd.DataFrame(False, index=df.index, columns=df.columns)

    for col in df.columns:
        s = df[col]
        present = ~is_missing_series(s)
        role = column_role(col, column_roles)
        tokens = set(name_tokens(col))

        # Email format
        if role == "email" and present.any():
            bad = present & ~s.astype(str).str.strip().str.match(EMAIL_RE)
            applicable.loc[present, col] = True
            invalid.loc[bad, col] = True
            if bad.any():
                issues.append(make_issue(
                    "invalid_email", "validity", str(col), int(bad.sum()), int(present.sum()),
                    f"{int(bad.sum())} invalid email addresses in '{col}'.",
                    rows=list(df.index[bad])))

        # Phone format: India = 10-digit mobile starting 6-9, with
        # optional +91 / 91 / 0 prefix. Generic = 10-13 digits.
        if role == "phone" and present.any():
            if str(phone_country).upper() in ("IN", "INDIA"):
                bad = present & ~s.apply(_valid_indian_mobile)
            else:
                digits = s.astype(str).str.replace(r"\D", "", regex=True)
                bad = present & ~digits.str.len().between(10, 13)
            applicable.loc[present, col] = True
            invalid.loc[bad, col] = True
            if bad.any():
                issues.append(make_issue(
                    "invalid_phone", "validity", str(col), int(bad.sum()), int(present.sum()),
                    f"{int(bad.sum())} invalid phone numbers in '{col}'.",
                    rows=list(df.index[bad])))

        # Negative values where they cannot exist; impossible ages
        if role in NON_NEGATIVE_ROLES or tokens & {"marks", "score"}:
            numeric = pd.to_numeric(s, errors="coerce")
            checked = present & numeric.notna()
            allow_negative = str(col) in {str(c) for c in
                                          (allow_negative_columns or [])}
            bad = checked & (numeric < 0)
            if allow_negative:
                bad = pd.Series(False, index=df.index)
            if role == "age":
                bad = bad | (checked & (numeric > 120))
            applicable.loc[checked, col] = True
            invalid.loc[bad, col] = True
            if bad.any():
                issues.append(make_issue(
                    "invalid_value", "validity", str(col), int(bad.sum()), int(checked.sum()),
                    f"{int(bad.sum())} impossible values in '{col}' "
                    f"(negative{' or age above 120' if role == 'age' else ''}).",
                    rows=list(df.index[bad])))

        # Dates: unparseable or in the future
        if role == "date" and present.any():
            # Locale-aware: dayfirst=True reads 05/11/2026 as 5 Nov.
            # utc=True makes timezone-aware values comparable.
            dayfirst = _detect_dayfirst(s[present]) \
                if date_dayfirst is None else bool(date_dayfirst)
            parsed = pd.to_datetime(s, errors="coerce", format="mixed",
                                    dayfirst=dayfirst, utc=True)
            bad_parse = present & parsed.isna()
            allow_future = str(col) in {str(c) for c in
                                        (allow_future_columns or [])}
            future = present & parsed.notna() & (
                parsed > pd.Timestamp.now(tz="UTC"))
            if allow_future:
                future = pd.Series(False, index=df.index)
            applicable.loc[present, col] = True
            invalid.loc[bad_parse | future, col] = True
            if bad_parse.any():
                issues.append(make_issue(
                    "invalid_date", "validity", str(col), int(bad_parse.sum()), int(present.sum()),
                    f"{int(bad_parse.sum())} unparseable dates in '{col}'.",
                    rows=list(df.index[bad_parse])))
            if future.any():
                issues.append(make_issue(
                    "future_date", "validity", str(col), int(future.sum()), int(present.sum()),
                    f"{int(future.sum())} future dates in '{col}'.",
                    rows=list(df.index[future])))

            # Mixed date formats in one column (e.g. 2026-11-05 and 05/11/2026)
            text_values = s.astype(str).str.strip()
            format_of = pd.Series("", index=df.index)
            for fmt_name, pattern in DATE_PATTERNS:
                matched = present & (format_of == "") & text_values.str.match(pattern)
                format_of.loc[matched] = fmt_name
            used = format_of[format_of != ""].value_counts()
            if len(used) > 1:
                majority = used.index[0]
                minority = present & (format_of != "") & (format_of != majority)
                invalid.loc[minority, col] = True
                issues.append(make_issue(
                    "mixed_date_format", "validity", str(col),
                    int(minority.sum()), int(present.sum()),
                    f"'{col}' mixes date formats ({', '.join(used.index)}). "
                    f"{int(minority.sum())} values do not use the main format ({majority}).",
                    rows=list(df.index[minority])))

        # Numbers stored as text (column mostly numeric but typed as text)
        if is_text_series(s) and present.any() and role not in ("email", "phone", "date", "id", "zip"):
            numeric = pd.to_numeric(s, errors="coerce")
            parse_rate = float(numeric[present].notna().mean()) if present.any() else 0.0
            if parse_rate >= 0.8:
                bad = present & numeric.isna()
                applicable.loc[present, col] = True
                invalid.loc[bad, col] = True
                if bad.any():
                    issues.append(make_issue(
                        "numeric_as_text", "validity", str(col), int(bad.sum()), int(present.sum()),
                        f"'{col}' is mostly numeric but {int(bad.sum())} values are text "
                        f"that cannot be read as numbers.",
                        rows=list(df.index[bad])))
                else:
                    issues.append(make_issue(
                        "numeric_as_text", "validity", str(col), 0, int(present.sum()),
                        f"'{col}' holds numbers stored as text — convert to a numeric type.",
                        severity="low"))

    # Configurable business rules: {"amount": {"min": 0, "max": 100000},
    # "status": {"allowed": ["Paid", "Pending"]}}
    clean_rules, _errors = validate_business_rules(business_rules)
    for col, rule in (clean_rules or {}).items():
        if col not in df.columns:
            continue
        s = df[col]
        present = ~is_missing_series(s)
        bad = pd.Series(False, index=df.index)
        reasons = []
        if "min" in rule or "max" in rule:
            numeric = pd.to_numeric(s, errors="coerce")
            checked = present & numeric.notna()
            if "min" in rule:
                bad = bad | (checked & (numeric < rule["min"]))
                reasons.append(f"below {rule['min']}")
            if "max" in rule:
                bad = bad | (checked & (numeric > rule["max"]))
                reasons.append(f"above {rule['max']}")
            applicable.loc[checked, col] = True
        if "allowed" in rule:
            allowed = {str(v) for v in rule["allowed"]}
            bad = bad | (present & ~s.astype(str).isin(allowed))
            reasons.append(f"outside allowed values {sorted(allowed)}")
            applicable.loc[present, col] = True
        invalid.loc[bad, col] = True
        if bad.any():
            issues.append(make_issue(
                "business_rule_violation", "validity", str(col),
                int(bad.sum()), int(present.sum()),
                f"{int(bad.sum())} values in '{col}' break your business rule "
                f"({' or '.join(reasons)}).",
                rows=list(df.index[bad])))

    # Row-based: rows with any invalid cell, of rows that had any check.
    metrics = {
        "affected": int(invalid.any(axis=1).sum()),
        "applicable": int(applicable.any(axis=1).sum()),
        "bad_mask": invalid,
    }
    return issues, metrics
