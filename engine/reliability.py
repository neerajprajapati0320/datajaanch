"""Reliability checks (v4.3) — silent wrong-result traps found by
auditing real-world messy data:

- mixed-type columns (numbers and text together) scored 100 before
- infinite values (inf/-inf) passed every check
- boolean variants (yes/TRUE/0/No in one column) looked consistent
- hidden zero-width/control characters split categories invisibly
- duplicate/blank headers were silently renamed by the reader

These feed the validity category: a row with any of these problems
is not clean, and the score must say so.
"""
import re

import numpy as np
import pandas as pd

from .common import is_missing_series, is_text_series, make_issue

HIDDEN_CHARS = re.compile(
    "[\u200b-\u200f\u202a-\u202e\u2060\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
BOOLEAN_VARIANTS = {
    "true": True, "t": True, "yes": True, "y": True, "1": True,
    "false": False, "f": False, "no": False, "n": False, "0": False,
}


def check_reliability(df: pd.DataFrame):
    issues = []
    bad = pd.DataFrame(False, index=df.index, columns=df.columns)
    applicable = pd.DataFrame(False, index=df.index, columns=df.columns)

    # Header hygiene: duplicate or auto-named blank headers.
    seen = {}
    for col in df.columns:
        name = str(col)
        base = re.sub(r"(_\d+|\.\d+)$", "", name)
        if name.startswith(("Unnamed:", "unnamed_column_")) \
                or (base != name and base in seen):
            issues.append(make_issue(
                "bad_header", "validity", name, len(df), len(df),
                f"Column header '{name}' is blank or duplicated — "
                "rename it in the source so reports and joins are "
                "unambiguous.", rows=list(df.index[:10]),
                severity="medium"))
        seen[base] = True

    for col in df.columns:
        series = df[col]
        present = ~is_missing_series(series)
        if not present.any():
            continue
        applicable.loc[present, col] = True
        text = series.astype(str).str.strip()

        # Infinite values, numeric or textual.
        numeric = pd.to_numeric(series, errors="coerce")
        inf_mask = present & (
            text.str.lower().isin(["inf", "-inf", "infinity",
                                   "-infinity", "+inf"])
            | np.isinf(numeric.fillna(0).astype(float)))
        if inf_mask.any():
            issues.append(make_issue(
                "infinite_values", "validity", str(col),
                int(inf_mask.sum()), int(present.sum()),
                f"'{col}' contains {int(inf_mask.sum())} infinite "
                "values — averages and totals become meaningless.",
                rows=list(df.index[inf_mask]), severity="high"))
            bad.loc[inf_mask, col] = True

        if not is_text_series(series):
            continue
        values = text[present]

        # Hidden characters.
        hidden_mask = present & text.str.contains(HIDDEN_CHARS,
                                                  regex=True)
        if hidden_mask.any():
            issues.append(make_issue(
                "hidden_characters", "validity", str(col),
                int(hidden_mask.sum()), int(present.sum()),
                f"'{col}' contains invisible characters (zero-width "
                "or control codes) in "
                f"{int(hidden_mask.sum())} values — identical-looking "
                "values will not match in joins or grouping.",
                rows=list(df.index[hidden_mask]), severity="medium"))
            bad.loc[hidden_mask, col] = True

        # Boolean variants mixed in one column.
        lowered = values.str.lower()
        bool_share = float(lowered.isin(BOOLEAN_VARIANTS).mean())
        styles = set()
        for value in lowered.unique():
            if value in ("true", "false"):
                styles.add("true/false")
            elif value in ("yes", "no"):
                styles.add("yes/no")
            elif value in ("1", "0"):
                styles.add("1/0")
            elif value in ("y", "n", "t", "f"):
                styles.add("single-letter")
        if bool_share > 0.8 and len(styles) > 1:
            mask = present & text.str.lower().isin(BOOLEAN_VARIANTS)
            issues.append(make_issue(
                "boolean_variants", "consistency", str(col),
                int(mask.sum()), int(present.sum()),
                f"'{col}' mixes boolean styles ({', '.join(sorted(styles))})"
                " — filters written for one style silently miss rows.",
                rows=list(df.index[mask]), severity="medium"))
            bad.loc[mask, col] = True
            continue

        # Mixed types: mostly numeric but some text (or vice versa).
        parsed = pd.to_numeric(
            values.str.replace(r"[₹$€£,\s%]", "", regex=True),
            errors="coerce")
        numeric_share = float(parsed.notna().mean())
        if 0.5 <= numeric_share < 1.0 and len(values) >= 3:
            text_rows = values[parsed.isna()].index
            issues.append(make_issue(
                "mixed_types", "validity", str(col),
                len(text_rows), int(present.sum()),
                f"'{col}' mixes numbers and text: "
                f"{len(text_rows)} of {int(present.sum())} values are "
                "not numeric, so sums and averages silently skip or "
                "fail on them.",
                rows=list(text_rows), severity="high"))
            bad.loc[text_rows, col] = True

    metrics = {"affected_rows": bad.any(axis=1),
               "applicable_rows": applicable.any(axis=1),
               "bad_mask": bad}
    return issues, metrics
