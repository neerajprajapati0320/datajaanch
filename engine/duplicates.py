"""Duplicate checks: exact rows, single/composite keys, and fuzzy
near-duplicate text values (flagged for review, never auto-merged)."""
import re
from difflib import SequenceMatcher

import pandas as pd

from .common import column_role, is_missing_series, is_text_series, make_issue
from .pii import mask_value


def _normalise_text(value: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", str(value).strip().lower()).strip()


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 3:
        return 99
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def find_fuzzy_pairs(values, threshold=0.92, max_comparisons=200_000,
                     window=10):
    """Pairs of distinct values that look like the same thing typed
    slightly differently, e.g. 'Mumbai' vs 'Mumbia'.

    Sorted-neighbourhood blocking: values are sorted by their normalised
    form and each value is compared only with the next `window` values —
    typos sort next to each other, so high-cardinality columns stay
    near-linear instead of O(n^2). A configurable comparison budget caps
    the worst case; when exhausted the search stops and returns what it
    found (a review aid, not a guarantee)."""
    unique = [v for v in dict.fromkeys(values) if str(v).strip()]
    normalised = {v: _normalise_text(v) for v in unique}
    # Precompute digit-stripped forms once: 'Customer 1' vs 'Customer 10'
    # differ only by number — different records, not typos.
    stripped = {v: re.sub(r"\d+", "", normalised[v]) for v in unique}
    ordered = sorted((v for v in unique if normalised[v]),
                     key=lambda v: normalised[v])
    pairs = []
    comparisons = 0
    for i, a in enumerate(ordered):
        na = normalised[a]
        for b in ordered[i + 1:i + 1 + window]:
            # Budget counts every candidate examined, so the worst case
            # is genuinely capped even when most pairs are skipped.
            comparisons += 1
            if comparisons > max_comparisons:
                return pairs
            nb = normalised[b]
            if abs(len(na) - len(nb)) > 3 or na == nb:
                continue
            if stripped[a] == stripped[b]:
                continue
            ratio = SequenceMatcher(None, na, nb).ratio()
            # Short words: a 1-2 letter typo drops the ratio a lot
            # ('mumbai'/'mumbia' = 0.83), so edit distance also counts.
            if ratio >= threshold or (ratio >= 0.8
                                      and _edit_distance(na, nb) <= 2):
                pairs.append((a, b))
    return pairs


def check_duplicates(df: pd.DataFrame, key_column=None, key_columns=None,
                     fuzzy_threshold=0.92, fuzzy_max_comparisons=200_000):
    issues = []
    rows = len(df)

    exact_mask = df.duplicated(keep="first")
    exact_count = int(exact_mask.sum())
    if exact_count:
        issues.append(make_issue(
            "duplicate_rows", "uniqueness", "(all columns)", exact_count, rows,
            f"{exact_count} exact duplicate rows (extra copies beyond the first).",
            rows=list(df.index[exact_mask]),
        ))

    key_count = 0
    key_mask = pd.Series(False, index=df.index)
    keys = [k for k in (key_columns or ([key_column] if key_column else []))
            if k in df.columns]
    if keys and rows:
        key_mask = df.duplicated(subset=keys, keep="first")
        for k in keys:
            key_mask = key_mask & df[k].notna()
        key_count = int(key_mask.sum())
        if key_count:
            label = " + ".join(str(k) for k in keys)
            issues.append(make_issue(
                "duplicate_key", "uniqueness", label, key_count, rows,
                f"{key_count} duplicate '{label}' combinations — "
                f"this key should be unique.",
                rows=list(df.index[key_mask]),
            ))

    # Fuzzy near-duplicates in text columns: review only, not scored,
    # because similar names can be genuinely different entities.
    for col in df.columns:
        if not is_text_series(df[col]):
            continue
        present = ~is_missing_series(df[col])
        values = df.loc[present, col].astype(str)
        if values.nunique() < 2:
            continue
        pairs = find_fuzzy_pairs(list(values.unique()), fuzzy_threshold,
                                 max_comparisons=fuzzy_max_comparisons)
        if pairs:
            # Reports must not leak raw PII examples.
            sensitive = column_role(col) in ("email", "phone") or any(
                "@" in str(v) for pair in pairs for v in pair)
            show = (lambda v: mask_value(v)) if sensitive else (lambda v: v)
            examples = ", ".join(
                f"'{show(a)}' ~ '{show(b)}'" for a, b in pairs[:3])
            affected_values = {v for pair in pairs for v in pair}
            mask = df[col].astype(str).isin(affected_values) & present
            issues.append(make_issue(
                "fuzzy_duplicate_values", "uniqueness", str(col),
                int(mask.sum()), int(present.sum()),
                f"{len(pairs)} pair(s) of similar values in '{col}' may be "
                f"the same thing typed differently ({examples}). "
                f"Flagged for review — similar names can be genuinely different.",
                rows=list(df.index[mask]), severity="review"))

    # Affected rows = UNION of exact-duplicate and duplicate-key rows:
    # they can be different row sets, and max() would undercount.
    # Fuzzy findings are review-only and do not lower the core score.
    metrics = {"affected": int((exact_mask | key_mask).sum()),
               "applicable": rows}
    return issues, metrics
