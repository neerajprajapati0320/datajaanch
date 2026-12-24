"""Data drift + column relationships (v3.0 intelligence).

Drift: compare a reference dataset with a new one — per-column
missing-rate change, mean shift (in pooled std units) and category
distribution change (population stability index, PSI).
Relationships: numeric correlations and functional-dependency hints
(one column's value determines another's).
"""
import numpy as np
import pandas as pd

from .common import is_missing_series, is_text_series


def _psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    cur = pd.to_numeric(current, errors="coerce").dropna()
    if len(ref) < 20 or len(cur) < 20:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    ref_pct = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_pct = np.histogram(
        cur.clip(edges[0], edges[-1]), bins=edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compare_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    columns = {}
    for col in reference.columns:
        if col not in current.columns:
            columns[str(col)] = {"status": "missing_in_current"}
            continue
        ref_missing = float(is_missing_series(reference[col]).mean())
        cur_missing = float(is_missing_series(current[col]).mean())
        entry = {
            "missing_rate_reference": round(ref_missing, 4),
            "missing_rate_current": round(cur_missing, 4),
            "missing_rate_change": round(cur_missing - ref_missing, 4),
        }
        ref_num = pd.to_numeric(reference[col], errors="coerce")
        cur_num = pd.to_numeric(current[col], errors="coerce")
        if ref_num.notna().mean() > 0.8 and cur_num.notna().mean() > 0.8:
            pooled = float(np.sqrt(
                (ref_num.var() + cur_num.var()) / 2)) or 1.0
            entry["mean_shift_std"] = round(
                float(cur_num.mean() - ref_num.mean()) / pooled, 3)
            entry["psi"] = round(_psi(ref_num, cur_num), 4)
        elif is_text_series(reference[col]):
            ref_dist = reference[col].astype(str).value_counts(
                normalize=True)
            cur_dist = current[col].astype(str).value_counts(
                normalize=True)
            categories = set(ref_dist.index) | set(cur_dist.index)
            entry["new_categories"] = sorted(
                str(c) for c in set(cur_dist.index) - set(ref_dist.index))[:10]
            entry["category_shift"] = round(float(sum(
                abs(cur_dist.get(c, 0) - ref_dist.get(c, 0))
                for c in categories) / 2), 4)
        psi = entry.get("psi", 0)
        entry["status"] = (
            "drift" if psi > 0.25
            or abs(entry["missing_rate_change"]) > 0.1
            or abs(entry.get("mean_shift_std", 0)) > 0.5
            else "watch" if psi > 0.1
            or abs(entry["missing_rate_change"]) > 0.03
            else "stable")
        columns[str(col)] = entry
    drifted = [name for name, entry in columns.items()
               if entry.get("status") == "drift"]
    return {"columns": columns, "drifted_columns": drifted,
            "reference_rows": int(len(reference)),
            "current_rows": int(len(current))}


def column_relationships(df: pd.DataFrame, min_correlation: float = 0.7,
                         max_columns: int = 30) -> dict:
    numeric = {}
    for col in list(df.columns)[:max_columns]:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() >= 10 and series.nunique() > 2:
            numeric[str(col)] = series
    correlations = []
    names = list(numeric)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair = pd.concat([numeric[a], numeric[b]], axis=1).dropna()
            if len(pair) < 10:
                continue
            corr = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
            if abs(corr) >= min_correlation:
                correlations.append({
                    "columns": [a, b], "correlation": round(corr, 3),
                    "note": "Strong linear relationship — check for "
                            "derived/duplicated measures."})
    dependencies = []
    text_cols = [c for c in list(df.columns)[:max_columns]
                 if df[c].nunique() <= 100 and len(df) >= 10]
    for a in text_cols:
        for b in text_cols:
            if a == b:
                continue
            grouped = df.groupby(a, dropna=True)[b].nunique()
            if len(grouped) >= 2 and bool((grouped <= 1).all()):
                dependencies.append({
                    "determines": str(a), "determined": str(b),
                    "note": f"Each '{a}' always has the same '{b}' — "
                            f"possible lookup/derived column."})
    return {"correlations": correlations,
            "functional_dependencies": dependencies[:20]}
