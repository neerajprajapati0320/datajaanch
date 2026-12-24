"""Outlier flagging with the IQR method, plus IsolationForest row anomalies
when scikit-learn is available.

Outliers are FLAGGED FOR REVIEW, never treated as errors and never deleted:
a high-value transaction can be completely genuine.

Clean data must look clean:
- Binary / low-cardinality columns (is_returned 0/1) are never outliers.
- ID / zip / phone columns are identifiers, not measurements.
- IsolationForest uses contamination="auto" (the original paper's
  threshold) instead of forcing a fixed % of rows to be "anomalies".
- Heavily skewed non-negative columns (amounts) are judged on a
  log scale, so a long right tail is not automatically "unusual".
"""
import numpy as np
import pandas as pd

from .common import column_role, is_text_series, make_issue

SKIP_ROLES = {"id", "zip", "phone"}
MIN_UNIQUE = 6  # at/below this a column is categorical, not measured


def _iqr_mask(present: pd.Series, s: pd.Series):
    """(mask over s, detail) or (None, '') when nothing is unusual."""
    values = present
    scale = ""
    if present.min() >= 0 and len(present) >= 20:
        try:
            if float(present.skew()) > 2.0:
                values = np.log1p(present)
                scale = " (log scale — skewed amounts)"
        except Exception:
            pass
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        # Almost every value identical: only a truly rare difference
        # (<=2% of rows) is worth a review flag.
        different = present != present.iloc[0] if len(present) else present
        mode = present.mode()
        if len(mode):
            different = present != mode.iloc[0]
        if float(different.mean()) > 0.02:
            return None, ""
        mask = s.notna() & (s != (mode.iloc[0] if len(mode) else q1))
        return mask, "different from the value in almost every row"
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    checked = np.log1p(s.clip(lower=0)) if scale else s
    mask = s.notna() & ((checked < low) | (checked > high))
    detail = f"outside the IQR range{scale}"
    if not scale:
        detail += f" {low:.2f} to {high:.2f}"
    return mask, detail


def check_outliers(df: pd.DataFrame, column_roles=None):
    issues = []
    rows_outlier = pd.Series(False, index=df.index)
    outlier_mask = pd.DataFrame(False, index=df.index, columns=df.columns)
    rows_numeric = pd.Series(False, index=df.index)
    numeric_cols = []

    for col in df.columns:
        if column_role(col, column_roles) in SKIP_ROLES:
            continue
        s = pd.to_numeric(df[col], errors="coerce") \
            if is_text_series(df[col]) else df[col]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        present = s.dropna()
        if len(present) < 8:
            continue
        if present.nunique() < MIN_UNIQUE:
            # Categorical/binary columns are not outliers — EXCEPT a
            # near-constant column with a rare extreme value
            # ([100]*20 + [100000]). A 0/1 flag's "1" is not extreme.
            mode = present.mode()
            if not len(mode):
                continue
            dominant = float((present == mode.iloc[0]).mean())
            extreme = present[(present - mode.iloc[0]).abs()
                              > 10 * max(1.0, abs(float(mode.iloc[0])))]
            if dominant < 0.8 or not len(extreme):
                continue
            mask = s.isin(extreme.unique())
            rows_outlier = rows_outlier | mask
            outlier_mask.loc[mask, col] = True
            rows_numeric = rows_numeric | s.notna()
            numeric_cols.append(col)
            issues.append(make_issue(
                "outlier", "outlier", str(col), int(mask.sum()),
                int(len(present)),
                f"{int(mask.sum())} unusual values in '{col}' (far from "
                f"the value in almost every row, {mode.iloc[0]:g}). "
                f"Flagged for review only — these may be genuine.",
                rows=list(df.index[mask]), severity="review"))
            continue
        numeric_cols.append(col)
        rows_numeric = rows_numeric | s.notna()
        mask, detail = _iqr_mask(present, s)
        if mask is None:
            continue
        count = int(mask.sum())
        rows_outlier = rows_outlier | mask
        outlier_mask.loc[mask, col] = True
        if count:
            issues.append(make_issue(
                "outlier", "outlier", str(col), count, int(len(present)),
                f"{count} unusual values in '{col}' ({detail}). "
                f"Flagged for review only — these may be genuine.",
                rows=list(df.index[mask]), severity="review"))

    # Row-level anomalies via IsolationForest (optional dependency).
    # Identifier columns are excluded from the features, and
    # contamination="auto" does not force a fixed share of clean rows
    # to be flagged.
    if len(numeric_cols) >= 2 and len(df) >= 50:
        try:
            from sklearn.ensemble import IsolationForest

            matrix = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
            complete = matrix.dropna()
            if len(complete) >= 50:
                model = IsolationForest(contamination="auto",
                                        random_state=42).fit(complete)
                scores = model.decision_function(complete)
                # A fixed contamination forces clean rows to be flagged,
                # and sklearn's "auto" threshold flags ~20% of clean
                # normal data. Flag only scores that are robustly far
                # below the typical score (median - 7 * MAD-sigma):
                # ~0.1% of clean rows, real planted anomalies still hit.
                median = float(np.median(scores))
                mad = float(np.median(np.abs(scores - median))) or 1e-9
                threshold = median - 7 * 1.4826 * mad
                anomaly_rows = list(complete.index[
                    (scores < threshold) & (scores < 0)])
                if anomaly_rows:
                    issues.append(make_issue(
                        "row_anomaly", "outlier", "(row pattern)",
                        len(anomaly_rows), len(complete),
                        f"{len(anomaly_rows)} rows have an unusual "
                        f"combination of numeric values "
                        f"(IsolationForest). Review, do not auto-delete.",
                        rows=anomaly_rows, severity="review"))
                    rows_outlier.loc[anomaly_rows] = True
        except ImportError:
            pass  # IQR results above still stand on their own.

    # Row-based: rows with any outlier value, of rows with numeric data.
    metrics = {"affected": int(rows_outlier.sum()),
               "applicable": int(rows_numeric.sum()),
               "bad_mask": outlier_mask}
    return issues, metrics
