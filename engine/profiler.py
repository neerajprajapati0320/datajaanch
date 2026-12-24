"""Dataset profiling: shape, types, missing and unique counts per column."""
import pandas as pd

from .common import is_missing_series


def profile_dataframe(df: pd.DataFrame, placeholders=None) -> dict:
    columns = []
    for col in df.columns:
        s = df[col]
        columns.append({
            "name": str(col),
            "dtype": str(s.dtype),
            "missing": int(is_missing_series(
                s, (placeholders or {}).get(col,
                                            (placeholders or {}).get("*", []))
                if isinstance(placeholders, dict) else placeholders).sum()),
            "unique": int(s.nunique(dropna=True)),
            "sample": [str(v)[:100] for v in s.dropna().unique()[:3]],
        })
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_kb": round(float(df.memory_usage(deep=True).sum()) / 1024, 1),
        "column_profiles": columns,
    }
