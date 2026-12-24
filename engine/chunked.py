"""Chunked streaming analysis for large CSVs (v2.0).

Reads the file in chunks and aggregates the checks that stream well —
missing/placeholder counts, duplicate keys (hash set), invalid
email/phone counts, numeric ranges — without holding the whole file
in memory. Results use the same definitions as the in-memory engine.
"""
import hashlib

import pandas as pd

from .common import column_role, is_missing_series
from .io import _decode, _sniff_delimiter
from .type_validation import EMAIL_RE, _valid_indian_mobile


def analyze_csv_chunks(path: str, key_columns=None, chunk_size: int = 50_000,
                       phone_country: str = "IN") -> dict:
    with open(path, "rb") as handle:
        head = handle.read(65536)
    delimiter = _sniff_delimiter(_decode(head))
    total_rows = 0
    missing = {}
    invalid = {}
    numeric_stats = {}
    seen_keys = set()
    duplicate_key_rows = 0
    columns = []

    reader = pd.read_csv(path, dtype=str, keep_default_na=False,
                         sep=delimiter, chunksize=chunk_size,
                         engine="python")
    for chunk in reader:
        columns = list(chunk.columns)
        total_rows += len(chunk)
        for col in columns:
            mask = is_missing_series(chunk[col])
            missing[col] = missing.get(col, 0) + int(mask.sum())
            present = chunk.loc[~mask, col].astype(str).str.strip()
            role = column_role(col)
            if role == "email" and len(present):
                bad = ~present.str.match(EMAIL_RE)
                invalid[col] = invalid.get(col, 0) + int(bad.sum())
            elif role == "phone" and len(present):
                if str(phone_country).upper() in ("IN", "INDIA"):
                    bad = ~present.apply(_valid_indian_mobile)
                else:
                    digits = present.str.replace(r"\D", "", regex=True)
                    bad = ~digits.str.len().between(10, 13)
                invalid[col] = invalid.get(col, 0) + int(bad.sum())
            numeric = pd.to_numeric(present, errors="coerce")
            if len(present) and numeric.notna().all():
                stats = numeric_stats.setdefault(
                    col, {"min": None, "max": None, "sum": 0.0, "count": 0})
                stats["min"] = float(numeric.min()) if stats["min"] is None \
                    else min(stats["min"], float(numeric.min()))
                stats["max"] = float(numeric.max()) if stats["max"] is None \
                    else max(stats["max"], float(numeric.max()))
                stats["sum"] += float(numeric.sum())
                stats["count"] += int(numeric.count())
        keys = [k for k in (key_columns or []) if k in columns]
        if keys:
            for values in chunk[keys].itertuples(index=False, name=None):
                digest = hashlib.sha256(
                    repr(values).encode()).hexdigest()
                if digest in seen_keys:
                    duplicate_key_rows += 1
                else:
                    seen_keys.add(digest)

    for stats in numeric_stats.values():
        stats["mean"] = stats["sum"] / stats["count"] if stats["count"] else None
        del stats["sum"]
    return {
        "engine": "chunked",
        "rows": total_rows,
        "columns": columns,
        "missing_by_column": missing,
        "invalid_by_column": invalid,
        "numeric_stats": numeric_stats,
        "duplicate_key_rows": duplicate_key_rows,
        "key_columns": list(key_columns or []),
    }
