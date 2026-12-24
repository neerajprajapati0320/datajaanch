"""Dataset reading that preserves the user's data faithfully.

Files are read as TEXT first (dtype=str, keep_default_na=False), then
types are inferred deliberately:
- A phone column with one missing value no longer becomes float, so
  9876543210 does not turn into "9876543210.0" (11 digits, "invalid").
- Leading zeros (zip 02134, SKU 00123) survive.
- Placeholders like N/A / null stay visible for the missing-value
  check instead of pandas silently converting them to NaN.
- A column becomes numeric only when every present value parses as a
  number, no value has a meaningful leading zero, and the column role
  is not an identifier (id/phone/zip).
"""
import csv
import io as _io
import json as _json

import pandas as pd

from .common import PLACEHOLDERS, column_role

IDENTIFIER_ROLES = {"id", "phone", "zip"}


def excel_sheet_names(data: bytes) -> list:
    with pd.ExcelFile(_io.BytesIO(data)) as book:
        return list(book.sheet_names)


def _sniff_delimiter(text: str, header_row: int = 0) -> str:
    sample = "\n".join(text.splitlines()[header_row:header_row + 20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("cp1252", errors="replace")


def infer_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns to numeric only when it is provably safe."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if not (s.dtype == object or pd.api.types.is_string_dtype(s)):
            continue
        text = s.astype(str).str.strip()
        present = ~text.str.lower().isin(PLACEHOLDERS) & s.notna() \
            & (text != "")
        if not present.any():
            continue
        if column_role(col) in IDENTIFIER_ROLES:
            continue
        values = text[present]
        if float(values.str.match(r"^0\d+$").mean() or 0) > 0.1:
            continue  # leading zeros carry meaning
        numeric = pd.to_numeric(
            values.str.replace(r"[₹$€£,\s]", "", regex=True),
            errors="coerce")
        if numeric.notna().all() and not numeric.isin(
                [float("inf"), float("-inf")]).any():
            converted = pd.Series(pd.NA, index=out.index, dtype="Float64")
            converted.loc[present] = numeric.astype("Float64")
            # Plain float when no missing, so downstream maths is simple.
            out[col] = converted.astype(float) \
                if present.all() else converted
    return out


def read_dataset(name: str, data: bytes, sheet=None, header_row: int = 0,
                 infer: bool = True) -> pd.DataFrame:
    """Read CSV/Excel bytes faithfully. header_row is 0-based (the row
    containing column names); sheet selects an Excel sheet by name."""
    lower = str(name).lower()
    if lower.endswith((".json", ".jsonl", ".ndjson")):
        text = _decode(data)
        if lower.endswith(".json") and text.lstrip().startswith("["):
            records = _json.loads(text)
        elif lower.endswith(".json") and text.lstrip().startswith("{"):
            parsed = _json.loads(text)
            records = parsed if isinstance(parsed, list) else [parsed]
        else:  # JSON lines
            records = [_json.loads(line) for line in text.splitlines()
                       if line.strip()]
        if not isinstance(records, list) or not records:
            raise ValueError("JSON must be a list of objects or "
                             "JSON lines.")
        df = pd.json_normalize(records, sep=".")
        df = df.astype(object).where(df.notna(), "")
        df = df.astype(str).replace(
            {"nan": "", "None": "", "<NA>": "", "True": "true",
             "False": "false"})
    elif lower.endswith((".csv", ".tsv", ".txt")):
        text = _decode(data)
        df = pd.read_csv(_io.StringIO(text), dtype=str,
                         keep_default_na=False,
                         sep=_sniff_delimiter(text, header_row),
                         header=header_row, engine="python")
    elif lower.endswith(".parquet"):
        df = pd.read_parquet(_io.BytesIO(data))
        df = df.astype(object).where(df.notna(), "")
        df = df.astype(str).replace({"nan": "", "None": "", "<NA>": ""})
    else:
        df = pd.read_excel(_io.BytesIO(data), dtype=str,
                           keep_default_na=False,
                           sheet_name=sheet if sheet is not None else 0,
                           header=header_row)
    df.columns = _clean_headers(df.columns)
    return infer_types(df) if infer else df


def _clean_headers(columns) -> list:
    """Blank/duplicate headers get clear unique names instead of
    pandas' silent 'Unnamed: 1' / 'id.1', so the user sees the
    problem and every later step can address columns unambiguously.
    The reliability check still flags these columns."""
    cleaned, seen = [], {}
    for position, column in enumerate(columns, start=1):
        name = str(column).strip()
        if "." in name and name.rsplit(".", 1)[1].isdigit():
            stem, suffix = name.rsplit(".", 1)
            name = f"{stem}_{int(suffix) + 1}"  # pandas dup mangling
        if not name or name.lower().startswith("unnamed:"):
            name = f"unnamed_column_{position}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        cleaned.append(name)
    return cleaned
