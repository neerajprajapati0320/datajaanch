"""DuckDB large-file engine (v2.0 Scalability).

Profiles and checks CSV/Parquet files with SQL aggregation instead of
loading everything into pandas memory: row count, per-column missing /
unique / numeric stats, exact-duplicate count and duplicate-key count
are computed by DuckDB, which streams and spills to disk when needed.

This complements — never replaces — the deterministic pandas engine:
scores and fix decisions still come from the same definitions.
DuckDB is an optional dependency; callers check `available()`.
"""
import os


def available() -> bool:
    try:
        import duckdb  # noqa: F401
        return True
    except ImportError:
        return False


def _connect():
    import duckdb
    return duckdb.connect(database=":memory:")


def _source_sql(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    escaped = path.replace("'", "''")
    if ext == ".parquet":
        return f"read_parquet('{escaped}')"
    return f"read_csv_auto('{escaped}', header=true)"


def profile_large_file(path: str, key_columns=None) -> dict:
    """SQL-aggregated profile + duplicate checks for a big CSV/Parquet."""
    if not available():
        raise RuntimeError(
            "DuckDB is not installed. Install it with: pip install duckdb")
    con = _connect()
    src = _source_sql(path)
    con.execute(f"CREATE VIEW data AS SELECT * FROM {src}")
    columns = [row[0] for row in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name='data' ORDER BY ordinal_position").fetchall()]
    types = {row[0]: row[1] for row in con.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_name='data'").fetchall()}
    rows = con.execute("SELECT COUNT(*) FROM data").fetchone()[0]

    column_profiles = []
    for col in columns:
        quoted = '"' + col.replace('"', '""') + '"'
        missing, unique = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE {quoted} IS NULL), "
            f"COUNT(DISTINCT {quoted}) FROM data").fetchone()
        entry = {"name": col, "dtype": types.get(col, ""),
                 "missing": int(missing), "unique": int(unique)}
        if types.get(col, "").upper() in (
                "BIGINT", "INTEGER", "DOUBLE", "FLOAT", "DECIMAL",
                "HUGEINT", "SMALLINT", "TINYINT"):
            stats = con.execute(
                f"SELECT MIN({quoted}), MAX({quoted}), AVG({quoted}) "
                f"FROM data").fetchone()
            entry.update({"min": stats[0], "max": stats[1],
                          "mean": stats[2]})
        column_profiles.append(entry)

    distinct_rows = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT * FROM data)").fetchone()[0]
    result = {
        "engine": "duckdb",
        "rows": int(rows),
        "columns": len(columns),
        "duplicate_rows": int(rows - distinct_rows),
        "column_profiles": column_profiles,
    }
    keys = [k for k in (key_columns or []) if k in columns]
    if keys:
        quoted_keys = ", ".join(
            '"' + k.replace('"', '""') + '"' for k in keys)
        dup_keys = con.execute(
            f"SELECT COUNT(*) FROM (SELECT {quoted_keys} FROM data "
            f"WHERE {quoted_keys.split(',')[0]} IS NOT NULL "
            f"GROUP BY {quoted_keys} HAVING COUNT(*) > 1)").fetchone()[0]
        result["duplicate_key_groups"] = int(dup_keys)
        result["key_columns"] = keys
    con.close()
    return result
