"""SQL database sources (v2.0): SQLite built-in, other databases via
an optional SQLAlchemy connection string from the environment.

Safety rules:
- Read-only: only SELECT / WITH queries are accepted, one statement.
- Credentials never pass through chat or the UI text boxes: a database
  URL is read from the DATAJAANCH_DATABASE_URL environment variable.
- Row limits apply by default so a huge table cannot exhaust memory;
  use the DuckDB engine for genuinely large files/tables.
"""
import os
import re
import sqlite3

import pandas as pd

MAX_ROWS_DEFAULT = 200_000
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|replace|"
    r"attach|pragma|vacuum|grant|revoke)\b", re.IGNORECASE)


def validate_readonly_query(query: str) -> str:
    cleaned = str(query).strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Empty query.")
    if ";" in cleaned:
        raise ValueError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed (read-only).")
    if _FORBIDDEN.search(cleaned):
        raise ValueError("Query contains a forbidden keyword.")
    return cleaned


def sqlite_tables(path: str) -> list:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        return [row[0] for row in rows]
    finally:
        con.close()


def profile_sqlite(path: str) -> dict:
    """Database profiling: every table's row count and columns."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = {}
        for table in sqlite_tables(path):
            quoted = '"' + table.replace('"', '""') + '"'
            count = con.execute(
                f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
            columns = [row[1] for row in con.execute(
                f"PRAGMA table_info({quoted})").fetchall()]
            tables[table] = {"rows": int(count), "columns": columns}
        return {"database": os.path.basename(path), "tables": tables}
    finally:
        con.close()


def read_sqlite(path: str, table: str = None, query: str = None,
                limit: int = MAX_ROWS_DEFAULT) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        if query:
            sql = validate_readonly_query(query)
        elif table:
            if table not in sqlite_tables(path):
                raise ValueError(f"Table '{table}' does not exist.")
            quoted = '"' + table.replace('"', '""') + '"'
            sql = f"SELECT * FROM {quoted}"
        else:
            raise ValueError("Give a table name or a SELECT query.")
        return pd.read_sql_query(
            f"SELECT * FROM ({sql}) LIMIT {int(limit)}", con)
    finally:
        con.close()


def read_database_url(query: str, limit: int = MAX_ROWS_DEFAULT,
                      url: str = None) -> pd.DataFrame:
    """PostgreSQL/MySQL/etc. via SQLAlchemy (optional dependency).
    The URL — with credentials — comes from the environment only."""
    url = url or os.environ.get("DATAJAANCH_DATABASE_URL")
    if not url:
        raise RuntimeError(
            "Set DATAJAANCH_DATABASE_URL in the environment first "
            "(credentials are never entered in the UI).")
    try:
        from sqlalchemy import create_engine, text
    except ImportError as exc:
        raise RuntimeError(
            "SQLAlchemy is not installed: pip install sqlalchemy "
            "plus your database driver.") from exc
    sql = validate_readonly_query(query)
    engine = create_engine(url)
    with engine.connect() as con:
        return pd.read_sql_query(
            text(f"SELECT * FROM ({sql}) AS dq LIMIT :lim"), con,
            params={"lim": int(limit)})
