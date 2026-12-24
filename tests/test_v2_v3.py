"""v2.0 Scalability + v3.0 AI-layer tests."""
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.analyzer import analyze
from engine.chunked import analyze_csv_chunks
from engine.drift import column_relationships, compare_drift
from engine.duckdb_engine import available as duckdb_available
from engine.duckdb_engine import profile_large_file
from engine.io import read_dataset
from engine.sql_source import profile_sqlite, read_sqlite, validate_readonly_query
from explanations.ai_assist import (
    explain_anomaly_row,
    llm_narrative,
    narrative_report,
    privacy_safe_summary,
    recommend_fixes,
    root_cause_suggestions,
)


def sample_df(rows=200):
    rng = np.random.default_rng(5)
    return pd.DataFrame({
        "order_id": range(rows),
        "city": rng.choice(["Mumbai", "Delhi"], rows),
        "amount": rng.normal(1000, 100, rows),
        "email": [f"user{i}@example.com" for i in range(rows)],
    })


def _pyarrow_importable():
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


class TestDuckDB(unittest.TestCase):
    @unittest.skipUnless(duckdb_available(), "duckdb not installed")
    def test_profile_csv_and_parquet(self):
        df = sample_df(1000)
        df.loc[0, "amount"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "big.csv")
            parquet_path = os.path.join(tmp, "big.parquet")
            df.to_csv(csv_path, index=False)
            df.to_parquet(parquet_path, index=False)
            for path in (csv_path, parquet_path):
                profile = profile_large_file(path, key_columns=["order_id"])
                self.assertEqual(profile["rows"], 1000)
                self.assertEqual(profile["duplicate_key_groups"], 0)
                amount = [c for c in profile["column_profiles"]
                          if c["name"] == "amount"][0]
                self.assertEqual(amount["missing"], 1)

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("pyarrow")
        and _pyarrow_importable(),
        "pyarrow not installed or incompatible with numpy")
    def test_parquet_upload_reading(self):
        buffer = io.BytesIO()
        sample_df(10).to_parquet(buffer, index=False)
        df = read_dataset("x.parquet", buffer.getvalue())
        self.assertEqual(len(df), 10)
        self.assertIn("order_id", df.columns)


class TestSQLSource(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "shop.db")
        con = sqlite3.connect(self.path)
        sample_df(100).to_sql("orders", con, index=False)
        con.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_profile_and_read(self):
        profile = profile_sqlite(self.path)
        self.assertEqual(profile["tables"]["orders"]["rows"], 100)
        self.assertEqual(len(read_sqlite(self.path, table="orders")), 100)
        self.assertEqual(len(read_sqlite(
            self.path, query="SELECT * FROM orders WHERE amount > 1000")),
            len(read_sqlite(self.path, table="orders").query(
                "amount > 1000")))

    def test_write_queries_blocked(self):
        for query in ("DELETE FROM orders", "SELECT 1; DROP TABLE orders",
                      "UPDATE orders SET amount=0", "PRAGMA user_version"):
            with self.assertRaises(ValueError):
                validate_readonly_query(query)


class TestChunked(unittest.TestCase):
    def test_chunked_matches_definitions(self):
        df = sample_df(500)
        df.loc[:9, "email"] = "not-an-email"
        df.loc[:4, "amount"] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.csv")
            df.to_csv(path, index=False)
            result = analyze_csv_chunks(path, key_columns=["city"],
                                        chunk_size=64)
        self.assertEqual(result["rows"], 500)
        self.assertEqual(result["missing_by_column"]["amount"], 5)
        self.assertEqual(result["invalid_by_column"]["email"], 10)
        self.assertGreater(result["duplicate_key_rows"], 0)


class TestAILayer(unittest.TestCase):
    def test_privacy_safe_summary_has_no_raw_values(self):
        result = analyze(sample_df())
        summary = str(privacy_safe_summary(result))
        self.assertNotIn("user0@example.com", summary)
        self.assertNotIn("@example.com", summary)

    def test_narrative_and_recommendations(self):
        df = sample_df()
        result = analyze(df)
        narrative = narrative_report(result)
        self.assertIn("core data quality", narrative)
        ranked = recommend_fixes(
            [{"id": "trim_whitespace::city", "title": "Trim"},
             {"id": "numeric_text_to_number::amount", "title": "Convert"}],
            {"trim_whitespace::city": {"affected": 50},
             "numeric_text_to_number::amount": {"affected": 50}})
        self.assertEqual(ranked[0]["fix_id"], "trim_whitespace::city")

    def test_root_cause_concentration(self):
        df = pd.DataFrame({
            "source": ["web"] * 100 + ["store"] * 100,
            "phone": [None] * 90 + ["9876543210"] * 110})
        suggestions = root_cause_suggestions(df, analyze(df))
        self.assertTrue(any("concentrated" in s["hypothesis"]
                            for s in suggestions))

    def test_anomaly_explanation(self):
        df = sample_df()
        df.loc[0, "amount"] = 100000
        explanation = explain_anomaly_row(df, 0)
        self.assertEqual(explanation["contributions"][0]["column"],
                         "amount")

    def test_llm_requires_opt_in(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                llm_narrative(analyze(sample_df()))


class TestDriftRelationships(unittest.TestCase):
    def test_drift_detected(self):
        reference = sample_df(500)
        current = sample_df(500)
        current["amount"] = current["amount"] + 500
        drift = compare_drift(reference, current)
        self.assertIn("amount", drift["drifted_columns"])

    def test_relationships(self):
        df = pd.DataFrame({
            "price": range(100),
            "total": [p * 2 for p in range(100)],
            "city": ["Mumbai"] * 50 + ["Delhi"] * 50,
            "state": ["MH"] * 50 + ["DL"] * 50})
        rel = column_relationships(df)
        self.assertTrue(rel["correlations"])
        self.assertTrue(any(
            d["determines"] == "city" and d["determined"] == "state"
            for d in rel["functional_dependencies"]))


if __name__ == "__main__":
    unittest.main()
