"""Fail-closed quality gates: a failed check must never look like
success (CLI exit codes, contract verdict, API gate)."""
import os
import sqlite3
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cli
from engine.unique import validate_contract

SAMPLE = os.path.join(os.path.dirname(__file__), "..",
                      "sample_data", "sales_sample.csv")


class TestQualityGate(unittest.TestCase):
    def test_pandas_gate_fails_below_min_score(self):
        self.assertEqual(cli.main([SAMPLE, "--min-score", "99"]), 1)
        self.assertEqual(cli.main([SAMPLE, "--min-score", "80"]), 0)

    def test_profiling_engines_fail_closed_on_gate(self):
        for engine in ("duckdb", "chunked"):
            self.assertEqual(
                cli.main([SAMPLE, "--engine", engine,
                          "--min-score", "99"]), 2, engine)
            self.assertEqual(
                cli.main([SAMPLE, "--engine", engine,
                          "--alert-below", "99"]), 2, engine)

    def test_sqlite_gate_is_evaluated(self):
        with tempfile.TemporaryDirectory() as folder:
            db = os.path.join(folder, "t.db")
            con = sqlite3.connect(db)
            con.execute("create table t (email text)")
            con.executemany("insert into t values (?)",
                            [("bad",)] * 10)
            con.commit()
            con.close()
            self.assertEqual(
                cli.main([db, "--sqlite-table", "t",
                          "--min-score", "99"]), 1)
            self.assertEqual(
                cli.main([db, "--sqlite-table", "t",
                          "--min-score", "10"]), 0)
            # Missing table selection is a clean error, not success.
            self.assertEqual(cli.main([db, "--min-score", "99"]), 2)

    def test_empty_contract_never_passes(self):
        df = pd.DataFrame({"a": [1, 2]})
        self.assertFalse(validate_contract(df, {"columns": {}})["passed"])
        self.assertFalse(validate_contract(df, {})["passed"])
        self.assertFalse(validate_contract(df, None)["passed"])

    def test_empty_dataset_never_passes_contract(self):
        verdict = validate_contract(
            pd.DataFrame({"a": []}),
            {"columns": {"a": {"max_missing_rate": 0.0}}})
        self.assertFalse(verdict["passed"])

    def test_batch_empty_folder_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(cli.main(["--batch", folder]), 1)


if __name__ == "__main__":
    unittest.main()
