"""v1.1 regression + edge-case tests: privacy statement, session reset,
Excel row numbers, numeric constants, score separation, sequential
preview, empty columns, mixed date formats, per-column scores."""
import io
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app_state import file_fingerprint, reset_cleaning_state
from cleaning.fix_preview import preview_fix, preview_sequence, propose_fixes
from engine.analyzer import analyze
from reports.report_generator import excel_report, issues_dataframe
from sample_data.generate_sample import build_sample


def checks_found(result):
    return {i["check"] for i in result["issues"]}


class TestPrivacyAndSession(unittest.TestCase):
    def test_privacy_statement_is_accurate(self):
        app_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
        with open(app_path) as fh:
            app_text = fh.read()
        # Must admit the browser uploads to the Streamlit server and
        # explain localhost vs cloud — not claim "never transmitted".
        self.assertIn("uploads the file to the Streamlit server", app_text)
        self.assertIn("cloud", app_text.lower())
        self.assertNotIn("not sent anywhere", app_text)

    def test_new_upload_resets_cleaning_state(self):
        state = {"cleaned": "old", "audit": ["old"]}
        fp1 = file_fingerprint("a.csv", b"one")
        self.assertTrue(reset_cleaning_state(state, fp1))
        self.assertNotIn("cleaned", state)
        self.assertNotIn("audit", state)
        # Same file again: state survives (e.g. after applying fixes).
        state["cleaned"] = "new"
        self.assertFalse(reset_cleaning_state(state, fp1))
        self.assertEqual(state["cleaned"], "new")
        # Different file: reset again.
        fp2 = file_fingerprint("b.csv", b"two")
        self.assertTrue(reset_cleaning_state(state, fp2))
        self.assertNotIn("cleaned", state)


class TestReportsV11(unittest.TestCase):
    def test_excel_issues_have_row_numbers(self):
        result = analyze(build_sample())
        frame = issues_dataframe(result)
        self.assertIn("affected_spreadsheet_rows_sample", frame.columns)
        self.assertTrue(frame["affected_spreadsheet_rows_sample"].astype(str).str.len().gt(0).any())
        sheets = pd.read_excel(io.BytesIO(excel_report(result)), sheet_name=None)
        self.assertIn("affected_spreadsheet_rows_sample", sheets["Issues"].columns)
        self.assertIn("Column Scores", sheets)


class TestDetectionV11(unittest.TestCase):
    def test_numeric_constant_column(self):
        df = pd.DataFrame({"amount": [100, 100, 100, 100], "qty": [1, 2, 3, 4]})
        result = analyze(df)
        constants = [i for i in result["issues"] if i["check"] == "constant_column"]
        self.assertEqual([i["column"] for i in constants], ["amount"])

    def test_empty_column(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [None, None, None]})
        result = analyze(df)
        self.assertIn("empty_column", checks_found(result))

    def test_mixed_date_formats(self):
        df = pd.DataFrame({"order_date": ["2026-11-05", "2026-11-06",
                                          "07/11/2026", "2026-11-08"]})
        result = analyze(df)
        self.assertIn("mixed_date_format", checks_found(result))

    def test_single_date_format_is_fine(self):
        df = pd.DataFrame({"order_date": ["2026-11-05", "2026-11-06", "2026-11-07"]})
        self.assertNotIn("mixed_date_format", checks_found(analyze(df)))

    def test_per_column_scores(self):
        result = analyze(build_sample())
        scores = result["per_column_scores"]
        self.assertEqual(scores["quantity"]["score"], 100.0)
        self.assertLess(scores["email"]["score"], 100.0)
        self.assertLess(scores["order_id"]["score"], 100.0)  # duplicate keys


class TestScoreSeparation(unittest.TestCase):
    def test_genuine_outlier_does_not_lower_core_score(self):
        base = pd.DataFrame({"amount": list(range(100, 130)),
                             "city": ["Pune"] * 30})
        with_outlier = pd.concat(
            [base, pd.DataFrame({"amount": [999999], "city": ["Pune"]})],
            ignore_index=True)
        core_base = analyze(base)["scores"]["core_quality_score"]
        result = analyze(with_outlier)
        self.assertEqual(result["scores"]["core_quality_score"], core_base)
        self.assertLess(result["scores"]["anomaly_review_score"], 100.0)


class TestSequentialPreview(unittest.TestCase):
    def test_duplicate_preview_after_normalisation(self):
        # Rows differ only by city spelling: not duplicates on raw data,
        # duplicates after trim + normalise.
        df = pd.DataFrame({"city": ["Mumbai", "mumbai "], "amount": [100, 100]})
        fixes = propose_fixes(df, analyze(df)["issues"])
        dup_fix = {"id": "drop_exact_duplicates", "title": "x",
                   "description": "x", "column": None}
        self.assertEqual(preview_fix(df, dup_fix)["affected"], 0)
        all_fixes = fixes + [dup_fix]
        previews = preview_sequence(df, all_fixes, [f["id"] for f in all_fixes])
        self.assertEqual(previews["drop_exact_duplicates"]["affected"], 1)


class TestEdgeCases(unittest.TestCase):
    def test_all_numeric_no_text(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = analyze(df)
        self.assertIsNone(result["scores"]["categories"]["consistency"]["score"])
        self.assertIsNotNone(result["scores"]["core_quality_score"])

    def test_single_row(self):
        result = analyze(pd.DataFrame({"a": [1], "b": ["x"]}))
        self.assertIsNotNone(result["scores"]["core_quality_score"])

    def test_empty_dataframe(self):
        result = analyze(pd.DataFrame({"a": [], "b": []}))
        self.assertEqual(result["profile"]["rows"], 0)


if __name__ == "__main__":
    unittest.main()
