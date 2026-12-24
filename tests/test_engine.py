"""Tests with synthetic datasets whose errors are known in advance.
Run: python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import apply_fixes, preview_fix, propose_fixes
from engine.analyzer import analyze
from engine.quality_score import category_score, compute_scores
from reports.report_generator import excel_report, html_report, pdf_report
from sample_data.generate_sample import build_sample


def checks_found(result):
    return {i["check"] for i in result["issues"]}


class TestDetection(unittest.TestCase):
    def test_missing_and_placeholders(self):
        df = pd.DataFrame({"a": [1, None, 3, 4], "b": ["x", "N/A", "y", "?"]})
        result = analyze(df)
        # row-based: rows 1 and 3 contain missing/placeholder values
        self.assertEqual(result["metrics"]["completeness"]["affected"], 2)
        self.assertIn("missing_values", checks_found(result))

    def test_duplicates_exact_and_key(self):
        df = pd.DataFrame({"order_id": [1, 2, 2, 3], "amount": [10, 20, 20, 30]})
        result = analyze(df)
        self.assertIn("duplicate_rows", checks_found(result))
        self.assertIn("duplicate_key", checks_found(result))
        self.assertEqual(result["metrics"]["uniqueness"]["affected"], 1)

    def test_invalid_email_and_negative_amount(self):
        df = pd.DataFrame({
            "email": ["ok@example.com", "not-an-email", "also@bad"],
            "amount": [100, -50, 200],
        })
        result = analyze(df)
        self.assertIn("invalid_email", checks_found(result))
        self.assertIn("invalid_value", checks_found(result))
        # row-based: rows 1 and 2 contain invalid values
        self.assertEqual(result["metrics"]["validity"]["affected"], 2)

    def test_inconsistent_categories(self):
        df = pd.DataFrame({"city": ["Mumbai", "Mumbai", "mumbai ", "Delhi"]})
        result = analyze(df)
        self.assertIn("inconsistent_category", checks_found(result))
        self.assertEqual(result["metrics"]["consistency"]["affected"], 1)

    def test_outlier_flagged_for_review_never_error(self):
        df = pd.DataFrame({"amount": [100] * 20 + [100000]})
        result = analyze(df)
        outliers = [i for i in result["issues"] if i["check"] == "outlier"]
        self.assertTrue(outliers)
        self.assertEqual(outliers[0]["severity"], "review")
        self.assertIn("genuine", outliers[0]["message"])


class TestScoring(unittest.TestCase):
    def test_category_score_formula(self):
        self.assertEqual(category_score(0, 100), 100.0)
        self.assertEqual(category_score(25, 100), 75.0)
        self.assertIsNone(category_score(0, 0))  # not applicable, never zero

    def test_weight_redistribution(self):
        # Consistency has nothing applicable -> its 15 weight redistributes.
        metrics = {
            "completeness": {"affected": 0, "applicable": 100},   # 100
            "uniqueness": {"affected": 0, "applicable": 100},     # 100
            "validity": {"affected": 50, "applicable": 100},      # 50
            "consistency": {"affected": 0, "applicable": 0},      # N/A
            "outlier": {"affected": 0, "applicable": 100},        # 100
        }
        scores = compute_scores(metrics)
        # Core score excludes outliers entirely (separate anomaly score),
        # and consistency (N/A) weight redistributes over the core.
        expected = (25 * 100 + 20 * 100 + 25 * 50) / 70
        self.assertAlmostEqual(scores["overall"], round(expected, 2))
        self.assertIsNone(scores["categories"]["consistency"]["score"])
        total_effective = sum(c["effective_weight"] for c in scores["categories"].values())
        self.assertAlmostEqual(total_effective, 100.0, places=1)


class TestFixesAndAudit(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "city": ["Mumbai", "mumbai ", "Delhi", "Delhi"],
            "amount": ["100", "200", "300", "300"],
        })
        # make rows 2 and 3 exact duplicates after cleaning spellings
        self.result = analyze(self.df)
        self.fixes = propose_fixes(self.df, self.result["issues"])

    def test_unapproved_fix_changes_nothing(self):
        cleaned, audit = apply_fixes(self.df, self.fixes, approved_ids=[])
        pd.testing.assert_frame_equal(cleaned, self.df)
        self.assertEqual(audit, [])

    def test_approved_fix_writes_audit_trail(self):
        fix_ids = [f["id"] for f in self.fixes if f["id"].startswith("normalize_category")]
        self.assertTrue(fix_ids)
        cleaned, audit = apply_fixes(self.df, self.fixes, approved_ids=fix_ids)
        self.assertEqual(cleaned.loc[1, "city"], "Mumbai")
        self.assertEqual(len(audit), 1)
        entry = audit[0]
        self.assertEqual(entry["original_value"], "mumbai ")
        self.assertEqual(entry["updated_value"], "Mumbai")
        self.assertTrue(entry["reason"])
        self.assertTrue(entry["approved"])
        self.assertTrue(entry["timestamp"])

    def test_preview_does_not_mutate(self):
        before = self.df.copy()
        for fix in self.fixes:
            preview_fix(self.df, fix)
        pd.testing.assert_frame_equal(self.df, before)

    def test_no_auto_fix_for_outliers_or_missing(self):
        df = pd.DataFrame({"amount": [100] * 20 + [100000], "name": [None] + ["x"] * 20})
        fixes = propose_fixes(df, analyze(df)["issues"])
        # No fix may delete outliers or drop rows for missing values.
        # (Turning placeholders into proper missing values is allowed.)
        self.assertFalse(any("outlier" in f["id"] for f in fixes))
        self.assertFalse(any(f["id"].startswith("drop") and "duplicate" not in f["id"]
                             for f in fixes))


class TestSampleAndReports(unittest.TestCase):
    def test_sample_dataset_known_errors(self):
        result = analyze(build_sample())
        found = checks_found(result)
        for expected in ("missing_values", "duplicate_rows", "duplicate_key",
                         "invalid_email", "invalid_value", "inconsistent_category",
                         "future_date", "invalid_date", "constant_column"):
            self.assertIn(expected, found, f"missing check: {expected}")
        self.assertIsNotNone(result["scores"]["overall"])
        self.assertLess(result["scores"]["overall"], 100)

    def test_every_issue_has_explanation(self):
        for issue in analyze(build_sample())["issues"]:
            self.assertTrue(issue["cause"], issue)
            self.assertTrue(issue["impact"], issue)
            self.assertTrue(issue["fix"], issue)

    def test_reports_generate(self):
        result = analyze(build_sample())
        self.assertIn("Data Quality Report", html_report(result, "sales_sample.csv"))
        self.assertTrue(excel_report(result).startswith(b"PK"))  # xlsx is a zip
        self.assertTrue(pdf_report(result).startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
