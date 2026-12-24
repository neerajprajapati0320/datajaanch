"""v4.2 important-addition tests."""
import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.analyzer import analyze
from engine.important import (
    batch_analyze,
    fairness_check,
    k_anonymity,
    make_certificate,
    row_diff,
    time_series_checks,
    verify_certificate,
)
from engine.unique import english_narrative


class TestImportant(unittest.TestCase):
    def test_advanced_only_report(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        report = english_narrative(analyze(df))
        self.assertIn("proportional", report)

    def test_row_diff(self):
        old = pd.DataFrame({"id": [1, 2, 3], "amt": [100, 200, 300]})
        new = pd.DataFrame({"id": [2, 3, 4], "amt": [200, 350, 400]})
        diff = row_diff(old, new, "id")
        self.assertEqual(diff["added"], ["4"])
        self.assertEqual(diff["removed"], ["1"])
        self.assertEqual(diff["changed_count"], 1)
        self.assertEqual(
            diff["changed"][0]["changes"]["amt"]["after"], "350")

    def test_time_series_gaps(self):
        df = pd.DataFrame({"date": pd.date_range(
            "2026-01-01", periods=10, freq="D").tolist()
            + [pd.Timestamp("2026-02-01")]})
        checks = time_series_checks(df, "date")
        self.assertTrue(checks["gap_starts"])

    def test_fairness_and_anonymity(self):
        fair = pd.DataFrame({
            "gender": ["M"] * 100 + ["F"] * 100,
            "approved": [1] * 80 + [0] * 20 + [1] * 40 + [0] * 60})
        result = fairness_check(fair, "gender", "approved")
        self.assertEqual(result["disparity_ratio"], 0.5)
        anon = pd.DataFrame({"age": [25, 25, 30],
                             "city": ["A", "A", "B"]})
        self.assertEqual(k_anonymity(anon, ["age", "city"])["k"], 1)

    def test_certificate_tamper_evident(self):
        result = analyze(pd.DataFrame({"a": [1, 2]}))
        cert = make_certificate(result, "fp")
        self.assertTrue(verify_certificate(cert))
        tampered = {**cert, "core_quality_score": 100}
        self.assertFalse(verify_certificate(tampered))
        signed = make_certificate(result, "fp", secret="s3cret")
        self.assertTrue(verify_certificate(signed, "s3cret"))
        self.assertFalse(verify_certificate(signed, "wrong"))

    def test_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({"a": [1, 2]}).to_csv(
                os.path.join(tmp, "a.csv"), index=False)
            report = batch_analyze(tmp, min_score=50)
            self.assertTrue(report["all_passed"])


if __name__ == "__main__":
    unittest.main()
