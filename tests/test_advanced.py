"""v4.0 advanced feature tests."""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import propose_fixes
from engine.advanced import best_plan, english_answer, gstin_valid, india_checks, join_doctor, ml_readiness, record_run
from engine.analyzer import analyze


class TestAdvanced(unittest.TestCase):
    def test_ml_readiness_catches_leakage_and_imbalance(self):
        rng = np.random.default_rng(1)
        n = 500
        y = np.array([0] * 480 + [1] * 20)
        df = pd.DataFrame({
            "age": rng.integers(20, 60, n),
            "approved_amount": y * 1000 + rng.normal(0, 1, n),
            "target": y})
        df = pd.concat([df, df.head(20)], ignore_index=True)
        readiness = ml_readiness(df, "target")
        checks = {f["check"] for f in readiness["findings"]}
        self.assertIn("target_leakage", checks)
        self.assertIn("class_imbalance", checks)
        self.assertIn("train_test_contamination", checks)
        self.assertLess(readiness["ml_readiness_score"], 65)

    def test_join_doctor_explosion(self):
        left = pd.DataFrame({"customer_id": [1, 1, 2, 3, 9]})
        right = pd.DataFrame({"customer_id": [1, 1, 2, 4]})
        report = join_doctor(left, right, "customer_id")
        self.assertEqual(report["many_to_many_keys"], 1)
        self.assertEqual(report["orphan_left_keys"], 2)
        self.assertIn("danger", report["verdict"])

    def test_english_qa(self):
        df = pd.DataFrame({"order_id": [1, 1, 2],
                           "city": ["Mumbai", "mumbai", "Delhi"]})
        result = analyze(df)
        self.assertIn("score", english_answer("what is the score", df, result))
        self.assertIn("duplicate",
                      english_answer("how many duplicates", df, result))
        self.assertIn("did not understand",
                      english_answer("what is the weather", df, result))

    def test_best_plan(self):
        df = pd.DataFrame({
            "order_id": [1, 2, 3, 3],
            "city": ["Mumbai", "mumbai ", "Delhi", "Delhi"],
            "amount": [100, 200, 300, 300]})
        result = analyze(df)
        fixes = propose_fixes(df, result["issues"])
        plan = best_plan(df, fixes, result)
        self.assertGreaterEqual(plan["gain"], 0)
        self.assertGreaterEqual(plan["score_after"], plan["score_now"])

    def test_history_trend(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = analyze(df)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "hist.db")
            first = record_run(result, "fp1", db_path=db)
            second = record_run(result, "fp1", db_path=db)
        self.assertIsNone(first["score_change_vs_last"])
        self.assertEqual(second["score_change_vs_last"], 0.0)
        self.assertEqual(len(second["history"]), 2)

    def test_india_checks(self):
        self.assertTrue(gstin_valid("27AAPFU0939F1ZV"))
        self.assertFalse(gstin_valid("27AAPFU0939F1ZX"))
        df = pd.DataFrame({
            "gstin": ["27AAPFU0939F1ZV", "bad"],
            "pincode": ["400001", "110001"],
            "state": ["Maharashtra", "Maharashtra"]})
        checks = {f["check"] for f in india_checks(df)}
        self.assertIn("invalid_gstin", checks)
        self.assertIn("pin_state_mismatch", checks)


if __name__ == "__main__":
    unittest.main()
