"""v4.4 polish: evidence insights + before/after comparison."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import apply_fixes, propose_fixes
from cleaning.session import compare_datasets
from engine.analyzer import analyze
from explanations.ai_assist import evidence_insights


class TestPolish(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "city": ["Mumbai", "mumbai ", "Delhi", "Delhi"],
            "email": ["a@x.com", "bad", "c@x.com", "c@x.com"],
            "amount": [100, 200, 300, 300],
        })

    def test_every_insight_has_evidence(self):
        result = analyze(self.df)
        insights = evidence_insights(self.df, result)
        self.assertTrue(insights)
        for insight in insights:
            self.assertTrue(insight["evidence"])
            self.assertTrue(insight["method"])
            self.assertIn(insight["confidence"],
                          ("high", "medium", "low"))

    def test_clean_data_insight_is_evidence_based(self):
        clean = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        insights = evidence_insights(clean, analyze(clean))
        self.assertIn("100", insights[0]["evidence"])

    def test_before_after_comparison(self):
        before = analyze(self.df)
        fixes = propose_fixes(self.df, before["issues"])
        approved = [f["id"] for f in fixes
                    if not f["id"].startswith("mask_pii")]
        cleaned, audit = apply_fixes(self.df, fixes, approved)
        after = analyze(cleaned)
        impact = compare_datasets(self.df, cleaned, before, after,
                                  audit_trail=audit)
        self.assertIn("categories", impact)
        self.assertEqual(len(impact["categories"]), 5)
        self.assertLessEqual(impact["issues_after"],
                             impact["issues_before"])
        self.assertTrue(impact["changed_cell_samples"])
        sample = impact["changed_cell_samples"][0]
        self.assertIn("before", sample)
        self.assertIn("after", sample)
        self.assertGreaterEqual(impact["core_score_after"],
                                impact["core_score_before"])


if __name__ == "__main__":
    unittest.main()
