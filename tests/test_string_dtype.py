"""v1.2.2 (Neeraj's improvement): pandas string-dtype compatibility.
Pandas 3 reads text columns as `str` dtype, not object — every text check
must work on object, string and categorical columns alike."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import apply_fixes, propose_fixes
from engine.analyzer import analyze
from engine.common import is_text_series


class TestStringDtype(unittest.TestCase):
    def test_is_text_series_all_dtypes(self):
        self.assertTrue(is_text_series(pd.Series(["a"], dtype="object")))
        self.assertTrue(is_text_series(pd.Series(["a"], dtype="string")))
        self.assertTrue(is_text_series(pd.Series(["a"], dtype="category")))
        self.assertFalse(is_text_series(pd.Series([1], dtype="int64")))
        self.assertFalse(is_text_series(pd.Series([True])))

    def test_string_dtype_end_to_end(self):
        df = pd.DataFrame({
            "city": pd.Series(["Mumbai", "mumbai ", "Delhi", "Delhi"], dtype="string"),
            "email": pd.Series(["bad", "ok@example.com", "x@y.com", "x@y.com"],
                               dtype="string"),
            "amount": pd.Series(["100", "200", "300", "300"], dtype="string"),
        })
        result = analyze(df)
        found = {i["check"] for i in result["issues"]}
        # These two were silently missed before v1.2.2 on string dtype.
        self.assertIn("inconsistent_category", found)
        self.assertIn("numeric_as_text", found)
        fixes = propose_fixes(df, result["issues"])
        fix_ids = [f["id"] for f in fixes if not f["id"].startswith("mask_pii")]
        cleaned, audit = apply_fixes(df, fixes, fix_ids)
        self.assertEqual(cleaned["city"].tolist(), ["Mumbai", "Mumbai", "Delhi"])
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned["amount"]))
        self.assertTrue(audit)


if __name__ == "__main__":
    unittest.main()
