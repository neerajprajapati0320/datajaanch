"""v4.3 reliability: real-world messy data must not silently pass."""
import io
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import apply_fixes, preview_fix, propose_fixes
from engine.analyzer import analyze
from engine.io import read_dataset


def checks_of(data, name="x.csv"):
    df = read_dataset(name, data)
    result = analyze(df)
    return df, result, {i["check"] for i in result["issues"]}


class TestMessyData(unittest.TestCase):
    def test_json_jsonl_tsv_and_nested(self):
        df, _r, _c = checks_of(
            b'[{"id":1,"addr":{"city":"Mumbai"}},'
            b'{"id":2,"addr":{"city":"Delhi"}}]', "x.json")
        self.assertIn("addr.city", df.columns)
        df, _r, _c = checks_of(b'{"id":1}\n{"id":2}\n', "x.jsonl")
        self.assertEqual(len(df), 2)
        df, _r, _c = checks_of(b"id\tamt\n1\t100\n", "x.tsv")
        self.assertEqual(list(df.columns), ["id", "amt"])

    def test_silent_traps_now_flagged(self):
        _df, _r, checks = checks_of(
            b"id,id,amt\n1,2,100\n3,4,200\n")
        self.assertIn("bad_header", checks)
        _df, _r, checks = checks_of(
            "id,city\n1,Mum\u200bbai\n2,Mumbai\n3,Delhi\n".encode())
        self.assertIn("hidden_characters", checks)
        _df, result, checks = checks_of(
            b"id,amt\n1,100\n2,abc\n3,200\n4,300\n")
        self.assertIn("mixed_types", checks)
        self.assertLess(result["scores"]["core_quality_score"], 100)
        _df, _r, checks = checks_of(
            b"id,amt\n1,inf\n2,100\n3,-inf\n4,200\n")
        self.assertIn("infinite_values", checks)
        _df, _r, checks = checks_of(
            b"id,active\n1,yes\n2,TRUE\n3,0\n4,No\n")
        self.assertIn("boolean_variants", checks)

    def test_clean_data_still_scores_100(self):
        _df, result, checks = checks_of(
            b"id,amt,city\n1,100,Mumbai\n2,200,Delhi\n3,300,Pune\n")
        self.assertEqual(result["scores"]["core_quality_score"], 100.0)
        self.assertEqual(checks, set())

    def test_new_fixes_work_and_are_idempotent(self):
        df, result, _c = checks_of(
            "id,city,active\n1,Mum\u200bbai,yes\n2,Delhi,TRUE\n"
            "3,Pune,0\n4,Goa,No\n".encode())
        fixes = propose_fixes(df, result["issues"])
        ids = [f["id"] for f in fixes]
        self.assertTrue(any(i.startswith("clean_hidden") for i in ids))
        self.assertTrue(any(i.startswith("normalize_boolean")
                            for i in ids))
        cleaned, audit = apply_fixes(df, fixes, ids)
        self.assertNotIn("\u200b", "".join(cleaned["city"].astype(str)))
        self.assertTrue(set(cleaned["active"]) <= {"true", "false"})
        # Idempotent: applying again changes nothing.
        again, audit2 = apply_fixes(cleaned, fixes, ids)
        self.assertEqual(len(audit2), 0)
        pd.testing.assert_frame_equal(
            cleaned.reset_index(drop=True),
            again.reset_index(drop=True))
        # Preview count equals applied count for each fix.
        for fix in fixes:
            preview = preview_fix(df, fix)
            _out, applied = apply_fixes(df, fixes, [fix["id"]])
            self.assertEqual(preview["affected"], len(applied),
                             fix["id"])

    def test_property_fuzz_never_crashes(self):
        rng = np.random.default_rng(0)
        pool = [None, "", 1, 2.5, "abc", "2026-01-01", np.inf, np.nan,
                True, "N/A", -5, 10 ** 15, "x@y.com", "9876543210",
                "yes", "Mum\u200bbai"]
        for _trial in range(200):
            n = int(rng.integers(0, 60))
            cols = int(rng.integers(1, 8))
            df = pd.DataFrame({
                f"c{j}": [pool[i] for i in rng.integers(0, len(pool), n)]
                for j in range(cols)})
            result = analyze(df)
            score = result["scores"]["core_quality_score"]
            if score is not None:
                self.assertGreaterEqual(score, 0)
                self.assertLessEqual(score, 100)
            for issue in result["issues"]:
                self.assertLessEqual(issue["count"],
                                     max(issue["total"], len(df)))
                self.assertTrue(issue["cause"])
                self.assertTrue(issue["impact"])

    def test_roundtrip_export_reimport(self):
        df, result, _c = checks_of(
            b"id,city,amt\n1,Mumbai ,100\n2,mumbai,200\n3,Delhi,300\n")
        fixes = propose_fixes(df, result["issues"])
        cleaned, _audit = apply_fixes(
            df, fixes, [f["id"] for f in fixes])
        buffer = io.StringIO()
        cleaned.to_csv(buffer, index=False)
        reimported = read_dataset(
            "cleaned.csv", buffer.getvalue().encode())
        new_score = analyze(reimported)["scores"]["core_quality_score"]
        self.assertGreaterEqual(
            new_score, result["scores"]["core_quality_score"])


if __name__ == "__main__":
    unittest.main()
