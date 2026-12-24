"""v1.2.1 regression tests: legacy .xls, numeric PII, string/categorical
sanitising, reproducible history + replay, empty/repeated cleaning,
fuzzy comparison budget."""
import io
import json
import os
import sys
import unittest
import zipfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app_state import validate_upload
from cleaning.fix_preview import apply_fixes, propose_fixes
from cleaning.session import CleaningSession, dataset_sha256, replay_history
from engine.analyzer import analyze
from engine.duplicates import find_fuzzy_pairs
from reports.report_generator import sanitize_for_export
from version import APP_VERSION


def _real_xlsx_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
    return buffer.getvalue()

class TestBugFixes(unittest.TestCase):
    def test_legacy_xls_ole_signature_accepted(self):
        ole = bytes.fromhex("D0CF11E0A1B11AE1") + b"rest"
        self.assertIsNone(validate_upload("old.xls", ole))
        self.assertIsNotNone(validate_upload("old.xls", b"PKrest"))
        self.assertIsNone(validate_upload("new.xlsx", _real_xlsx_bytes()))
        self.assertIsNotNone(validate_upload("new.xlsx", ole))

    def test_numeric_aadhaar_detected(self):
        df = pd.DataFrame({"aadhaar_no": [234567890124, 345678901238],
                           "amount": [100, 200]})
        pii = [i for i in analyze(df)["issues"] if i["check"] == "pii_detected"]
        self.assertEqual([i["column"] for i in pii], ["aadhaar_no"])

    def test_numeric_pii_masking(self):
        df = pd.DataFrame({"aadhaar_no": [234567890124, 345678901238]})
        fixes = propose_fixes(df, analyze(df)["issues"])
        mask_ids = [f["id"] for f in fixes if f["id"].startswith("mask_pii")]
        cleaned, audit = apply_fixes(df, fixes, mask_ids)
        self.assertTrue(cleaned["aadhaar_no"].astype(str).str.contains(r"\*").all())
        self.assertNotIn("234567890124", str(audit))

    def test_sanitizer_string_and_categorical(self):
        for dtype in ("object", "string", "category"):
            df = pd.DataFrame({"x": pd.Series(["=1+1", "safe"], dtype=dtype)})
            out = sanitize_for_export(df)
            self.assertEqual(out["x"].tolist(), ["'=1+1", "safe"], dtype)


class TestReproducibleHistory(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"city": ["Mumbai", "mumbai ", "Delhi", "Delhi"],
                                "amount": [1, 1, 2, 2]})
        self.config = {"phone_country": "IN",
                       "placeholders": {"*": ["UNKNOWN"]}}

    def test_history_document_complete(self):
        session = CleaningSession(self.df, config=self.config)
        fixes = propose_fixes(self.df, analyze(self.df, config=self.config)["issues"])
        session.apply(fixes, [f["id"] for f in fixes],
                      placeholders=self.config["placeholders"])
        doc = json.loads(session.history_json())
        self.assertEqual(doc["app_version"], APP_VERSION)
        self.assertEqual(doc["original_sha256"], dataset_sha256(self.df))
        self.assertEqual(doc["config"], self.config)
        self.assertEqual(doc["operations"][0]["sequence"], 1)
        self.assertTrue(doc["operations"][0]["timestamp"])
        self.assertTrue(doc["final_sha256"])

    def test_replay_reproduces_and_verifies(self):
        session = CleaningSession(self.df, config=self.config)
        fixes = propose_fixes(self.df, analyze(self.df, config=self.config)["issues"])
        session.apply(fixes, [f["id"] for f in fixes],
                      placeholders=self.config["placeholders"])
        replay = replay_history(self.df, session.history_json())
        self.assertTrue(replay["fingerprint_match"])
        self.assertTrue(replay["final_match"])
        pd.testing.assert_frame_equal(
            replay["cleaned"].reset_index(drop=True),
            session.current.reset_index(drop=True))

    def test_replay_rejects_wrong_dataset(self):
        session = CleaningSession(self.df, config=self.config)
        other = pd.DataFrame({"city": ["Pune"], "amount": [9]})
        with self.assertRaises(ValueError):
            replay_history(other, session.history_json())

    def test_empty_and_repeated_operations(self):
        session = CleaningSession(self.df, config=self.config)
        fixes = propose_fixes(self.df, analyze(self.df, config=self.config)["issues"])
        entries = session.apply(fixes, [])  # empty approval
        self.assertEqual(entries, [])
        self.assertEqual(session.history[-1]["changes"], 0)
        session.apply(fixes, [f["id"] for f in fixes])
        first_changes = session.history[-1]["changes"]
        self.assertGreater(first_changes, 0)
        # Repeating the same operation: nothing left to change.
        fixes2 = propose_fixes(session.current,
                               analyze(session.current, config=self.config)["issues"])
        entries2 = session.apply(fixes2, [f["id"] for f in fixes2])
        self.assertEqual(entries2, [])
        self.assertTrue(session.undo())


class TestFuzzyBudget(unittest.TestCase):
    def test_budget_caps_comparisons(self):
        values = [f"Name{i}" for i in range(5000)] + ["Mumbai", "Mumbia"]
        pairs = find_fuzzy_pairs(values, max_comparisons=100)
        self.assertIsInstance(pairs, list)  # returns, does not hang

    def test_high_cardinality_still_finds_typo(self):
        values = [f"City{i}" for i in range(20000)] + ["Mumbai", "Mumbia"]
        pairs = find_fuzzy_pairs(values)
        self.assertIn(("Mumbai", "Mumbia"), pairs)


if __name__ == "__main__":
    unittest.main()
