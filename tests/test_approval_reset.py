"""Pre-release review fixes: checkbox approval reset, privacy docstring
consistency, spreadsheet row-number convention, honest README labelling."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app_state import file_fingerprint, fix_checkbox_key, reset_cleaning_state
from engine.analyzer import analyze
from reports.report_generator import issues_dataframe, spreadsheet_rows

ROOT = os.path.join(os.path.dirname(__file__), "..")


class TestCheckboxApprovalReset(unittest.TestCase):
    def test_approval_does_not_carry_to_new_file(self):
        fp_a = file_fingerprint("a.csv", b"file-a")
        fp_b = file_fingerprint("b.csv", b"file-b")
        key_a = fix_checkbox_key(fp_a, "drop_exact_duplicates")
        key_b = fix_checkbox_key(fp_b, "drop_exact_duplicates")
        self.assertNotEqual(key_a, key_b)

        state = {"file_fingerprint": fp_a, key_a: True,
                 "fix_checkbox_keys": [key_a],
                 "cleaned": "old", "audit": ["old"]}
        self.assertTrue(reset_cleaning_state(state, fp_b))
        self.assertNotIn(key_a, state)          # old approval cleared
        self.assertNotIn(key_b, state)          # new file starts unchecked
        self.assertNotIn("cleaned", state)
        self.assertNotIn("audit", state)

    def test_same_file_keeps_approval(self):
        fp = file_fingerprint("a.csv", b"file-a")
        key = fix_checkbox_key(fp, "drop_exact_duplicates")
        state = {"file_fingerprint": fp, key: True, "fix_checkbox_keys": [key]}
        self.assertFalse(reset_cleaning_state(state, fp))
        self.assertTrue(state[key])


class TestPrivacyConsistency(unittest.TestCase):
    def test_no_broad_transmission_claims(self):
        for rel in ("engine/analyzer.py", "reports/report_generator.py"):
            with open(os.path.join(ROOT, rel)) as fh:
                text = fh.read()
            self.assertNotIn("nothing is transmitted", text.lower(), rel)
            self.assertNotIn("never stored or transmitted", text.lower(), rel)
            self.assertIn("Streamlit server", text, rel)


class TestSpreadsheetRows(unittest.TestCase):
    def test_header_offset(self):
        # Header = row 1, first data row = row 2.
        self.assertEqual(spreadsheet_rows([0, 1, 9]), "2, 3, 11")

    def test_excel_column_uses_spreadsheet_rows(self):
        df = pd.DataFrame({"email": ["bad", "ok@example.com"]})
        frame = issues_dataframe(analyze(df))
        bad_email = frame[frame["check"] == "invalid_email"].iloc[0]
        self.assertEqual(bad_email["affected_spreadsheet_rows_sample"], "2")


class TestHonestLabelling(unittest.TestCase):
    def test_readme_does_not_claim_production_ready(self):
        with open(os.path.join(ROOT, "README.md")) as fh:
            readme = fh.read().lower()
        self.assertNotIn("production-ready mvp", readme)
        self.assertIn("known limitations", readme)


if __name__ == "__main__":
    unittest.main()
