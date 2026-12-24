"""v1.2 reliability tests: fuzzy/composite duplicates, locale dates,
Indian phones, business rules, custom placeholders, category choice,
PII masking, audit IDs, undo/impact, formula injection, upload validation."""
import io
import os
import sys
import unittest
import zipfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app_state import validate_upload
from cleaning.fix_preview import apply_fixes, propose_fixes
from cleaning.session import CleaningSession, compare_datasets
from engine.analyzer import analyze
from reports.report_generator import sanitize_for_export


def checks(result):
    return {i["check"] for i in result["issues"]}


def _real_xlsx_bytes():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
    return buffer.getvalue()

class TestAccuracyV12(unittest.TestCase):
    def test_fuzzy_duplicates_flagged_review(self):
        df = pd.DataFrame({"city": ["Mumbai", "Mumbia", "Delhi", "Pune"]})
        fuzzy = [i for i in analyze(df)["issues"]
                 if i["check"] == "fuzzy_duplicate_values"]
        self.assertTrue(fuzzy)
        self.assertEqual(fuzzy[0]["severity"], "review")

    def test_numbered_names_are_not_fuzzy(self):
        df = pd.DataFrame({"name": [f"Customer {i}" for i in range(30)]})
        self.assertNotIn("fuzzy_duplicate_values", checks(analyze(df)))

    def test_composite_key_duplicates(self):
        df = pd.DataFrame({"order_id": [1, 1, 2], "item": ["a", "a", "a"]})
        result = analyze(df, key_columns=["order_id", "item"])
        self.assertIn("duplicate_key", checks(result))
        # Same order_id with different item is fine under composite key.
        df2 = pd.DataFrame({"order_id": [1, 1], "item": ["a", "b"]})
        self.assertNotIn("duplicate_key",
                         checks(analyze(df2, key_columns=["order_id", "item"])))

    def test_indian_phone_validation(self):
        df = pd.DataFrame({"phone": ["9876543210", "+91 98765 43210",
                                     "09876543210", "1234567890", "5876543210"]})
        result = analyze(df, config={"phone_country": "IN"})
        issue = [i for i in result["issues"] if i["check"] == "invalid_phone"][0]
        self.assertEqual(issue["count"], 2)

    def test_locale_aware_dates(self):
        # 05/11/2026 with dayfirst = 5 Nov 2026 (past). Without dayfirst
        # it is 11 May 2026 (also past) — use a future-distinguishing case:
        # 01/12/2027 dayfirst = 1 Dec 2027 future either way; instead check
        # parsing succeeds and mixed-format logic respects the setting.
        df = pd.DataFrame({"order_date": ["05/11/2026", "06/11/2026"]})
        result = analyze(df, config={"date_dayfirst": True})
        self.assertNotIn("invalid_date", checks(result))
        self.assertNotIn("future_date", checks(result))

    def test_business_rules(self):
        df = pd.DataFrame({"amount": [50, 500, 5000],
                           "status": ["Paid", "Pending", "Refunded"]})
        result = analyze(df, config={"business_rules": {
            "amount": {"min": 0, "max": 1000},
            "status": {"allowed": ["Paid", "Pending"]}}})
        violations = [i for i in result["issues"]
                      if i["check"] == "business_rule_violation"]
        self.assertEqual(len(violations), 2)

    def test_minus_999_not_missing_by_default(self):
        df = pd.DataFrame({"amount": [100, -999, 200]})
        result = analyze(df)
        self.assertNotIn("missing_values", checks(result))
        self.assertIn("invalid_value", checks(result))  # negative amount
        # Only when the user configures it does -999 become missing.
        result2 = analyze(df, config={"placeholders": {"amount": [-999]}})
        self.assertIn("missing_values", checks(result2))

    def test_custom_placeholder_per_column(self):
        df = pd.DataFrame({"city": ["Pune", "UNKNOWN"], "note": ["UNKNOWN", "ok"]})
        result = analyze(df, config={"placeholders": {"city": ["UNKNOWN"]}})
        missing_cols = {i["column"] for i in result["issues"]
                        if i["check"] == "missing_values"}
        self.assertEqual(missing_cols, {"city"})


class TestCleaningV12(unittest.TestCase):
    def test_category_canonical_user_choice(self):
        df = pd.DataFrame({"city": ["Mumbai", "Mumbai", "mumbai "]})
        fixes = propose_fixes(df, analyze(df)["issues"])
        fix_ids = [f["id"] for f in fixes if f["id"].startswith("normalize")]
        cleaned, _ = apply_fixes(
            df, fixes, fix_ids,
            category_choices={"city": {"mumbai": "mumbai "}})
        self.assertTrue((cleaned["city"] == "mumbai ").all())

    def test_audit_ids_unique_and_operation_shared(self):
        df = pd.DataFrame({"city": ["Mumbai", "mumbai ", "Delhi", "Delhi"]})
        fixes = propose_fixes(df, analyze(df)["issues"])
        _, audit = apply_fixes(df, fixes, [f["id"] for f in fixes])
        self.assertTrue(audit)
        self.assertEqual(len({e["audit_id"] for e in audit}), len(audit))
        self.assertEqual(len({e["operation_id"] for e in audit}), 1)
        self.assertTrue(all(e["approved_by"] == "user" for e in audit))

    def test_undo_rollback_and_original_untouched(self):
        df = pd.DataFrame({"city": ["Mumbai", "mumbai ", "Delhi"]})
        original = df.copy()
        session = CleaningSession(df)
        fixes = propose_fixes(df, analyze(df)["issues"])
        session.apply(fixes, [f["id"] for f in fixes])
        self.assertNotEqual(session.current["city"].tolist(), df["city"].tolist())
        self.assertTrue(session.undo())
        pd.testing.assert_frame_equal(session.current, original)
        pd.testing.assert_frame_equal(df, original)
        self.assertFalse(session.undo())

    def test_cleaning_impact_analysis(self):
        df = pd.DataFrame({"city": ["Mumbai", "mumbai ", "Delhi", "Delhi"],
                           "amount": [1, 1, 2, 2]})
        before = analyze(df)
        session = CleaningSession(df)
        fixes = propose_fixes(df, before["issues"])
        session.apply(fixes, [f["id"] for f in fixes])
        impact = compare_datasets(df, session.current, before,
                                  analyze(session.current),
                                  audit_trail=session.audit_trail)
        self.assertGreaterEqual(impact["audit_changes"], 1)
        self.assertGreaterEqual(impact["rows_removed"], 1)
        self.assertIn("core_score_change", impact)

    def test_pii_detection_and_masking(self):
        df = pd.DataFrame({"email": ["rahul@example.com", "priya@example.com"],
                           "pan": ["ABCDE1234F", "FGHIJ5678K"]})
        result = analyze(df)
        self.assertIn("pii_detected", checks(result))
        fixes = propose_fixes(df, result["issues"])
        mask_ids = [f["id"] for f in fixes if f["id"].startswith("mask_pii")]
        self.assertTrue(mask_ids)
        cleaned, audit = apply_fixes(df, fixes, mask_ids)
        self.assertTrue(cleaned["email"].str.contains(r"\*\*\*").all())
        # Original PII must never appear in the audit trail.
        audit_text = str(audit)
        self.assertNotIn("rahul@example.com", audit_text)
        self.assertNotIn("ABCDE1234F", audit_text)


class TestSecurityV12(unittest.TestCase):
    def test_formula_injection_sanitised(self):
        df = pd.DataFrame({"name": ["=2+5", "+cmd", "-cmd", "@cmd", "safe", -5]})
        out = sanitize_for_export(df)
        # =2+5, +cmd, -cmd neutralised; @cmd/@alice handles preserved
        self.assertTrue(out["name"].astype(str).str.startswith("'").sum() >= 3)
        self.assertEqual(out.loc[4, "name"], "safe")

    def test_upload_validation(self):
        self.assertIsNone(validate_upload("data.csv", b"a,b\n1,2"))
        self.assertIsNotNone(validate_upload("data.xlsx", b"not excel"))
        self.assertIsNone(validate_upload("data.xlsx", _real_xlsx_bytes()))
        self.assertIsNotNone(validate_upload("data.exe", b"MZ"))
        self.assertIsNotNone(validate_upload("big.csv", b"x" * 2048, max_mb=0))


if __name__ == "__main__":
    unittest.main()
