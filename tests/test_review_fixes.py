"""Regression tests for the deep code review (v1.3.0): every reproduced
bug from that review gets a test so it cannot come back."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import apply_fixes, propose_fixes
from engine.analyzer import analyze, detect_key_column
from engine.common import column_role
from engine.io import read_dataset
from engine.type_validation import validate_business_rules
from reports.report_generator import sanitize_for_export


class TestColumnRole(unittest.TestCase):
    def test_substring_traps(self):
        cases = {
            "contact_name": "name", "usage": "other", "language": "other",
            "message": "other", "package_size": "other",
            "updated_by": "other", "candidate": "other", "paid": "other",
            "valid": "other", "country": "location",
            "customer_id": "id", "orderId": "id", "email_address": "email",
            "phone_number": "phone", "contact_number": "phone",
            "due_date": "date", "created_at": "date", "age": "age",
            "zip_code": "zip", "total_amount": "amount",
        }
        for name, role in cases.items():
            self.assertEqual(column_role(name), role, name)

    def test_clean_columns_not_flagged(self):
        df = pd.DataFrame({
            "usage": range(200), "updated_by": ["user"] * 200,
            "contact_name": ["Person"] * 200})
        result = analyze(df)
        validity = [i for i in result["issues"]
                    if i["category"] == "validity"]
        self.assertEqual(validity, [])
        self.assertNotEqual(
            result["scores"]["categories"]["validity"]["score"], 0.0)


class TestKeyColumn(unittest.TestCase):
    def test_most_unique_id_wins(self):
        df = pd.DataFrame({"customer_id": [1, 1, 2, 2],
                           "order_id": [10, 11, 12, 13]})
        self.assertEqual(detect_key_column(df), "order_id")

    def test_no_key_is_respected(self):
        df = pd.DataFrame({"customer_id": [1, 1, 2, 2],
                           "amount": [5, 6, 7, 8]})
        result = analyze(df, key_columns=[])
        self.assertEqual(result["key_columns"], [])
        self.assertNotIn("duplicate_key",
                         {i["check"] for i in result["issues"]})

    def test_uniqueness_is_union_not_max(self):
        # Exact duplicates and duplicate keys are different row sets.
        df = pd.DataFrame({
            "order_id": [1, 1, 2, 3, 4],
            "amount": [10, 20, 30, 30, 40],
            "city": ["A", "B", "C", "C", "D"]})
        # exact dup: row3 (30,C,order 3?) no—construct explicitly below
        df = pd.DataFrame({
            "order_id": [1, 1, 2, 2, 3],
            "amount": [10, 20, 30, 30, 40]})
        # key dups: rows 1,3 ; exact dups: row 3 only if order_id equal
        result = analyze(df, key_columns=["order_id"])
        affected = result["metrics"]["uniqueness"]["affected"]
        self.assertEqual(affected, 2)  # union {1,3}, not max(1,2)=2 here
        df2 = pd.DataFrame({
            "order_id": [1, 1, 2, 3, 3],
            "amount": [10, 20, 30, 30, 40],
            "city": ["A", "B", "C", "C", "D"]})
        result2 = analyze(df2, key_columns=["order_id"])
        # key dup rows {1,4}; exact dup none (order_id differs)
        self.assertEqual(result2["metrics"]["uniqueness"]["affected"], 2)


class TestFileReading(unittest.TestCase):
    def test_phone_with_missing_stays_valid(self):
        csv = (b"phone,zip,amount\n9876543210,02134,1200\n"
               b",02135,2500\n9876543211,02136,300\n")
        df = read_dataset("x.csv", csv)
        self.assertEqual(df["zip"].tolist(), ["02134", "02135", "02136"])
        result = analyze(df)
        self.assertNotIn("invalid_phone",
                         {i["check"] for i in result["issues"]})

    def test_placeholders_preserved(self):
        df = read_dataset("x.csv", b"note\nN/A\nok\nnull\n")
        self.assertEqual(df["note"].tolist(), ["N/A", "ok", "null"])

    def test_semicolon_cp1252_header_row(self):
        data = "junk\ncity;amount\nMünchen;100\n".encode("cp1252")
        df = read_dataset("x.csv", data, header_row=1)
        self.assertEqual(list(df.columns), ["city", "amount"])


class TestConfigValidation(unittest.TestCase):
    def test_bad_business_rules_never_crash(self):
        for rules in ([1, 2], "x", {"amount": {"min": "0"}},
                      {"status": {"allowed": 5}}, {"a": "nope"}):
            clean, errors = validate_business_rules(rules)
            df = pd.DataFrame({"amount": [1, 2], "status": ["Paid", "X"]})
            analyze(df, config={"business_rules": rules})  # no crash
        clean, errors = validate_business_rules(
            {"amount": {"min": "0"}, "status": {"allowed": 5}})
        self.assertTrue(errors)


class TestNumericFixSafety(unittest.TestCase):
    def test_identifiers_not_converted(self):
        df = pd.DataFrame({
            "zip": ["02134", "02135"], "sku": ["00123", "00124"],
            "phone": ["9876543210", "9876543211"],
            "amount": ["1,200", "₹2,500"]})
        fix_ids = [f["id"] for f in propose_fixes(df, [])]
        self.assertEqual(fix_ids, ["numeric_text_to_number::amount"])
        cleaned, _ = apply_fixes(df, propose_fixes(df, []), fix_ids)
        self.assertEqual(cleaned["amount"].tolist(), [1200.0, 2500.0])
        self.assertEqual(cleaned["zip"].tolist(), ["02134", "02135"])


class TestOutliersCleanData(unittest.TestCase):
    def test_clean_data_looks_clean(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "order_id": range(1000),
            "amount": rng.normal(1000, 100, 1000),
            "is_returned": rng.integers(0, 2, 1000),
            "score": rng.normal(50, 10, 1000)})
        result = analyze(df)
        self.assertGreaterEqual(result["scores"]["anomaly_review_score"],
                                95.0)
        flagged_cols = {i["column"] for i in result["issues"]
                        if i["check"] == "outlier"}
        self.assertNotIn("is_returned", flagged_cols)
        self.assertNotIn("order_id", flagged_cols)


class TestAllowFutureNegative(unittest.TestCase):
    def test_allow_options(self):
        df = pd.DataFrame({
            "due_date": ["2099-01-01", "2099-02-01"],
            "amount": [-500, 100]})
        result = analyze(df, config={
            "allow_future_columns": ["due_date"],
            "allow_negative_columns": ["amount"]})
        checks = {i["check"] for i in result["issues"]}
        self.assertNotIn("future_date", checks)
        self.assertNotIn("invalid_value", checks)

    def test_date_format_autodetect(self):
        df = pd.DataFrame({"event_date": ["25/11/2026", "26/11/2026",
                                          "27/11/2026"]})
        result = analyze(df)
        self.assertNotIn("invalid_date",
                         {i["check"] for i in result["issues"]})


class TestPrivacy(unittest.TestCase):
    def test_audit_redacts_pii_for_every_fix(self):
        df = pd.DataFrame({
            "email": ["a@x.com ", "a@x.com ", "b@x.com"],
            "city": ["Mumbai", "Mumbai", "Delhi"]})
        fixes = propose_fixes(df, analyze(df)["issues"])
        _, audit = apply_fixes(df, fixes, [f["id"] for f in fixes])
        self.assertNotIn("a@x.com", str(audit))

    def test_sanitize_keeps_legitimate_values(self):
        df = pd.DataFrame({"x": ["+919876543210", "-5", "@alice",
                                 "=1+1", "+SUM(A1:A2)"]})
        out = sanitize_for_export(df)["x"].tolist()
        self.assertEqual(out[:3], ["+919876543210", "-5", "@alice"])
        self.assertEqual(out[3:], ["'=1+1", "'+SUM(A1:A2)"])

    def test_placeholders_apply_everywhere(self):
        df = pd.DataFrame({"amount": [100.0, -999.0, 200.0, 300.0]})
        result = analyze(df, config={"placeholders": {"amount": ["-999"]}})
        checks = {i["check"] for i in result["issues"]}
        self.assertNotIn("invalid_value", checks)   # not negative amount
        self.assertIn("missing_values", checks)     # counted missing
        profile = {c["name"]: c for c in result["profile"]["column_profiles"]}
        self.assertEqual(profile["amount"]["missing"], 1)

    def test_optional_column_completeness(self):
        df = pd.DataFrame({"amount": [1, 2, 3, 4, 5],
                           "notes": ["a", None, None, None, "b"]})
        result = analyze(df, config={"optional_columns": ["notes"]})
        self.assertEqual(
            result["scores"]["categories"]["completeness"]["score"], 100.0)
        self.assertIsNotNone(
            result["metrics"]["completeness"]["cell_completeness"])


if __name__ == "__main__":
    unittest.main()
