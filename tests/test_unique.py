"""v3.1 unique feature tests."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cleaning.fix_preview import propose_fixes
from engine.analyzer import analyze
from engine.unique import (
    cost_estimate,
    dpdp_risk,
    english_narrative,
    fixes_to_python_code,
    generate_contract,
    simulate_fix_scores,
    validate_contract,
    whatsapp_summary,
)


def dirty_df():
    return pd.DataFrame({
        "order_id": [1, 2, 3, 3, 4, 5],
        "city": ["Mumbai", "mumbai ", "Delhi", "Delhi", "Pune", "PUNE"],
        "email": ["a@x.com", "b@x.com", "c@x.com", "c@x.com", "e@x.com", "f@x.com"],
        "amount": [100, 200, 300, 300, 400, 500],
    })


class TestUnique(unittest.TestCase):
    def test_what_if_simulator(self):
        df = dirty_df()
        result = analyze(df)
        fixes = propose_fixes(df, result["issues"])
        rows = simulate_fix_scores(df, fixes, result)
        self.assertTrue(rows)
        self.assertTrue(all(r["gain"] is not None for r in rows))
        self.assertEqual(rows[0]["gain"], max(r["gain"] for r in rows))
        self.assertEqual(len(df), 6)  # simulation changed nothing

    def test_fix_to_code_compiles(self):
        df = dirty_df()
        fixes = propose_fixes(df, analyze(df)["issues"])
        code = fixes_to_python_code(fixes, [f["id"] for f in fixes])
        compile(code, "cleaning_steps.py", "exec")
        self.assertIn("drop_duplicates", code)

    def test_contract_roundtrip_and_violation(self):
        df = dirty_df()
        contract = generate_contract(df, analyze(df))
        self.assertTrue(validate_contract(df, contract)["passed"])
        bad = df.copy()
        bad.loc[0, "city"] = "Atlantis"
        verdict = validate_contract(bad, contract)
        self.assertFalse(verdict["passed"])
        self.assertTrue(any(v["violation"] == "new_categories"
                            for v in verdict["violations"]))

    def test_dpdp_and_cost(self):
        df = dirty_df()
        risk = dpdp_risk(df)
        self.assertLess(risk["dpdp_readiness_score"], 100)
        self.assertTrue(risk["personal_data_columns"])
        cost = cost_estimate(analyze(df), 100)
        self.assertEqual(cost["estimated_monthly_cost"],
                         cost["bad_records"] * 100)

    def test_advanced_english_and_whatsapp_no_pii(self):
        result = analyze(dirty_df())
        self.assertIn("proportional", english_narrative(result))
        summary = whatsapp_summary(result)
        self.assertIn("DataJaanch Report", summary)
        self.assertNotIn("@example.com", summary)


if __name__ == "__main__":
    unittest.main()
