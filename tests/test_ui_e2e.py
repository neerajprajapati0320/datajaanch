"""Streamlit UI end-to-end tests (AppTest). Skipped when Streamlit is not
installed, so the engine suite still runs anywhere:
    pip install streamlit && python -m unittest tests.test_ui_e2e
"""
import os
import unittest
from unittest import mock

try:
    from streamlit.testing.v1 import AppTest
    # AppTest.file_uploader exists only in newer Streamlit; the app
    # itself runs on the declared minimum, these UI tests need more.
    HAS_STREAMLIT = hasattr(AppTest, "file_uploader")
except ImportError:
    HAS_STREAMLIT = False

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")
CSV_A = (b"city,email,amount\nMumbai,a@x.com,100\n"
         b"mumbai ,bad,200\nDelhi,c@x.com,300\n")
CSV_B = (b"city,email,amount\nPune,a@x.com,100\n"
         b"pune ,bad,200\nGoa,c@x.com,300\n")


@unittest.skipUnless(HAS_STREAMLIT,
                     "streamlit AppTest too old for UI tests")
class TestStreamlitUI(unittest.TestCase):
    def run_app(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertEqual(list(at.exception), [])
        return at

    def test_initial_load(self):
        at = self.run_app()
        self.assertEqual(at.title[0].value, "DataJaanch")
        self.assertEqual(len(at.file_uploader), 1)

    def test_sample_dataset_flow(self):
        at = self.run_app()
        at.button[0].click().run()  # sample dataset
        self.assertEqual(list(at.exception), [])
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["Core quality score"], "86.21 / 100")
        self.assertEqual(metrics["Rows"], "64")
        self.assertTrue(at.checkbox)          # fix approvals offered
        # Affected-rows + flagged-rows downloads; reports are on demand.
        self.assertEqual(len(at.download_button), 5)  # +code/contract/cert
        [b for b in at.button if b.label == "Generate reports"][0] \
            .click().run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(len(at.download_button), 8)  # + HTML/Excel/PDF

    def test_apply_and_undo(self):
        at = self.run_app()
        at.button[0].click().run()
        for box in at.checkbox:
            if "Mask" not in box.label:
                box.set_value(True)
        at.run()
        [b for b in at.button if "Apply" in b.label][0].click().run()
        self.assertEqual(list(at.exception), [])
        # Issues remain after these fixes, so the banner must be a
        # warning, not a success (applying fixes != quality pass).
        self.assertTrue(any("Fixes applied" in w.value
                            for w in at.warning))
        self.assertFalse(any("Fixes applied" in s.value
                             for s in at.success))
        # affected/flagged + cleaned raw + Excel-safe + audit + history
        self.assertEqual(len(at.download_button), 9)
        [b for b in at.button if "Undo" in b.label][0].click().run()
        self.assertEqual(list(at.exception), [])
        self.assertTrue(any("Rolled back" in s.value for s in at.success))
        self.assertEqual(len(at.download_button), 5)  # +code/contract/cert

    def test_upload_and_approval_reset(self):
        at = self.run_app()
        at.file_uploader[0].set_value(("a.csv", CSV_A, "text/csv")).run()
        self.assertEqual(list(at.exception), [])
        self.assertTrue(at.checkbox)
        at.checkbox[0].set_value(True).run()
        self.assertTrue(at.checkbox[0].value)
        # A different file must not inherit the previous file's approval.
        at.file_uploader[0].set_value(("b.csv", CSV_B, "text/csv")).run()
        self.assertEqual(list(at.exception), [])
        self.assertTrue(all(not box.value for box in at.checkbox))

    def test_password_gate(self):
        with mock.patch.dict(os.environ,
                             {"DATAJAANCH_PASSWORD": "s3cret-test"}):
            at = self.run_app()
            self.assertEqual(len(at.file_uploader), 0)  # locked
            at.text_input[0].set_value("wrong").run()
            [b for b in at.button if b.label == "Unlock"][0].click().run()
            self.assertEqual(len(at.file_uploader), 0)  # still locked
            self.assertTrue(any("Wrong password" in e.value
                                for e in at.error))
            at.text_input[0].set_value("s3cret-test").run()
            [b for b in at.button if b.label == "Unlock"][0].click().run()
            self.assertEqual(list(at.exception), [])
            self.assertEqual(len(at.file_uploader), 1)  # unlocked

    def test_malformed_upload_shows_error_not_crash(self):
        at = self.run_app()
        at.file_uploader[0].set_value(
            ("bad.xlsx", b"not a zip at all", "application/vnd.ms-excel")).run()
        self.assertEqual(list(at.exception), [])
        self.assertTrue(any("valid .xlsx" in e.value for e in at.error))


if __name__ == "__main__":
    unittest.main()
