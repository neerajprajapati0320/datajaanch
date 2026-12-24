"""Malformed-file fuzz regression tests (v1.2.4).

Every hostile/broken upload must end in exactly one of three clean
outcomes: rejected by validate_upload with a clear message, a parse
error the UI already turns into a friendly message, or a successful
analysis. Never an unhandled crash in the engine.
"""
import io
import os
import sys
import unittest
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from app_state import validate_upload
from engine.analyzer import analyze


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


CASES = [
    ("empty.csv", b""),
    ("empty.xlsx", b""),
    ("empty.xls", b""),
    ("random.xlsx", bytes(range(256)) * 4),
    ("noworkbook.xlsx", make_zip({"hello.txt": "hi"})),
    ("traversal.xlsx", make_zip({"../../evil.txt": "x"})),
    ("corrupt.xlsx", b"PK" + b"\x00" * 200),
    ("nul.csv", b"a,b\n" + b"1,2\n" * 2000 + b"\x00,3\n"),
    ("badutf8.csv", b"name,city\n\xff\xfe,Mumbai\n"),
    ("headeronly.csv", b"a,b,c\n"),
    ("onerow.csv", b"a,b\n1,2\n"),
    ("dupheaders.csv", b"a,a,a\n1,2,3\n4,5,6\n"),
    ("ragged.csv", b"a,b,c\n1,2\n3,4,5,6,7\n"),
    ("bom.csv", b"\xef\xbb\xbfa,b\n1,2\n"),
    ("semicolon.csv", b"a;b\n1;2\n"),
    ("unclosed.csv", b'a,b\n"unclosed,2\n3,4\n'),
    ("hugecell.csv", b"a,b\n" + b"x" * 200000 + b",2\n"),
    ("inf.csv", b"a,b\ninf,-inf\nNaN,1e999\n"),
    ("formula.csv", b"a,b\n=1+1,@SUM(A1)\n"),
    ("text.xlsx", b"a,b\n1,2\n"),
    ("zip.csv", make_zip({"a.txt": "hi"})),
    ("oleonly.xls", bytes.fromhex("D0CF11E0A1B11AE1") + b"\x00" * 100),
    ("spaces.csv", b"   \n  \n"),
    ("commas.csv", b",,,\n,,,\n"),
    ("script.csv", b"<script>alert(1)</script>,b\n<x>,2\n"),
    ("double.csv.xlsx", b"a,b\n1,2\n"),
    ("UPPER.CSV", b"a,b\n1,2\n"),
    ("noext", b"a,b\n1,2\n"),
]


class TestMalformedUploads(unittest.TestCase):
    def test_no_case_crashes_the_engine(self):
        for filename, data in CASES:
            with self.subTest(filename=filename):
                if validate_upload(filename, data):
                    continue  # clean rejection
                try:
                    if filename.lower().endswith(".csv"):
                        df = pd.read_csv(io.BytesIO(data))
                    else:
                        df = pd.read_excel(io.BytesIO(data))
                except Exception:
                    continue  # UI shows a friendly read error
                result = analyze(df)  # must not raise
                self.assertIn("scores", result)

    def test_empty_file_rejected_with_clear_message(self):
        self.assertIn("empty", validate_upload("a.csv", b""))

    def test_nul_byte_anywhere_rejected(self):
        data = b"a,b\n" + b"1,2\n" * 5000 + b"\x00,3\n"
        self.assertIsNotNone(validate_upload("a.csv", data))

    def test_corrupt_zip_xlsx_rejected(self):
        self.assertIn("corrupted",
                      validate_upload("a.xlsx", b"PK" + b"\x00" * 200))

    def test_zip_bomb_xlsx_rejected_before_parsing(self):
        # ~300 MB of zeros compresses to a tiny upload; the guard reads
        # the ZIP directory and rejects on uncompressed size alone.
        bomb = make_zip({"xl/worksheets/sheet1.xml": b"0" * 300_000_000})
        self.assertLess(len(bomb), 1024 * 1024)
        self.assertIn("uncompressed", validate_upload("bomb.xlsx", bomb))

    def test_mutated_zip_headers_never_crash_validation(self):
        # Fuzzing (benchmarks/fuzz_malformed.py) found mutated ZIP headers
        # raising NotImplementedError inside validate_upload.
        buffer = io.BytesIO()
        pd.DataFrame({"a": range(20)}).to_excel(buffer, index=False)
        base = bytearray(buffer.getvalue())
        for pos in range(0, min(len(base), 400), 7):
            mutated = bytearray(base)
            mutated[pos] = (mutated[pos] + 0x40) % 256
            validate_upload("mutant.xlsx", bytes(mutated))  # must not raise

    def test_xlrd_declared_for_legacy_xls(self):
        # .xls passes validation and the UI offers it, so the reader
        # engine must actually be installed from requirements.
        requirements = os.path.join(os.path.dirname(__file__), "..",
                                    "requirements.txt")
        with open(requirements) as handle:
            self.assertIn("xlrd", handle.read())


if __name__ == "__main__":
    unittest.main()
