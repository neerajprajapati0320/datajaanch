"""Malformed-file fuzz: hostile/broken uploads must produce a clean error
or a valid analysis — never an unhandled crash in analyze/reports.
Run: python benchmarks/fuzz_malformed.py
"""
import io
import os
import random
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from app_state import validate_upload
from engine.analyzer import analyze
from reports.report_generator import excel_report, html_report, pdf_report

random.seed(42)
FAILURES = []


def try_upload(name, data):
    """Mirror app.py: validate -> parse (guarded) -> analyze + reports."""
    error = validate_upload(name, data)
    if error:
        return f"rejected: {error[:50]}"
    try:
        if name.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(data))
        else:
            df = pd.read_excel(io.BytesIO(data))
    except Exception as exc:  # app.py catches this and shows an error
        return f"parse error shown: {type(exc).__name__}"
    try:
        result = analyze(df)
        html_report(result, name)
        excel_report(result)
        pdf_report(result, name)
    except Exception as exc:
        FAILURES.append((name, type(exc).__name__, str(exc)[:160]))
        return f"CRASH {type(exc).__name__}: {str(exc)[:80]}"
    return f"ok ({len(df)} rows, {len(result['issues'])} issues)"


def make_xlsx(rows):
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, index=False)
    return buf.getvalue()


CASES = [
    ("empty.csv", b""),
    ("only_header.csv", b"a,b,c\n"),
    ("no_header.csv", b"1,2,3\n4,5,6\n"),
    ("ragged.csv", b"a,b,c\n1,2\n3,4,5,6,7\n,,\n"),
    ("binary.csv", bytes(random.randrange(256) for _ in range(2000))),
    ("null_bytes.csv", b"a,b\n1,\x002\n"),
    ("huge_cell.csv", b"a\n" + b"x" * 200_000 + b"\n"),
    ("many_columns.csv", (",".join(f"c{i}" for i in range(500)) + "\n"
                          + ",".join("1" for _ in range(500)) + "\n").encode()),
    ("dup_columns.csv", b"a,a,a\n1,2,3\n1,2,3\n"),
    ("formula.csv", b"name,note\nx,=1+1\ny,+SUM(A1:A9)\nz,@cmd\nw,-2+3\n"),
    ("unicode.csv", "शहर,ईमेल\nमुंबई,a@x.com\nदिल्ली,bad\n".encode()),
    ("latin1.csv", "city\nMünchen\nZürich\n".encode("latin-1")),
    ("semicolons.csv", b"a;b;c\n1;2;3\n"),
    ("quotes.csv", b'a,b\n"unclosed,2\n3,4\n'),
    ("all_null.csv", b"a,b\n,\n,\n,\n"),
    ("one_row.csv", b"a,b\n1,2\n"),
    ("fake.xlsx", b"PK" + b"\x00" * 100),
    ("text.xlsx", b"hello world, not excel"),
    ("empty.xlsx", b""),
    ("fake.xls", bytes.fromhex("D0CF11E0A1B11AE1") + b"\x00" * 200),
    ("zip_no_excel.xlsx", None),   # filled below
    ("zip_bomb.xlsx", None),       # filled below
    ("good.xlsx", make_xlsx({"city": ["Mumbai", "mumbai "],
                             "amount": [100, -5]})),
    ("formula.xlsx", make_xlsx({"note": ["=1+1", "+SUM(A1:A2)"]})),
    ("wrong_ext.txt", b"a,b\n1,2\n"),
    ("no_ext", b"a,b\n1,2\n"),
]

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    z.writestr("hello.txt", "not an excel file")
CASES[20] = ("zip_no_excel.xlsx", buf.getvalue())

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("xl/worksheets/sheet1.xml", b"0" * (300 * 1024 * 1024))
CASES[21] = ("zip_bomb.xlsx", buf.getvalue())

# Random mutations of a valid CSV and XLSX.
base_csv = open(os.path.join(os.path.dirname(__file__), "..",
                             "sample_data", "sales_sample.csv"), "rb").read()
base_xlsx = make_xlsx({"a": list(range(50)), "b": ["x"] * 50})
for i in range(60):
    data = bytearray(base_csv if i % 2 == 0 else base_xlsx)
    for _ in range(random.randrange(1, 40)):
        data[random.randrange(len(data))] = random.randrange(256)
    CASES.append((f"mutant{i}.{'csv' if i % 2 == 0 else 'xlsx'}", bytes(data)))
for i in range(20):  # truncations
    src = base_csv if i % 2 == 0 else base_xlsx
    CASES.append((f"trunc{i}.{'csv' if i % 2 == 0 else 'xlsx'}",
                  src[:random.randrange(1, len(src))]))

if __name__ == "__main__":
    for name, data in CASES:
        print(f"{name:22s} {try_upload(name, data)}")
    print(f"\n{len(CASES)} cases, {len(FAILURES)} crash(es)")
    for failure in FAILURES:
        print("CRASH:", failure)
    sys.exit(1 if FAILURES else 0)
