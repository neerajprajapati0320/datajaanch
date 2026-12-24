"""PII detection: emails, Indian mobiles, Aadhaar-like and PAN-like values.
Findings are privacy warnings, not quality-score penalties. Masking is
offered as an approved fix; original PII is never written to the audit trail.
"""
import re

import pandas as pd

from .common import is_missing_series, is_text_series, make_issue

PATTERNS = {
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
    "pan": re.compile(r"^[A-Za-z]{5}\d{4}[A-Za-z]$"),
}
# PII embedded in free text ("call me on 98765 43210", "mail a@b.com")
TEXT_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "phone": re.compile(r"(?<!\d)(?:\+91[\s-]?|91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"),
    "pan": re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b"),
}
AADHAAR_RE = re.compile(r"^\d{4}[ ]?\d{4}[ ]?\d{4}$")

# Verhoeff checksum (Aadhaar's check digit): a random 12-digit
# transaction reference passes only ~1 time in 10, so it is no longer
# automatically labelled "Aadhaar-like".
_VERHOEFF_D = [
    [0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],
    [3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],
    [6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],
    [9,8,7,6,5,4,3,2,1,0]]
_VERHOEFF_P = [
    [0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],
    [8,9,1,6,0,4,3,5,2,7],[9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],
    [2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]


def verhoeff_valid(digits: str) -> bool:
    digits = re.sub(r"\D", "", str(digits))
    if len(digits) != 12:
        return False
    check = 0
    for i, ch in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(ch)]]
    return check == 0


def mask_value(value) -> str:
    text = str(value).strip()
    if " " in text:
        # Free text with embedded PII: redact the PII, keep the sentence.
        redacted = TEXT_PATTERNS["email"].sub("***@***", text)
        redacted = TEXT_PATTERNS["phone"].sub("******", redacted)
        return TEXT_PATTERNS["pan"].sub("***", redacted)
    if "@" in text:
        name, _, domain = text.partition("@")
        return (name[:1] + "***@" + domain) if name else "***@" + domain
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 10 and re.fullmatch(r"[\d +\-()]+", text):
        return "******" + digits[-4:]
    if re.fullmatch(r"[A-Za-z]{5}\d{4}[A-Za-z]", text):
        return text[:2] + "***" + text[-1]
    redacted = TEXT_PATTERNS["email"].sub("***@***", text)
    redacted = TEXT_PATTERNS["phone"].sub("******", redacted)
    redacted = TEXT_PATTERNS["pan"].sub("***", redacted)
    if redacted != text:
        return redacted
    return text[:1] + "***" if text else text


def check_pii(df: pd.DataFrame):
    issues = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            # Identifiers stored as numbers: 12-digit Aadhaar-like values
            # and 10-digit Indian-mobile-like values.
            present = s.notna()
            if not present.any():
                continue
            whole = present & (s % 1 == 0)
            for kind, digits in (("aadhaar", 12), ("phone", 10)):
                low, high = 10 ** (digits - 1), 10 ** digits
                mask = whole & (s.abs() >= low) & (s.abs() < high)
                if kind == "aadhaar":
                    mask = mask & s.apply(
                        lambda v: verhoeff_valid(str(int(abs(v))))
                        if pd.notna(v) and abs(v) != float("inf")
                        else False)
                if kind == "phone":
                    # Indian mobiles start 6-9; require that to avoid
                    # flagging every 10-digit order number.
                    first_digit = (s.abs() // 10 ** 9)
                    mask = mask & first_digit.between(6, 9)
                    name_hint = any(k in str(col).lower() for k in
                                    ("phone", "mobile", "contact", "aadhaar",
                                     "uid", "id_number", "identity"))
                    if not name_hint:
                        continue
                if mask.any():
                    issues.append(make_issue(
                        "pii_detected", "privacy", str(col),
                        int(mask.sum()), int(present.sum()),
                        f"'{col}' contains {int(mask.sum())} numeric "
                        f"{kind}-like personal identifiers. Mask them "
                        f"before sharing this dataset.",
                        rows=list(df.index[mask]), severity="medium"))
            continue
        if not is_text_series(s):
            continue
        present = ~is_missing_series(s)
        if not present.any():
            continue
        text = s.astype(str).str.strip()
        aadhaar_mask = present & text.str.match(AADHAAR_RE) & text.apply(
            verhoeff_valid)
        if aadhaar_mask.any():
            issues.append(make_issue(
                "pii_detected", "privacy", str(col),
                int(aadhaar_mask.sum()), int(present.sum()),
                f"'{col}' contains {int(aadhaar_mask.sum())} aadhaar-like "
                f"personal values (checksum-valid). Mask them before "
                f"sharing this dataset.",
                rows=list(df.index[aadhaar_mask]), severity="medium"))
        for kind, pattern in PATTERNS.items():
            mask = present & text.str.match(pattern)
            if mask.any():
                issues.append(make_issue(
                    "pii_detected", "privacy", str(col),
                    int(mask.sum()), int(present.sum()),
                    f"'{col}' contains {int(mask.sum())} {kind}-like personal "
                    f"values. Mask them before sharing this dataset.",
                    rows=list(df.index[mask]), severity="medium"))
        # Embedded in free text, where the whole cell is not the PII.
        for kind, pattern in TEXT_PATTERNS.items():
            if kind in PATTERNS:
                exact = present & text.str.match(PATTERNS[kind])
            else:
                exact = pd.Series(False, index=df.index)
            # Cap searched length: regex on a 200k-char cell can
            # backtrack for minutes (fuzz hugecell case).
            mask = present & text.str.slice(0, 5000).str.contains(pattern) \
                & ~exact
            if mask.any():
                issues.append(make_issue(
                    "pii_detected", "privacy", str(col),
                    int(mask.sum()), int(present.sum()),
                    f"'{col}' contains {int(mask.sum())} {kind}-like "
                    f"personal values inside free text. Mask them before "
                    f"sharing this dataset.",
                    rows=list(df.index[mask]), severity="medium"))
    return issues
