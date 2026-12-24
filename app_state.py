"""Session-state helpers for the Streamlit UI (kept separate so the
reset logic can be unit-tested without Streamlit)."""
import hashlib
import io
import zipfile


def file_fingerprint(name: str, data: bytes) -> str:
    """Identity of an uploaded file: name + size + content hash."""
    return f"{name}:{len(data)}:{hashlib.sha256(data).hexdigest()}"


def fix_checkbox_key(fingerprint: str, fix_id: str) -> str:
    """Checkbox session key scoped to one uploaded file. A new file gets
    different keys, so a previous file's approval can never appear
    pre-checked — approval is always explicit for the current file."""
    return f"fix::{fingerprint}::{fix_id}"


def reset_cleaning_state(state, fingerprint: str) -> bool:
    """If the uploaded file changed, drop the previous file's cleaned
    data, audit trail AND fix-checkbox approvals, so none of them can
    carry over to a new upload. Returns True when a reset happened."""
    if state.get("file_fingerprint") == fingerprint:
        return False
    state["file_fingerprint"] = fingerprint
    state.pop("cleaned", None)
    state.pop("audit", None)
    for key in list(state.get("fix_checkbox_keys", [])):
        state.pop(key, None)
    state["fix_checkbox_keys"] = []
    return True


MAX_UPLOAD_MB = 50
# An .xlsx is a ZIP; a small upload can expand enormously (zip bomb).
# Cap the total uncompressed size read from the ZIP directory, before
# any parser decompresses it.
MAX_XLSX_UNCOMPRESSED_MB = 250


def validate_upload(name: str, data: bytes, max_mb: int = MAX_UPLOAD_MB):
    """Return an error message, or None when the upload looks acceptable.
    Checks size, extension and basic file signature (malformed-file guard)."""
    if not data:
        return "This file is empty. Please upload a file with data."
    if len(data) > max_mb * 1024 * 1024:
        return f"File is larger than {max_mb} MB. Please upload a smaller file."
    lower = name.lower()
    if lower.endswith(".xlsx"):
        # Modern Excel is a ZIP package.
        if not data.startswith(b"PK"):
            return "This does not look like a valid .xlsx file."
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                uncompressed = sum(info.file_size
                                   for info in archive.infolist())
        except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError,
                RuntimeError, OSError, EOFError, ValueError):
            # Fuzzing found mutated ZIP headers raising NotImplementedError
            # ("zip file version ...") — every unreadable package must be a
            # clean rejection, never a crash.
            return "This .xlsx file is corrupted (unreadable ZIP package)."
        if uncompressed > MAX_XLSX_UNCOMPRESSED_MB * 1024 * 1024:
            return ("This .xlsx expands to more than "
                    f"{MAX_XLSX_UNCOMPRESSED_MB} MB uncompressed and was "
                    "rejected for safety.")
    elif lower.endswith(".xls"):
        # Legacy Excel 97-2003 uses the OLE Compound File signature.
        if not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
            return "This does not look like a valid legacy .xls file."
    elif lower.endswith(".parquet"):
        if not (data.startswith(b"PAR1") and data.endswith(b"PAR1")):
            return "This does not look like a valid .parquet file."
    elif lower.endswith((".db", ".sqlite", ".sqlite3")):
        if not data.startswith(b"SQLite format 3\x00"):
            return "This does not look like a valid SQLite database."
    elif lower.endswith((".json", ".jsonl", ".ndjson")):
        text = data.decode("utf-8-sig", errors="replace").lstrip()
        if not text.startswith(("{", "[")):
            return "This does not look like a valid JSON file."
    elif lower.endswith((".csv", ".tsv", ".txt")):
        # Scan the whole file, not just the head: a binary payload
        # appended after valid-looking rows is still not CSV text.
        if b"\x00" in data:
            return "This does not look like a valid CSV text file."
    else:
        return "Only CSV, TSV, Excel, Parquet, JSON and SQLite files are supported."
    return None
