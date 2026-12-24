"""Report generation: HTML, Excel and PDF — generated in memory from the
analysis result. This module stores nothing; the upload path (browser to
Streamlit server) is documented in app.py.

Row-number convention: engine issues carry DataFrame index values.
Reports convert them to SPREADSHEET row numbers for CSV/Excel files:
header = row 1, first data row = row 2, so spreadsheet_row = index + 2
(assuming the default integer index produced by read_csv/read_excel).
"""
import html
import io

import pandas as pd


def spreadsheet_rows(index_values) -> str:
    """DataFrame index values -> spreadsheet row numbers (header = row 1,
    first data row = row 2)."""
    return ", ".join(str(int(v) + 2) for v in index_values)


def sanitize_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Formula-injection protection for the Excel-safe export: cells that
    look like formulas (=..., +SUM(...), @SUM(...), -1+2) get an
    apostrophe prefix. Legitimate values are untouched: +919876543210
    (phone), -5 (negative), @alice (handle) stay exactly as they are.
    A raw (unsanitised) download is also offered in the UI."""
    out = df.copy()
    for col in out.columns:
        # object, pandas string and categorical dtypes all carry text.
        if (out[col].dtype == object
                or pd.api.types.is_string_dtype(out[col])
                or isinstance(out[col].dtype, pd.CategoricalDtype)):
            out[col] = out[col].astype(object)
            mask = out[col].astype(str).str.match(
                r"^(?:[=\t\r]|[+-][A-Za-z]|@[A-Za-z]+\(|"
                r"-?\d+(?:\.\d+)?[+\-*/^])")
            out.loc[mask, col] = "'" + out.loc[mask, col].astype(str)
    return out


def issues_dataframe(result: dict) -> pd.DataFrame:
    cols = ["severity", "category", "check", "column", "count", "total",
            "affected_spreadsheet_rows_sample",
            "affected_spreadsheet_rows_all", "message", "cause", "impact", "fix"]
    if not result["issues"]:
        return pd.DataFrame(columns=cols)
    frame = pd.DataFrame(result["issues"])
    # Row numbers so the user can find each issue in their file.
    # (First 10 affected rows; "count" holds the full total.)
    frame["affected_spreadsheet_rows_sample"] = frame.apply(
        lambda r: spreadsheet_rows(r.get("rows_sample") or r["rows"][:10])
        if r["rows"] else "", axis=1)
    frame["affected_spreadsheet_rows_all"] = frame["rows"].apply(
        lambda r: spreadsheet_rows(r) if r else "")
    return frame[cols]


def _score_lines(result: dict):
    scores = result["scores"]
    lines = [f"Core Data Quality Score: {scores['core_quality_score']} / 100",
             f"Anomaly Review Score: {scores['anomaly_review_score']} / 100 "
             f"(outliers flagged for review; not part of the core score)"]
    for name, c in scores["categories"].items():
        if c["score"] is None:
            lines.append(f"{name.title()}: not applicable "
                         f"(weight redistributed to other categories)")
        else:
            weight_note = (f", effective weight {c['effective_weight']}%"
                           if c["in_core_score"] else ", reported separately")
            lines.append(f"{name.title()}: {c['score']} / 100 "
                         f"({c['affected']} affected of {c['applicable']} checked rows"
                         f"{weight_note})")
    return lines


def _impact_lines(impact) -> list:
    if not impact:
        return []
    return ["Cleaning impact (before -> after):",
            f"Rows {impact.get('rows_before')} -> {impact.get('rows_after')} "
            f"({impact.get('rows_removed')} removed), "
            f"{impact.get('values_changed')} values changed, "
            f"core score {impact.get('core_score_before')} -> "
            f"{impact.get('core_score_after')} / 100."]


def html_report(result: dict, filename: str = "dataset", impact=None) -> str:
    p = result["profile"]
    score_rows = "".join(f"<li>{html.escape(line)}</li>" for line in _score_lines(result))
    issue_rows = "".join(
        "<tr>"
        f"<td>{html.escape(i['severity'])}</td><td>{html.escape(str(i['column']))}</td>"
        f"<td>{html.escape(i['message'])}</td><td>{html.escape(i['cause'])}</td>"
        f"<td>{html.escape(i['impact'])}</td><td>{html.escape(i['fix'])}</td>"
        f"<td>{html.escape(spreadsheet_rows(i.get('rows_sample') or i['rows'][:10]))}</td></tr>"
        for i in result["issues"]
    ) or "<tr><td colspan='7'>No issues found.</td></tr>"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Data Quality Report — {html.escape(filename)}</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;color:#1a1a1a}}
table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccc;padding:8px;text-align:left;vertical-align:top}}
th{{background:#f0f0f0}}</style></head><body>
<h1>Data Quality Report</h1>
<p><b>File:</b> {html.escape(filename)} &nbsp; <b>Rows:</b> {p['rows']} &nbsp;
<b>Columns:</b> {p['columns']} &nbsp; <b>Duplicate rows:</b> {p['duplicate_rows']}</p>
<h2>Quality Score</h2><ul>{score_rows}</ul>
{''.join(f'<p>{html.escape(line)}</p>' for line in _impact_lines(impact))}
<p>Score formula per category: 100 x (1 - affected rows / applicable rows).
The core score covers completeness, uniqueness, validity and consistency;
outliers are reported separately as an anomaly review score, because a
genuine high-value record is not bad data. Categories with nothing
applicable are excluded and their weight is redistributed proportionally —
never counted as zero.</p>
<h2>Issues ({len(result['issues'])})</h2>
<table><tr><th>Severity</th><th>Column</th><th>Problem</th><th>Likely cause</th>
<th>Business impact</th><th>Suggested fix</th>
<th>Affected spreadsheet rows (sample; header = row 1)</th></tr>{issue_rows}</table>
<p>Outliers are flagged for review only and are never auto-deleted.
This report was generated by the app from the analysis result; the app
itself does not store the uploaded dataset.</p>
</body></html>"""


def excel_report(result: dict, audit_trail=None, impact=None) -> bytes:
    buffer = io.BytesIO()
    summary = pd.DataFrame({"Data Quality Summary": _score_lines(result)})
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        sanitize_for_export(issues_dataframe(result)).to_excel(
            writer, sheet_name="Issues", index=False)
        column_scores = pd.DataFrame([
            {"column": name, "score": v["score"],
             "affected_rows": v["affected_rows"], "rows": v["rows"]}
            for name, v in result.get("per_column_scores", {}).items()])
        column_scores.to_excel(writer, sheet_name="Column Scores", index=False)
        if impact:
            pd.DataFrame([impact]).to_excel(
                writer, sheet_name="Cleaning Impact", index=False)
        if audit_trail:
            sanitize_for_export(pd.DataFrame(audit_trail)).to_excel(
                writer, sheet_name="Audit Trail", index=False)
    return buffer.getvalue()


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def pdf_report(result: dict, filename: str = "dataset", impact=None) -> bytes:
    """Minimal dependency-free PDF: score summary + issue list, paginated."""
    p = result["profile"]
    lines = [
        "Data Quality Report",
        f"File: {filename}   Rows: {p['rows']}   Columns: {p['columns']}",
        "",
        *_score_lines(result),
        *_impact_lines(impact),
        "",
        f"Issues ({len(result['issues'])}):",
    ]
    for i in result["issues"]:
        lines.append(f"[{i['severity'].upper()}] {i['column']}: {i['message']}")
        lines.append(f"  Likely cause: {i['cause']}")
        lines.append(f"  Impact: {i['impact']}")
        lines.append(f"  Fix: {i['fix']}")
        if i["rows"]:
            lines.append(f"  Affected spreadsheet rows (sample, header = row 1): "
                         f"{spreadsheet_rows(i.get('rows_sample') or i['rows'][:10])}")
        lines.append("")
    lines.append("Outliers are flagged for review only, never auto-deleted.")
    lines.append("The app itself does not store the uploaded dataset.")

    # Wrap long lines
    wrapped = []
    for line in lines:
        while len(line) > 105:
            cut = line.rfind(" ", 0, 105)
            cut = cut if cut > 40 else 105
            wrapped.append(line[:cut])
            line = "  " + line[cut:].strip()
        wrapped.append(line)

    pages = [wrapped[i:i + 48] for i in range(0, len(wrapped), 48)] or [[]]
    objects = []
    page_ids = []
    content_ids = []
    next_id = 3
    for _ in pages:
        page_ids.append(next_id)
        content_ids.append(next_id + 1)
        next_id += 2
    font_id = next_id

    objects.append((1, "<< /Type /Catalog /Pages 2 0 R >>"))
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append((2, f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>"))
    for page_id, content_id, page_lines in zip(page_ids, content_ids, pages):
        objects.append((page_id,
                        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                        f"/Contents {content_id} 0 R "
                        f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>"))
        stream = ["BT /F1 10 Tf 40 800 Td 14 TL"]
        for line in page_lines:
            safe = _pdf_escape(line.encode("latin-1", "replace").decode("latin-1"))
            stream.append(f"({safe}) Tj T*")
        stream.append("ET")
        body = "\n".join(stream)
        objects.append((content_id, f"<< /Length {len(body)} >>\nstream\n{body}\nendstream"))
    objects.append((font_id, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"))

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = {}
    for obj_id, body in sorted(objects):
        offsets[obj_id] = out.tell()
        out.write(f"{obj_id} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref_pos = out.tell()
    max_id = max(offsets)
    out.write(f"xref\n0 {max_id + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for obj_id in range(1, max_id + 1):
        out.write(f"{offsets[obj_id]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {max_id + 1} /Root 1 0 R >>\n"
              f"startxref\n{xref_pos}\n%%EOF".encode())
    return out.getvalue()
