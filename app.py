"""DataJaanch — Streamlit UI.

Data quality: problem, cause, impact, fix.
(Working title during development: DataSentinel AI.)

Privacy, stated accurately: the browser uploads the file to the Streamlit
server, which processes it in memory. On localhost that server is your own
computer, so the data never leaves it. On a cloud deployment the file
travels to that server — do not upload sensitive data there. The app itself
never stores the dataset on disk or sends it to any third party.
"""
import hashlib
import hmac
import json
import logging
import os
import time

import pandas as pd
import streamlit as st

from app_state import file_fingerprint, fix_checkbox_key, reset_cleaning_state, validate_upload
from cleaning.fix_preview import ordered_fixes, preview_sequence, propose_fixes
from cleaning.session import CleaningSession, compare_datasets, replay_history
from engine.analyzer import analyze, detect_key_column
from engine.drift import column_relationships, compare_drift
from engine.io import excel_sheet_names, read_dataset
from engine.type_validation import validate_business_rules
from explanations.ai_assist import (
    explain_anomaly_row,
    llm_narrative,
    narrative_report,
    recommend_fixes,
    root_cause_suggestions,
)
from reports.report_generator import (
    excel_report,
    html_report,
    issues_dataframe,
    pdf_report,
    sanitize_for_export,
    spreadsheet_rows,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("datajaanch")

st.set_page_config(page_title="DataJaanch", layout="wide",
                   page_icon="🔍")

st.markdown("""
<style>
  .block-container {max-width: 1280px; padding-top: 1.6rem;}
  h1 {letter-spacing: -0.02em; color: #0B2E3A;}
  .dj-hero {
    background: linear-gradient(120deg, #0B2E3A 0%, #0F766E 72%,
                                #14919B 100%);
    color: #FFFFFF; border-radius: 16px; padding: 22px 26px;
    margin: 4px 0 18px 0; box-shadow: 0 10px 28px rgba(11,46,58,.18);
  }
  .dj-hero .dj-tag {font-size: 1.28rem; font-weight: 700;
                    line-height: 1.3;}
  .dj-hero .dj-sub {opacity: .88; margin-top: 6px; font-size: .95rem;}
  .dj-chip {display: inline-block; padding: 2px 10px; border-radius: 999px;
            font-size: .78rem; font-weight: 600; margin-right: 6px;}
  .dj-high {background: #FDE8E8; color: #9B1C1C;}
  .dj-medium {background: #FEF3C7; color: #92400E;}
  .dj-review {background: #E0F2FE; color: #075985;}
  .dj-ok {background: #D1FAE5; color: #065F46;}
  div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 14px; padding: 14px 16px;
    box-shadow: 0 2px 10px rgba(11,46,58,.05);
  }
  div[data-testid="stMetricValue"] {color: #0B2E3A; font-weight: 700;
    font-size: 1.55rem; white-space: nowrap; overflow: visible;}
  div[data-testid="stMetricLabel"] {font-size: .82rem;}
  .stTabs [data-baseweb="tab-list"] {gap: 4px;}
  .stTabs [data-baseweb="tab"] {
    background: #FFFFFF; border: 1px solid #E2E8F0;
    border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 600;
  }
  .stTabs [aria-selected="true"] {color: #0F766E;
    border-bottom: 3px solid #0F766E;}
  section[data-testid="stSidebar"] {background: #FFFFFF;
    border-right: 1px solid #E2E8F0;}
  .stButton > button, .stDownloadButton > button {
    border-radius: 10px; font-weight: 600;}
  div[data-testid="stExpander"] {background: #FFFFFF;
    border: 1px solid #E2E8F0; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

EXAMPLE_PASSWORD = "change-me-to-a-long-random-password"
MAX_PASSWORD_ATTEMPTS = 5
LOCKOUT_SECONDS = 60


def _required_password():
    """Optional deployment password: Streamlit secrets first, then the
    DATAJAANCH_PASSWORD environment variable. Unset = open (local use).
    The example file's placeholder password is never accepted."""
    try:
        secret = st.secrets.get("app_password")
    except Exception:
        secret = None
    password = (secret or os.environ.get("DATAJAANCH_PASSWORD")
                or os.environ.get("DATASENTINEL_PASSWORD"))
    if password == EXAMPLE_PASSWORD:
        return None
    return password


_password = _required_password()
if _password and not st.session_state.get("authenticated"):
    st.title("DataJaanch")
    locked_until = st.session_state.get("password_locked_until", 0)
    if time.time() < locked_until:
        st.error("Too many wrong attempts. Try again in a minute.")
        st.stop()
    entered = st.text_input("Password", type="password")
    if st.button("Unlock"):
        # Bytes comparison: non-ASCII passwords must not crash.
        if hmac.compare_digest(entered.encode(), str(_password).encode()):
            st.session_state["authenticated"] = True
            st.session_state["password_attempts"] = 0
            st.rerun()
        else:
            attempts = st.session_state.get("password_attempts", 0) + 1
            st.session_state["password_attempts"] = attempts
            if attempts >= MAX_PASSWORD_ATTEMPTS:
                st.session_state["password_locked_until"] = \
                    time.time() + LOCKOUT_SECONDS
                st.session_state["password_attempts"] = 0
                st.error("Too many wrong attempts. Locked for a minute.")
            else:
                st.error("Wrong password.")
    st.stop()

st.title("DataJaanch")
st.markdown(
    '<div class="dj-hero"><div class="dj-tag">Data quality — problem, '
    'cause, impact, fix.</div><div class="dj-sub">Intelligent data '
    'quality and anomaly detection that explains why a problem likely '
    'happened, what it affects, and lets you approve every fix with a '
    'full audit trail.</div></div>', unsafe_allow_html=True)
with st.expander("Privacy — where your data goes"):
    st.write("Your browser uploads the file to the Streamlit server, "
             "which processes it in memory. Running locally "
             "(localhost), that server is your own computer and the "
             "data never leaves it. On a cloud deployment the file "
             "travels to that server, so do not upload sensitive data "
             "there. The app itself never stores your dataset or "
             "sends it to any third party.")


@st.cache_data(show_spinner=False)
def cached_analyze(cache_key: str, _df: pd.DataFrame, key_columns: tuple,
                   config_json: str) -> dict:
    """Analysis cached on file fingerprint + config hash: checkbox clicks
    and other reruns do not re-run the whole engine."""
    return analyze(_df, key_columns=list(key_columns),
                   config=json.loads(config_json))


@st.cache_data(show_spinner=False)
def cached_previews(cache_key: str, _df: pd.DataFrame, fixes_json: str,
                    approved: tuple, choices_json: str,
                    placeholders_json: str) -> dict:
    fixes = json.loads(fixes_json)
    return preview_sequence(
        _df, fixes, list(approved),
        category_choices=json.loads(choices_json),
        placeholders=json.loads(placeholders_json))


def parse_placeholders(text: str) -> dict:
    """'UNKNOWN, -999' = all columns; 'amount:-999, status:UNKNOWN'
    = per-column."""
    placeholders = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            col, value = part.split(":", 1)
            placeholders.setdefault(col.strip(), []).append(value.strip())
        else:
            placeholders.setdefault("*", []).append(part)
    return placeholders


def parse_role_overrides(text: str) -> dict:
    """'contact=phone, txn_ref=id' — user corrects role detection."""
    overrides = {}
    for part in text.split(","):
        if "=" in part:
            col, role = part.split("=", 1)
            overrides[col.strip()] = role.strip().lower()
    return overrides


uploaded = st.file_uploader(
    "Upload a CSV, Excel, Parquet, JSON or SQLite file (max 50 MB)",
    type=["csv", "tsv", "xlsx", "xls", "parquet", "json", "jsonl",
          "db", "sqlite", "sqlite3"])
use_sample = st.button("Or try the sample sales dataset (with planted errors)")

df = None
filename = "dataset"
raw = None
if uploaded is not None:
    filename = uploaded.name
    raw = uploaded.getvalue()
    error = validate_upload(filename, raw)
    if error:
        st.error(error)
        st.stop()
    if reset_cleaning_state(st.session_state, file_fingerprint(filename, raw)):
        st.session_state.pop("cleaning_session", None)
        st.session_state.pop("generated_reports", None)
    sheet = None
    sqlite_table = None
    if filename.lower().endswith((".db", ".sqlite", ".sqlite3")):
        import tempfile

        from engine.sql_source import profile_sqlite, sqlite_tables
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            tmp.write(raw)
            st.session_state["sqlite_path"] = tmp.name
        tables = sqlite_tables(st.session_state["sqlite_path"])
        st.sidebar.write("Database profile:")
        st.sidebar.json(profile_sqlite(st.session_state["sqlite_path"]))
        sqlite_table = st.sidebar.selectbox("SQLite table", tables)
    if filename.lower().endswith((".xlsx", ".xls")):
        try:
            sheets = excel_sheet_names(raw)
        except Exception:
            sheets = []
        if len(sheets) > 1:
            sheet = st.sidebar.selectbox("Excel sheet", sheets)
    header_row = st.sidebar.number_input(
        "Header row (1 = first row)", min_value=1, value=1, step=1) - 1
    try:
        if sqlite_table:
            from engine.sql_source import read_sqlite
            df = read_sqlite(st.session_state["sqlite_path"],
                             table=sqlite_table)
            df = df.astype(object).where(df.notna(), "").astype(str)
            from engine.io import infer_types
            df = infer_types(df)
        else:
            df = read_dataset(filename, raw, sheet=sheet,
                              header_row=int(header_row))
    except Exception as exc:
        log.warning("read failed: %s", type(exc).__name__)
        st.error(f"Could not read this file ({type(exc).__name__}). "
                 f"Please check it is a valid CSV/Excel file with a header row.")
        st.stop()
elif use_sample or st.session_state.get("sample_loaded"):
    st.session_state["sample_loaded"] = True
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "sample_data", "sales_sample.csv")
    with open(sample_path, "rb") as fh:
        raw = fh.read()
    if reset_cleaning_state(st.session_state,
                            file_fingerprint("sales_sample.csv", raw)):
        st.session_state.pop("cleaning_session", None)
        st.session_state.pop("generated_reports", None)
    df = read_dataset("sales_sample.csv", raw)
    filename = "sales_sample.csv"

if df is None:
    st.write("Upload a file to see its quality score, problems with likely "
             "causes and business impact, and safe fix previews.")
    st.stop()

if len(df) > 100_000:
    st.warning(f"This file has {len(df):,} rows. Analysis is benchmarked "
               f"up to 1M rows (see README) but may take a while; "
               f"results are cached between clicks.")

# --- Configuration (sidebar): your rules, your data knowledge ---
st.sidebar.header("Validation settings")
phone_country = st.sidebar.selectbox("Phone validation", ["India", "Generic"])
date_format = st.sidebar.selectbox(
    "Date format in file",
    ["Auto-detect", "DD/MM/YYYY", "MM/DD/YYYY"])
custom_placeholders = st.sidebar.text_input(
    "Custom missing-value placeholders",
    help="Comma separated for all columns (UNKNOWN, -999), or per "
         "column: amount:-999, status:UNKNOWN. Numeric sentinels are "
         "never assumed missing without this.")
role_override_text = st.sidebar.text_input(
    "Column role overrides (optional)",
    help="Correct role detection, e.g. contact=phone, txn_ref=id. "
         "Roles: email, phone, id, zip, amount, date, age, quantity, "
         "location, name, other.")
business_rules_text = st.sidebar.text_area(
    "Business rules (JSON, optional)",
    placeholder='{"amount": {"min": 0, "max": 100000}, '
                '"status": {"allowed": ["Paid", "Pending"]}}')
business_rules = None
if business_rules_text.strip():
    try:
        parsed_rules = json.loads(business_rules_text)
    except json.JSONDecodeError:
        st.sidebar.error("Business rules JSON is invalid — ignoring it.")
        parsed_rules = None
    if parsed_rules is not None:
        business_rules, rule_errors = validate_business_rules(parsed_rules)
        for rule_error in rule_errors:
            st.sidebar.error(rule_error)

default_key = detect_key_column(df)
key_columns = st.sidebar.multiselect(
    "Unique key column(s) — empty means no key check",
    list(df.columns),
    default=[default_key] if default_key else [])
optional_columns = st.sidebar.multiselect(
    "Optional columns (empty is OK, e.g. notes)", list(df.columns))
allow_future = st.sidebar.multiselect(
    "Columns where future dates are correct (due/expiry/delivery)",
    list(df.columns))
allow_negative = st.sidebar.multiselect(
    "Columns where negative values are correct (refunds)",
    list(df.columns))

config = {
    "phone_country": "IN" if phone_country == "India" else "generic",
    "date_dayfirst": {"Auto-detect": None, "DD/MM/YYYY": True,
                      "MM/DD/YYYY": False}[date_format],
    "placeholders": parse_placeholders(custom_placeholders),
    "business_rules": business_rules,
    "optional_columns": list(optional_columns),
    "allow_future_columns": list(allow_future),
    "allow_negative_columns": list(allow_negative),
    "column_roles": parse_role_overrides(role_override_text),
}
config_json = json.dumps(config, sort_keys=True, default=str)
fingerprint = st.session_state.get("file_fingerprint", filename)
cache_key = hashlib.sha256(
    f"{fingerprint}|{config_json}|{key_columns}".encode()).hexdigest()
result = cached_analyze(cache_key, df, tuple(key_columns), config_json)
profile, scores = result["profile"], result["scores"]

(tab_dashboard, tab_cleaning, tab_anomaly, tab_profiler,
 tab_ai, tab_unique, tab_advanced) = st.tabs(
    ["Data Quality Dashboard", "Cleaning Studio",
     "Anomaly Explorer", "Column Profiler", "AI Insights",
     "Unique Features", "Advanced Features"])

with tab_dashboard:
    st.subheader("Data preview")
    st.dataframe(df.head(20), width="stretch")
    st.subheader("Quality score")
    cols = st.columns(5)
    cols[0].metric("Core quality score",
                   f"{scores['core_quality_score']} / 100")
    anomaly = scores["anomaly_review_score"]
    cols[1].metric("Anomaly review score",
                   f"{anomaly} / 100" if anomaly is not None else "N/A")
    cols[2].metric("Rows", profile["rows"])
    cols[3].metric("Columns", profile["columns"])
    cols[4].metric("Issues found", len(result["issues"]))
    _core = scores["core_quality_score"] or 0
    st.progress(min(max(_core / 100, 0.0), 1.0),
                text=f"Core quality {_core}/100 — "
                     + ("excellent" if _core >= 95 else
                        "good" if _core >= 85 else
                        "needs attention" if _core >= 70 else
                        "poor — fix before trusting reports"))
    _sev = {}
    for _issue in result["issues"]:
        _sev[_issue["severity"]] = _sev.get(_issue["severity"], 0) + 1
    st.markdown(
        "".join(
            f'<span class="dj-chip dj-{name}">{name}: '
            f'{_sev.get(name, 0)}</span>'
            for name in ("high", "medium", "review"))
        + ('<span class="dj-chip dj-ok">clean checks pass</span>'
           if not result["issues"] else ""),
        unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{
        "Category": name.title(),
        "Score": c["score"],
        "Affected rows": c["affected"], "Checked rows": c["applicable"],
        "Effective weight %": c["effective_weight"]
        if c["in_core_score"] else None,
    } for name, c in scores["categories"].items()]), width="stretch")
    cell_completeness = result["metrics"]["completeness"].get(
        "cell_completeness")
    st.caption("Category score = % of checked rows clean in that category. "
               "Outliers are a separate anomaly review score — a genuine "
               "high-value record is not bad data."
               + (f" Cell-based completeness: {cell_completeness}%."
                  if cell_completeness is not None else ""))
    st.subheader("Per-column quality score")
    st.dataframe(pd.DataFrame([
        {"Column": name, "Score": v["score"],
         "Affected rows": v["affected_rows"], "Rows": v["rows"]}
        for name, v in result["per_column_scores"].items()]),
        width="stretch")
    st.subheader("Problems, likely causes and business impact")
    if not result["issues"]:
        st.success("No issues found by the current checks. "
                   "That is not a guarantee the data is "
                   "correct — only that these rules passed.")
    for issue in result["issues"]:
        with st.expander(
                f"[{issue['severity'].upper()}] {issue['column']} — "
                f"{issue['message']}"):
            st.write(f"**Likely cause:** {issue['cause']}")
            st.write(f"**Business impact:** {issue['impact']}")
            st.write(f"**Suggested fix:** {issue['fix']}")
            if issue["rows"]:
                st.write("**Affected spreadsheet rows (sample; header is "
                         f"row 1):** {spreadsheet_rows(issue['rows_sample'])}"
                         f" — {len(issue['rows'])} row(s) total, full list "
                         "in the download below.")
    if result["issues"]:
        st.download_button(
            "Download all affected rows (CSV)",
            sanitize_for_export(issues_dataframe(result))
            .to_csv(index=False).encode(),
            "affected_rows.csv", "text/csv")
        flagged = sorted({r for i in result["issues"] for r in i["rows"]
                          if isinstance(r, int) and r in df.index})
        if flagged:
            st.download_button(
                "Download flagged rows from your file (CSV)",
                sanitize_for_export(df.loc[flagged])
                .to_csv(index=False).encode(),
                "flagged_rows.csv", "text/csv")

with tab_cleaning:
    st.subheader("Fix preview & approval")
    st.write("Nothing changes without your approval. Outliers and missing "
             "rows are never auto-fixed. The original file stays untouched; "
             "every approved change gets a unique audit ID, and the last "
             "operation can be rolled back. PII values are redacted in "
             "the audit trail for every fix.")
    if "cleaning_session" not in st.session_state:
        st.session_state["cleaning_session"] = CleaningSession(
            df, config=config)
    session = st.session_state["cleaning_session"]
    session.config = json.loads(config_json)  # history uses latest config
    working = session.current
    if session.history:
        working_key = hashlib.sha256(
            f"{cache_key}|{len(session.history)}|"
            f"{session.history[-1]['operation_id']}".encode()).hexdigest()
        working_result = cached_analyze(
            working_key, working, tuple(key_columns), config_json)
    else:
        working_result = result  # nothing cleaned yet: reuse, don't redo
    fixes = ordered_fixes(propose_fixes(
        working, working_result["issues"],
        placeholders=config["placeholders"]))

    category_choices = {}
    for fix in fixes:
        for group in fix.get("groups", []):
            options = list(group["spellings"].keys())
            chosen = st.selectbox(
                f"'{fix['column']}': keep which spelling for {options}?",
                options, index=options.index(group["canonical"]),
                key=f"choice::{fingerprint}::{fix['id']}::"
                    f"{group['normalised']}")
            category_choices.setdefault(fix["column"], {})[
                group["normalised"]] = chosen

    checkbox_keys = {f["id"]: fix_checkbox_key(fingerprint, f["id"])
                     for f in fixes}
    st.session_state["fix_checkbox_keys"] = list(checkbox_keys.values())
    pre_approved = [f["id"] for f in fixes
                    if st.session_state.get(checkbox_keys[f["id"]])]
    preview_key = hashlib.sha256(
        f"{cache_key}|{len(session.history)}|{sorted(pre_approved)}|"
        f"{json.dumps(category_choices, sort_keys=True)}".encode()
    ).hexdigest()
    previews = cached_previews(
        preview_key, working,
        json.dumps([{k: v for k, v in f.items() if k != "groups"}
                    for f in fixes]),
        tuple(sorted(pre_approved)),
        json.dumps(category_choices),
        json.dumps(config["placeholders"]))
    approved_ids = []
    for fix in fixes:
        preview = previews[fix["id"]]
        if st.checkbox(f"{fix['title']} — {preview['affected']} change(s)",
                       key=checkbox_keys[fix["id"]]):
            approved_ids.append(fix["id"])
        st.caption(fix["description"])
        if preview["sample_changes"]:
            st.dataframe(pd.DataFrame(preview["sample_changes"])[
                ["row_index", "column", "original_value", "updated_value",
                 "reason"]], width="stretch")

    action_cols = st.columns(2)
    if fixes and action_cols[0].button("Apply approved fixes"):
        entries = session.apply(fixes, approved_ids,
                                category_choices=category_choices,
                                placeholders=config["placeholders"],
                                config=config)
        after_result = analyze(session.current,
                               key_columns=list(key_columns), config=config)
        impact = compare_datasets(df, session.current, result, after_result,
                                  audit_trail=session.audit_trail)
        st.session_state["last_impact"] = impact
        st.session_state.pop("generated_reports", None)
        # No st.rerun(): it would wipe this message before the user sees
        # it, and the cleaned-data section below renders in this same run.
        _remaining = impact.get("issues_remaining") or []
        _msg = (f"Fixes applied. {len(entries)} change(s) recorded. "
                f"Core score {impact['core_score_before']} -> "
                f"{impact['core_score_after']} / 100. "
                f"{len(_remaining)} issue(s) still remain — applying "
                "fixes is not by itself a quality pass.")
        if (impact.get("core_score_change") or 0) < 0 or _remaining:
            st.warning(_msg)
        else:
            st.success(_msg)
    if action_cols[1].button("Undo / rollback last cleaning operation"):
        if session.undo():
            st.session_state.pop("last_impact", None)
            st.session_state.pop("generated_reports", None)
            st.success("Rolled back.")
        else:
            st.info("Nothing to undo.")

    if "last_impact" in st.session_state:
        impact = st.session_state["last_impact"]
        st.subheader("Before / After comparison")
        impact_cols = st.columns(4)
        impact_cols[0].metric(
            "Core score (after)",
            f"{impact.get('core_score_after')} / 100",
            delta=f"{impact.get('core_score_change'):+.2f} vs before "
                  f"({impact.get('core_score_before')})"
            if impact.get("core_score_change") is not None else None)
        impact_cols[1].metric(
            "Rows", f"{impact['rows_before']:,} -> "
                    f"{impact['rows_after']:,}")
        impact_cols[2].metric("Values changed",
                              impact["values_changed"])
        impact_cols[3].metric(
            "Issues", f"{impact.get('issues_before', '?')} -> "
                      f"{impact.get('issues_after', '?')}")
        if impact.get("categories"):
            st.write("**Category scores — before vs after**")
            st.dataframe(pd.DataFrame(impact["categories"]),
                         width="stretch")
        _ba_cols = st.columns(2)
        with _ba_cols[0]:
            st.write("**Resolved**")
            if impact.get("issues_resolved"):
                st.dataframe(pd.DataFrame(impact["issues_resolved"]),
                             width="stretch")
            else:
                st.write("No issue fully resolved yet.")
        with _ba_cols[1]:
            st.write("**Still remaining**")
            if impact.get("issues_remaining"):
                st.dataframe(pd.DataFrame(impact["issues_remaining"]),
                             width="stretch")
            else:
                st.write("Nothing remaining — dataset is clean.")
        if impact.get("changed_cell_samples"):
            st.write("**Changed cells (sample, PII redacted)**")
            st.dataframe(pd.DataFrame(impact["changed_cell_samples"]),
                         width="stretch")
        _side = st.columns(2)
        with _side[0]:
            st.write("**Before (original)**")
            st.dataframe(df.head(10), width="stretch")
        with _side[1]:
            st.write("**After (cleaned)**")
            st.dataframe(session.current.head(10), width="stretch")
    if session.history:
        st.subheader("Cleaned data")
        st.dataframe(session.current.head(20), width="stretch")
        download_cols = st.columns(2)
        download_cols[0].download_button(
            "Download cleaned CSV (raw values)",
            session.current.to_csv(index=False).encode(),
            "cleaned_data_raw.csv", "text/csv")
        download_cols[1].download_button(
            "Download cleaned CSV (Excel-safe)",
            sanitize_for_export(session.current).to_csv(index=False).encode(),
            "cleaned_data_excel_safe.csv", "text/csv")
        st.subheader("Audit trail")
        st.dataframe(pd.DataFrame(session.audit_trail), width="stretch")
        st.download_button(
            "Download audit trail CSV",
            sanitize_for_export(pd.DataFrame(session.audit_trail))
            .to_csv(index=False).encode(),
            "audit_trail.csv", "text/csv")
        st.download_button("Download cleaning history (JSON, reproducible)",
                           session.history_json().encode(),
                           "cleaning_history.json", "application/json")

    st.subheader("Replay a saved cleaning history")
    history_file = st.file_uploader(
        "Upload cleaning_history.json (replays on the current dataset)",
        type=["json"], key="history_upload")
    if history_file is not None and st.button("Replay history"):
        try:
            replayed = replay_history(df, history_file.getvalue().decode())
            if replayed["final_match"]:
                st.success(
                    f"Replay verified: {replayed['operations_replayed']} "
                    "operation(s) reproduced the recorded final dataset "
                    "exactly.")
            else:
                st.warning("Replay finished but the final fingerprint "
                           "does not match the history.")
            st.dataframe(replayed["cleaned"].head(20), width="stretch")
        except Exception as exc:
            st.error(f"Could not replay this history: {exc}")

    st.subheader("Reports")
    st.write("Reports are generated on demand (not on every click) and "
             "include the cleaning impact when fixes were applied.")
    if st.button("Generate reports"):
        impact = st.session_state.get("last_impact")
        st.session_state["generated_reports"] = {
            "html": html_report(result, filename, impact=impact).encode(),
            "excel": excel_report(result, session.audit_trail,
                                  impact=impact),
            "pdf": pdf_report(result, filename, impact=impact),
        }
    if "generated_reports" in st.session_state:
        reports = st.session_state["generated_reports"]
        report_cols = st.columns(3)
        report_cols[0].download_button(
            "HTML report", reports["html"],
            "data_quality_report.html", "text/html")
        report_cols[1].download_button(
            "Excel report", reports["excel"], "data_quality_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        report_cols[2].download_button(
            "PDF report", reports["pdf"],
            "data_quality_report.pdf", "application/pdf")

with tab_anomaly:
    st.subheader("Anomaly Explorer")
    st.write("Outliers and fuzzy near-duplicates are flagged for review "
             "only — never auto-deleted or auto-merged.")
    anomalies = [i for i in result["issues"]
                 if i["check"] in ("outlier", "row_anomaly",
                                   "fuzzy_duplicate_values")]
    if not anomalies:
        st.info("No anomalies flagged by the current checks.")
    for issue in anomalies:
        with st.expander(
                f"[{issue['severity'].upper()}] {issue['column']} — "
                f"{issue['message']}"):
            st.write(f"**Possible causes:** {issue['cause']}")
            st.write(f"**Impact if it is an error:** {issue['impact']}")
            if issue["rows"]:
                st.write("**Spreadsheet rows (sample):** "
                         f"{spreadsheet_rows(issue['rows_sample'])}")
    numeric_cols = list(df.select_dtypes(include="number").columns)
    if numeric_cols:
        chosen = st.selectbox("Numeric column distribution", numeric_cols)
        counts, _ = pd.cut(df[chosen].dropna(), bins=10, retbins=True)
        hist = (counts.value_counts().sort_index().rename_axis("range")
                .reset_index(name="rows"))
        hist["range"] = hist["range"].astype(str)
        st.bar_chart(hist.set_index("range"))

with tab_profiler:
    st.subheader("Column Profiler")
    st.dataframe(pd.DataFrame(profile["column_profiles"]), width="stretch")
    if numeric_cols:
        st.subheader("Numeric summary")
        st.dataframe(df[numeric_cols].describe().T, width="stretch")


with tab_ai:
    st.subheader("AI Insights (suggestions — engine stays the truth)")
    st.write("Generated locally from aggregate results. No raw data is "
             "sent anywhere; the optional LLM rewrite receives only "
             "scores and issue counts, and only when you opt in.")
    st.markdown(narrative_report(result))
    st.subheader("Evidence-based insights")
    st.write("Every claim below carries its evidence, the method that "
             "produced it, and a confidence level. No evidence, no "
             "claim.")
    from explanations.ai_assist import evidence_insights
    st.dataframe(pd.DataFrame(evidence_insights(df, result))[
        ["insight", "evidence", "method", "confidence",
         "recommended_action"]], width="stretch")
    st.subheader("Root-cause suggestions")
    suggestions = root_cause_suggestions(df, result)
    if suggestions:
        for suggestion in suggestions:
            st.write(f"- ({suggestion['confidence']} confidence) "
                     f"{suggestion['hypothesis']}")
    else:
        st.write("No concentration pattern found.")
    st.subheader("Recommended fix order (you still approve each fix)")
    st.dataframe(pd.DataFrame(recommend_fixes(fixes, previews)),
                 width="stretch")
    anomaly_rows = [r for i in result["issues"]
                    if i["check"] in ("outlier", "row_anomaly")
                    for r in i["rows"][:1]]
    if anomaly_rows:
        st.subheader("Why is this row unusual?")
        explanation = explain_anomaly_row(df, anomaly_rows[0])
        st.write(f"Row index {explanation['row_index']}: biggest "
                 "contributors (z-score vs column average)")
        st.dataframe(pd.DataFrame(explanation["contributions"]),
                     width="stretch")
    st.subheader("Column relationships")
    relationships = column_relationships(df)
    if relationships["correlations"]:
        st.dataframe(pd.DataFrame(relationships["correlations"]),
                     width="stretch")
    if relationships["functional_dependencies"]:
        st.dataframe(
            pd.DataFrame(relationships["functional_dependencies"]),
            width="stretch")
    if not relationships["correlations"] and \
            not relationships["functional_dependencies"]:
        st.write("No strong relationships detected.")
    st.subheader("Data drift vs a reference file")
    reference_file = st.file_uploader(
        "Upload the older/reference version of this dataset",
        type=["csv", "xlsx", "parquet"], key="drift_reference")
    if reference_file is not None:
        try:
            reference_df = read_dataset(reference_file.name,
                                        reference_file.getvalue())
            drift = compare_drift(reference_df, df)
            st.write(f"Reference {drift['reference_rows']:,} rows vs "
                     f"current {drift['current_rows']:,} rows. "
                     f"Drifted columns: "
                     f"{drift['drifted_columns'] or 'none'}")
            st.dataframe(pd.DataFrame(drift["columns"]).T,
                         width="stretch")
        except Exception as exc:
            st.error(f"Could not compare: {type(exc).__name__}")
    st.subheader("Optional LLM narrative (explicit opt-in)")
    st.write("Needs DATAJAANCH_LLM_URL + DATAJAANCH_LLM_MODEL in the "
             "server environment. Only aggregate scores/counts are "
             "sent — never raw values or PII.")
    if st.button("Rewrite narrative with LLM"):
        try:
            st.markdown(llm_narrative(result))
        except Exception as exc:
            st.info(str(exc))


with tab_unique:
    from engine.unique import (
        contract_to_json,
        cost_estimate,
        dpdp_risk,
        english_narrative,
        fixes_to_python_code,
        generate_contract,
        simulate_fix_scores,
        validate_contract,
        whatsapp_summary,
    )
    st.subheader("What-if: how much will each fix raise the score?")
    st.write("This is a simulation — your real data does not change. "
             "Approval stays with you.")
    if st.button("Simulate score gain"):
        st.dataframe(pd.DataFrame(simulate_fix_scores(
            df, fixes, result, config=config,
            key_columns=key_columns)), width="stretch")
    st.subheader("Cost of bad data (estimate)")
    per_record = st.number_input(
        "Cost of one bad record (Rs) — rework, failed delivery, "
        "support", min_value=0.0, value=50.0, step=10.0)
    cost = cost_estimate(result, per_record)
    st.metric("Bad records", cost["bad_records"])
    st.metric("Estimated cost (Rs)",
              f"{cost['estimated_monthly_cost']:,.0f}")
    st.caption(cost["note"])
    st.subheader("DPDP / personal-data risk")
    risk = dpdp_risk(df)
    st.metric("DPDP readiness", f"{risk['dpdp_readiness_score']}/100 "
              f"({risk['level']})")
    if risk["personal_data_columns"]:
        st.dataframe(pd.DataFrame(risk["personal_data_columns"]),
                     width="stretch")
    for item in risk["checklist"]:
        st.write(f"- {item}")
    st.caption(risk["note"])
    st.subheader("Report (Advanced English)")
    st.markdown(english_narrative(result))
    st.subheader("Manager summary (WhatsApp-ready)")
    st.code(whatsapp_summary(result, cost), language=None)
    st.subheader("Turn fixes into Python code")
    st.write("A ready pandas script of your approved fixes — drop it "
             "into your own pipeline.")
    code_text = fixes_to_python_code(fixes, approved_ids)
    st.code(code_text, language="python")
    st.download_button("Download cleaning_steps.py", code_text,
                       file_name="cleaning_steps.py")
    st.subheader("Data contract (automatic)")
    st.write("Generate a contract from this data and validate the "
             "next file against it — no hand-written rules.")
    contract = generate_contract(df, result)
    st.download_button("Download data_contract.json",
                       contract_to_json(contract),
                       file_name="data_contract.json")
    contract_file = st.file_uploader(
        "Upload a contract JSON to validate this data",
        type=["json"], key="contract_upload")
    if contract_file is not None:
        try:
            import json as _json
            uploaded_contract = _json.loads(
                contract_file.getvalue().decode("utf-8"))
            verdict = validate_contract(df, uploaded_contract)
            if verdict["passed"]:
                st.success("Contract PASS — the data matches the "
                           "contract.")
            else:
                st.error("Contract FAIL:")
                st.dataframe(pd.DataFrame(verdict["violations"]),
                             width="stretch")
        except Exception as exc:
            st.error(f"Could not read the contract: {type(exc).__name__}")


with tab_advanced:
    from engine.advanced import best_plan, english_answer, india_checks, join_doctor, ml_readiness, record_run
    st.subheader("Ask in English")
    question = st.text_input(
        "Type a question — for example: what is the score / what is "
        "the biggest problem / how many duplicates", key="english_q")
    if question:
        st.info(english_answer(question, df, result))
    st.subheader("ML Readiness — is the data ready for a model?")
    target = st.selectbox("Choose the target column",
                          list(df.columns), key="ml_target")
    if st.button("Check ML readiness"):
        readiness = ml_readiness(df, target)
        st.metric("ML readiness",
                  f"{readiness['ml_readiness_score']}/100 "
                  f"({readiness['verdict']})")
        for finding in readiness["findings"]:
            st.write(f"- [{finding['severity']}] {finding['detail']}")
        if not readiness["findings"]:
            st.write("No ML risks found.")
    st.subheader("Join Doctor — before joining two tables")
    join_file = st.file_uploader(
        "Upload the second table (CSV/Excel/Parquet)",
        type=["csv", "xlsx", "parquet"], key="join_file")
    if join_file is not None:
        try:
            right_df = read_dataset(join_file.name,
                                    join_file.getvalue())
            common = [c for c in df.columns if c in right_df.columns]
            if common:
                join_key = st.selectbox("Join key", common,
                                        key="join_key")
                report = join_doctor(df, right_df, join_key)
                st.metric("Verdict", report["verdict"])
                st.json(report)
            else:
                st.warning("The two tables share no common column.")
        except Exception as exc:
            st.error(f"Join check failed: {type(exc).__name__}")
    st.subheader("Best plan — the strongest fix combination")
    st.write("Every combination is simulated; the plan with the best "
             "score gain at the lowest risk is recommended. You "
             "still approve it.")
    if st.button("Find the best plan"):
        plan = best_plan(df, fixes, result, config=config,
                         key_columns=key_columns)
        st.write(f"Score can go from {plan['score_now']} to "
                 f"{plan['score_after']} "
                 f"(+{plan['gain']}, risk {plan['risk']})")
        for title in plan["titles"]:
            st.write(f"- {title}")
    st.subheader("India checks — GSTIN + PIN/state")
    india = india_checks(df)
    if india:
        for finding in india:
            st.write(f"- {finding['detail']}")
    else:
        st.write("No GSTIN/PIN problems found (or those columns are "
                 "not present).")
    st.subheader("Score history")
    if st.button("Save this run to history"):
        history = record_run(result, fingerprint)
        if history["score_change_vs_last"] is not None:
            st.write("Score change vs last run: "
                     f"{history['score_change_vs_last']:+.2f}")
        st.dataframe(pd.DataFrame(history["history"]),
                     width="stretch")
    st.subheader("Row-level diff vs an older version")
    diff_file = st.file_uploader(
        "Upload the older version of this dataset",
        type=["csv", "xlsx", "parquet"], key="diff_file")
    if diff_file is not None:
        try:
            from engine.important import row_diff
            old_df = read_dataset(diff_file.name, diff_file.getvalue())
            common_keys = [c for c in df.columns if c in old_df.columns]
            diff_key = st.selectbox("Diff key", common_keys,
                                    key="diff_key")
            diff = row_diff(old_df, df, diff_key)
            st.write(f"Added {diff['added_count']}, removed "
                     f"{diff['removed_count']}, changed "
                     f"{diff['changed_count']}, unchanged "
                     f"{diff['unchanged_count']}")
            if diff["changed"]:
                st.json(diff["changed"][:10])
        except Exception as exc:
            st.error(f"Diff failed: {type(exc).__name__}")
    st.subheader("Time-series, fairness and anonymity checks")
    from engine.important import fairness_check, k_anonymity, make_certificate, time_series_checks
    date_cols = [c for c in df.columns
                 if "date" in str(c).lower()
                 or "time" in str(c).lower()]
    if date_cols:
        ts = time_series_checks(df, date_cols[0])
        st.write(f"Time series ({ts['date_column']}): "
                 f"{ts['valid_dates']} valid dates, "
                 f"{ts['duplicate_timestamps']} duplicate timestamps, "
                 f"range {ts['range'][0]} to {ts['range'][1]}")
        for finding in ts["findings"]:
            st.write(f"- {finding}")
    group_col = st.selectbox("Fairness: group column",
                             list(df.columns), key="fair_group")
    outcome_col = st.selectbox("Fairness: outcome column",
                               list(df.columns), key="fair_outcome")
    if st.button("Check fairness"):
        try:
            fair = fairness_check(df, group_col, outcome_col)
            st.write(f"Disparity ratio: {fair['disparity_ratio']} — "
                     f"{fair['verdict']}")
            st.json(fair["groups"])
        except Exception as exc:
            st.error(f"Fairness check failed: {type(exc).__name__}")
    quasi = st.multiselect(
        "k-anonymity: quasi-identifier columns (age, city, gender...)",
        list(df.columns), key="quasi_cols")
    if quasi:
        anon = k_anonymity(df, quasi)
        st.write(f"k = {anon['k']} ({anon['risk']} risk). "
                 f"{anon['advice']}")
    st.subheader("Quality certificate (hash-signed)")
    certificate = make_certificate(result, fingerprint)
    st.json(certificate)
    st.download_button(
        "Download certificate.json",
        json.dumps(certificate, indent=2),
        file_name="datajaanch_certificate.json")
