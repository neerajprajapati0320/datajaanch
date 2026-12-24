"""Batch/CI mode: analyse a file without the Streamlit UI.

Usage:
    python -m cli data.csv [--key order_id] [--min-score 80]
    datajaanch data.xlsx --json report.json

Exit codes: 0 = analysis completed AND (when --min-score is given)
the quality gate passed; 1 = quality gate FAILED; 2 = the file could
not be read or the requested gate cannot be evaluated. Without
--min-score, exit 0 only means the analysis ran — it is not a quality
pass. Profiling engines (duckdb/chunked) do not compute the core
score, so --min-score with them fails closed (exit 2) instead of
silently succeeding.
"""
import argparse
import json
import sys

from app_state import validate_upload
from engine.analyzer import analyze
from engine.io import read_dataset


def _gate(score, min_score) -> int:
    """0 pass / 1 fail. A missing score never passes a gate."""
    if min_score is None:
        return 0
    if score is None or score < min_score:
        print(f"FAIL: core score {score} is below the required "
              f"{min_score}", file=sys.stderr)
        return 1
    print(f"PASS: core score {score} >= {min_score}")
    return 0


def _maybe_alert(score, alert_below, label) -> None:
    if alert_below is None or score is None or score >= alert_below:
        return
    from engine.important import webhook_alert
    try:
        sent = webhook_alert(
            f"DataJaanch quality alert: {label} scored {score}, "
            f"below the alert threshold {alert_below}.")
    except Exception as exc:  # alert failure must not mask the gate
        print(f"warning: webhook alert failed ({type(exc).__name__})",
              file=sys.stderr)
        return
    if not sent:
        print("warning: alert threshold crossed but no webhook is "
              "configured (DATAJAANCH_WEBHOOK_URL)", file=sys.stderr)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="datajaanch",
        description="Explainable data-quality check for CSV/Excel.")
    parser.add_argument("file", nargs="?", default=None,
                        help="CSV or Excel file to check")
    parser.add_argument("--key", action="append", default=None,
                        help="Unique key column (repeat for composite). "
                             "Default: auto-detect most unique id column.")
    parser.add_argument("--no-key", action="store_true",
                        help="Disable the duplicate-key check")
    parser.add_argument("--min-score", type=float, default=None,
                        help="Fail (exit 1) below this core score")
    parser.add_argument("--json", default=None,
                        help="Write the full result JSON to this path")
    parser.add_argument("--engine", choices=["pandas", "duckdb", "chunked"],
                        default="pandas",
                        help="duckdb/chunked profile large CSV/Parquet "
                             "without loading everything into memory")
    parser.add_argument("--sqlite-table", default=None,
                        help="For a .db/.sqlite file: table to analyse")
    parser.add_argument("--query", default=None,
                        help="Read-only SELECT query for SQLite files")
    parser.add_argument("--batch", default=None, metavar="FOLDER",
                        help="Analyse every data file in a folder; "
                             "exit 1 if any file is below --min-score")
    parser.add_argument("--alert-below", type=float, default=None,
                        help="Send a webhook alert (DATAJAANCH_WEBHOOK_URL) "
                             "when the score is below this value")
    args = parser.parse_args(argv)

    if args.batch:
        from engine.important import batch_analyze, webhook_alert
        report = batch_analyze(args.batch,
                               min_score=args.min_score or 80)
        print(json.dumps(report, indent=2, default=str))
        if args.alert_below is not None:
            below = [f for f in report["files"]
                     if not f["passed"]
                     or (f.get("core_score") is not None
                         and f["core_score"] < args.alert_below)]
            if below:
                try:
                    sent = webhook_alert(
                        f"DataJaanch batch alert in {args.batch}: "
                        + ", ".join(f["file"] for f in below))
                    if not sent:
                        print("warning: alert threshold crossed but "
                              "no webhook is configured "
                              "(DATAJAANCH_WEBHOOK_URL)",
                              file=sys.stderr)
                except Exception as exc:
                    print("warning: webhook alert failed "
                          f"({type(exc).__name__})", file=sys.stderr)
        if not report["all_passed"]:
            print("FAIL: batch quality gate failed", file=sys.stderr)
        return 0 if report["all_passed"] else 1
    if not args.file:
        parser.error("a file is required unless --batch is used")
    if args.engine in ("duckdb", "chunked"):
        if args.min_score is not None or args.alert_below is not None:
            print("error: --engine duckdb/chunked profiles large files "
                  "but does not compute the core quality score, so a "
                  "--min-score/--alert-below gate cannot be evaluated. "
                  "Run the pandas engine for the gate, or drop the "
                  "gate flags for profiling only.", file=sys.stderr)
            return 2
        if args.engine == "duckdb":
            from engine.duckdb_engine import profile_large_file
            profile = profile_large_file(
                args.file, key_columns=args.key)
        else:
            from engine.chunked import analyze_csv_chunks
            profile = analyze_csv_chunks(args.file, key_columns=args.key)
        print(json.dumps(profile, indent=2, default=str))
        print("note: profiling only — no core quality score was "
              "computed, so this is not a quality pass.",
              file=sys.stderr)
        if args.json:
            with open(args.json, "w") as handle:
                json.dump(profile, handle, indent=2, default=str)
        return 0
    if args.file.lower().endswith((".db", ".sqlite", ".sqlite3")):
        from engine.io import infer_types
        from engine.sql_source import read_sqlite
        try:
            frame = read_sqlite(args.file, table=args.sqlite_table,
                                query=args.query)
        except Exception as exc:
            print(f"error: could not read SQLite source "
                  f"({type(exc).__name__}: {exc})", file=sys.stderr)
            return 2
        df = infer_types(
            frame.astype(object).where(frame.notna(), "").astype(str))
        result = analyze(df, key_columns=[] if args.no_key else args.key)
        score = result["scores"]["core_quality_score"]
        print(f"Core quality score: {score} / 100")
        for issue in result["issues"]:
            print(f"[{issue['severity'].upper()}] {issue['column']}: "
                  f"{issue['message']}")
        if args.json:
            with open(args.json, "w") as handle:
                json.dump(result, handle, indent=2, default=str)
        _maybe_alert(score, args.alert_below, args.file)
        return _gate(score, args.min_score)
    with open(args.file, "rb") as handle:
        data = handle.read()
    error = validate_upload(args.file, data)
    if error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        df = read_dataset(args.file, data)
    except Exception as exc:
        print(f"error: could not read file ({type(exc).__name__})",
              file=sys.stderr)
        return 2

    key_columns = [] if args.no_key else args.key
    result = analyze(df, key_columns=key_columns)
    scores = result["scores"]
    print(f"Rows: {result['profile']['rows']}  "
          f"Columns: {result['profile']['columns']}")
    print(f"Core quality score: {scores['core_quality_score']} / 100")
    print(f"Anomaly review score: {scores['anomaly_review_score']} / 100")
    for issue in result["issues"]:
        print(f"[{issue['severity'].upper()}] {issue['column']}: "
              f"{issue['message']}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=2, default=str)
    _maybe_alert(scores["core_quality_score"], args.alert_below,
                 args.file)
    return _gate(scores["core_quality_score"], args.min_score)


if __name__ == "__main__":
    raise SystemExit(main())
