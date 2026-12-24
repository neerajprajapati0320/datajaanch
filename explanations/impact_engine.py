"""Rule-based explanation engine: likely cause + business impact + fix.

Causes are always stated as *likely* — data alone cannot prove why a problem
happened. Impact is written for the column's business role, so a duplicate
order_id talks about double-counted revenue, not generic 'bad data'.
"""
from engine.common import column_role

ROLE_IMPACT = {
    "amount": "Totals, revenue and averages computed from this column will be wrong.",
    "id": "Records cannot be matched or joined reliably; counts may double up.",
    "date": "Time-based reports, trends and ageing calculations will be wrong.",
    "email": "These customers cannot be reached by email campaigns or invoices.",
    "phone": "These customers cannot be contacted by call or WhatsApp.",
    "age": "Age-based segmentation and eligibility checks will misclassify people.",
    "quantity": "Stock and fulfilment numbers will not reconcile.",
    "location": "Region-wise reports will split one place into several buckets.",
    "name": "Customer matching and deduplication become unreliable.",
    "other": "Any report or model using this column inherits the error.",
}


def explain(issue: dict) -> dict:
    check = issue["check"]
    role = column_role(issue["column"])
    impact = ROLE_IMPACT.get(role, ROLE_IMPACT["other"])

    table = {
        "mixed_types": (
            "Likely cause: free-text entry in a numeric field, or two systems writing different formats.",
            "Sums, averages and models silently skip or fail on the text values. " + impact,
            "Decide the column's true type, convert safely, and validate at entry.",
        ),
        "infinite_values": (
            "Likely cause: division by zero or an overflow in the source calculation.",
            "One infinite value destroys every average and total for the column.",
            "Find the calculation that produced it; treat as missing only with approval.",
        ),
        "boolean_variants": (
            "Likely cause: data merged from systems that encode yes/no differently.",
            "Filters and counts written for one style silently miss rows in another.",
            "Standardise to one boolean style (approved fix available).",
        ),
        "hidden_characters": (
            "Likely cause: copy-paste from web pages or PDFs carrying zero-width characters.",
            "Identical-looking values fail to match in joins, grouping and deduplication.",
            "Strip hidden characters (approved fix available).",
        ),
        "bad_header": (
            "Likely cause: blank or repeated column names in the source file.",
            "Reports, joins and column selection become ambiguous.",
            "Rename headers uniquely in the source file.",
        ),
        "missing_values": (
            "Likely cause: optional form fields, a source system that does not "
            "capture this value, or an incomplete export.",
            impact + " Rows with gaps are usually dropped from analysis, silently shrinking the sample.",
            "Find why the source leaves it blank. Fill only where a safe default exists; never invent values.",
        ),
        "empty_column": (
            "Likely cause: a field the source system never fills, or a column added for future use.",
            "It adds noise to every report and can break tools that expect data in it.",
            "Drop the column, or start capturing real values in it.",
        ),
        "mixed_date_format": (
            "Likely cause: data merged from two systems, or free-text date entry.",
            "Dates can be read day/month swapped, silently shifting records by months. " + impact,
            "Convert everything to one format (YYYY-MM-DD) and enforce it at entry.",
        ),
        "empty_rows": (
            "Likely cause: blank lines in the source file or a failed import batch.",
            "Row counts inflate and averages get diluted.",
            "Safe to remove after approval — they carry no information.",
        ),
        "duplicate_rows": (
            "Likely cause: the same file imported twice, or a join that multiplied rows.",
            "Every total over this data is overstated; the same event is counted more than once.",
            "Keep the first copy, remove exact duplicates after approval.",
        ),
        "duplicate_key": (
            "Likely cause: re-imported records, or an ID that is not actually unique in the source.",
            impact,
            "Check whether these are true duplicates or separate events sharing an ID before removing anything.",
        ),
        "invalid_email": (
            "Likely cause: typing mistakes at entry, or placeholder text typed to bypass a required field.",
            impact,
            "Correct from the source system where possible; do not guess addresses.",
        ),
        "invalid_phone": (
            "Likely cause: missing country/area code, or numbers typed with errors.",
            impact,
            "Standardise format at entry; verify short numbers against the source.",
        ),
        "invalid_value": (
            "Likely cause: refunds/returns entered as negatives, sign errors, or a unit mix-up.",
            impact,
            "Confirm with the business whether negatives are legitimate (e.g. refunds) before changing them.",
        ),
        "invalid_date": (
            "Likely cause: mixed date formats (DD/MM vs MM/DD) or free-text entry.",
            impact,
            "Parse with one declared format and fix the source format.",
        ),
        "future_date": (
            "Likely cause: wrong year typed, or scheduled/planned dates mixed with actuals.",
            impact,
            "Verify against the source; separate planned dates into their own column.",
        ),
        "numeric_as_text": (
            "Likely cause: values pasted from Excel/CSV with symbols, commas or stray text.",
            "The column cannot be summed or averaged until it is numeric; tools may silently skip it.",
            "Convert to numeric after approval; non-numeric leftovers "
            "become missing and are listed in the audit trail.",
        ),
        "outlier": (
            "Possible causes: a genuine high-value case, a decimal/unit "
            "error (e.g. paise vs rupees), or an extra zero.",
            "If it is an error, averages and totals are badly skewed. "
            "If genuine, deleting it would understate reality.",
            "Review these rows manually. Flagged only — this tool never deletes outliers.",
        ),
        "row_anomaly": (
            "Possible causes: a rare but genuine combination, or several small errors in the same row.",
            "Such rows can distort models and averages if they are errors.",
            "Review manually. Flagged only — never auto-deleted.",
        ),
        "inconsistent_category": (
            "Likely cause: free-text entry with different capitalisation or extra spaces.",
            impact,
            "Normalise to the most common spelling after approval; add a dropdown at entry.",
        ),
        "fuzzy_duplicate_values": (
            "Likely cause: manual typing with small spelling differences.",
            "Group-by reports split one entity into two, understating both. " + impact,
            "Review each pair; merge only after confirming they are the same entity.",
        ),
        "business_rule_violation": (
            "Likely cause: entry errors, or the rule changed and old data predates it.",
            impact,
            "Fix at the source, or update the rule if the business has changed.",
        ),
        "pii_detected": (
            "Personal data stored in a shareable dataset.",
            "Sharing this file can expose customers and create legal/privacy risk.",
            "Mask personal values before sharing; keep the original access-controlled.",
        ),
        "constant_column": (
            "Likely cause: a default value filled for every row, or a column nobody maintains.",
            "No analytical value; it can mislead models into treating it as a signal.",
            "Drop it from analysis, or start capturing real values.",
        ),
        "high_cardinality": (
            "Likely cause: free-text notes stored in a category column, or an ID-like field.",
            "Grouping by this column produces one group per row — useless for summaries.",
            "Confirm what the column is meant to hold; move free text to a notes field.",
        ),
    }

    cause, impact_text, fix = table.get(check, ("Likely cause: unknown.", impact, "Review manually."))
    issue["cause"] = cause
    issue["impact"] = impact_text
    issue["fix"] = fix
    return issue


def explain_all(issues):
    return [explain(i) for i in issues]
