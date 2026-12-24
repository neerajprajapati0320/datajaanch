"""Cleaning session: undo/rollback, genuinely reproducible history with
replay + verification, and Cleaning Impact Analysis.
The original dataset is never mutated; every operation works on a copy.
"""
import copy
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from version import APP_VERSION

from .fix_preview import apply_fixes, propose_fixes


def dataset_sha256(df: pd.DataFrame) -> str:
    """Stable fingerprint of a dataset's contents (CSV serialisation)."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


class CleaningSession:
    def __init__(self, original: pd.DataFrame, config=None):
        self.original = original.copy()
        self.current = original.copy()
        self.config = copy.deepcopy(config or {})
        self.original_sha256 = dataset_sha256(original)
        self.audit_trail = []
        self.history = []      # reproducible operation log
        self._undo_stack = []  # (dataframe, audit_trail) before each op

    def apply(self, fixes, approved_ids, category_choices=None,
              placeholders=None, config=None):
        if config is not None:
            # History must record the config in force at apply time,
            # not a stale snapshot from session creation.
            self.config = copy.deepcopy(config)
        self._undo_stack.append((self.current.copy(), list(self.audit_trail)))
        cleaned, entries = apply_fixes(
            self.current, fixes, approved_ids,
            category_choices=category_choices, placeholders=placeholders)
        self.current = cleaned
        self.audit_trail.extend(entries)
        self.history.append({
            "sequence": len(self.history) + 1,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "operation_id": entries[0]["operation_id"] if entries else "",
            "approved_fix_ids": list(approved_ids),
            "category_choices": category_choices or {},
            "placeholders": placeholders or {},
            "changes": len(entries),
        })
        return entries

    def undo(self) -> bool:
        """Roll back the last cleaning operation. False if nothing to undo."""
        if not self._undo_stack:
            return False
        self.current, self.audit_trail = self._undo_stack.pop()
        if self.history:
            self.history.pop()
        return True

    def history_document(self) -> dict:
        """Everything needed to reproduce and audit this cleaning later:
        app version, original dataset fingerprint, complete validation
        configuration, and the ordered operations."""
        return {
            "app_version": APP_VERSION,
            "original_sha256": self.original_sha256,
            "original_shape": list(self.original.shape),
            "final_sha256": dataset_sha256(self.current),
            "config": self.config,
            "operations": self.history,
        }

    def history_json(self) -> str:
        return json.dumps(self.history_document(), indent=2, default=str)


def replay_history(original: pd.DataFrame, history) -> dict:
    """Re-run a saved cleaning history on the original dataset and verify
    the result matches the recorded final fingerprint.

    Returns {cleaned, audit_trail, fingerprint_match, final_match,
    operations_replayed}. Raises ValueError if the supplied dataset is
    not the one the history was recorded against."""
    from engine.analyzer import analyze  # local import: avoids a cycle

    doc = json.loads(history) if isinstance(history, str) else history
    if dataset_sha256(original) != doc.get("original_sha256"):
        raise ValueError(
            "Dataset fingerprint does not match the cleaning history — "
            "this is not the original dataset the history belongs to.")
    config = doc.get("config") or {}
    session = CleaningSession(original, config=config)
    for operation in doc.get("operations", []):
        result = analyze(session.current, config=config)
        fixes = propose_fixes(session.current, result["issues"],
                              placeholders=operation.get("placeholders")
                              or config.get("placeholders"))
        session.apply(fixes, operation.get("approved_fix_ids", []),
                      category_choices=operation.get("category_choices"),
                      placeholders=operation.get("placeholders")
                      or config.get("placeholders"))
    final_sha = dataset_sha256(session.current)
    return {
        "cleaned": session.current,
        "audit_trail": session.audit_trail,
        "fingerprint_match": True,
        "final_match": final_sha == doc.get("final_sha256"),
        "final_sha256": final_sha,
        "operations_replayed": len(doc.get("operations", [])),
    }


def compare_datasets(before: pd.DataFrame, after: pd.DataFrame,
                     before_result=None, after_result=None,
                     audit_trail=None) -> dict:
    """Cleaning Impact Analysis: rows/values changed + score movement."""
    common_cols = [c for c in before.columns if c in after.columns]
    common_index = before.index.intersection(after.index)
    changed_cells = 0
    changed_rows = set()
    for col in common_cols:
        a = before.loc[common_index, col].astype(str)
        b = after.loc[common_index, col].astype(str)
        diff = a != b
        changed_cells += int(diff.sum())
        changed_rows.update(common_index[diff].tolist())
    impact = {
        "rows_before": int(len(before)),
        "rows_after": int(len(after)),
        "rows_removed": int(len(before) - len(after)),
        "values_changed": changed_cells,
        "rows_changed": len(changed_rows),
        # Includes changes to rows later removed as duplicates.
        "audit_changes": len(audit_trail) if audit_trail is not None else None,
    }
    if before_result and after_result:
        b = before_result["scores"]["core_quality_score"]
        a = after_result["scores"]["core_quality_score"]
        impact["core_score_before"] = b
        impact["core_score_after"] = a
        impact["core_score_change"] = round(a - b, 2) if None not in (a, b) else None
        impact["categories"] = [{
            "category": name.title(),
            "before": before_result["scores"]["categories"][name]["score"],
            "after": after_result["scores"]["categories"][name]["score"],
        } for name in before_result["scores"]["categories"]]
        before_issues = {(i["check"], i["column"]): i["count"]
                         for i in before_result["issues"]}
        after_issues = {(i["check"], i["column"]): i["count"]
                        for i in after_result["issues"]}
        impact["issues_before"] = len(before_issues)
        impact["issues_after"] = len(after_issues)
        impact["issues_resolved"] = [
            {"check": check, "column": column,
             "count_before": count}
            for (check, column), count in before_issues.items()
            if (check, column) not in after_issues]
        impact["issues_remaining"] = [
            {"check": check, "column": column, "count": count}
            for (check, column), count in after_issues.items()]
        impact["changed_cell_samples"] = [
            {"row": entry.get("row_index"),
             "column": entry.get("column"),
             "before": entry.get("original_value"),
             "after": entry.get("updated_value")}
            for entry in (audit_trail or [])[:10]]
    return impact
