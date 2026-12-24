"""Transparent, mathematically consistent quality scores.

Two separate scores, deliberately:

1. CORE DATA QUALITY SCORE — completeness, uniqueness, validity, consistency.
   These are actual data problems.
2. ANOMALY REVIEW SCORE — outliers only. An outlier is not automatically
   bad data (a genuine high-value transaction must not lower the quality
   score), so it is reported separately as "rows needing review".

Each category score is defined the same way:

    category_score = 100 * (1 - affected_rows / applicable_rows)

i.e. the percentage of applicable rows that are clean in that category.
Row-based scoring is deliberate — one bad cell makes the whole record
unreliable for reporting, even if 99% of cells are fine.

If a core category has nothing applicable (e.g. no text columns, so
consistency cannot be judged), its score is None — NOT zero — and its
weight is redistributed proportionally across the applicable categories:

    core = sum(weight_i * score_i) / sum(weight_i for applicable core i)
"""

CORE_WEIGHTS = {
    "completeness": 25,
    "uniqueness": 20,
    "validity": 25,
    "consistency": 15,
}
ANOMALY_CATEGORY = "outlier"


def category_score(affected: int, applicable: int):
    if applicable <= 0:
        return None
    return round(max(0.0, 100.0 * (1.0 - affected / applicable)), 2)


def compute_scores(metrics: dict) -> dict:
    """metrics: {category: {"affected": int, "applicable": int}}"""
    categories = {}
    for name in list(CORE_WEIGHTS) + [ANOMALY_CATEGORY]:
        m = metrics.get(name, {"affected": 0, "applicable": 0})
        categories[name] = {
            "score": category_score(m["affected"], m["applicable"]),
            "weight": CORE_WEIGHTS.get(name, 0),
            "affected": m["affected"],
            "applicable": m["applicable"],
            "effective_weight": 0.0,
            "in_core_score": name in CORE_WEIGHTS,
        }

    applicable = {n: c for n, c in categories.items()
                  if c["in_core_score"] and c["score"] is not None}
    total_weight = sum(c["weight"] for c in applicable.values())
    if applicable and total_weight:
        core = sum(c["weight"] * c["score"] for c in applicable.values()) / total_weight
        for c in applicable.values():
            c["effective_weight"] = round(100.0 * c["weight"] / total_weight, 2)
        core = round(core, 2)
    else:
        core = None

    return {
        # "overall" kept as the core score for backward compatibility.
        "overall": core,
        "core_quality_score": core,
        "anomaly_review_score": categories[ANOMALY_CATEGORY]["score"],
        "categories": categories,
    }
