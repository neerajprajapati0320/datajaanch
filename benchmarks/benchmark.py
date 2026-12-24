"""Benchmarks: row scaling, wide datasets, high-cardinality text,
Excel upload path, and peak memory.

Usage:
  python benchmarks/benchmark.py                 # 10K + 100K rows
  python benchmarks/benchmark.py 500000 1000000  # row scaling
  python benchmarks/benchmark.py --scenarios     # wide / high-card / excel
"""
import io
import os
import resource
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from engine.analyzer import analyze


def make_frame(rows):
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "order_id": np.arange(1000, 1000 + rows),
        "email": [f"user{i}@example.com" for i in range(rows)],
        "city": rng.choice(["Mumbai", "Delhi", "Pune", "mumbai "], rows),
        "amount": rng.integers(100, 20000, rows),
        "order_date": "2026-11-15",
    })


def make_wide(rows, cols=40):
    rng = np.random.default_rng(42)
    data = {f"metric_{i}": rng.integers(0, 1000, rows) for i in range(cols - 5)}
    base = make_frame(rows)
    for col in base.columns:
        data[col] = base[col].values
    return pd.DataFrame(data)


def make_high_cardinality(rows):
    rng = np.random.default_rng(42)
    first = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Karan",
             "Meera", "Arjun", "Divya", "Rohan", "Kavita", "Nikhil", "Pooja"]
    last = ["Sharma", "Patel", "Khan", "Iyer", "Singh", "Das", "Nair",
            "Gupta", "Rao", "Verma", "Joshi", "Menon"]
    names = [f"{rng.choice(first)} {rng.choice(last)} {i}" for i in range(rows)]
    df = make_frame(rows)
    df["customer_name"] = names
    df.loc[0, "customer_name"] = "Mumbai Traders"
    df.loc[1, "customer_name"] = "Mumbia Traders"
    return df


def run(label, df, read_seconds=0.0):
    start = time.perf_counter()
    result = analyze(df)
    elapsed = time.perf_counter() - start
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{label:<28} rows={len(df):>9,} cols={len(df.columns):>3}  "
          f"read={read_seconds:5.2f}s analyze={elapsed:6.2f}s  "
          f"core={result['scores']['core_quality_score']}  "
          f"issues={len(result['issues'])}  peak_rss={peak_mb:.0f} MB")
    return elapsed


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--scenarios" in args:
        run("wide 100K x 40", make_wide(100_000))
        run("high-cardinality 100K", make_high_cardinality(100_000))
        frame = make_frame(10_000)
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False)
        start = time.perf_counter()
        loaded = pd.read_excel(io.BytesIO(buffer.getvalue()))
        run("excel upload 10K", loaded, read_seconds=time.perf_counter() - start)
    else:
        sizes = [int(a) for a in args] or [10_000, 100_000]
        for rows in sizes:
            run(f"rows {rows:,}", make_frame(rows))
