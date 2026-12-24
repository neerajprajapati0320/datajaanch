"""Generate a synthetic sales dataset with KNOWN planted errors.

Used for the demo and for tests: every detection rule has something real
to find, and the expected counts are known in advance.
"""
import os
import random

import pandas as pd

random.seed(42)

CITIES = ["Mumbai", "Delhi", "Pune", "Bangalore", "Chennai"]
PRODUCTS = ["Laptop", "Phone", "Headphones", "Keyboard", "Monitor"]


def build_sample() -> pd.DataFrame:
    rows = []
    for i in range(1, 61):
        rows.append({
            "order_id": 1000 + i,
            "customer_name": f"Customer {i}",
            "email": f"customer{i}@example.com",
            "city": random.choice(CITIES),
            "product": random.choice(PRODUCTS),
            "quantity": random.randint(1, 5),
            "amount": random.randint(500, 20000),
            "order_date": f"2026-11-{random.randint(1, 28):02d}",
            "source": "Store",
        })
    df = pd.DataFrame(rows)

    # Planted errors (known counts):
    df.loc[2, "email"] = "not-an-email"          # invalid email x2
    df.loc[7, "email"] = "missing-at.example.com"
    df.loc[4, "amount"] = -1500                  # negative amount x1
    df.loc[9, "amount"] = 950000                 # genuine-looking outlier x1
    df.loc[3, "city"] = "mumbai "                # inconsistent category x3
    df.loc[11, "city"] = "MUMBAI"
    df.loc[15, "city"] = "delhi"
    df.loc[5, "customer_name"] = None            # missing x3
    df.loc[13, "email"] = None
    df.loc[21, "city"] = "N/A"                   # placeholder x2
    df.loc[25, "product"] = "?"
    df.loc[6, "order_date"] = "2027-05-01"       # future date x1
    df.loc[17, "order_date"] = "not-a-date"      # invalid date x1
    df.loc[30, "order_id"] = df.loc[29, "order_id"]  # duplicate key x1
    # Extra dirt so the demo score visibly reflects a messy real file:
    df.loc[[8, 18, 28, 38], "customer_name"] = None   # more missing
    df.loc[[12, 22, 32], "email"] = "bad-email"
    df.loc[[14, 24, 34, 44], "city"] = ["pune", "CHENNAI", "bangalore ", "delhi "]
    df.loc[[16, 26], "amount"] = [-200, -999]
    df.loc[[19, 39], "product"] = "N/A"
    df.loc[45, "order_date"] = "2027-01-15"           # another future date
    df.loc[46, "order_id"] = df.loc[45, "order_id"]   # another duplicate key
    df = pd.concat([df, df.iloc[[0, 1, 40, 41]]], ignore_index=True)  # exact duplicates x4
    return df


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "sales_sample.csv")
    build_sample().to_csv(out, index=False)
    print(f"Wrote {out}")
