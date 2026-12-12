from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
regions = rng.choice(["North", "South", "East", "West", "north"], n)
ages = rng.normal(42, 12, n).round(1)
income = rng.normal(55000, 18000, n).round(2)
credit = rng.normal(680, 75, n).round(0)
target = (income / 18000 + credit / 90 - ages / 20 + rng.normal(0, 2.5, n)) > 3
for arr in (ages, income, credit):
    pass

df = pd.DataFrame({"customer_id": [f"C{i:05d}" for i in range(n)], "age": ages,
                   "income": income, "credit_score": credit,
                   "region": regions, "tenure_months": rng.integers(1, 120, n),
                   "purchased": target.astype(int)})
for col, frac in (("age", .06), ("income", .05), ("region", .04)):
    idx = rng.choice(n, int(n * frac), replace=False)
    df.loc[idx, col] = np.nan
df.loc[rng.choice(n, 8, replace=False), "income"] = rng.choice([250000, -5000], 8)
df = pd.concat([df, df.iloc[:12].copy()], ignore_index=True)
out = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
df.to_csv(out, index=False)
print(f"Synthetic sample saved to {out}")
