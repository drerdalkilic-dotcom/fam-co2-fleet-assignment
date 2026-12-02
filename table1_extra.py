"""Table 1 additions: a route x type median baseline and skill relative to it (within-route explanatory power)."""
import pandas as pd
import numpy as np
import yaml
from fam import models

cfg = yaml.safe_load(open("config.yaml"))
f = pd.read_parquet("data/processed/flights.parquet")
rows = []
for target in cfg["ml"]["targets"]:
    for name, tr, te in models.rolling_folds(f, cfg):
        a, b = f.loc[tr], f.loc[te]
        y = b[target].values
        med = a.groupby(["Origin", "Dest", "ac"])[target].median()
        base = b.join(med.rename("m"), on=["Origin", "Dest", "ac"])["m"]
        base = base.fillna(a[target].median()).values
        p = models.Model("lightgbm", 42, n_jobs=2).fit(a, a[target]).predict(b)
        grp_mean = b.groupby(["Origin", "Dest", "ac"])[target].transform("mean").values
        sse_m, sse_b = ((y - p) ** 2).sum(), ((y - base) ** 2).sum()
        rows.append({"target": target, "fold": name,
                     "baseline_rmse": np.sqrt(((y - base) ** 2).mean()), "baseline_mae": np.abs(y - base).mean(),
                     "lgbm_rmse": np.sqrt(((y - p) ** 2).mean()), "lgbm_mae": np.abs(y - p).mean(),
                     "skill_vs_baseline": 1 - sse_m / sse_b,
                     "within_group_r2": 1 - sse_m / ((y - grp_mean) ** 2).sum(),
                     "baseline_within_group_r2": 1 - sse_b / ((y - grp_mean) ** 2).sum()})
        print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv("outputs/revision/table1_extra_folds.csv", index=False)
print(out.groupby("target").mean(numeric_only=True).round(3))
