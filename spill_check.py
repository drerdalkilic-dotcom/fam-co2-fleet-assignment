"""Out-of-sample check of the demand and spill model against T-100 load factors.

For every directional study route and month, predicted passengers = sum over types of
departures x E[min(D, seats)], D ~ Normal(mu, cv*mu), with mu from January 2023 - March 2024
(as in the optimization). Predicted load factor = predicted passengers / seats, compared with
the T-100 load factor. Writes outputs/revision5/spill_check.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import run
from fam import optimize

ROOT = Path(__file__).resolve().parent
cfg = run.load_cfg(ROOT / "config.yaml")
man, lookup, t100 = run.manual_inputs(cfg, ROOT)
dem = optimize.demand_table(t100, cfg, None)
f = pd.read_parquet(ROOT / "data" / "processed" / "flights.parquet", columns=["spoke"])
spokes = set(f.spoke.unique())
t = t100[t100.ac.isin(cfg["fleet_types"]) & (((t100.origin == cfg["hub"]) & t100.dest.isin(spokes)) |
                                             ((t100.dest == cfg["hub"]) & t100.origin.isin(spokes)))]
rows = []
for cv in (0.2, 0.3, 0.4):
    x = t.merge(dem.rename(columns={"Origin": "origin", "Dest": "dest"}), on=["origin", "dest"])
    s_per = x.seats / x.departures
    sig = cv * x.mu
    z = (s_per - x.mu) / sig
    spill = sig * norm.pdf(z) - (s_per - x.mu) * (1 - norm.cdf(z))
    x["pred_pax"] = x.departures * (x.mu - spill)
    g = x.groupby(["year", "month", "origin", "dest"])[["passengers", "seats", "pred_pax"]].sum()
    g["lf_obs"], g["lf_pred"] = g.passengers / g.seats, g.pred_pax / g.seats
    g["cv"] = cv
    rows.append(g.reset_index())
R = pd.concat(rows)
R["period"] = np.where(R.year * 100 + R.month <= 202403, "fit (Jan 2023-Mar 2024)", "out of sample (Apr-Dec 2024)")
R.loc[(R.year == 2024) & R.month.isin([4, 5]), "period2"] = "test months (Apr-May 2024)"
R.loc[(R.year == 2024) & R.month.isin([6, 7, 8]), "period2"] = "summer (Jun-Aug 2024)"
(ROOT / "outputs" / "revision5").mkdir(parents=True, exist_ok=True)
R.to_csv(ROOT / "outputs" / "revision5" / "spill_check.csv", index=False)
def summ(d):
    e = d.lf_pred - d.lf_obs
    return pd.Series({"n": len(d), "lf_obs": d.lf_obs.mean(), "lf_pred": d.lf_pred.mean(), "bias": e.mean(),
                      "mae": e.abs().mean(), "corr": np.corrcoef(d.lf_obs, d.lf_pred)[0, 1],
                      "share_obs_over_85": (d.lf_obs > 0.85).mean()})
S = pd.concat([R.groupby(["cv", "period"]).apply(summ), R.dropna(subset=["period2"]).groupby(["cv", "period2"]).apply(summ)])
S.round(3).to_csv(ROOT / "outputs" / "revision5" / "spill_check_summary.csv")
print(S.round(3).to_string())
