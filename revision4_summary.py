"""Summaries of revision4.py runs -> outputs/revision4/*.csv (copied to results/)"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs" / "revision4"
rng = np.random.default_rng(0)
COMPS = [("S1.5", "S1"), ("S2", "S1.5"), ("S2", "S1"), ("S1.5_prevcaps", "S1_prevcaps"),
         ("S2_prevcaps", "S1.5_prevcaps"), ("S2_prevcaps", "S1_prevcaps")]
EVS = ["asym", "asym_med", "asym_f41", "asym_med_f41", "asym_raw", "asym_med_raw"]


def load(variant):
    return [pickle.load(open(p, "rb")) for p in sorted(OUT.glob(f"week_*_{variant}.pkl"))]


# week-level tests: mean, 95% week-block bootstrap interval (10,000 resamples), weeks negative, weekly values
rows, match = [], []
for v in ("base", "noown"):
    W = load(v)
    match += [{"variant": v, "week": r["week"], **r["match"]} for r in W]
    for ev in EVS:
        for a, b in COMPS:
            for m, sc, unit in (("co2_t", 1, "t"), ("cost", 1000, "kUSD")):
                d = np.array([(r["scores"][ev][a][m] - r["scores"][ev][b][m]) / sc for r in W])
                bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                rows.append(dict(variant=v, scoring=ev, comparison=f"{a} vs {b}", unit=unit, mean=round(d.mean(), 1),
                                 lo=round(np.percentile(bs, 2.5), 1), hi=round(np.percentile(bs, 97.5), 1),
                                 neg=int((d < 0).sum()), **{r["week"]: round(x, 1) for r, x in zip(W, d)}))
pd.DataFrame(rows).to_csv(OUT / "week_level_tests_r4.csv", index=False)
pd.DataFrame(match).round(3).to_csv(OUT / "type_match_share.csv", index=False)

# spill scoring sensitivity: plans fixed at the base case, only the spill scoring varies
sp = []
for r in load("base"):
    s = r["scores"]
    inten = s["asym"]["S2"]["co2_t"] * 1000 / s["asym"]["S2"]["rpk"]  # kg CO2 per RPK under S2
    for ev in ("asym", "asym_cv0.2", "asym_cv0.4", "asym_fare0.7", "asym_fare1.3"):
        for n in ("S1", "S1.5", "S2", "Knee", "EmisMin"):
            if n in s[ev]:
                x = s[ev][n]
                sp.append(dict(week=r["week"], scoring=ev, strategy=n, cost=round(x["cost"]), co2_t=round(x["co2_t"]),
                               net_spill=round(x["net_spill_pax"]),
                               net_co2_t=round(x["co2_t"] + x["lost_pkm"] * inten / 1000)))
pd.DataFrame(sp).to_csv(OUT / "spill_scoring_sensitivity.csv", index=False)
