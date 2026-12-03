"""Summarize bi-objective knee and emission-minimizing points against S2 (cost-only, predicted).
Spring: outputs/revision/strategies_by_week.csv (realized asymmetric scoring).
Summer: outputs/revision3/knee_<week>_base.pkl.
Net CO2 adds the emissions of extra spilled passengers flown by other carriers,
at the S2 CO2 per passenger-km of the same week (summer only; spring lacks lost pkm)."""
import glob, pickle, pandas as pd
rows = []
for f in sorted(glob.glob("outputs/revision3/knee_2024-0[78]-*_base.pkl")):
    d = pickle.load(open(f, "rb")); s2 = d["S2"]; g = s2["co2_t"] / s2["rpk"]
    for pt in ("Knee", "EmisMin"):
        p = d[pt]
        dco2 = p["co2_t"] - s2["co2_t"]
        rows.append(dict(season="summer", week=d["week"], point=pt,
            d_co2_t=round(dco2), d_co2_pct=round(100 * dco2 / s2["co2_t"], 2),
            d_cost_usd=round(p["cost"] - s2["cost"]),
            d_cost_pct=round(100 * (p["cost"] - s2["cost"]) / s2["cost"], 2),
            d_net_spill_pax=round(p["net_spill_pax"] - s2["net_spill_pax"]),
            d_net_co2_t=round(dco2 + g * (p["lost_pkm"] - s2["lost_pkm"])),
            pareto_points=d["n"]))
df = pd.DataFrame(rows)
print(df.to_string())
print(df.groupby("point")[["d_co2_t", "d_co2_pct", "d_cost_usd", "d_cost_pct", "d_net_spill_pax", "d_net_co2_t"]].mean().round(2))
df.to_csv("outputs/final/knee_summer.csv", index=False)
