"""Figures 1 and 3 with readable labels (eighth-round review)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "outputs" / "figures"

LABELS = {"distance": "Route distance (mi)", "Dest": "Destination airport", "Origin": "Origin airport",
          "headwind_kt": "Mean headwind at 300 hPa (kt)", "temp_cruise_k": "Temperature at 300 hPa (K)",
          "ac": "Aircraft type", "seats": "Seats", "load_factor": "Load factor",
          "dep_hour_local": "Departure hour (local)", "dow": "Day of week", "month": "Month",
          "holiday": "Holiday", "near_holiday": "Within 2 days of a holiday",
          "orig_deps_hr": "Departures in the hour, origin", "dest_arrs_hr": "Arrivals in the hour, destination"}
for side, name in (("o", "Origin"), ("d", "Destination")):
    LABELS.update({f"{side}_tmpf": f"{name} temperature (°F)", f"{side}_sknt": f"{name} wind speed (kt)",
                   f"{side}_gust": f"{name} wind gust (kt)", f"{side}_vsby": f"{name} visibility (mi)",
                   f"{side}_ceil": f"{name} cloud ceiling (ft)", f"{side}_precip": f"{name} precipitation (in/h)",
                   f"{side}_thunder": f"{name} thunderstorm"})


def fig3():
    pf = pd.read_csv(ROOT / "outputs" / "pareto_front.csv")
    t3 = pd.read_csv(ROOT / "outputs" / "table3_assignments.csv")
    sp = pd.read_csv(ROOT / "outputs" / "revision4" / "spill_scoring_sensitivity.csv")
    s15 = sp[(sp.week == "2024-05-06") & (sp.scoring == "asym") & (sp.strategy == "S1.5")].iloc[0]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(pf.plan_cost_usd / 1e3, pf.plan_co2_t, "-o", ms=3, color="#2b5c8a", label="Pareto frontier (planned)")
    ax.scatter(pf.total_cost_usd / 1e3, pf.co2_t, s=12, color="#8fb3d9", label="Frontier points, realized")
    pts = [("Catalog (S1)", t3[t3.strategy == "S1 Static"].iloc[0], "s", "#b5523b"),
           ("Median (S1.5)", s15.rename({"cost": "total_cost_usd"}), "o", "#c98a1b"),
           ("Predicted (S2)", t3[t3.strategy == "S2 Cost-only, predicted"].iloc[0], "^", "#3b7d4f"),
           ("Bi-objective knee (S3)", t3[t3.strategy == "S3 Knee point"].iloc[0], "D", "#2b5c8a")]
    for name, r, mk, col in pts:
        ax.scatter(r.total_cost_usd / 1e3, r.co2_t, marker=mk, s=55, color=col, label=f"{name}, realized",
                   zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Total weekly cost (thousand USD)")
    ax.set_ylabel("Weekly CO₂ (t)")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_pareto_r8.png", dpi=200)


def fig1():
    import shap
    import run
    from fam import models
    cfg = run.load_cfg(ROOT / "config.yaml")
    df = pd.read_parquet(ROOT / "data" / "processed" / "flights.parquet")
    P = cfg["periods"]
    d = pd.to_datetime(df.FlightDate)
    data = df[(d >= pd.Timestamp(P["train_start"])) & (d <= pd.Timestamp(P["valid_end"]))]
    m = models.Model("lightgbm", cfg["ml"]["random_state"]).fit(data, data["air_time"])
    X = models._as_cat(data.sample(5000, random_state=0), m.cats)
    sv = shap.TreeExplainer(m.m).shap_values(X)
    Xl = X.rename(columns=LABELS)
    plt.figure()
    shap.summary_plot(sv, Xl, show=False, max_display=15)
    plt.xlabel("SHAP value (effect on airborne time, min)")
    plt.tight_layout()
    plt.savefig(FIG / "fig1_shap_summary_r8.png", dpi=200)


if __name__ == "__main__":
    {"fig1": fig1, "fig3": fig3}[sys.argv[1]]()
