"""Do conditions shift the durations of aircraft types on the same route unequally?

    python type_differential.py

For each test flight, the deviation of each phase from the route x type median of January 2023 - March 2024.
On route-days flown by two or more types, each type's mean deviation is split into a common route-day part
(the mean over types) and a type-specific part (the type's deviation minus that mean). Reports the standard
deviation of the type-specific part, its share of the variance of type deviations, by season and by whether
a thunderstorm was reported at either airport at the scheduled departure hour. Writes
outputs/final/type_differential.csv.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
f = pd.read_parquet(ROOT / "data/processed/flights.parquet")
f = f[(f.Cancelled == 0) & (f.Diverted == 0)].copy()
f["d"] = pd.to_datetime(f.FlightDate)
f["block"] = f.taxi_out + f.air_time + f.taxi_in
P = ["taxi_out", "air_time", "taxi_in", "block"]
base = f[(f.d >= "2023-01-01") & (f.d <= "2024-03-31")].groupby(["Origin", "Dest", "ac"])[P].median()
per = {"spring": ("2024-04-01", "2024-05-26"), "summer": ("2024-06-03", "2024-08-25")}
rows = []
for name, (a, b) in per.items():
    t = f[(f.d >= a) & (f.d <= b)].join(base, on=["Origin", "Dest", "ac"], rsuffix="_m")
    for p in P:
        t[p + "_dev"] = t[p] - t[p + "_m"]
    t["thunder"] = ((t.o_thunder > 0) | (t.d_thunder > 0)).astype(int)
    g = t.groupby(["Origin", "Dest", "FlightDate", "ac"]).agg(
        **{p: (p + "_dev", "mean") for p in P}, thunder=("thunder", "max"), n=("block", "size"))
    g = g.reset_index()
    k = g.groupby(["Origin", "Dest", "FlightDate"]).ac.transform("nunique")
    g = g[k >= 2].copy()
    g["thunder_day"] = g.groupby(["Origin", "Dest", "FlightDate"]).thunder.transform("max")
    for p in P:
        g[p + "_common"] = g.groupby(["Origin", "Dest", "FlightDate"])[p].transform("mean")
        g[p + "_spec"] = g[p] - g[p + "_common"]
    for sub, gg in (("all", g), ("thunder", g[g.thunder_day == 1]), ("no thunder", g[g.thunder_day == 0])):
        for p in P:
            rows.append(dict(season=name, days=sub, phase=p, route_days=gg[["Origin", "Dest", "FlightDate"]].drop_duplicates().shape[0],
                             sd_type_specific=gg[p + "_spec"].std(), sd_common=gg[p + "_common"].std(),
                             share_type_specific=(gg[p + "_spec"] ** 2).mean() / (gg[p] ** 2).mean()))
R = pd.DataFrame(rows).round(3)
(ROOT / "outputs/final").mkdir(parents=True, exist_ok=True)
R.to_csv(ROOT / "outputs/final/type_differential.csv", index=False)
print(R.to_string())
