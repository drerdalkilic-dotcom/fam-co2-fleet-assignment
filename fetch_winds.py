"""Download 300 hPa wind and temperature from the Open-Meteo Historical Forecast API
for every 2-degree grid point that the study routes cross, and write
data/raw/winds/upper_winds.csv (lat, lon, time, wind_speed_kn, wind_dir_deg, temp_c).

    python fetch_winds.py 2022-12-31 2024-05-31
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

import run
from fam import geo

API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
VARS = "wind_speed_300hPa,wind_direction_300hPa,temperature_300hPa"


SPOKES = ["LGA", "TPA", "DCA", "FLL", "BOS", "PBI", "DTW", "MCO", "RDU", "MSY", "MIA", "MSP", "AUS", "DEN", "BWI",
          "SLC", "LAX", "BNA", "PHL", "DFW", "RSW", "MEM", "LAS", "CHS", "IND"]   # the 25 study routes


def grid_points(cfg, n_pts=8, grid=2.0):
    pts = set()
    for spoke in SPOKES:
        a, b = geo.airport(cfg["hub"]), geo.airport(spoke)
        lat, lon, _ = geo.gc_points(a["lat"], a["lon"], b["lat"], b["lon"], n=n_pts)
        pts |= {(int(grid * round(x / grid)), int(grid * round(y / grid))) for x, y in zip(lat, lon)}
    return sorted(pts)


def main(start, end):
    root = Path(__file__).resolve().parent
    cfg = run.load_cfg(root / "config.yaml")
    out = []
    for la, lo in grid_points(cfg):
        r = requests.get(API, params={"latitude": la, "longitude": lo, "start_date": start, "end_date": end,
                                      "hourly": VARS, "wind_speed_unit": "kn", "timezone": "GMT"}, timeout=120)
        r.raise_for_status()
        h = r.json()["hourly"]
        out.append(pd.DataFrame({"lat": la, "lon": lo, "time": h["time"],
                                 "wind_speed_kn": h["wind_speed_300hPa"], "wind_dir_deg": h["wind_direction_300hPa"],
                                 "temp_c": h["temperature_300hPa"]}))
        time.sleep(1)
    dst = root / cfg["data_dir"] / "raw" / "winds"
    dst.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(dst / "upper_winds.csv", index=False)
    print("wrote", len(out), "grid points")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
