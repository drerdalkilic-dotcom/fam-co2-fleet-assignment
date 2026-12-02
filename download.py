"""Download the public data sources.

Automatic downloads: BTS on-time (monthly PREZIP files), FAA registry,
Iowa Environmental Mesonet ASOS observations, ERA5 (needs a CDS API key in
~/.cdsapirc). T-100, DB1B and Form 41 have no stable file URLs on TranStats,
so they are downloaded by hand once (see README) and placed in data/raw/manual/.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ONTIME_URL = ("https://transtats.bts.gov/PREZIP/"
              "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")
FAA_URL = "https://registry.faa.gov/database/ReleasableAircraft.zip"
ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

ONTIME_COLS = [
    "Year", "Month", "DayofMonth", "DayOfWeek", "FlightDate", "Reporting_Airline",
    "Tail_Number", "Flight_Number_Reporting_Airline", "Origin", "Dest",
    "CRSDepTime", "DepTime", "TaxiOut", "WheelsOff", "WheelsOn", "TaxiIn",
    "CRSArrTime", "ArrTime", "Cancelled", "Diverted", "CRSElapsedTime",
    "ActualElapsedTime", "AirTime", "Distance",
]


def months_between(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def download_ontime(raw: Path, start: date, end: date, session=None):
    """Download each month and keep only the columns used, as parquet."""
    s = session or requests.Session()
    out = raw / "ontime"
    out.mkdir(parents=True, exist_ok=True)
    for y, m in months_between(start, end):
        target = out / f"ontime_{y}_{m:02d}.parquet"
        if target.exists():
            continue
        print(f"on-time {y}-{m:02d} ...", flush=True)
        r = s.get(ONTIME_URL.format(y=y, m=m), timeout=600)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
            df = pd.read_csv(z.open(name), usecols=lambda c: c in ONTIME_COLS,
                             dtype={"Tail_Number": str, "CRSDepTime": str,
                                    "CRSArrTime": str, "DepTime": str,
                                    "ArrTime": str, "WheelsOff": str, "WheelsOn": str},
                             low_memory=False)
        df.to_parquet(target, index=False)


def download_faa(raw: Path, session=None):
    s = session or requests.Session()
    out = raw / "faa"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "MASTER.txt").exists():
        return
    print("FAA registry ...", flush=True)
    r = s.get(FAA_URL, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for n in ("MASTER.txt", "ACFTREF.txt", "DEREG.txt"):
            if n in z.namelist():
                (out / n).write_bytes(z.read(n))


def download_asos(raw: Path, stations, start: date, end: date, session=None):
    """Hourly-or-better surface observations for each airport (UTC)."""
    s = session or requests.Session()
    out = raw / "asos"
    out.mkdir(parents=True, exist_ok=True)
    for st in stations:
        target = out / f"{st}.csv"
        if target.exists():
            continue
        print(f"ASOS {st} ...", flush=True)
        params = [("station", st), ("tz", "Etc/UTC"), ("format", "onlycomma"),
                  ("latlon", "no"), ("missing", "M"), ("trace", "0.0001"),
                  ("direct", "no"), ("report_type", "3"), ("report_type", "4"),
                  ("year1", start.year), ("month1", start.month), ("day1", start.day),
                  ("year2", end.year), ("month2", end.month), ("day2", end.day)]
        for v in ("tmpf", "sknt", "drct", "gust", "vsby", "skyc1", "skyl1", "p01i", "wxcodes"):
            params.append(("data", v))
        r = s.get(ASOS_URL, params=params, timeout=600)
        r.raise_for_status()
        target.write_text(r.text)


def download_era5(raw: Path, cfg: dict, start: date, end: date):
    """Monthly ERA5 pressure-level files (u, v, t) over the U.S."""
    import cdsapi  # needs ~/.cdsapirc with the user's own key

    w = cfg["weather"]
    out = raw / "era5"
    out.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client()
    for y, m in months_between(start, end):
        target = out / f"era5_{y}_{m:02d}.nc"
        if target.exists():
            continue
        print(f"ERA5 {y}-{m:02d} ...", flush=True)
        c.retrieve("reanalysis-era5-pressure-levels", {
            "product_type": ["reanalysis"],
            "variable": ["u_component_of_wind", "v_component_of_wind", "temperature"],
            "pressure_level": [str(w["era5_pressure_hpa"])],
            "year": [str(y)], "month": [f"{m:02d}"],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in w["era5_hours"]],
            "area": w["era5_area"],
            "grid": [w["era5_grid_deg"], w["era5_grid_deg"]],
            "data_format": "netcdf", "download_format": "unarchived",
        }, str(target))
