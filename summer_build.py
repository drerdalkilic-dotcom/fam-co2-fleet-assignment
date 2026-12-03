"""Add the summer of 2024 (June - August) to the analysis dataset.

    python summer_build.py <folder with ontime_2024_{6,7,8}.zip, asos_<ST>.csv, wind_<lat>_<lon>.json>

1. on-time zips -> data/raw/ontime/ontime_2024_MM.parquet (same columns as fam.download)
2. ASOS files appended to data/raw/asos/<ST>.csv, winds appended to data/raw/winds/upper_winds.csv
3. the dataset is rebuilt through 2024-08-25; flights up to 2024-05-31 are taken unchanged from the
   original file (saved as flights_spring.parquet), so every spring result stays exactly as reported.
"""
from __future__ import annotations

import io
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

import run
from fam import dataset, download

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"


def main(src):
    src = Path(src)
    for m in (6, 7, 8):
        target = RAW / "ontime" / f"ontime_2024_{m:02d}.parquet"
        if not target.exists():
            with zipfile.ZipFile(src / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_{m}.zip") as z:
                name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
                df = pd.read_csv(z.open(name), usecols=lambda c: c in download.ONTIME_COLS,
                                 dtype={"Tail_Number": str, "CRSDepTime": str, "CRSArrTime": str, "DepTime": str,
                                        "ArrTime": str, "WheelsOff": str, "WheelsOn": str}, low_memory=False)
            df.to_parquet(target, index=False)
            print("on-time", m, len(df), flush=True)
    new_all = pd.read_csv(src / "asos_summer2024.csv", dtype=str)
    new_all = new_all[new_all.station.notna() & (new_all.station != "station")]
    for st, new in new_all.groupby("station"):
        p = RAW / "asos" / f"{st}.csv"
        old = pd.read_csv(p, dtype=str) if p.exists() else new.iloc[:0]
        both = pd.concat([old, new]).drop_duplicates(subset=["station", "valid"]).sort_values("valid")
        both.to_csv(p, index=False)
    w_old = pd.read_csv(RAW / "winds" / "upper_winds.csv")
    w_new = pd.read_csv(src / "winds_summer2024_all.csv")
    w = pd.concat([w_old, w_new]).drop_duplicates(subset=["lat", "lon", "time"], keep="first").sort_values(
        ["lat", "lon", "time"])
    w.to_csv(RAW / "winds" / "upper_winds.csv", index=False)
    print("winds", len(w_old), "->", len(w), flush=True)

    cfg = run.load_cfg(ROOT / "config.yaml")
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    cfg["periods"]["test_week_start"] = "2024-08-19"
    _, _, t100 = run.manual_inputs(cfg, ROOT)
    f_all = dataset.build(cfg, ROOT, t100)
    proc = ROOT / "data" / "processed"
    spring = proc / "flights_spring.parquet"
    if not spring.exists():
        shutil.copy(proc / "flights.parquet", spring)
    old = pd.read_parquet(spring)
    new = f_all[pd.to_datetime(f_all.FlightDate) >= pd.Timestamp("2024-06-01")][old.columns]
    out = pd.concat([old, new], ignore_index=True)
    out.to_parquet(proc / "flights.parquet", index=False)
    print("flights", len(old), "+", len(new), "=", len(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
