"""Move files downloaded by hand (or by a browser) into data/raw in the layout run.py expects.

    python ingest.py <folder with the downloaded files>
"""
from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

from fam.download import ONTIME_COLS

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"


def main(src: Path):
    (RAW / "ontime").mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*")):
        n = f.name
        m = re.match(r"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_(\d{4})_(\d{1,2})\.zip", n)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
            out = RAW / "ontime" / f"ontime_{y}_{mo:02d}.parquet"
            if out.exists():
                continue
            with zipfile.ZipFile(f) as z:
                csv = [x for x in z.namelist() if x.lower().endswith(".csv")][0]
                df = pd.read_csv(z.open(csv), usecols=lambda c: c in ONTIME_COLS, low_memory=False,
                                 dtype={"Tail_Number": str, "CRSDepTime": str, "CRSArrTime": str, "DepTime": str,
                                        "ArrTime": str, "WheelsOff": str, "WheelsOn": str})
            df.to_parquet(out, index=False)
            print("on-time", y, mo, len(df))
        elif n == "ReleasableAircraft.zip":
            (RAW / "faa").mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(f) as z:
                for x in ("MASTER.txt", "ACFTREF.txt", "DEREG.txt"):
                    if x in z.namelist():
                        (RAW / "faa" / x).write_bytes(z.read(x))
            print("faa registry")
        elif n.startswith("T_F41SCHEDULE_P52") or n.startswith("T_F41SCHEDULE_P12") or n.startswith("T_T100D_SEGMENT"):
            kind = "p52" if "P52" in n else "p12a" if "P12" in n else "t100"
            d = RAW / "manual" / kind
            d.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(f) as z:
                csv = [x for x in z.namelist() if x.lower().endswith(".csv")][0]
                (d / (f.stem + ".csv")).write_bytes(z.read(csv))
            print(kind, n)
        elif n.startswith("asos_") and n.endswith(".csv"):
            (RAW / "asos").mkdir(parents=True, exist_ok=True)
            df = pd.read_csv(f, low_memory=False)
            for st, g in df.groupby("station"):
                g.to_csv(RAW / "asos" / f"{st}.csv", index=False)
            print("asos", df.station.nunique(), "stations")
        elif n.startswith("upper_winds") and n.endswith(".csv"):
            (RAW / "winds").mkdir(parents=True, exist_ok=True)
            shutil.copy(f, RAW / "winds" / "upper_winds.csv")
            print("upper winds")
        elif n.startswith("fares") and n.endswith(".csv"):
            (RAW / "manual" / "fares").mkdir(parents=True, exist_ok=True)
            shutil.copy(f, RAW / "manual" / "fares" / n)
            print("fares")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
