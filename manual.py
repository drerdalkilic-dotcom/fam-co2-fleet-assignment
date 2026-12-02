"""Readers for the files downloaded by hand from TranStats.

Expected layout (any number of CSV files per folder; zipped CSVs also work):
  data/raw/manual/t100/          T-100 Domestic Segment (U.S. Carriers)
  data/raw/manual/db1b/          DB1B Market
  data/raw/manual/p52/           Form 41 Schedule P-5.2
  data/raw/manual/p12a/          Form 41 Schedule P-12(a)
  data/raw/manual/L_AIRCRAFT_TYPE.csv   BTS lookup: Code, Description

TranStats column names change slightly between tables and years, so each
reader looks for a list of candidate names and stops with a clear message
naming the columns it found if none match.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


def _read_folder(folder: Path, usecols=None) -> pd.DataFrame:
    files = sorted(list(folder.glob("*.csv")) + list(folder.glob("*.zip")))
    if not files:
        raise FileNotFoundError(f"No CSV files in {folder}. See README, section 'Manual downloads'.")
    frames = [pd.read_csv(f, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip().upper() for c in df.columns]
    return df


def _pick(df: pd.DataFrame, candidates, what: str, required=True):
    for c in candidates:
        if c.upper() in df.columns:
            return c.upper()
    if required:
        raise KeyError(f"Could not find a column for '{what}'. Tried {candidates}. "
                       f"Columns present: {list(df.columns)}")
    return None


def map_description(desc: str, aircraft_map: dict) -> str | None:
    s = str(desc)
    for code, pattern in aircraft_map.items():
        if re.search(pattern, s, flags=re.I):
            return code
    return None


def load_aircraft_lookup(manual: Path, aircraft_map: dict) -> dict:
    lk = pd.read_csv(manual / "L_AIRCRAFT_TYPE.csv")
    lk.columns = [c.strip() for c in lk.columns]
    return {int(r.Code): map_description(r.Description, aircraft_map) for r in lk.itertuples()}


def load_t100(manual: Path, carrier: str, type_lookup: dict) -> pd.DataFrame:
    df = _read_folder(manual / "t100")
    car = _pick(df, ["UNIQUE_CARRIER", "CARRIER"], "carrier")
    df = df[df[car] == carrier].copy()
    out = pd.DataFrame({
        "year": df[_pick(df, ["YEAR"], "year")].astype(int),
        "month": df[_pick(df, ["MONTH"], "month")].astype(int),
        "origin": df[_pick(df, ["ORIGIN"], "origin")],
        "dest": df[_pick(df, ["DEST"], "dest")],
        "ac": df[_pick(df, ["AIRCRAFT_TYPE"], "aircraft type")].astype(int).map(type_lookup),
        "departures": df[_pick(df, ["DEPARTURES_PERFORMED"], "departures")],
        "distance": df[_pick(df, ["DISTANCE"], "distance")],
        "seats": df[_pick(df, ["SEATS"], "seats")],
        "passengers": df[_pick(df, ["PASSENGERS"], "passengers")],
        "air_time": df[_pick(df, ["AIR_TIME"], "air time")],
        "ramp_time": df[_pick(df, ["RAMP_TO_RAMP"], "ramp-to-ramp time")],
    })
    return out[out.departures > 0]


def load_fares(manual: Path) -> pd.DataFrame:
    """Average one-way fare by airport pair (columns a1, a2, fare).

    Uses data/raw/manual/fares/fares.csv when present (built from DOT's Consumer
    Airfare Report, Table 6, which DOT derives from DB1B); otherwise DB1B Market."""
    f = manual / "fares" / "fares.csv"
    if f.exists():
        return pd.read_csv(f)[["a1", "a2", "fare"]]
    return load_db1b(manual)


def load_db1b(manual: Path) -> pd.DataFrame:
    """Passenger-weighted average one-way market fare, non-directional."""
    df = _read_folder(manual / "db1b")
    o = _pick(df, ["ORIGIN"], "origin")
    d = _pick(df, ["DEST"], "dest")
    fare = _pick(df, ["MKT_FARE", "MARKET_FARE"], "market fare")
    pax = _pick(df, ["PASSENGERS"], "passengers")
    df = df[(df[fare] >= 25) & (df[fare] <= 2500)]
    a = df[[o, d]].min(axis=1)
    b = df[[o, d]].max(axis=1)
    g = (df.assign(_a=a, _b=b, _w=df[fare] * df[pax])
           .groupby(["_a", "_b"]).agg(w=("_w", "sum"), p=(pax, "sum")))
    g["fare"] = g.w / g.p
    return g["fare"].rename_axis(["a1", "a2"]).reset_index()


def load_form41(manual: Path, carrier: str, type_lookup: dict, start, end) -> pd.DataFrame:
    """Type-level fuel cost, non-fuel cost and airborne hours over a period."""
    p52 = _read_folder(manual / "p52")
    car = _pick(p52, ["UNIQUE_CARRIER", "CARRIER"], "carrier")
    p52 = p52[p52[car] == carrier].copy()
    yq = p52[_pick(p52, ["YEAR"], "year")] * 10 + p52[_pick(p52, ["QUARTER"], "quarter")]
    q0 = start.year * 10 + (start.month - 1) // 3 + 1
    q1 = end.year * 10 + (end.month - 1) // 3 + 1
    p52 = p52[(yq >= q0) & (yq <= q1)]
    fuel_c = _pick(p52, ["FUEL_FLY_OPS", "AIRCRAFT_FUEL", "FUEL"], "fuel expense")
    tot_c = _pick(p52, ["TOT_AIR_OP_EXPENSES", "TOTAL_AIRCRAFT_OPERATING_EXPENSES",
                        "TOT_AIRCRAFT_OP_EXP"], "total aircraft operating expense")
    hrs_c = _pick(p52, ["TOTAL_AIR_HOURS", "AIR_HOURS", "AIRBORNE_HOURS"], "airborne hours")
    gal_c = _pick(p52, ["AIR_FUELS_ISSUED", "FUEL_GALLONS", "AIRCRAFT_FUELS_ISSUED"],
                  "fuel gallons", required=False)
    p52["ac"] = p52[_pick(p52, ["AIRCRAFT_TYPE"], "aircraft type")].astype(int).map(type_lookup)
    agg = {"fuel_usd": (fuel_c, "sum"), "total_usd": (tot_c, "sum"), "air_hours": (hrs_c, "sum")}
    if gal_c:
        agg["gallons"] = (gal_c, "sum")
    g = p52.dropna(subset=["ac"]).groupby("ac").agg(**agg)
    g["nonfuel_usd"] = g.total_usd - g.fuel_usd
    return g


def load_fuel_price(manual: Path, carrier: str, start, end) -> float:
    """Carrier's average domestic fuel price (USD per gallon) over the period."""
    df = _read_folder(manual / "p12a")
    car = _pick(df, ["UNIQUE_CARRIER", "CARRIER"], "carrier")
    df = df[df[car] == carrier]
    ym = df[_pick(df, ["YEAR"], "year")] * 100 + df[_pick(df, ["MONTH"], "month")]
    df = df[(ym >= start.year * 100 + start.month) & (ym <= end.year * 100 + end.month)]
    gal = _pick(df, ["TDOMT_GALLONS", "TOTAL_GALLONS"], "gallons")
    cost = _pick(df, ["TDOMT_COST", "TOTAL_COST"], "fuel cost")
    return float(df[cost].sum() / df[gal].sum())
