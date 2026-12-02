"""Build the flight-level analysis dataset from the raw files."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import geo
from .download import months_between
from .manual import map_description


# ---------------------------------------------------------------- on-time

def _local_to_utc(day: pd.Series, hhmm: pd.Series, tz: pd.Series) -> pd.Series:
    """Combine a local date and an 'hhmm' string into a UTC timestamp, airport by airport."""
    hhmm = pd.to_numeric(hhmm, errors="coerce")
    hh = (hhmm // 100) % 24
    mm = hhmm % 100
    naive = pd.to_datetime(day) + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="m")
    out = pd.Series(pd.NaT, index=day.index, dtype="datetime64[ns, UTC]")
    for z in tz.dropna().unique():
        m = tz == z
        out[m] = (naive[m].dt.tz_localize(z, ambiguous="NaT", nonexistent="shift_forward")
                  .dt.tz_convert("UTC"))
    return out


KEEP = ["FlightDate", "Reporting_Airline", "Tail_Number", "Origin", "Dest", "CRSDepTime", "TaxiOut",
        "TaxiIn", "Cancelled", "Diverted", "CRSElapsedTime", "AirTime", "Distance"]


def load_ontime(raw: Path, start: date, end: date, airports=None) -> pd.DataFrame:
    """Monthly files, optionally only flights touching the given airports (keeps memory low)."""
    files = [raw / "ontime" / f"ontime_{y}_{m:02d}.parquet" for y, m in months_between(start, end)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing on-time files: {missing[:5]}...")
    out = []
    for f in files:
        d = pd.read_parquet(f, columns=KEEP)
        if airports is not None:
            d = d[d.Origin.isin(airports) | d.Dest.isin(airports)]
        for c in ("Reporting_Airline", "Origin", "Dest"):
            d[c] = d[c].astype(str)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def hub_airports(raw: Path, start: date, end: date, carrier: str, hub: str) -> set:
    s = set()
    for y, m in months_between(start, end):
        d = pd.read_parquet(raw / "ontime" / f"ontime_{y}_{m:02d}.parquet",
                            columns=["Reporting_Airline", "Origin", "Dest"])
        d = d[(d.Reporting_Airline == carrier) & ((d.Origin == hub) | (d.Dest == hub))]
        s |= set(d.Origin) | set(d.Dest)
    return s


def congestion_counts(ot: pd.DataFrame, airports) -> pd.DataFrame:
    """Scheduled departures and arrivals per airport and UTC hour, all carriers."""
    rows = []
    for col_ap, col_t, kind in (("Origin", "sched_dep_utc", "deps"), ("Dest", "sched_arr_utc", "arrs")):
        sub = ot[ot[col_ap].isin(airports)]
        c = sub.groupby([sub[col_ap], sub[col_t].dt.floor("h")]).size().rename(kind)
        c.index.names = ["airport", "hour"]
        rows.append(c)
    return pd.concat(rows, axis=1).fillna(0).reset_index()


# ---------------------------------------------------------------- aircraft

def tail_to_type(raw: Path, aircraft_map: dict) -> pd.Series:
    faa = raw / "faa"
    ref = pd.read_csv(faa / "ACFTREF.txt", dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    ref.columns = [c.strip() for c in ref.columns]
    ref["desc"] = ref["MFR"].str.strip() + " " + ref["MODEL"].str.strip()
    ref["ac"] = ref["desc"].map(lambda s: map_description(s, aircraft_map))
    code2ac = ref.set_index(ref["CODE"].str.strip())["ac"]
    frames = []
    for name in ("MASTER.txt", "DEREG.txt"):
        p = faa / name
        if p.exists():
            m = pd.read_csv(p, dtype=str, on_bad_lines="skip", encoding="utf-8-sig", encoding_errors="replace")
            m.columns = [c.strip().replace("-", " ") for c in m.columns]
            frames.append(pd.DataFrame({"tail": "N" + m["N NUMBER"].str.strip(),
                                        "ac": m["MFR MDL CODE"].str.strip().map(code2ac)}))
    t = pd.concat(frames).dropna().drop_duplicates("tail")
    return t.set_index("tail")["ac"]


# ---------------------------------------------------------------- weather

def load_asos(raw: Path, stations) -> pd.DataFrame:
    frames = []
    for st in stations:
        p = raw / "asos" / f"{st}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, na_values=["M"], low_memory=False)
        d["valid"] = pd.to_datetime(d["valid"], utc=True)
        d["thunder"] = d.get("wxcodes", pd.Series("", index=d.index)).astype(str).str.contains("TS").astype(int)
        d["hour"] = d["valid"].dt.floor("h")
        num = ["tmpf", "sknt", "gust", "vsby", "skyl1", "p01i"]
        for c in num:
            d[c] = pd.to_numeric(d.get(c), errors="coerce")
        g = d.groupby("hour").agg(tmpf=("tmpf", "mean"), sknt=("sknt", "max"), gust=("gust", "max"),
                                  vsby=("vsby", "min"), ceil=("skyl1", "min"), precip=("p01i", "max"),
                                  thunder=("thunder", "max"))
        g["gust"] = g["gust"].fillna(g["sknt"])
        g["vsby"] = g["vsby"].clip(upper=10)
        g["sknt"] = g["sknt"].clip(upper=80)
        g["gust"] = g["gust"].clip(upper=100)
        g["ceil"] = g["ceil"].fillna(25000)
        g["precip"] = g["precip"].fillna(0)
        g["airport"] = st
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)


def era5_headwind(raw: Path, legs: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """Mean headwind (kt, positive = against) and temperature (K) along each leg's great circle."""
    out = []
    legs = legs.copy()
    legs["_ym"] = legs[time_col].dt.strftime("%Y_%m")
    for ym, grp in legs.groupby("_ym"):
        p = raw / "era5" / f"era5_{ym}.nc"
        if not p.exists():
            raise FileNotFoundError(p)
        ds = xr.open_dataset(p)
        tname = "valid_time" if "valid_time" in ds.dims else "time"
        ds = ds.squeeze(drop=True)
        times = pd.to_datetime(ds[tname].values).values.astype("datetime64[ns]")
        for (o, d), g2 in grp.groupby(["Origin", "Dest"]):
            ao, ad = geo.airport(o), geo.airport(d)
            lat, lon, brg = geo.gc_points(ao["lat"], ao["lon"], ad["lat"], ad["lon"])
            tq = g2[time_col].dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]")
            idx = np.clip(np.searchsorted(times, tq), 1, len(times) - 1)
            prev_closer = (tq - times[idx - 1]) < (times[idx] - tq)
            idx = np.where(prev_closer, idx - 1, idx)
            sub = ds.isel({tname: np.unique(idx)}).sel(latitude=xr.DataArray(lat, dims="p"),
                                                         longitude=xr.DataArray(lon, dims="p"),
                                                         method="nearest")
            u, v, t = sub["u"].values, sub["v"].values, sub["t"].values  # (time, p)
            # tailwind = wind projected on track; headwind is its negative
            tail = u * np.sin(brg) + v * np.cos(brg)
            hw = -tail.mean(axis=1) * 1.94384
            tm = t.mean(axis=1)
            pos = {k: i for i, k in enumerate(np.unique(idx))}
            sel = np.array([pos[i] for i in idx])
            out.append(pd.DataFrame({"row": g2.index, "headwind_kt": hw[sel], "temp_cruise_k": tm[sel]}))
    return pd.concat(out).set_index("row")


def openmeteo_headwind(raw: Path, legs: pd.DataFrame, time_col: str, n_pts: int = 8, grid: float = 2.0):
    """Same quantities as era5_headwind, from hourly 300 hPa winds on a 2-degree grid
    (Open-Meteo Historical Forecast API), file data/raw/winds/upper_winds.csv."""
    w = pd.read_csv(raw / "winds" / "upper_winds.csv")
    w["time"] = pd.to_datetime(w["time"]).dt.tz_localize("UTC").astype("datetime64[ns, UTC]")
    rad = np.radians(w.wind_dir_deg)
    w["u"] = -w.wind_speed_kn * np.sin(rad)   # direction is where the wind blows FROM
    w["v"] = -w.wind_speed_kn * np.cos(rad)
    piv = {c: w.pivot_table(index="time", columns=["lat", "lon"], values=c) for c in ("u", "v", "temp_c")}
    out = []
    for (o, d), g in legs.groupby(["Origin", "Dest"]):
        ao, ad = geo.airport(o), geo.airport(d)
        lat, lon, brg = geo.gc_points(ao["lat"], ao["lon"], ad["lat"], ad["lon"], n=n_pts)
        keys = [(int(grid * round(a / grid)), int(grid * round(b / grid))) for a, b in zip(lat, lon)]
        tail = sum(piv["u"][k] * np.sin(b) + piv["v"][k] * np.cos(b) for k, b in zip(keys, brg)) / len(keys)
        temp = sum(piv["temp_c"][k] for k in keys) / len(keys) + 273.15
        h = g[time_col].dt.floor("h").astype("datetime64[ns, UTC]")
        idx = pd.DatetimeIndex(h)
        out.append(pd.DataFrame({"row": g.index, "headwind_kt": (-tail).reindex(idx).values,
                                 "temp_cruise_k": temp.reindex(idx).values}))
    return pd.concat(out).set_index("row")


# ---------------------------------------------------------------- build

def build(cfg: dict, root: Path, t100: pd.DataFrame) -> pd.DataFrame:
    raw = root / cfg["data_dir"] / "raw"
    P = cfg["periods"]
    start = pd.Timestamp(P["train_start"]).date()
    test_end = (pd.Timestamp(P["test_week_start"]) + timedelta(days=6)).date()

    hub = cfg["hub"]
    ot = load_ontime(raw, start, test_end, hub_airports(raw, start, test_end, cfg["carrier"], hub))
    ot = ot[(ot.Cancelled == 0) & (ot.Diverted == 0)].copy()
    car = ot[(ot.Reporting_Airline == cfg["carrier"]) & ((ot.Origin == hub) | (ot.Dest == hub))]
    airports = sorted(set(car.Origin) | set(car.Dest))

    # times in UTC (all carriers at these airports, for the congestion counts)
    ot = ot[ot.Origin.isin(airports) | ot.Dest.isin(airports)].copy()
    tz = {a: geo.airport(a)["tz"] for a in set(ot.Origin) | set(ot.Dest) if _safe_airport(a)}
    ot = ot[ot.Origin.isin(tz) & ot.Dest.isin(tz)]
    ot["sched_dep_utc"] = _local_to_utc(ot.FlightDate, ot.CRSDepTime, ot.Origin.map(tz))
    ot["sched_arr_utc"] = ot.sched_dep_utc + pd.to_timedelta(ot.CRSElapsedTime, unit="m")
    for c_ in ("sched_dep_utc", "sched_arr_utc"):
        ot[c_] = ot[c_].astype("datetime64[ns, UTC]")
    cong = congestion_counts(ot, airports)
    cong["hour"] = cong["hour"].astype("datetime64[ns, UTC]")

    f = ot[(ot.Reporting_Airline == cfg["carrier"]) & ((ot.Origin == hub) | (ot.Dest == hub))].copy()
    f = f.dropna(subset=["TaxiOut", "TaxiIn", "AirTime", "Tail_Number", "sched_dep_utc"])
    f["ac"] = f.Tail_Number.str.strip().map(tail_to_type(raw, cfg["aircraft_map"]))
    f = f[f.ac.isin(cfg["fleet_types"])]

    # route selection on the training period
    f["spoke"] = np.where(f.Origin == hub, f.Dest, f.Origin)
    tr = f[f.sched_dep_utc < pd.Timestamp(P["train_end"], tz="UTC") + pd.Timedelta(days=1)]
    rs = cfg["route_selection"]
    by = tr.groupby(["spoke", "ac"]).size().unstack(fill_value=0)
    ok = (by >= rs["min_flights_per_type"]).sum(axis=1) >= rs["min_types_per_route"]
    spokes = by[ok].sum(axis=1).sort_values(ascending=False).head(rs["n_routes"]).index
    f = f[f.spoke.isin(spokes)].copy()

    # plausibility filter on airborne time
    med = f.groupby(["Origin", "Dest", "ac"]).AirTime.transform("median")
    f = f[(f.AirTime > 0.5 * med) & (f.AirTime < 1.5 * med)]

    # targets
    f = f.rename(columns={"TaxiOut": "taxi_out", "AirTime": "air_time", "TaxiIn": "taxi_in",
                          "Distance": "distance"})
    f["sched_block"] = f.CRSElapsedTime

    # calendar
    f["dep_hour_local"] = (pd.to_numeric(f.CRSDepTime, errors="coerce") // 100).astype(int) % 24
    d = pd.to_datetime(f.FlightDate)
    f["dow"] = d.dt.dayofweek
    f["month"] = d.dt.month
    f["year"] = d.dt.year
    hol = USFederalHolidayCalendar().holidays(start=str(start - timedelta(days=7)),
                                              end=str(test_end + timedelta(days=7)))
    f["holiday"] = d.isin(hol).astype(int)
    days = pd.Series(d.unique())
    near = {x: int(len(hol) > 0 and np.min(np.abs((hol - x).days)) <= 2) for x in days}
    f["near_holiday"] = d.map(near)

    # congestion
    c = cong.rename(columns={"airport": "Origin", "hour": "_h"})
    f["_h"] = f.sched_dep_utc.dt.floor("h")
    f = f.merge(c[["Origin", "_h", "deps"]].rename(columns={"deps": "orig_deps_hr"}), on=["Origin", "_h"], how="left")
    f["_h"] = f.sched_arr_utc.dt.floor("h")
    f = f.merge(c.rename(columns={"Origin": "Dest"})[["Dest", "_h", "arrs"]].rename(columns={"arrs": "dest_arrs_hr"}),
                on=["Dest", "_h"], how="left")

    # surface weather (nearest hour within 2 h)
    asos = load_asos(raw, airports)
    wx_cols = ["tmpf", "sknt", "gust", "vsby", "ceil", "precip", "thunder"]
    for side, tcol, ap in (("o", "sched_dep_utc", "Origin"), ("d", "sched_arr_utc", "Dest")):
        w = asos.rename(columns={c: f"{side}_{c}" for c in wx_cols}).rename(columns={"airport": ap, "hour": tcol})
        f[tcol] = f[tcol].astype("datetime64[ns, UTC]")
        w[tcol] = w[tcol].astype("datetime64[ns, UTC]")
        f = f.sort_values(tcol)
        w = w.sort_values(tcol)
        f = pd.merge_asof(f, w, on=tcol, by=ap, tolerance=pd.Timedelta("2h"), direction="nearest")

    # upper-air wind along the route
    f = f.reset_index(drop=True)
    if (raw / "winds" / "upper_winds.csv").exists():
        hw = openmeteo_headwind(raw, f, "sched_dep_utc")
    else:
        hw = era5_headwind(raw, f, "sched_dep_utc")
    f = f.join(hw)

    # load factor by route, month and type (T-100); fall back to the route-month average
    t = t100.copy()
    lf = t.groupby(["year", "month", "origin", "dest", "ac"])[["passengers", "seats"]].sum()
    lf = (lf.passengers / lf.seats).rename("load_factor").reset_index()
    lf_r = t.groupby(["year", "month", "origin", "dest"])[["passengers", "seats"]].sum()
    lf_r = (lf_r.passengers / lf_r.seats).rename("lf_route").reset_index()
    f = f.merge(lf, left_on=["year", "month", "Origin", "Dest", "ac"],
                right_on=["year", "month", "origin", "dest", "ac"], how="left").drop(columns=["origin", "dest"])
    f = f.merge(lf_r, left_on=["year", "month", "Origin", "Dest"],
                right_on=["year", "month", "origin", "dest"], how="left").drop(columns=["origin", "dest"])
    f["load_factor"] = f.load_factor.fillna(f.lf_route).fillna(f.lf_route.mean()).clip(0.3, 1.0)
    f["seats"] = f.ac.map(cfg["seats"])

    return f.drop(columns=["_h"]).sort_values("sched_dep_utc").reset_index(drop=True)


def _safe_airport(a):
    try:
        geo.airport(a)
        return True
    except Exception:
        return False
