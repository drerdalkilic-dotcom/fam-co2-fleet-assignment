"""Synthetic raw data in the exact formats of the real sources.

Used ONLY to test that the pipeline runs end to end. Numbers produced from
this data are not findings and must never be reported as results.
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import geo
from .download import months_between
from .fuel import FuelModel

SPOKES = ["LGA", "BOS", "MCO", "DFW", "ORD", "DCA", "MIA", "DEN", "MSP", "TPA"]
TYPES = {  # openap code: (FAA model string, BTS code, BTS description, TAS kt, seats, nonfuel USD/bh, true alpha)
    "a319": ("A319-114", 698, "Airbus Industrie A319", 440, 132, 3800, 1.06),
    "a320": ("A320-212", 694, "Airbus Industrie A320-100/200", 447, 157, 4000, 0.96),
    "a321": ("A321-211", 699, "Airbus Industrie A321", 450, 191, 4600, 1.03),
    "b739": ("737-932ER", 888, "Boeing 737-900ER", 453, 180, 4500, 1.09),
    "b752": ("757-232", 622, "Boeing 757-200", 460, 199, 5600, 0.98),
}
MFR = {"a": "AIRBUS", "b": "BOEING"}


def _wind(lat, lon, t_hours):
    """Smooth, moving jet-stream-like field (m/s) used both to write ERA5 and to fly the aircraft."""
    doy = (t_hours / 24.0) % 365.25
    season = 1 + 0.6 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    jet_lat = 40 + 6 * np.sin(2 * np.pi * doy / 365.25) + 4 * np.sin(2 * np.pi * t_hours / (24 * 6.3))
    u = 12 + 30 * season * np.exp(-((lat - jet_lat) / 6) ** 2) + 6 * np.sin(np.radians(lon) * 3 + t_hours / 37)
    v = 8 * np.sin(np.radians(lon) * 2 - t_hours / 29) * np.cos(np.radians(lat) * 2)
    temp = 230 - 0.4 * (lat - 35) + 4 * np.cos(2 * np.pi * (doy - 200) / 365.25)
    return u, v, temp


def make(root: Path, cfg: dict, seed: int = 7):
    rng = np.random.default_rng(seed)
    raw = root / cfg["data_dir"] / "raw"
    man = raw / "manual"
    for p in ["ontime", "faa", "asos", "era5", "manual/t100", "manual/db1b", "manual/p52", "manual/p12a"]:
        (raw / p).mkdir(parents=True, exist_ok=True)
    P = cfg["periods"]
    start = pd.Timestamp(P["train_start"])
    end = pd.Timestamp(P["test_week_start"]) + timedelta(days=6)
    t_ref = pd.Timestamp("2023-01-01", tz="UTC")
    hub = cfg["hub"]
    aps = [hub] + SPOKES
    info = {a: geo.airport(a) for a in aps}

    # ---- ERA5-like files (2 degree grid, 3-hourly)
    lats = np.arange(50, 23.9, -2.0)
    lons = np.arange(-125, -65.9, 2.0)
    for y, m in months_between(start.date(), end.date()):
        t = pd.date_range(f"{y}-{m:02d}-01", periods=pd.Period(f"{y}-{m:02d}").days_in_month * 8, freq="3h")
        th = ((t.tz_localize("UTC") - t_ref).total_seconds() / 3600).values
        LA, LO, TH = np.meshgrid(lats, lons, th, indexing="ij")
        u, v, tt = _wind(LA, LO, TH)
        tr = lambda a: np.transpose(a, (2, 0, 1))[:, None]
        ds = xr.Dataset({"u": (("valid_time", "pressure_level", "latitude", "longitude"), tr(u).astype("f4")),
                         "v": (("valid_time", "pressure_level", "latitude", "longitude"), tr(v).astype("f4")),
                         "t": (("valid_time", "pressure_level", "latitude", "longitude"), tr(tt).astype("f4"))},
                        coords={"valid_time": t.values, "pressure_level": [300.0], "latitude": lats, "longitude": lons})
        ds.to_netcdf(raw / "era5" / f"era5_{y}_{m:02d}.nc")

    # ---- surface weather (hourly)
    hrs = pd.date_range(start - timedelta(days=1), end + timedelta(days=2), freq="h", tz="UTC")
    wx = {}
    for a in aps:
        n = len(hrs)
        doy = hrs.dayofyear.values
        hod = hrs.hour.values
        summer = np.clip(np.cos(2 * np.pi * (doy - 200) / 365), 0, 1)
        storm = rng.random(n) < (0.01 + 0.06 * summer * ((hod >= 18) | (hod <= 1)))
        storm = storm | np.roll(storm, 1)
        low_vis = rng.random(n) < 0.03
        d = pd.DataFrame({
            "station": a, "valid": hrs.strftime("%Y-%m-%d %H:%M"),
            "tmpf": 60 + 25 * np.cos(2 * np.pi * (doy - 200) / 365) + rng.normal(0, 5, n),
            "sknt": np.clip(rng.gamma(2, 4, n) + 10 * storm, 0, None).round(),
            "drct": rng.integers(0, 360, n), "gust": np.where(storm, rng.integers(25, 45, n), np.nan),
            "vsby": np.where(low_vis | storm, rng.uniform(0.5, 3, n), 10.0).round(2),
            "skyc1": "SCT", "skyl1": np.where(low_vis, rng.integers(200, 900, n), rng.integers(2000, 25000, n)),
            "p01i": np.where(storm, rng.uniform(0.05, 0.6, n), 0.0).round(2),
            "wxcodes": np.where(storm, "TSRA", "")})
        d.to_csv(raw / "asos" / f"{a}.csv", index=False)
        wx[a] = d.assign(hour=hrs).set_index("hour")[["vsby"]].assign(storm=storm.astype(int))

    # ---- fleet and tails
    tails = {k: [f"N{900 + i}{k[1:4].upper()}" for i in range(40)] for k in TYPES}
    ref = pd.DataFrame([{"CODE": f"{i:07d}", "MFR": MFR[k[0]], "MODEL": v[0]} for i, (k, v) in enumerate(TYPES.items())])
    ref.to_csv(raw / "faa" / "ACFTREF.txt", index=False)
    code_of = dict(zip(TYPES, ref.CODE))
    pd.DataFrame([{"N-NUMBER": t[1:], "MFR MDL CODE": code_of[k]} for k in TYPES for t in tails[k]]) \
        .to_csv(raw / "faa" / "MASTER.txt", index=False)
    pd.DataFrame({"Code": [v[1] for v in TYPES.values()], "Description": [v[2] for v in TYPES.values()]}) \
        .to_csv(man / "L_AIRCRAFT_TYPE.csv", index=False)

    # ---- schedule
    elig = {s: list(rng.choice(list(TYPES), size=rng.integers(2, 4), replace=False)) for s in SPOKES}
    elig["DEN"] = ["a321", "b752", "b739"]
    elig["LGA"] = ["a319", "a320", "a321"]
    n_rt = {s: int(rng.integers(4, 8)) for s in SPOKES}
    mu_route = {s: float(rng.uniform(130, 185)) for s in SPOKES}
    dep_hours = {s: np.sort(rng.choice(np.arange(6, 21), size=n_rt[s], replace=False)) for s in SPOKES}

    rows, pax_rows = [], []
    for day in pd.date_range(start, end, freq="D"):
        for s in SPOKES:
            dist_mi = _gc_miles(info[hub], info[s])
            for j, h in enumerate(dep_hours[s]):
                k = elig[s][(j + day.dayofyear + rng.integers(0, 2)) % len(elig[s])]
                tail = tails[k][rng.integers(0, len(tails[k]))]
                t_local = day + pd.Timedelta(hours=int(h), minutes=int(rng.choice([0, 15, 30, 45])))
                for leg, (o, d_) in enumerate(((hub, s), (s, hub))):
                    if leg == 1:
                        t_local = (dep_utc + pd.Timedelta(minutes=block + 55)).tz_convert(info[s]["tz"]).tz_localize(None)
                    dep_utc = t_local.tz_localize(info[o]["tz"]).tz_convert("UTC")
                    r = _fly(rng, info[o], info[d_], dist_mi, k, dep_utc, t_ref, wx[o], wx[d_])
                    block = r["sched_block"]
                    pax = int(min(TYPES[k][4], max(20, rng.normal(mu_route[s], 0.25 * mu_route[s]))))
                    rows.append({"Year": t_local.year, "Month": t_local.month, "DayofMonth": t_local.day,
                                 "DayOfWeek": t_local.dayofweek + 1, "FlightDate": t_local.strftime("%Y-%m-%d"),
                                 "Reporting_Airline": cfg["carrier"], "Tail_Number": tail,
                                 "Flight_Number_Reporting_Airline": 1000 + j * 2 + leg,
                                 "Origin": o, "Dest": d_, "CRSDepTime": t_local.strftime("%H%M"),
                                 "CRSArrTime": "", "DepTime": t_local.strftime("%H%M"), "ArrTime": "",
                                 "WheelsOff": "", "WheelsOn": "",
                                 "TaxiOut": r["taxi_out"], "TaxiIn": r["taxi_in"], "AirTime": r["air_time"],
                                 "CRSElapsedTime": block, "ActualElapsedTime": r["taxi_out"] + r["air_time"] + r["taxi_in"],
                                 "Cancelled": float(rng.random() < 0.01), "Diverted": 0.0, "Distance": dist_mi,
                                 "_pax": pax, "_k": k, "_hw": r["hw"]})
    ot = pd.DataFrame(rows)

    # other carriers, for congestion counts
    oth = ot.sample(frac=1.5, replace=True, random_state=seed).copy()
    oth["Reporting_Airline"] = "XX"
    shift = rng.integers(-180, 180, len(oth))
    hhmm = pd.to_numeric(oth.CRSDepTime)
    mins = ((hhmm // 100) * 60 + hhmm % 100 + shift).clip(300, 1430)
    oth["CRSDepTime"] = (mins // 60 * 100 + mins % 60).astype(int).astype(str).str.zfill(4)
    allot = pd.concat([ot, oth], ignore_index=True)
    allot["CRSDepTime"] = allot.CRSDepTime.astype(str).str.zfill(4)
    for (y, m), g in allot.groupby(["Year", "Month"]):
        g.drop(columns=["_pax", "_k", "_hw"]).to_parquet(raw / "ontime" / f"ontime_{y}_{m:02d}.parquet", index=False)

    # ---- T-100 (monthly, by route and type)
    dl = ot[ot.Cancelled == 0].copy()
    dl["seats"] = dl._k.map({k: v[4] for k, v in TYPES.items()})
    dl["block"] = dl.TaxiOut + dl.AirTime + dl.TaxiIn
    t100 = dl.groupby(["Year", "Month", "Origin", "Dest", "_k"]).agg(
        DEPARTURES_PERFORMED=("Tail_Number", "size"), SEATS=("seats", "sum"), PASSENGERS=("_pax", "sum"),
        DISTANCE=("Distance", "first"), AIR_TIME=("AirTime", "sum"), RAMP_TO_RAMP=("block", "sum")).reset_index()
    t100["AIRCRAFT_TYPE"] = t100._k.map({k: v[1] for k, v in TYPES.items()})
    t100 = t100.rename(columns={"Year": "YEAR", "Month": "MONTH", "Origin": "ORIGIN", "Dest": "DEST"})
    t100["UNIQUE_CARRIER"] = cfg["carrier"]
    t100.drop(columns="_k").to_csv(man / "t100" / "t100.csv", index=False)

    # ---- DB1B fares
    fares = []
    for s in SPOKES:
        base = 90 + 0.12 * _gc_miles(info[hub], info[s])
        for q in range(200):
            fares.append({"ORIGIN": hub if q % 2 else s, "DEST": s if q % 2 else hub,
                          "MKT_FARE": max(40, rng.normal(base, 0.35 * base)), "PASSENGERS": int(rng.integers(1, 6))})
    pd.DataFrame(fares).to_csv(man / "db1b" / "db1b.csv", index=False)

    # ---- Form 41: "true" fuel = OpenAP x true alpha
    fm = FuelModel(list(TYPES), cfg)
    dl["ac"] = dl._k
    dl["load_factor"] = dl._pax / dl.seats
    dl = dl.rename(columns={"TaxiOut": "taxi_out", "AirTime": "air_time", "TaxiIn": "taxi_in", "Distance": "distance"})
    dl["fuel_kg"] = fm.raw_fuel(dl) * dl.ac.map({k: v[6] for k, v in TYPES.items()})
    price = {(y, m): 2.6 + 0.3 * np.sin(m / 2) + rng.normal(0, 0.05) for y, m in months_between(start.date(), end.date())}
    dl["gal"] = dl.fuel_kg / cfg["physics"]["kg_per_gallon"]
    dl["usd"] = dl.gal * [price[(y, m)] for y, m in zip(dl.Year, dl.Month)]
    dl["QUARTER"] = (dl.Month - 1) // 3 + 1
    p52 = dl.groupby(["Year", "QUARTER", "ac"]).agg(FUEL_FLY_OPS=("usd", "sum"), AIR_FUELS_ISSUED=("gal", "sum"),
                                                     air_min=("air_time", "sum"), blk_min=("block", "sum")).reset_index()
    nonfuel = p52.ac.map({k: v[5] for k, v in TYPES.items()}) * p52.blk_min / 60
    p52["TOT_AIR_OP_EXPENSES"] = p52.FUEL_FLY_OPS + nonfuel
    p52["TOTAL_AIR_HOURS"] = p52.air_min / 60
    p52["AIRCRAFT_TYPE"] = p52.ac.map({k: v[1] for k, v in TYPES.items()})
    p52["UNIQUE_CARRIER"] = cfg["carrier"]
    p52.rename(columns={"Year": "YEAR"}).drop(columns=["ac", "air_min", "blk_min"]).to_csv(man / "p52" / "p52.csv", index=False)
    p12 = dl.groupby(["Year", "Month"]).agg(TDOMT_GALLONS=("gal", "sum"), TDOMT_COST=("usd", "sum")).reset_index()
    p12["UNIQUE_CARRIER"] = cfg["carrier"]
    p12.rename(columns={"Year": "YEAR", "Month": "MONTH"}).to_csv(man / "p12a" / "p12a.csv", index=False)
    return {"flights": len(ot), "true_alpha": {k: v[6] for k, v in TYPES.items()}}


def _gc_miles(a, b):
    p1, p2 = np.radians(a["lat"]), np.radians(b["lat"])
    dl = np.radians(b["lon"] - a["lon"])
    c = np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))
    return int(round(c * 3958.8))


def _fly(rng, ao, ad, dist_mi, k, dep_utc, t_ref, wx_o, wx_d):
    lat, lon, brg = geo.gc_points(ao["lat"], ao["lon"], ad["lat"], ad["lon"])
    th = (dep_utc - t_ref).total_seconds() / 3600
    th3 = np.round(th / 3) * 3
    u, v, _ = _wind(lat, lon, th3)
    hw_kt = -np.mean(u * np.sin(brg) + v * np.cos(brg)) * 1.94384
    tas = TYPES[k][3]
    gs = max(tas - hw_kt, 250)
    air = dist_mi * 0.868976 / gs * 60 + 14 + {"b752": -1, "a319": 1}.get(k, 0) + rng.normal(0, 3)
    h = dep_utc.floor("h")
    so = wx_o.loc[h] if h in wx_o.index else None
    sd = wx_d.loc[h + pd.Timedelta(hours=int(air // 60))] if (h + pd.Timedelta(hours=int(air // 60))) in wx_d.index else None
    hod_local = (dep_utc.hour - 5) % 24
    peak = 1 if hod_local in (7, 8, 16, 17, 18, 19) else 0
    taxi_out = 11 + 5 * peak + (6 if so is not None and so.storm else 0) + (3 if so is not None and so.vsby < 3 else 0) \
        + (1.5 if k in ("b752", "a321") else 0) + rng.gamma(2, 1.8)
    taxi_in = 6 + (3 if sd is not None and sd.storm else 0) + rng.gamma(2, 1.0)
    sched = int(round((dist_mi * 0.868976 / (tas - 10) * 60 + 14 + 24 + 8) / 5) * 5)
    return {"air_time": round(air), "taxi_out": round(taxi_out), "taxi_in": round(taxi_in),
            "sched_block": sched, "hw": hw_kt}
