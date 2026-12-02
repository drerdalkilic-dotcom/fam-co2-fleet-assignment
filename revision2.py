"""Fourth-round review analyses.

    python revision2.py week 2024-04-01     # one test week: S1, S1.5, S1.5-recent, S2 (+ stored knee/ends for the
                                            # four original weeks), alternative fuel scoring, net CO2
    python revision2.py sens 2024-05-06     # fleet-cap slack and ownership-free tau for one week
    python revision2.py summarize

Adds, compared with revision.py:
  * S1.5-recent: route x type medians from the same four weeks before the test week that S2 uses for its
    analog conditions, so S1.5-recent vs S2 isolates the learned condition effects from data recency.
  * Alternative fuel scoring of every assignment: (a) Form 41 type kg per block hour x realized block time,
    (b) uncalibrated OpenAP on realized durations. Neither is the calibrated model the planners optimize.
  * Net CO2: own CO2 plus the CO2 of passengers lost to other carriers (network CO2 per RPK x leg distance).
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import revision as R
import run
from fam import manual, optimize, report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "revision2"
OWN_COLS = ["RENTAL_FLY_OPS", "AIRFRAME_DEP", "ENGINE_DEP", "PARTS_DEP", "ENG_PARTS_DEP", "OTH_FLT_EQUIP_DEP",
            "FLT_EQUIP_A_EXP", "CAP_LEASES_DEP"]


def medians(f, legs, pairs, fm, lfmap, cfg, start, end):
    d = pd.to_datetime(f.FlightDate)
    h = f[(d >= start) & (d < end)]
    T = cfg["ml"]["targets"]
    med = h.groupby(["Origin", "Dest", "ac"])[T].median()
    med_r = h.groupby(["Origin", "Dest"])[T].median()
    x = pairs.join(legs.set_index("leg")[["Origin", "Dest", "distance"]], on="leg")
    x = x.join(med, on=["Origin", "Dest", "ac"])
    r = x[["Origin", "Dest"]].join(med_r, on=["Origin", "Dest"])
    # types not seen in the window fall back to the long-run route x type median, then the route median
    long = f[(d >= pd.Timestamp(cfg["periods"]["train_start"])) & (d <= pd.Timestamp(cfg["periods"]["valid_end"]))]
    lm = x[["Origin", "Dest", "ac"]].join(long.groupby(["Origin", "Dest", "ac"])[T].median(), on=["Origin", "Dest", "ac"])
    for t in T:
        x[t] = x[t].fillna(lm[t]).fillna(r[t])
    x["seats"] = x.ac.map(cfg["seats"])
    x["load_factor"] = [lfmap.get((o, dd, k), lfmap.get((o, dd), 0.82)) for o, dd, k in zip(x.Origin, x.Dest, x.ac)]
    x["fuel_kg"] = fm.fuel(x).values
    return x.set_index(["leg", "ac"])[T + ["load_factor", "fuel_kg"]]


def alt_fuel(dur, legs, S, kind):
    cfg = S["cfg"]
    x = dur.reset_index().join(legs.set_index("leg")[["distance"]], on="leg")
    x["seats"] = x.ac.map(cfg["seats"])
    if kind == "raw":
        x["fuel_kg"] = S["fm"].raw_fuel(x).values
    else:
        kgpbh = S["t2"].set_index("ac").form41_kg_per_air_hour * pd.Series(S["a2b"])
        x["fuel_kg"] = x.ac.map(kgpbh) * (x.taxi_out + x.air_time + x.taxi_in) / 60
    return x.set_index(["leg", "ac"])


def ev(a, c):
    idx = pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])
    x = c.loc[idx]
    rec = 0.15
    carried = (x.mu - x.net_spill_pax / (1 - rec)).clip(lower=0)
    return dict(cost=float(x.cost_usd.sum()), co2_t=float(x.co2_kg.sum() / 1000),
                net_spill_pax=float(x.net_spill_pax.sum()), carried=float(carried.sum()),
                rpk=float((carried * x.distance_km).sum()), lost_pkm=float((x.net_spill_pax * x.distance_km).sum()))


def ownership(S):
    cfg = S["cfg"]
    man, lookup, _ = run.manual_inputs(cfg, ROOT)
    p52 = manual._read_folder(man / "p52")
    p52 = p52[p52.UNIQUE_CARRIER == cfg["carrier"]]
    s, v = pd.Timestamp(cfg["periods"]["train_start"]), pd.Timestamp(cfg["periods"]["valid_end"])
    yq = p52.YEAR * 10 + p52.QUARTER
    p52 = p52[(yq >= s.year * 10 + 1) & (yq <= v.year * 10 + (v.month - 1) // 3 + 1)].copy()
    p52["ac"] = p52.AIRCRAFT_TYPE.astype(int).map(lookup)
    own = p52.dropna(subset=["ac"]).groupby("ac")[[c for c in OWN_COLS if c in p52]].sum().sum(axis=1)
    f41 = manual.load_form41(man, cfg["carrier"], lookup, s, v)
    return {k: (f41.loc[k, "nonfuel_usd"] - own.get(k, 0)) / (f41.loc[k, "air_hours"] / S["a2b"][k]) for k in S["tau"]}


def apply_variant(S, w, variant):
    """noown: tau without ownership. lag: fuel price, planning load factors and demand only from data
    published by the test week (shifted back three months)."""
    if "noown" in variant:
        S["tau"] = ownership(S)
    if "lag" in variant:
        cfg, t0 = S["cfg"], pd.Timestamp(w)
        man, _, t100 = run.manual_inputs(cfg, ROOT)
        S["price"] = manual.load_fuel_price(man, cfg["carrier"], t0 - pd.DateOffset(months=5), t0 - pd.DateOffset(months=3))
        d = pd.to_datetime(S["f"].FlightDate)
        hist = S["f"][(d < t0 - pd.Timedelta(days=90)) & (d >= t0 - pd.Timedelta(days=180))]
        lf = hist.groupby(["Origin", "Dest", "ac"]).load_factor.mean().to_dict()
        lf.update(hist.groupby(["Origin", "Dest"]).load_factor.mean().to_dict())
        S["lfmap"] = lf
        c2 = yaml.safe_load(yaml.safe_dump(cfg))
        c2["periods"]["valid_end"] = str(((t0 - pd.DateOffset(months=3)).replace(day=1) - pd.Timedelta(days=1)).date())
        S["demand"] = optimize.demand_table(t100, c2, None)
    return S


def week(w, variant="base"):
    OUT.mkdir(parents=True, exist_ok=True)
    S = R.setup(run.load_cfg(ROOT / "config.yaml"), w)
    S = apply_variant(S, w, variant)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    t0 = pd.Timestamp(w)
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    D = {"plan": run.plan_durations(S["f"], *args, q=0.5), "asym": run.realized_durations(*args),
         "sym": R.symmetric_durations(*args),
         "s15": medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, pd.Timestamp(cfg["periods"]["train_start"]),
                        pd.Timestamp(cfg["periods"]["valid_end"]) + pd.Timedelta(days=1)),
         "s15r": medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, t0 - pd.Timedelta(days=28), t0)}
    st = pairs.join(legs.set_index("leg")[["sched_block"]], on="leg")
    kgpbh = S["t2"].set_index("ac").form41_kg_per_air_hour * pd.Series(S["a2b"])
    st["fuel_kg"] = st.ac.map(kgpbh) * st.sched_block / 60
    for t in cfg["ml"]["targets"]:
        st[t] = 0.0
    st = st.set_index(["leg", "ac"])
    C = {k: R.coef(S, v) for k, v in D.items()}
    C["static"] = R.coef(S, st, block=st.sched_block)
    for ev_ in ("asym", "sym"):
        for kind in ("f41", "raw"):
            C[f"{ev_}_{kind}"] = R.coef(S, alt_fuel(D[ev_], legs, S, kind))
    dist = legs.set_index("leg").distance * 1.609344
    for k in C:
        C[k] = C[k].join(dist.rename("distance_km"), on="leg")
    solve = R.solver(S)
    A = {"Actual": dict(zip(legs.leg, legs.ac)), "S1": solve(C["static"])["assign"],
         "S1.5": solve(C["s15"])["assign"], "S1.5r": solve(C["s15r"])["assign"], "S2": solve(C["plan"])["assign"]}
    old = ROOT / "outputs" / "revision" / f"week_{w}.pkl"
    if old.exists():
        o = pickle.load(open(old, "rb"))
        A["Knee"] = o["assign"]["S3 Knee point"]
        A["EmisMin"] = o["assign"]["S3 Emission-minimizing end"]
    # prediction accuracy in the test week (actual type, realized conditions)
    acc = {}
    real = legs[["leg", "ac", "taxi_out", "air_time", "taxi_in"]].set_index(["leg", "ac"])
    for name, d in (("pred_sym", D["sym"]), ("median", D["s15"]), ("median_recent", D["s15r"])):
        j = real.join(d[cfg["ml"]["targets"]], rsuffix="_p", how="inner")
        acc[name] = {t: float(np.sqrt(((j[t] - j[t + "_p"]) ** 2).mean())) for t in cfg["ml"]["targets"]}
    scores = {ev_: {n: ev(a, C[ev_]) for n, a in A.items()}
              for ev_ in ("asym", "sym", "asym_f41", "asym_raw", "sym_f41", "sym_raw")}
    days = {}
    for ev_ in ("asym", "sym", "asym_f41", "asym_raw"):
        for n, a in A.items():
            idx = pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])
            x = C[ev_].loc[idx].reset_index().join(legs.set_index("leg")[["FlightDate"]], on="leg")
            days[(ev_, n)] = x.groupby("FlightDate")[["cost_usd", "co2_kg"]].sum()
    blk = (D["asym"].taxi_out + D["asym"].air_time + D["asym"].taxi_in) / 60
    mix = {n: blk.loc[pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])].groupby(level="ac").sum().to_dict()
           for n, a in A.items()}
    res = dict(week=w, variant=variant, n_legs=len(legs), scores=scores, acc=acc, days=days, mix=mix, price=S["price"],
               tau=S["tau"],
               differ={(a, b): sum(A[a][l] != A[b][l] for l in A[a]) for a in A for b in A if a < b})
    pickle.dump(res, open(OUT / (f"week_{w}.pkl" if variant == "base" else f"week_{w}_{variant}.pkl"), "wb"))
    print("done", w, len(legs), flush=True)


def sens(w):
    S = R.setup(run.load_cfg(ROOT / "config.yaml"), w)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    dp, da = run.plan_durations(S["f"], *args, q=0.5), run.realized_durations(*args)
    ds = medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, pd.Timestamp(cfg["periods"]["train_start"]),
                 pd.Timestamp(cfg["periods"]["valid_end"]) + pd.Timedelta(days=1))
    out = {}
    # fleet caps: +10%, +20% slack, and -10% where feasible
    base_caps = optimize.fleet_caps(legs, 0.0)
    for sl in (-0.1, 0.1, 0.2):
        caps = {k: max(1, int(np.floor(v * (1 + sl)))) if sl < 0 else int(np.ceil(v * (1 + sl))) for k, v in base_caps.items()}
        row = {}
        for name, c in (("S1.5", R.coef(S, ds)), ("S2", R.coef(S, dp))):
            fam = optimize.FAM(legs, c, caps, cfg["min_turn_minutes"], cfg["economics"]["service_level_theta"], cfg)
            r = fam.single("obj1")
            row[name] = None if r is None else ev(r["assign"], R.coef(S, da).join(
                (legs.set_index("leg").distance * 1.609344).rename("distance_km"), on="leg"))
        out[f"caps {sl:+.0%}"] = row
        print("caps", sl, {k: (None if v is None else round(v["co2_t"])) for k, v in row.items()}, flush=True)
    # tau without ownership (rentals, depreciation, amortization of flight equipment)
    man, lookup, _ = run.manual_inputs(cfg, ROOT)
    p52 = manual._read_folder(man / "p52")
    p52 = p52[p52.UNIQUE_CARRIER == cfg["carrier"]]
    s, v = pd.Timestamp(cfg["periods"]["train_start"]), pd.Timestamp(cfg["periods"]["valid_end"])
    yq = p52.YEAR * 10 + p52.QUARTER
    p52 = p52[(yq >= s.year * 10 + 1) & (yq <= v.year * 10 + (v.month - 1) // 3 + 1)].copy()
    p52["ac"] = p52.AIRCRAFT_TYPE.astype(int).map(lookup)
    own = p52.dropna(subset=["ac"]).groupby("ac")[[c for c in OWN_COLS if c in p52]].sum().sum(axis=1)
    f41 = manual.load_form41(man, cfg["carrier"], lookup, s, v)
    tau2 = {k: (f41.loc[k, "nonfuel_usd"] - own.get(k, 0)) / (f41.loc[k, "air_hours"] / S["a2b"][k])
            for k in S["tau"]}
    out["tau"] = {"base": S["tau"], "no_ownership": tau2,
                  "own_share": {k: float(own.get(k, 0) / f41.loc[k, "nonfuel_usd"]) for k in S["tau"]}}
    S2 = dict(S, tau=tau2)
    ca = R.coef(S2, da).join((legs.set_index("leg").distance * 1.609344).rename("distance_km"), on="leg")
    row = {}
    for name, d in (("S1.5", ds), ("S2", dp)):
        a = R.solver(S2)(R.coef(S2, d))["assign"]
        row[name] = ev(a, ca)
    out["tau_no_ownership"] = row
    print("tau", {k: round(v["co2_t"]) for k, v in row.items()}, flush=True)
    pickle.dump(out, open(OUT / f"sens_{w}.pkl", "wb"))


if __name__ == "__main__":
    if sys.argv[1] == "week":
        week(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "base")
    elif sys.argv[1] == "sens":
        sens(sys.argv[2])
