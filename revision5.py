"""Eighth-round review analyses.

    python revision5.py week 2024-04-01 [noown]

* Decomposition of the step from S1 to S1.5:
    S1     Form 41 fuel per block hour x scheduled block time
    S1m    Form 41 fuel per block hour x route-type median block time      (block time effect)
    S1.5u  uncalibrated OpenAP on route-type median durations              (route-length-aware fuel function)
    S1.5   calibrated OpenAP on route-type median durations                (calibration alpha)
* Block-hour caps: every type limited to 110% of the scheduled block hours it actually flew in the week
  (in addition to the aircraft-count caps), for S1, S1.5 and S2.
* Every assignment is scored with observed durations where the assigned type flew, and with either the
  prediction model ("asym") or route-type medians ("asym_med") for all other types.
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo
import yaml

import revision as R
import revision2 as R2
import run
from fam import optimize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "revision5"
DEMCAL = 1.157


def week(w, variant="base"):
    OUT.mkdir(parents=True, exist_ok=True)
    S = R.setup(run.load_cfg(ROOT / "config.yaml"), w)
    S = R2.apply_variant(S, w, variant)
    if "demcal" in variant:
        # demand scaled so that the spill model reproduces the T-100 load factor of the study routes over
        # January 2023 - March 2024 (factor from spill_check.py; uses no data after the fitting period)
        S["demand"] = S["demand"].assign(mu=S["demand"].mu * DEMCAL, sigma=S["demand"].sigma * DEMCAL)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    T = cfg["ml"]["targets"]
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    D = {"plan": run.plan_durations(S["f"], *args, q=0.5), "asym": run.realized_durations(*args),
         "s15": R2.medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, pd.Timestamp(cfg["periods"]["train_start"]),
                           pd.Timestamp(cfg["periods"]["valid_end"]) + pd.Timedelta(days=1))}
    am = D["s15"].copy()
    flown = pd.MultiIndex.from_arrays([legs.leg, legs.ac], names=["leg", "ac"])
    cols = T + ["load_factor", "fuel_kg"]
    am.loc[flown, cols] = D["asym"].loc[flown, cols].values
    D["asym_med"] = am
    st = pairs.join(legs.set_index("leg")[["sched_block"]], on="leg")
    kgpbh = S["t2"].set_index("ac").form41_kg_per_air_hour * pd.Series(S["a2b"])
    st["fuel_kg"] = st.ac.map(kgpbh) * st.sched_block / 60
    for t in T:
        st[t] = 0.0
    st = st.set_index(["leg", "ac"])
    C = {k: R.coef(S, v) for k, v in D.items()}
    C["static"] = R.coef(S, st, block=st.sched_block)
    C["s1m"] = R.coef(S, R2.alt_fuel(D["s15"], legs, S, "f41"))
    C["s15u"] = R.coef(S, R2.alt_fuel(D["s15"], legs, S, "raw"))
    for ev_ in ("asym", "asym_med"):
        for kind in ("f41", "raw"):
            C[f"{ev_}_{kind}"] = R.coef(S, R2.alt_fuel(D[ev_], legs, S, kind))
    dist = legs.set_index("leg").distance * 1.609344
    for k in C:
        C[k] = C[k].join(dist.rename("distance_km"), on="leg")
    solve = R.solver(S)
    A = {"Actual": dict(zip(legs.leg, legs.ac)), "S1": solve(C["static"])["assign"],
         "S1m": solve(C["s1m"])["assign"], "S1.5u": solve(C["s15u"])["assign"],
         "S1.5": solve(C["s15"])["assign"], "S2": solve(C["plan"])["assign"]}
    # block-hour caps
    sb = C["plan"].sched_block
    act_h = pd.Series({k: sum(sb.get((l, k), 0) for l, kk in A["Actual"].items() if kk == k) / 60 for k in S["tau"]})
    cfg_c = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_c["optimization"]["time_limit_s"] = int(os.environ.get("CAPLIMIT", 120))
    gap = {}
    if not os.environ.get("SKIPCAP"):
        for name, c in (("S1", C["static"]), ("S1.5", C["s15"]), ("S2", C["plan"])):
            fam = optimize.FAM(legs, c, optimize.fleet_caps(legs, 0.0), cfg["min_turn_minutes"],
                               cfg["economics"]["service_level_theta"], cfg_c)
            m = fam.m
            m.bh = pyo.Constraint(list(S["tau"]), rule=lambda m, k: sum(
                sb.get((l, kk), 0) / 60 * m.x[l, kk] for (l, kk) in fam.pairs if kk == k) <= 1.10 * act_h[k] + 1)
            r = fam.single("obj1")
            A[name + "_bh"] = None if r is None else r["assign"]
    evs = ["asym", "asym_med", "asym_f41", "asym_raw", "asym_med_f41", "asym_med_raw"]
    scores = {ev_: {n: R2.ev(a, C[ev_]) for n, a in A.items() if a is not None} for ev_ in evs}
    blk = (D["asym"].taxi_out + D["asym"].air_time + D["asym"].taxi_in) / 60
    mix = {n: blk.loc[pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])].groupby(level="ac").sum().to_dict()
           for n, a in A.items() if a is not None}
    act = A["Actual"]
    match = {n: sum(a[l] == act[l] for l in act) / len(act) for n, a in A.items() if a is not None}
    # test-week accuracy for the type that flew: prediction under realized conditions vs route-type median
    sym = R.symmetric_durations(*args)
    real = legs[["leg", "ac"] + T].set_index(["leg", "ac"])
    acc = {}
    for name, d in (("pred", sym), ("median", D["s15"])):
        j = real.join(d[T], rsuffix="_p", how="inner")
        acc[name] = {t: float(((j[t] - j[t + "_p"]) ** 2).mean() ** 0.5) for t in T}
        acc[name + "_n"] = len(j)
    res = dict(week=w, variant=variant, n_legs=len(legs), scores=scores, mix=mix, match=match, act_hours=act_h.to_dict(),
               acc=acc)
    pickle.dump(res, open(OUT / f"week_{w}_{variant}.pkl", "wb"))
    print("done", w, variant, {n: round(v["co2_t"]) for n, v in scores["asym"].items()}, flush=True)


if __name__ == "__main__":
    week(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "base")
