"""Fifth-round review analyses.

    python revision3.py week 2024-04-01 [variant]   # S1.5b (bias-shifted medians), aircraft used, block-hour caps
    python revision3.py knee 2024-05-06 noown       # Pareto front and knee with tau without ownership

S1.5b: long-run route x type medians shifted by the mean deviation of the last four weeks' realized durations
from those medians, shrunk toward the route-level deviation (weight n / (n + 20)). This is a fairer recency
baseline than S1.5r, which uses raw medians of the last four weeks.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import revision as R
import revision2 as R2
import run
from fam import optimize, report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "revision3"


def shifted_medians(S, t0):
    cfg, f, legs, pairs = S["cfg"], S["f"], S["legs"], S["pairs"]
    T = cfg["ml"]["targets"]
    d = pd.to_datetime(f.FlightDate)
    long = f[(d >= pd.Timestamp(cfg["periods"]["train_start"])) & (d <= pd.Timestamp(cfg["periods"]["valid_end"]))]
    med = long.groupby(["Origin", "Dest", "ac"])[T].median()
    rec = f[(d >= t0 - pd.Timedelta(days=28)) & (d < t0)].join(med, on=["Origin", "Dest", "ac"], rsuffix="_m")
    for t in T:
        rec[t + "_dev"] = rec[t] - rec[t + "_m"]
    dv = [t + "_dev" for t in T]
    g_rt = rec.groupby(["Origin", "Dest", "ac"])[dv].agg(["mean", "size"])
    g_r = rec.groupby(["Origin", "Dest"])[dv].mean()
    base = R2.medians(f, legs, pairs, S["fm"], S["lfmap"], cfg, pd.Timestamp(cfg["periods"]["train_start"]),
                      pd.Timestamp(cfg["periods"]["valid_end"]) + pd.Timedelta(days=1))
    x = base.reset_index().join(legs.set_index("leg")[["Origin", "Dest", "distance"]], on="leg")
    for t in T:
        m_rt = x[["Origin", "Dest", "ac"]].join(g_rt[(t + "_dev", "mean")].rename("m"), on=["Origin", "Dest", "ac"]).m
        n_rt = x[["Origin", "Dest", "ac"]].join(g_rt[(t + "_dev", "size")].rename("n"), on=["Origin", "Dest", "ac"]).n.fillna(0)
        m_r = x[["Origin", "Dest"]].join(g_r[t + "_dev"].rename("m"), on=["Origin", "Dest"]).m.fillna(0)
        w = n_rt / (n_rt + 20)
        x[t] = (x[t] + w * m_rt.fillna(0) + (1 - w) * m_r).clip(lower=1)
    x["seats"] = x.ac.map(cfg["seats"])
    x["fuel_kg"] = S["fm"].fuel(x).values
    return x.set_index(["leg", "ac"])[T + ["load_factor", "fuel_kg"]]


def fleet_used(S, coef, assign):
    """Smallest number of aircraft of each type that flies the assignment (count-line value, x fixed)."""
    cfg = S["cfg"]
    fam = optimize.FAM(S["legs"], coef, {k: 10 ** 6 for k in S["tau"]}, cfg["min_turn_minutes"], 1.0, cfg)
    m = fam.m
    for (l, k) in fam.pairs:
        m.x[l, k].fix(1 if assign.get(l) == k else 0)
    for o in (m.obj1, m.obj2, m.obj_aug):
        o.deactivate()
    m.objf = pyo.Objective(expr=sum(m.count[k].body for k in m.K))
    pyo.SolverFactory("appsi_highs").solve(m)
    return {k: round(pyo.value(m.count[k].body)) for k in m.K}


def week(w, variant="base"):
    OUT.mkdir(parents=True, exist_ok=True)
    S = R.setup(run.load_cfg(ROOT / "config.yaml"), w)
    S = R2.apply_variant(S, w, variant)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    t0 = pd.Timestamp(w)
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    D = {"plan": run.plan_durations(S["f"], *args, q=0.5), "asym": run.realized_durations(*args),
         "sym": R.symmetric_durations(*args),
         "s15": R2.medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, pd.Timestamp(cfg["periods"]["train_start"]),
                           pd.Timestamp(cfg["periods"]["valid_end"]) + pd.Timedelta(days=1)),
         "s15b": shifted_medians(S, t0)}
    st = pairs.join(legs.set_index("leg")[["sched_block"]], on="leg")
    kgpbh = S["t2"].set_index("ac").form41_kg_per_air_hour * pd.Series(S["a2b"])
    st["fuel_kg"] = st.ac.map(kgpbh) * st.sched_block / 60
    for t in cfg["ml"]["targets"]:
        st[t] = 0.0
    st = st.set_index(["leg", "ac"])
    C = {k: R.coef(S, v) for k, v in D.items()}
    C["static"] = R.coef(S, st, block=st.sched_block)
    for ev_ in ("asym", "sym"):
        C[f"{ev_}_f41"] = R.coef(S, R2.alt_fuel(D[ev_], legs, S, "f41"))
    dist = legs.set_index("leg").distance * 1.609344
    for k in C:
        C[k] = C[k].join(dist.rename("distance_km"), on="leg")
    solve = R.solver(S)
    A = {"Actual": dict(zip(legs.leg, legs.ac)), "S1": solve(C["static"])["assign"],
         "S1.5": solve(C["s15"])["assign"], "S1.5b": solve(C["s15b"])["assign"], "S2": solve(C["plan"])["assign"]}
    caps = optimize.fleet_caps(legs, 0.0)
    used = {n: fleet_used(S, C["plan"], a) for n, a in A.items() if n != "Actual"}
    # block-hour caps: each type limited to 110% of the scheduled block hours it actually flew this week
    sb = C["plan"].sched_block
    act_h = pd.Series({k: sum(sb.get((l, k), 0) for l, kk in A["Actual"].items() if kk == k) / 60 for k in S["tau"]})
    capped = {}
    import os, yaml
    cfg_c = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_c["optimization"]["time_limit_s"] = 120
    for name, c in (() if os.environ.get("SKIPCAP") else (("S1", C["static"]), ("S1.5", C["s15"]), ("S2", C["plan"]))):
        fam = optimize.FAM(legs, c, optimize.fleet_caps(legs, 0.0), cfg["min_turn_minutes"],
                           cfg["economics"]["service_level_theta"], cfg_c)
        m = fam.m
        m.bh = pyo.Constraint(list(S["tau"]), rule=lambda m, k: sum(sb.get((l, kk), 0) / 60 * m.x[l, kk]
                                                                     for (l, kk) in fam.pairs if kk == k) <= 1.10 * act_h[k] + 1)
        r = fam.single("obj1")
        capped[name] = None if r is None else r["assign"]
    scores = {ev_: {n: R2.ev(a, C[ev_]) for n, a in A.items()} for ev_ in ("asym", "sym", "asym_f41", "sym_f41")}
    scores_cap = {ev_: {n: (None if a is None else R2.ev(a, C[ev_])) for n, a in capped.items()}
                  for ev_ in ("asym", "sym", "asym_f41")}
    for ev_ in scores_cap:
        scores_cap[ev_]["Actual"] = R2.ev(A["Actual"], C[ev_])
    blk = (D["asym"].taxi_out + D["asym"].air_time + D["asym"].taxi_in) / 60
    mix_cap = {n: (None if a is None else blk.loc[pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])]
                   .groupby(level="ac").sum().to_dict()) for n, a in capped.items()}
    res = dict(week=w, variant=variant, caps=caps, used=used, act_hours=act_h.to_dict(), scores=scores,
               scores_cap=scores_cap, mix_cap=mix_cap)
    pickle.dump(res, open(OUT / f"week_{w}_{variant}.pkl", "wb"))
    print("done", w, variant, flush=True)


def knee(w, variant="noown"):
    OUT.mkdir(parents=True, exist_ok=True)
    S = R.setup(run.load_cfg(ROOT / "config.yaml"), w)
    S = R2.apply_variant(S, w, variant)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    cp = R.coef(S, run.plan_durations(S["f"], *args, q=0.5))
    ca = R.coef(S, run.realized_durations(*args)).join((legs.set_index("leg").distance * 1.609344).rename("distance_km"), on="leg")
    import os
    front = R.solver(S, grid=int(os.environ.get("GRID", 40)))(cp, "front")
    ki = optimize.knee(front)
    res = dict(week=w, variant=variant, n=len(front), knee=ki,
               S2=R2.ev(front[0]["assign"], ca), Knee=R2.ev(front[ki]["assign"], ca), EmisMin=R2.ev(front[-1]["assign"], ca))
    pickle.dump(res, open(OUT / f"knee_{w}_{variant}.pkl", "wb"))
    print("knee done", w, len(front), ki, flush=True)


if __name__ == "__main__":
    {"week": week, "knee": knee}[sys.argv[1]](sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "base")
