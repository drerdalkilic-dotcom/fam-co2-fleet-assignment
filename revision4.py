"""Seventh-round review analyses.

    python revision4.py week 2024-04-01 [noown]   # counterfactual-duration scoring, type-match shares,
                                                  # fleet caps from the previous week, spill scoring sensitivity

* Scoring "asym_med": observed durations where the assigned type is the type that flew; long-run route x type
  medians (S1.5's coefficients) for every other type. No prediction model enters this scoring.
* Fleet caps from the previous week: M_k = max over days of distinct tails of type k in week t-1, so the
  planner uses no information from the test week except the schedule.
* Spill scoring sensitivity: assignments fixed at their base-case plans; only the scoring uses CV 0.2 / 0.4
  and fares x0.7 / x1.3.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd
import yaml

import revision as R
import revision2 as R2
import run
from fam import optimize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "revision4"


def caps_solver(S, caps0):
    cfg = S["cfg"]

    def solve(c):
        for sl in (0.0, 0.1, 0.25, 0.5):
            caps = {k: int(-(-caps0.get(k, 0) * (1 + sl) // 1)) for k in S["tau"]}
            fam = optimize.FAM(S["legs"], c, caps, cfg["min_turn_minutes"], cfg["economics"]["service_level_theta"], cfg)
            r = fam.single("obj1")
            if r is not None:
                return r["assign"], sl
        return None, None
    return solve


def week(w, variant="base"):
    OUT.mkdir(parents=True, exist_ok=True)
    S = R.setup(run.load_cfg(ROOT / "config.yaml"), w)
    S = R2.apply_variant(S, w, variant)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    t0 = pd.Timestamp(w)
    T = cfg["ml"]["targets"]
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    D = {"plan": run.plan_durations(S["f"], *args, q=0.5), "asym": run.realized_durations(*args),
         "s15": R2.medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, pd.Timestamp(cfg["periods"]["train_start"]),
                           pd.Timestamp(cfg["periods"]["valid_end"]) + pd.Timedelta(days=1)),
         "s15r": R2.medians(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg, t0 - pd.Timedelta(days=28), t0)}
    # observed where the type flew, long-run medians elsewhere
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
    for ev_ in ("asym", "asym_med"):
        for kind in ("f41", "raw"):
            C[f"{ev_}_{kind}"] = R.coef(S, R2.alt_fuel(D[ev_], legs, S, kind))
    sens = {"cv0.2": dict(cv=0.2), "cv0.4": dict(cv=0.4), "fare0.7": dict(fare_mult=0.7), "fare1.3": dict(fare_mult=1.3)}
    for k, kw in sens.items():
        C[f"asym_{k}"] = R.coef(S, D["asym"], **kw)
    dist = legs.set_index("leg").distance * 1.609344
    for k in C:
        C[k] = C[k].join(dist.rename("distance_km"), on="leg")
    solve = R.solver(S)
    A = {"Actual": dict(zip(legs.leg, legs.ac)), "S1": solve(C["static"])["assign"],
         "S1.5": solve(C["s15"])["assign"], "S1.5r": solve(C["s15r"])["assign"], "S2": solve(C["plan"])["assign"]}
    old = ROOT / "outputs" / "revision" / f"week_{w}.pkl"
    if variant == "base" and old.exists():
        o = pickle.load(open(old, "rb"))
        A["Knee"] = o["assign"]["S3 Knee point"]
        A["EmisMin"] = o["assign"]["S3 Emission-minimizing end"]
    # fleet caps from the previous week
    c2 = yaml.safe_load(yaml.safe_dump(cfg))
    c2["periods"]["test_week_start"] = str((t0 - pd.Timedelta(days=7)).date())
    prev_legs, _ = optimize.test_week_legs(S["f"], c2)
    caps_prev = optimize.fleet_caps(prev_legs, 0.0)
    caps_now = optimize.fleet_caps(legs, 0.0)
    ps = caps_solver(S, caps_prev)
    slack = {}
    for n, c in (("S1", C["static"]), ("S1.5", C["s15"]), ("S2", C["plan"])):
        A[n + "_prevcaps"], slack[n] = ps(c)
    evs = ["asym", "asym_med", "asym_f41", "asym_raw", "asym_med_f41", "asym_med_raw"] + [f"asym_{k}" for k in sens]
    scores = {ev_: {n: R2.ev(a, C[ev_]) for n, a in A.items() if a is not None} for ev_ in evs}
    act = A["Actual"]
    match = {n: sum(a[l] == act[l] for l in act) / len(act) for n, a in A.items() if a is not None}
    res = dict(week=w, variant=variant, n_legs=len(legs), scores=scores, match=match, assign=A,
               caps_prev=caps_prev, caps_now=caps_now, slack_prev=slack)
    pickle.dump(res, open(OUT / f"week_{w}_{variant}.pkl", "wb"))
    print("done", w, variant, {n: round(v, 3) for n, v in match.items()}, slack, flush=True)


if __name__ == "__main__":
    week(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "base")
