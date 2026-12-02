"""Additional analyses requested in review.

    python revision.py week 2024-05-06     # solve all strategies for one test week, save to outputs/revision/
    python revision.py summarize           # tables across weeks, bootstrap intervals

Per week it adds, compared with run.py:
  * S1.5: no machine learning; route x type median durations from the training data, converted to fuel
    with the same calibrated OpenAP model that scores the strategies (isolates the value of
    condition-specific predictions from the value of a route-length-aware fuel model).
  * A symmetric evaluation: every type, including the one that actually flew, is scored with the model's
    prediction under the realized conditions of that day.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

import run
from fam import manual, optimize, report
from fam.fuel import FuelModel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "revision"


def symmetric_durations(legs, pairs, mdl, fm, lfmap, cfg):
    feats = [c for c in run.models.FEATURES if c not in ("ac", "seats", "load_factor")]
    base = legs[["leg"] + [c for c in feats if c in legs]]
    an = base.merge(pairs, on="leg")
    return run._predict_pairs(an, mdl, fm, lfmap, cfg, 0.5).groupby(["leg", "ac"]).mean()


def median_durations(f, legs, pairs, fm, lfmap, cfg):
    """S1.5: route x type medians over the training and validation period; no conditions, no ML."""
    P = cfg["periods"]
    d = pd.to_datetime(f.FlightDate)
    h = f[(d >= pd.Timestamp(P["train_start"])) & (d <= pd.Timestamp(P["valid_end"]))]
    T = cfg["ml"]["targets"]
    med = h.groupby(["Origin", "Dest", "ac"])[T].median()
    med_r = h.groupby(["Origin", "Dest"])[T].median()
    x = pairs.join(legs.set_index("leg")[["Origin", "Dest", "distance"]], on="leg")
    x = x.join(med, on=["Origin", "Dest", "ac"])
    r = x[["Origin", "Dest"]].join(med_r, on=["Origin", "Dest"])
    for t in T:
        x[t] = x[t].fillna(r[t])
    x["seats"] = x.ac.map(cfg["seats"])
    x["load_factor"] = [lfmap.get((o, dd, k), lfmap.get((o, dd), 0.82)) for o, dd, k in zip(x.Origin, x.Dest, x.ac)]
    x["fuel_kg"] = fm.fuel(x).values
    return x.set_index(["leg", "ac"])[T + ["load_factor", "fuel_kg"]]


def setup(cfg, week):
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    cfg["periods"]["test_week_start"] = week
    man, lookup, t100 = run.manual_inputs(cfg, ROOT)
    f = pd.read_parquet(ROOT / "data" / "processed" / "flights.parquet")
    mdl = joblib.load(ROOT / "outputs" / "models" / "stage1_models.joblib")
    P = cfg["periods"]
    s, v, t0 = pd.Timestamp(P["train_start"]), pd.Timestamp(P["valid_end"]), pd.Timestamp(week)
    f41 = manual.load_form41(man, cfg["carrier"], lookup, s, v)
    price = manual.load_fuel_price(man, cfg["carrier"], t0 - pd.DateOffset(months=2), t0)
    t_cal = t100[(t100.year * 100 + t100.month >= s.year * 100 + s.month) &
                 (t100.year * 100 + t100.month <= v.year * 100 + v.month)]
    fm = FuelModel(cfg["fleet_types"], cfg)
    t2 = fm.calibrate(t_cal, f41, price)
    a2b = t_cal.groupby("ac").apply(lambda g: g.air_time.sum() / g.ramp_time.sum()).to_dict()
    tau = {k: f41.loc[k, "nonfuel_usd"] / (f41.loc[k, "air_hours"] / a2b[k]) for k in f41.index if k in a2b}
    legs, trimmed = optimize.test_week_legs(f, cfg)
    elig = optimize.eligible_types(f, cfg)
    pairs = pd.DataFrame([(l, k) for l, sp, ka in zip(legs.leg, legs.spoke, legs.ac)
                          for k in sorted(set(elig.get(sp, [])) | {ka}) if k in tau], columns=["leg", "ac"])
    hist = f[(pd.to_datetime(f.FlightDate) < t0) & (pd.to_datetime(f.FlightDate) >= t0 - pd.Timedelta(days=90))]
    lfmap = hist.groupby(["Origin", "Dest", "ac"]).load_factor.mean().to_dict()
    lfmap.update(hist.groupby(["Origin", "Dest"]).load_factor.mean().to_dict())
    demand = optimize.demand_table(t100, cfg, None)
    fares = manual.load_fares(man)
    return dict(cfg=cfg, f=f, mdl=mdl, fm=fm, t2=t2, a2b=a2b, tau=tau, price=price, legs=legs, trimmed=trimmed,
                pairs=pairs, lfmap=lfmap, demand=demand, fares=fares)


def coef(S, dur, *, price=None, rec=None, cv=None, fare_mult=1.0, block=None):
    cfg = S["cfg"]
    econ = optimize.Econ((price or S["price"]) / cfg["physics"]["kg_per_gallon"], S["tau"], S["a2b"],
                         cfg["economics"]["recapture_rate"] if rec is None else rec, cfg["physics"]["co2_per_kg_fuel"])
    dem = S["demand"].copy()
    if cv is not None:
        dem["sigma"] = cv * dem.mu
    fares = S["fares"].assign(fare=S["fares"].fare * fare_mult)
    d = dur[cfg["ml"]["targets"]]
    if block is not None:
        d = d.assign(block_min=block)
    return optimize.build_coefficients(S["legs"], None, d, dur.fuel_kg, dem, fares, econ, cfg["seats"])


def solver(S, theta=None, grid=None):
    cfg = yaml.safe_load(yaml.safe_dump(S["cfg"]))
    if grid:
        cfg["optimization"]["grid_points"] = grid
    th = cfg["economics"]["service_level_theta"] if theta is None else theta

    def solve(c, which="obj1"):
        for sl in (0.0, 0.1, 0.25, 0.5):
            fam = optimize.FAM(S["legs"], c, optimize.fleet_caps(S["legs"], sl), cfg["min_turn_minutes"], th, cfg)
            r = fam.single(which) if which != "front" else run._safe_front(fam)
            if r is not None:
                return r
        raise RuntimeError("infeasible")
    return solve


def week(w, extra=False):
    OUT.mkdir(parents=True, exist_ok=True)
    S = setup(run.load_cfg(ROOT / "config.yaml"), w)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    dur_plan = run.plan_durations(S["f"], *args, q=0.5)
    dur_asym = run.realized_durations(*args)
    dur_sym = symmetric_durations(*args)
    dur_med = median_durations(S["f"], legs, pairs, S["fm"], S["lfmap"], cfg)
    st = pairs.join(legs.set_index("leg")[["sched_block"]], on="leg")
    kgpbh = S["t2"].set_index("ac").form41_kg_per_air_hour * pd.Series(S["a2b"])
    st["fuel_kg"] = st.ac.map(kgpbh) * st.sched_block / 60
    for t in cfg["ml"]["targets"]:
        st[t] = 0.0
    st = st.set_index(["leg", "ac"])
    C = {"plan": coef(S, dur_plan), "real_asym": coef(S, dur_asym), "real_sym": coef(S, dur_sym),
         "s15": coef(S, dur_med), "static": coef(S, st, block=st.sched_block)}
    solve = solver(S)
    A = {"Actual (as flown)": dict(zip(legs.leg, legs.ac))}
    A["S1 Static"] = solve(C["static"])["assign"]
    A["S1.5 Route-type medians"] = solve(C["s15"])["assign"]
    A["S2 Cost-only, predicted"] = solve(C["plan"])["assign"]
    front = solve(C["plan"], "front")
    ki = optimize.knee(front)
    A["S3 Cost-minimizing end"] = front[0]["assign"]
    A["S3 Knee point"] = front[ki]["assign"]
    A["S3 Emission-minimizing end"] = front[-1]["assign"]
    res = dict(week=w, legs=legs[["leg", "FlightDate", "Origin", "Dest", "ac", "spoke"]], n_trimmed=len(S["trimmed"]),
               coef={k: v[["fuel_kg", "fuel_usd", "nonfuel_usd", "spill_usd", "cost_usd", "co2_kg", "net_spill_pax", "mu"]]
                     for k, v in C.items()},
               assign=A, front=[{"Z1": p["Z1"], "Z2": p["Z2"], "spill": p.get("spill"), "assign": p["assign"]} for p in front],
               knee=ki, total_mu=float(C["plan"].groupby(level="leg").mu.first().sum()))
    if extra in ("all", "q80"):
        res["front_q80"] = [{"Z1": p["Z1"], "Z2": p["Z2"]} for p in solver(S, grid=80)(C["plan"], "front")]
    with open(OUT / f"week_{w}.pkl", "wb") as fh:
        pickle.dump(res, fh)
    print("done", w, len(legs), "legs, knee", ki, "of", len(front), flush=True)


def extra_checks(w):
    """Theta checks and demand/fare sensitivity for one week (saved separately)."""
    S = setup(run.load_cfg(ROOT / "config.yaml"), w)
    cfg, legs, pairs = S["cfg"], S["legs"], S["pairs"]
    args = (legs, pairs, S["mdl"], S["fm"], S["lfmap"], cfg)
    dur_plan = run.plan_durations(S["f"], *args, q=0.5)
    dur_asym = run.realized_durations(*args)
    dur_sym = symmetric_durations(*args)
    res = {"theta": {}, "sens": {}}
    cp0 = coef(S, dur_plan)
    for th in ():
        fr = solver(S, theta=th, grid=40)(cp0, "front")
        res["theta"][th] = dict(front=[{"Z1": p["Z1"], "Z2": p["Z2"], "spill": p.get("spill"), "assign": p["assign"]}
                                       for p in fr], knee=optimize.knee(fr))
        print("theta", th, len(fr), flush=True)
    for label, kw in {"cv=0.2": dict(cv=0.2), "cv=0.4": dict(cv=0.4), "fare x0.7": dict(fare_mult=0.7)}.items():
        cp, ce, cs = coef(S, dur_plan, **kw), coef(S, dur_asym, **kw), coef(S, dur_sym, **kw)
        a = solver(S)(cp)["assign"]
        res["sens"][label] = dict(s2=a, eval_asym=ce[["cost_usd", "co2_kg"]],
                                  eval_sym=cs[["cost_usd", "co2_kg"]])
        print("sens", label, flush=True)
    with open(OUT / f"extra_{w}.pkl", "wb") as fh:
        pickle.dump(res, fh)
    print("extra done", flush=True)




if __name__ == "__main__":
    if sys.argv[1] == "week":
        week(sys.argv[2], extra=sys.argv[3] if len(sys.argv) > 3 else False)
    elif sys.argv[1] == "extra":
        extra_checks(sys.argv[2])


def evaluate(assign, c):
    return report.evaluate(assign, c.assign(fuel_usd=c.fuel_usd))


def summarize():
    rng = np.random.default_rng(0)
    files = sorted(OUT.glob("week_*.pkl"))
    W = [pickle.load(open(f, "rb")) for f in files]
    rows, daily = [], []
    for r in W:
        s1 = r["assign"]["S1 Static"]
        for ev in ("real_asym", "real_sym"):
            c = r["coef"][ev]
            for name, a in r["assign"].items():
                e = report.evaluate(a, c)
                rows.append({"week": r["week"], "eval": ev, "strategy": name, **e,
                             "legs_reassigned_vs_S1": sum(a[l] != s1[l] for l in a), "legs": len(a)})
                idx = pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])
                x = c.loc[idx].reset_index().join(r["legs"].set_index("leg")[["FlightDate"]], on="leg")
                g = x.groupby("FlightDate")[["cost_usd", "co2_kg"]].sum()
                g["week"], g["eval"], g["strategy"] = r["week"], ev, name
                daily.append(g.reset_index())
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "strategies_by_week.csv", index=False)
    D = pd.concat(daily)
    pairs = [("S1.5 Route-type medians", "S1 Static"), ("S2 Cost-only, predicted", "S1.5 Route-type medians"),
             ("S2 Cost-only, predicted", "S1 Static"), ("S3 Knee point", "S2 Cost-only, predicted"),
             ("S3 Emission-minimizing end", "S2 Cost-only, predicted")]
    out = []
    for ev in ("real_asym", "real_sym"):
        d = D[D["eval"] == ev].pivot_table(index=["week", "FlightDate"], columns="strategy", values=["cost_usd", "co2_kg"])
        for a, b in pairs:
            dc = (d["cost_usd"][a] - d["cost_usd"][b]).values
            de = (d["co2_kg"][a] - d["co2_kg"][b]).values / 1000
            base_e = d["co2_kg"][b].values / 1000
            base_c = d["cost_usd"][b].values
            n = len(dc)
            bs = rng.integers(0, n, size=(5000, n))
            e_w, c_w = de[bs].mean(1) * 7, dc[bs].mean(1) * 7
            pe = de[bs].sum(1) / base_e[bs].sum(1) * 100
            pc = dc[bs].sum(1) / base_c[bs].sum(1) * 100
            wk = (pd.Series(de, index=d.index).groupby(level="week").sum())
            out.append({"eval": ev, "comparison": f"{a} vs {b}", "days": n,
                        "co2_t_per_week": de.mean() * 7, "co2_ci": (np.percentile(e_w, 2.5), np.percentile(e_w, 97.5)),
                        "co2_pct": de.sum() / base_e.sum() * 100, "co2_pct_ci": (np.percentile(pe, 2.5), np.percentile(pe, 97.5)),
                        "cost_usd_per_week": dc.mean() * 7, "cost_ci": (np.percentile(c_w, 2.5), np.percentile(c_w, 97.5)),
                        "cost_pct": dc.sum() / base_c.sum() * 100, "cost_pct_ci": (np.percentile(pc, 2.5), np.percentile(pc, 97.5)),
                        "co2_t_by_week": wk.round(0).to_dict()})
    B = pd.DataFrame(out)
    B.to_csv(OUT / "bootstrap_differences.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(T.groupby(["eval", "strategy"])[["total_cost_usd", "co2_t", "fuel_t", "net_spilled_pax", "legs_reassigned_vs_S1"]].mean().round(0))
    print(B.drop(columns=["co2_t_by_week"]).round(2).to_string())
    print(B[["eval", "comparison", "co2_t_by_week"]].to_string())
    # extra checks on the main week
    for r in W:
        if r["week"] != "2024-05-06":
            continue
        ex = OUT / f"extra_{r['week']}.pkl"
        if ex.exists():
            r.update(pickle.load(open(ex, "rb")))
        else:
            r.update({"theta": {}, "sens": {}})
        print("front points q40:", len(r["front"]))
        cap = r["front"][0]["spill"] + 0.03 * r["total_mu"]
        print("total mu", round(r["total_mu"]), "spill cost-min end", round(r["front"][0]["spill"]),
              "spill emission end", round(r["front"][-1]["spill"]), "cap at 3%", round(cap),
              "cap at 1%", round(r["front"][0]["spill"] + 0.01 * r["total_mu"]))
        for th, t in r["theta"].items():
            fr, k = t["front"], t["knee"]
            ka = fr[k]["assign"]
            best = min(range(len(r["front"])), key=lambda i: sum(ka[l] != r["front"][i]["assign"][l] for l in ka))
            diff = sum(ka[l] != r["front"][best]["assign"][l] for l in ka)
            print(f"theta={th}: points {len(fr)}, knee {k}, Z2 {fr[k]['Z2']:.1f}; closest base point {best} "
                  f"(Z2 {r['front'][best]['Z2']:.1f}), legs differing {diff}; emission end Z2 {fr[-1]['Z2']:.1f} vs base {r['front'][-1]['Z2']:.1f}")
        c_a, c_s = r["coef"]["real_asym"], r["coef"]["real_sym"]
        for lab, s in r["sens"].items():
            print(lab, "asym", _ev(s["s2"], s["eval_asym"]), "sym", _ev(s["s2"], s["eval_sym"]))


def _ev(a, c):
    idx = pd.MultiIndex.from_tuples(list(a.items()), names=["leg", "ac"])
    x = c.loc[idx]
    return (round(float(x.cost_usd.sum())), round(float(x.co2_kg.sum() / 1000), 1))


if __name__ == "__main__" and sys.argv[1] == "summarize":
    summarize()
