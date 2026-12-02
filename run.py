"""Run the study end to end.

    python run.py                      # real data: download, build, train, optimize
    python run.py --steps build train  # selected steps
    python run.py --synthetic          # pipeline test on synthetic data (NOT results)
"""
from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from fam import dataset, download, manual, models, optimize, report
from fam.fuel import FuelModel

ROOT = Path(__file__).resolve().parent
STEPS = ["download", "build", "train", "optimize"]


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def manual_inputs(cfg, root):
    man = root / cfg["data_dir"] / "raw" / "manual"
    lookup = manual.load_aircraft_lookup(man, cfg["aircraft_map"])
    t100 = manual.load_t100(man, cfg["carrier"], lookup)
    if cfg.get("seats") == "auto":
        t = t100[t100.ac.isin(cfg["fleet_types"])].groupby("ac")[["seats", "departures"]].sum()
        cfg["seats"] = {k: int(round(v)) for k, v in (t.seats / t.departures).items()}
        print(f"  seats from T-100: {cfg['seats']}")
    return man, lookup, t100


def step_download(cfg, root):
    raw = root / cfg["data_dir"] / "raw"
    P = cfg["periods"]
    start = pd.Timestamp(P["train_start"]).date()
    end = (pd.Timestamp(P["test_week_start"]) + timedelta(days=6)).date()
    download.download_ontime(raw, start, end)
    download.download_faa(raw)
    ot = dataset.load_ontime(raw, start, end)
    car = ot[(ot.Reporting_Airline == cfg["carrier"]) & ((ot.Origin == cfg["hub"]) | (ot.Dest == cfg["hub"]))]
    stations = sorted(set(car.Origin) | set(car.Dest))
    download.download_asos(raw, stations, start - timedelta(days=1), end + timedelta(days=2))
    download.download_era5(raw, cfg, start, end)


def step_build(cfg, root):
    _, _, t100 = manual_inputs(cfg, root)
    f = dataset.build(cfg, root, t100)
    out = root / cfg["data_dir"] / "processed"
    out.mkdir(parents=True, exist_ok=True)
    f.to_parquet(out / "flights.parquet", index=False)
    print(f"  {len(f):,} flights, {f.spoke.nunique()} routes, types: {sorted(f.ac.unique())}")


def step_train(cfg, root):
    f = pd.read_parquet(root / cfg["data_dir"] / "processed" / "flights.parquet")
    out = root / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    t1 = models.evaluate_models(f, cfg)
    t1.to_csv(out / "table1_prediction.csv", index=False)
    models.fit_final(f, cfg, t1, out / "models")
    imp = models.shap_figures(f, cfg, out / "figures")
    imp.to_csv(out / "shap_importance_air_time.csv")


def plan_durations(f, legs, pairs, mdl, fm, lfmap, cfg, q=0.5):
    """Expected durations and fuel for each (leg, type), using analog days from the 4 weeks before."""
    t0 = pd.Timestamp(cfg["periods"]["test_week_start"])
    d = pd.to_datetime(f.FlightDate)
    hist = f[(d >= t0 - pd.Timedelta(days=28)) & (d < t0)]
    keys = [["Origin", "Dest", "dow", "dep_hour_local"], ["Origin", "Dest", "dep_hour_local"], ["Origin", "Dest"]]
    feats = [c for c in models.FEATURES if c not in ("ac", "seats", "load_factor")]
    found, left = [], legs[["leg", "Origin", "Dest", "dow", "dep_hour_local"]]
    for k in keys:
        m = left.merge(hist[k + [c for c in feats if c not in k]], on=k, how="inner")
        found.append(m)
        left = left[~left.leg.isin(m.leg)]
        if left.empty:
            break
    an = pd.concat(found, ignore_index=True)
    an = an.merge(pairs, on="leg")
    return _predict_pairs(an, mdl, fm, lfmap, cfg, q).groupby(["leg", "ac"]).mean()


def realized_durations(legs, pairs, mdl, fm, lfmap, cfg):
    """Observed durations where the type flew; predictions under that day's conditions otherwise."""
    feats = [c for c in models.FEATURES if c not in ("ac", "seats", "load_factor")]
    base = legs[["leg"] + [c for c in feats if c in legs] + ["ac", "taxi_out", "air_time", "taxi_in", "load_factor"]] \
        .rename(columns={"ac": "ac_actual", "taxi_out": "o_to", "air_time": "o_air", "taxi_in": "o_ti", "load_factor": "o_lf"})
    an = base.merge(pairs, on="leg")
    p = _predict_pairs(an, mdl, fm, lfmap, cfg, 0.5)
    same = (an.ac == an.ac_actual).values
    obs = an.loc[same, ["o_to", "o_air", "o_ti", "o_lf"]].values
    p.loc[same, ["taxi_out", "air_time", "taxi_in", "load_factor"]] = obs
    p.loc[same, "fuel_kg"] = fm.fuel(p.loc[same].assign(distance=an.loc[same, "distance"].values,
                                                       seats=an.loc[same, "ac"].map(cfg["seats"]).values,
                                                       ac=an.loc[same, "ac"].values)).values
    return p.groupby(["leg", "ac"]).mean()


def _predict_pairs(an, mdl, fm, lfmap, cfg, q):
    an = an.copy()
    an["seats"] = an.ac.map(cfg["seats"])
    an["load_factor"] = [lfmap.get((o, d, k), lfmap.get((o, d), 0.82)) for o, d, k in zip(an.Origin, an.Dest, an.ac)]
    out = pd.DataFrame({"leg": an.leg.values, "ac": an.ac.values})
    for t in cfg["ml"]["targets"]:
        out[t] = np.clip(mdl[(t, q)].predict(an), 1, None)
    out["load_factor"] = an.load_factor.values
    tmp = an[["ac", "distance", "seats", "load_factor"]].reset_index(drop=True).join(
        out[cfg["ml"]["targets"]].reset_index(drop=True))
    out["fuel_kg"] = fm.fuel(tmp).values
    return out


def step_optimize(cfg, root, grid_override=None):
    out = root / cfg["out_dir"]
    man, lookup, t100 = manual_inputs(cfg, root)
    f = pd.read_parquet(root / cfg["data_dir"] / "processed" / "flights.parquet")
    mdl = joblib.load(out / "models" / "stage1_models.joblib")
    P = cfg["periods"]
    s, v = pd.Timestamp(P["train_start"]), pd.Timestamp(P["valid_end"])
    t0 = pd.Timestamp(P["test_week_start"])

    # economics and calibration
    f41 = manual.load_form41(man, cfg["carrier"], lookup, s, v)
    price_gal = cfg["economics"]["fuel_price_usd_per_gallon"] or \
        manual.load_fuel_price(man, cfg["carrier"], t0 - pd.DateOffset(months=2), t0)
    t_cal = t100[(t100.year * 100 + t100.month >= s.year * 100 + s.month) &
                 (t100.year * 100 + t100.month <= v.year * 100 + v.month)]
    fm = FuelModel(cfg["fleet_types"], cfg)
    t2 = fm.calibrate(t_cal, f41, price_gal)
    t2.to_csv(out / "table2_calibration.csv", index=False)
    a2b = t_cal.groupby("ac").apply(lambda g: g.air_time.sum() / g.ramp_time.sum()).to_dict()
    tau = {k: f41.loc[k, "nonfuel_usd"] / (f41.loc[k, "air_hours"] / a2b[k]) for k in f41.index if k in a2b}
    econ = optimize.Econ(price_gal / cfg["physics"]["kg_per_gallon"], tau, a2b,
                         cfg["economics"]["recapture_rate"], cfg["physics"]["co2_per_kg_fuel"])

    # schedule, eligibility, caps
    legs, trimmed = optimize.test_week_legs(f, cfg)
    elig = optimize.eligible_types(f, cfg)
    pairs = pd.DataFrame([(l, k) for l, sp, ka in zip(legs.leg, legs.spoke, legs.ac)
                          for k in sorted(set(elig.get(sp, [])) | {ka}) if k in tau], columns=["leg", "ac"])
    caps = optimize.fleet_caps(legs)
    hist = f[(pd.to_datetime(f.FlightDate) < t0) & (pd.to_datetime(f.FlightDate) >= t0 - pd.Timedelta(days=90))]
    lfmap = hist.groupby(["Origin", "Dest", "ac"]).load_factor.mean().to_dict()
    lfmap.update(hist.groupby(["Origin", "Dest"]).load_factor.mean().to_dict())
    demand = optimize.demand_table(t100, cfg, None)
    fares = manual.load_fares(man)

    # coefficients
    def coef_from(dur):
        c = optimize.build_coefficients(legs, None, dur[cfg["ml"]["targets"]], dur.fuel_kg, demand, fares, econ, cfg["seats"])
        return c
    plan = {q: coef_from(plan_durations(f, legs, pairs, mdl, fm, lfmap, cfg, q)) for q in [0.5] + cfg["ml"]["quantiles"]}
    real = coef_from(realized_durations(legs, pairs, mdl, fm, lfmap, cfg))
    st = pairs.copy().join(legs.set_index("leg")[["sched_block"]], on="leg")
    kgpbh = t2.set_index("ac").form41_kg_per_air_hour * pd.Series(a2b)
    st["fuel_kg"] = st.ac.map(kgpbh) * st.sched_block / 60
    st["taxi_out"], st["air_time"], st["taxi_in"] = 0.0, 0.0, 0.0
    st = st.set_index(["leg", "ac"])
    static = optimize.build_coefficients(legs, None, st[["taxi_out", "air_time", "taxi_in"]].assign(block_min=st.sched_block),
                                         st.fuel_kg, demand, fares, econ, cfg["seats"])

    theta = cfg["economics"]["service_level_theta"]
    turn = cfg["min_turn_minutes"]

    def solve(coef, which="obj1", slack_try=(0.0, 0.1, 0.25, 0.5)):
        for sl in slack_try:
            fam = optimize.FAM(legs, coef, optimize.fleet_caps(legs, sl), turn, theta, cfg)
            r = fam.single(which) if which != "front" else _safe_front(fam)
            if r is not None:
                return r, sl
        raise RuntimeError("Infeasible even with 50% extra aircraft; check the schedule trimming.")

    if grid_override:
        cfg["optimization"]["grid_points"] = grid_override
    s1, sl1 = solve(static)
    s2, sl2 = solve(plan[0.5])
    front, sl3 = solve(plan[0.5], "front")
    ki = optimize.knee(front)
    actual = dict(zip(legs.leg, legs.ac))
    strategies = {"Actual (as flown)": actual, "S1 Static": s1["assign"], "S2 Cost-only, predicted": s2["assign"],
                  "S3 Cost-minimizing end": front[0]["assign"], "S3 Knee point": front[ki]["assign"],
                  "S3 Emission-minimizing end": front[-1]["assign"]}
    t3 = report.table3(strategies, real, s1["assign"])
    t3.to_csv(out / "table3_assignments.csv", index=False)
    pf = pd.DataFrame([{"point": i, "plan_cost_usd": p["Z1"], "plan_co2_t": p["Z2"],
                        **report.evaluate(p["assign"], real)} for i, p in enumerate(front)])
    pf["knee"] = pf.point == ki
    pf.to_csv(out / "pareto_front.csv", index=False)
    report.table4(pf).to_csv(out / "table4_mac.csv", index=False)
    report.figure2(pf, t3, out / "figures" / "fig2_pareto.png", synthetic=root.name == "synthetic_test")

    # sensitivity
    sens = []
    base = dict(price=econ.price_usd_per_kg, rec=econ.recapture, theta=theta)

    def run_case(label, coef_plan, coef_eval, th=theta, grid=10):
        nonlocal theta
        old, theta = theta, th
        cfg_g = cfg["optimization"]["grid_points"]
        cfg["optimization"]["grid_points"] = grid
        try:
            a, _ = solve(coef_plan)
            fr, _ = solve(coef_plan, "front")
            kk = optimize.knee(fr)
            ra, rk = report.evaluate(a["assign"], coef_eval), report.evaluate(fr[kk]["assign"], coef_eval)
            sens.append({"case": label, "S2_cost_usd": ra["total_cost_usd"], "S2_co2_t": ra["co2_t"],
                         "knee_cost_usd": rk["total_cost_usd"], "knee_co2_t": rk["co2_t"], "front_points": len(fr)})
        finally:
            theta = old
            cfg["optimization"]["grid_points"] = cfg_g

    def recoef(coef, price=None, rec=None):
        e2 = optimize.Econ(price or econ.price_usd_per_kg, tau, a2b, econ.recapture if rec is None else rec, econ.co2_factor)
        c = coef.reset_index()
        return optimize.build_coefficients(legs, None, c.set_index(["leg", "ac"])[cfg["ml"]["targets"]],
                                           c.set_index(["leg", "ac"]).fuel_kg, demand, fares, e2, cfg["seats"])

    run_case("Base", plan[0.5], real)
    for m in (0.7, 1.3):
        run_case(f"Fuel price x{m}", recoef(plan[0.5], price=econ.price_usd_per_kg * m),
                 recoef(real, price=econ.price_usd_per_kg * m))
    for r in (0.0, 0.30):
        run_case(f"Recapture {r:.2f}", recoef(plan[0.5], rec=r), recoef(real, rec=r))
    for th in (0.01, 0.05):
        run_case(f"Service level theta {th:.2f}", plan[0.5], real, th=th)
    for q in cfg["ml"]["quantiles"]:
        run_case(f"Coefficients at P{int(q * 100)}", plan[q], real)
    # robustness: P50 decisions judged in a P90 world
    p90 = plan[max(cfg["ml"]["quantiles"])]
    a50, a90 = s2["assign"], solve(p90)[0]["assign"]
    rob = pd.DataFrame([{"decision": "chosen with P50", **report.evaluate(a50, p90)},
                        {"decision": "chosen with P90", **report.evaluate(a90, p90)}])
    pd.DataFrame(sens).to_csv(out / "table5_sensitivity.csv", index=False)
    rob.to_csv(out / "table5b_robustness_p90.csv", index=False)

    meta = {"legs": int(len(legs)), "legs_trimmed_for_balance": int(len(trimmed)), "pairs": int(len(pairs)),
            "fleet_caps": caps, "cap_slack_used": {"S1": sl1, "S2": sl2, "S3": sl3},
            "fuel_price_usd_per_gal": price_gal, "tau_usd_per_block_hour": tau, "air_to_block": a2b,
            "pareto_points": len(front), "knee_index": ki}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    report.markdown(out, synthetic=root.name == "synthetic_test")


def _safe_front(fam):
    try:
        return fam.augmecon2()
    except RuntimeError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--synthetic", action="store_true", help="pipeline test on synthetic data; NOT results")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    root = ROOT
    if a.synthetic:
        from fam import synthetic
        root = ROOT / "synthetic_test"
        root.mkdir(exist_ok=True)
        if "download" in a.steps:
            print("== synthetic raw data")
            print(synthetic.make(root, cfg))
    for s in STEPS:
        if s not in a.steps or (s == "download" and a.synthetic):
            continue
        print(f"== {s}")
        globals()[f"step_{s}"](cfg, root)


if __name__ == "__main__":
    main()
