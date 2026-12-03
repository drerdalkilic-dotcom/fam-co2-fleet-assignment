"""Week-level tests for every comparison reported in the paper, from the stored weekly runs.

    python tables_final.py

Every interval uses the same seed and therefore the same 10,000 week-block resamples (one fixed index
matrix per number of weeks), so all tables come from one run of one script. Writes
outputs/final/week_level_tests_all.csv (one row per period, cost definition, scoring, comparison and metric,
with the weekly values).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "final"
SEED, B = 20240401, 10000
SPRING = [str(d.date()) for d in pd.date_range("2024-04-01", "2024-05-20", freq="7D")]
SUMMER = [str(d.date()) for d in pd.date_range("2024-06-03", "2024-08-19", freq="7D")]


def load(folder, pattern, weeks, extra=()):
    """Scores by week; files named in `extra` (same week) add the strategies the main file lacks
    (seasonal medians, block-hour caps). Strategies in both files must agree, which is checked."""
    out = {}
    for w in weeks:
        p = ROOT / "outputs" / folder / pattern.format(w=w)
        if not p.exists():
            continue
        sc = pickle.load(open(p, "rb"))["scores"]
        for ev_ in sc:
            sc[ev_].pop("S1.5s", None)   # the seasonal benchmark is taken from the _seas2 runs only
        for e in extra:
            q = ROOT / "outputs" / folder / e.format(w=w)
            if q.exists():
                se = pickle.load(open(q, "rb"))["scores"]
                if "_seas2" not in e:
                    for ev_ in se:
                        se[ev_].pop("S1.5s", None)
                for ev_ in sc:
                    for k, v in se.get(ev_, {}).items():
                        if k in sc[ev_]:
                            assert abs(sc[ev_][k]["co2_t"] - v["co2_t"]) < 1e-6, (w, ev_, k)
                        else:
                            sc[ev_][k] = v
        out[w] = sc
    return out


def boot(d):
    n = len(d)
    idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
    bs = d[idx].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d < 0).sum())


def tests(store, period, variant, scoring, comps):
    rows = []
    weeks = sorted(store)
    for a, b in comps:
        if not all(scoring in store[w] and a in store[w][scoring] and b in store[w][scoring] for w in weeks):
            continue
        for m, sc, unit in (("co2_t", 1, "t"), ("cost", 1000, "kUSD")):
            d = np.array([(store[w][scoring][a][m] - store[w][scoring][b][m]) / sc for w in weeks])
            mean, lo, hi, neg = boot(d)
            rows.append(dict(period=period, variant=variant, scoring=scoring, comparison=f"{a} vs {b}", unit=unit,
                             mean=round(mean), lo=round(lo), hi=round(hi), neg=neg, n=len(d),
                             **{w: round(x) for w, x in zip(weeks, d)}))
    return rows


MAIN = [("S1.5", "S1"), ("S1.5r", "S1.5"), ("S2", "S1.5r"), ("S2", "S1.5"), ("S2", "S1"), ("Actual", "S1")]
DECOMP = [("S1m", "S1"), ("S1.5u", "S1m"), ("S1.5", "S1.5u"), ("S1.5", "S1"), ("S2", "S1.5"), ("S2", "S1"),
          ("S1.5_bh", "S1_bh"), ("S2_bh", "S1.5_bh"), ("S2_bh", "S1_bh"), ("Actual", "S1_bh"),
          ("S1.5s", "S1.5"), ("S2", "S1.5s"), ("S1.5s", "S1")]
PREV = [("S1.5_prevcaps", "S1_prevcaps"), ("S2_prevcaps", "S1.5_prevcaps"), ("S2_prevcaps", "S1_prevcaps")]
KNEE = [("Knee", "S2"), ("EmisMin", "S2")]

rows = []
for v, suf in (("base", ""), ("noown", "_noown"), ("noown_lag", "_noown_lag")):
    r2 = load("revision2", "week_{w}" + suf + ".pkl", SPRING)
    for sc in ("asym", "sym", "asym_f41", "asym_raw"):
        rows += tests(r2, "spring", v, sc, MAIN + KNEE)
for v in ("base", "noown"):
    r4 = load("revision4", "week_{w}_" + v + ".pkl", SPRING)
    for sc in ("asym_med", "asym_med_f41", "asym_med_raw"):
        rows += tests(r4, "spring", v, sc, MAIN + KNEE)
    for sc in ("asym", "asym_med"):
        rows += tests(r4, "spring", v, sc, PREV)
SUMMER_EX = [w for w in SUMMER if w != "2024-07-15"]   # week of Delta's July 19, 2024 IT outage
for period, weeks in (("spring", SPRING), ("summer", SUMMER), ("summer_ex0715", SUMMER_EX)):
    for v in ("base", "noown", "demcal", "noown_demcal"):
        r5 = load("revision5", "week_{w}_" + v + ".pkl", weeks, extra=("week_{w}_" + v + "_seas2.pkl", "week_{w}_" + v + "_caps.pkl"))
        if len(r5) < 2:
            continue
        for sc in ("asym", "asym_med", "asym_f41", "asym_raw", "asym_med_f41", "asym_med_raw"):
            rows += tests(r5, period, v + "_r5", sc, DECOMP)
OUT.mkdir(parents=True, exist_ok=True)
T = pd.DataFrame(rows)
for c in T.columns[10:]:
    T[c] = T[c].astype("Int64")   # weekly values, integers; empty where a week is not in the period
T.to_csv(OUT / "week_level_tests_all.csv", index=False)
print(len(T), "rows")
