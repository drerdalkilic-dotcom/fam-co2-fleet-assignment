"""Stage 2: cost coefficients, time-space fleet assignment model and AUGMECON2."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from scipy.stats import norm

WEEK = 7 * 1440


# ------------------------------------------------------------------ schedule

def test_week_legs(f: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Legs of the test week, trimmed so arrivals equal departures at every spoke."""
    t0 = pd.Timestamp(cfg["periods"]["test_week_start"])
    d = pd.to_datetime(f.FlightDate)
    legs = f[(d >= t0) & (d < t0 + pd.Timedelta(days=7))].copy()
    hub = cfg["hub"]
    dropped = []
    for s in legs.spoke.unique():
        out_ = legs[(legs.Origin == s)].sort_values("sched_dep_utc")
        in_ = legs[(legs.Dest == s)].sort_values("sched_dep_utc")
        diff = len(in_) - len(out_)
        if diff > 0:
            dropped += list(in_.index[-diff:])
        elif diff < 0:
            dropped += list(out_.index[:(-diff)])
    trimmed = legs.loc[dropped]
    legs = legs.drop(index=dropped).reset_index().rename(columns={"index": "row"})
    legs["leg"] = np.arange(len(legs))
    count_t = t0.tz_localize("UTC") + pd.Timedelta(hours=cfg["optimization"]["count_time_utc_hour"])
    legs["dep_rel"] = ((legs.sched_dep_utc - count_t).dt.total_seconds() / 60) % WEEK
    return legs, trimmed


def eligible_types(f: pd.DataFrame, cfg: dict) -> dict:
    """Types that flew each (unordered) route at least min_flights times before the test week."""
    t0 = pd.Timestamp(cfg["periods"]["test_week_start"])
    h = f[pd.to_datetime(f.FlightDate) < t0]
    n = h.groupby(["spoke", "ac"]).size()
    n = n[n >= cfg["route_selection"]["min_flights_per_type"]]
    return {s: sorted(g.index.get_level_values("ac")) for s, g in n.groupby(level="spoke")}


def fleet_caps(legs: pd.DataFrame, slack: float = 0.0) -> dict:
    """Aircraft devoted to these routes: max over days of distinct tails of each type."""
    d = legs.groupby([pd.to_datetime(legs.FlightDate), "ac"]).Tail_Number.nunique()
    caps = d.groupby(level="ac").max()
    return {k: int(math.ceil(v * (1 + slack))) for k, v in caps.items()}


# ------------------------------------------------------------------ coefficients

@dataclass
class Econ:
    price_usd_per_kg: float
    tau_usd_per_block_hour: dict
    air_to_block: dict
    recapture: float
    co2_factor: float


def demand_table(t100: pd.DataFrame, cfg: dict, hub_routes) -> pd.DataFrame:
    """Mean demand per departure by directional route, from uncensored months."""
    P = cfg["periods"]
    t = t100.copy()
    ym = t.year * 100 + t.month
    s, e = pd.Timestamp(P["train_start"]), pd.Timestamp(P["valid_end"])
    t = t[(ym >= s.year * 100 + s.month) & (ym <= e.year * 100 + e.month)]
    g = t.groupby(["year", "month", "origin", "dest"])[["passengers", "seats", "departures"]].sum()
    g["lf"] = g.passengers / g.seats
    g["ppd"] = g.passengers / g.departures
    lim = cfg["economics"]["uncensored_lf_max"]
    rows = []
    for (o, d), x in g.groupby(level=["origin", "dest"]):
        u = x[x.lf <= lim]
        mu = u.ppd.mean() if len(u) >= 2 else x.ppd.mean() * 1.05
        rows.append({"Origin": o, "Dest": d, "mu": mu, "lf_mean": x.lf.mean()})
    out = pd.DataFrame(rows)
    out["sigma"] = cfg["economics"]["demand_cv"] * out.mu
    return out


def expected_spill(mu, sigma, seats):
    z = (seats - mu) / sigma
    return sigma * norm.pdf(z) - (seats - mu) * (1 - norm.cdf(z))


def build_coefficients(legs, types_of, durations: pd.DataFrame, fuel_kg: pd.Series,
                       demand: pd.DataFrame, fares: pd.DataFrame, econ: Econ, seats: dict) -> pd.DataFrame:
    """durations: index (leg, ac) with taxi_out, air_time, taxi_in (min); fuel_kg same index."""
    c = durations.copy()
    c["fuel_kg"] = fuel_kg
    c = c.reset_index()
    lg = legs.set_index("leg")
    c = c.join(lg[["Origin", "Dest", "sched_block"]], on="leg")
    c = c.merge(demand[["Origin", "Dest", "mu", "sigma"]], on=["Origin", "Dest"], how="left")
    a1 = c[["Origin", "Dest"]].min(axis=1)
    a2 = c[["Origin", "Dest"]].max(axis=1)
    c = c.assign(a1=a1, a2=a2).merge(fares, on=["a1", "a2"], how="left").drop(columns=["a1", "a2"])
    c["fare"] = c.fare.fillna(fares.fare.median())
    c["mu"] = c.mu.fillna(demand.mu.median())
    c["sigma"] = c.sigma.fillna(demand.sigma.median())
    c["block_min"] = c.taxi_out + c.air_time + c.taxi_in if "block_min" not in c else c.block_min
    c["seats"] = c.ac.map(seats)
    c["exp_spill"] = expected_spill(c.mu, c.sigma, c.seats)
    c["net_spill_pax"] = (1 - econ.recapture) * c.exp_spill
    c["fuel_usd"] = econ.price_usd_per_kg * c.fuel_kg
    c["nonfuel_usd"] = c.ac.map(econ.tau_usd_per_block_hour) * c.block_min / 60
    c["spill_usd"] = c.net_spill_pax * c.fare
    c["cost_usd"] = c.fuel_usd + c.nonfuel_usd + c.spill_usd
    c["co2_kg"] = econ.co2_factor * c.fuel_kg
    return c.set_index(["leg", "ac"])


# ------------------------------------------------------------------ model

class FAM:
    """Time-space network fleet assignment (Hane et al., 1995) with two objectives."""

    def __init__(self, legs, coef: pd.DataFrame, caps: dict, turn: dict, theta: float, cfg: dict):
        self.legs, self.coef, self.cfg = legs, coef, cfg
        m = pyo.ConcreteModel()
        pairs = list(coef.index)
        m.P = pyo.Set(initialize=pairs, dimen=2)
        m.x = pyo.Var(m.P, domain=pyo.Binary)
        lg = legs.set_index("leg")

        # nodes and arcs per type
        arcs_in, arcs_out, ground, cross_x, cross_g = {}, {}, [], {}, {}
        for k in sorted(coef.index.get_level_values("ac").unique()):
            kl = [l for (l, kk) in pairs if kk == k]
            ev = {}
            cross_x[k] = []
            for l in kl:
                o, d, dep = lg.at[l, "Origin"], lg.at[l, "Dest"], lg.at[l, "dep_rel"]
                end = dep + coef.at[(l, k), "sched_block"] + turn[k]
                ev.setdefault(o, set()).add(round(dep, 3))
                ev.setdefault(d, set()).add(round(end % WEEK, 3))
                arcs_out.setdefault((k, o, round(dep, 3)), []).append(l)
                arcs_in.setdefault((k, d, round(end % WEEK, 3)), []).append(l)
                if end >= WEEK:
                    cross_x[k].append(l)
            cross_g[k] = []
            for s, times in ev.items():
                ts = sorted(times)
                for i, t in enumerate(ts):
                    nxt = ts[(i + 1) % len(ts)]
                    g = (k, s, t, nxt)
                    ground.append(g)
                    if i == len(ts) - 1:
                        cross_g[k].append(g)
        m.G = pyo.Set(initialize=ground, dimen=4)
        m.y = pyo.Var(m.G, domain=pyo.NonNegativeReals)

        nodes = {}
        for g in ground:
            k, s, t, nxt = g
            nodes.setdefault((k, s, t), {"gin": [], "gout": []})["gout"].append(g)
            nodes.setdefault((k, s, nxt), {"gin": [], "gout": []})["gin"].append(g)
        m.N = pyo.Set(initialize=list(nodes), dimen=3)

        def bal(m, k, s, t):
            n = nodes[(k, s, t)]
            return (sum(m.y[g] for g in n["gin"]) + sum(m.x[l, k] for l in arcs_in.get((k, s, t), []))
                    - sum(m.y[g] for g in n["gout"]) - sum(m.x[l, k] for l in arcs_out.get((k, s, t), []))) == 0
        m.balance = pyo.Constraint(m.N, rule=bal)

        by_leg = {}
        for (l, k) in pairs:
            by_leg.setdefault(l, []).append(k)
        m.L = pyo.Set(initialize=sorted(by_leg))
        m.cover = pyo.Constraint(m.L, rule=lambda m, l: sum(m.x[l, k] for k in by_leg[l]) == 1)
        m.K = pyo.Set(initialize=sorted(cross_x))
        m.count = pyo.Constraint(m.K, rule=lambda m, k: sum(m.y[g] for g in cross_g[k])
                                 + sum(m.x[l, k] for l in cross_x[k]) <= caps.get(k, 0))
        # Service level: net spill may exceed the cost-minimizing solution's spill by at most
        # theta x total demand. Activated in augmecon2 once that reference spill is known.
        self.total_mu = coef.groupby(level="leg").mu.first().sum()
        self.theta = theta
        m.Spill = pyo.Expression(expr=sum(coef.at[p, "net_spill_pax"] * m.x[p] for p in pairs))
        m.svc_cap = pyo.Param(mutable=True, initialize=1e15)
        m.service = pyo.Constraint(expr=m.Spill <= m.svc_cap)
        m.service.deactivate()

        m.Z1 = pyo.Expression(expr=sum(coef.at[p, "cost_usd"] * m.x[p] for p in pairs))
        m.Z2 = pyo.Expression(expr=sum(coef.at[p, "co2_kg"] / 1000 * m.x[p] for p in pairs))  # tonnes
        m.z1_ub = pyo.Param(mutable=True, initialize=1e15)
        m.z2_ub = pyo.Param(mutable=True, initialize=1e15)
        m.c1 = pyo.Constraint(expr=m.Z1 <= m.z1_ub)
        m.c2 = pyo.Constraint(expr=m.Z2 <= m.z2_ub)
        m.e2 = pyo.Param(mutable=True, initialize=0.0)
        m.s2 = pyo.Var(domain=pyo.NonNegativeReals)
        m.aug = pyo.Constraint(expr=m.Z2 + m.s2 == m.e2)
        m.aug.deactivate()
        m.r2 = pyo.Param(mutable=True, initialize=1.0)
        m.obj1 = pyo.Objective(expr=m.Z1)
        m.obj2 = pyo.Objective(expr=m.Z2)
        m.obj_aug = pyo.Objective(expr=m.Z1 - cfg["optimization"]["eps"] * m.s2 / m.r2)
        self.m, self.pairs = m, pairs
        name = cfg["optimization"]["solver"]
        self.appsi = name == "appsi_highs"
        if self.appsi:
            from pyomo.contrib.appsi.solvers import Highs
            self.opt = Highs()
            self.opt.config.time_limit = cfg["optimization"]["time_limit_s"]
            self.opt.config.load_solution = False
            self.opt.config.stream_solver = False
            self.opt.highs_options = {"mip_rel_gap": 1e-6, "output_flag": False}
        else:
            self.opt = pyo.SolverFactory(name)
            self.opt.options["TimeLimit"] = cfg["optimization"]["time_limit_s"]
            self.opt.options["MIPGap"] = 1e-6

    def _solve(self, which):
        m = self.m
        for o in (m.obj1, m.obj2, m.obj_aug):
            o.deactivate()
        getattr(m, which).activate()
        if self.appsi:
            res = self.opt.solve(m)
            tc = str(res.termination_condition).lower()
            if res.best_feasible_objective is None or not ("optimal" in tc or "limit" in tc):
                return None
            res.solution_loader.load_vars()
        else:
            res = self.opt.solve(m, load_solutions=False)
            tc = str(res.solver.termination_condition).lower()
            if not ("optimal" in tc or "limit" in tc) or len(res.solution) == 0:
                return None
            m.solutions.load_from(res)
        return {"Z1": pyo.value(m.Z1), "Z2": pyo.value(m.Z2), "spill": pyo.value(m.Spill), "s2": (pyo.value(m.s2, exception=False) or 0.0),
                "assign": {l: k for (l, k) in self.pairs if pyo.value(m.x[l, k]) > 0.5}}

    def single(self, which="obj1"):
        return self._solve(which)

    def augmecon2(self):
        m, q = self.m, self.cfg["optimization"]["grid_points"]
        # payoff table by lexicographic optimization
        a = self._solve("obj1")
        if a is None:
            raise RuntimeError("Cost-minimizing problem infeasible; check fleet caps and theta.")
        m.z1_ub = a["Z1"] * (1 + 1e-7) + 1e-6
        a = self._solve("obj2")
        m.svc_cap = a["spill"] + self.theta * self.total_mu
        m.service.activate()
        m.z1_ub = 1e15
        b = self._solve("obj2")
        m.z2_ub = b["Z2"] * (1 + 1e-7) + 1e-6
        b2 = self._solve("obj1")
        if b2 is None:                      # numerical tolerance or time limit: loosen once, else keep b
            m.z2_ub = b["Z2"] * (1 + 1e-5) + 1e-3
            b2 = self._solve("obj1")
        b = b2 or b
        m.z2_ub = 1e15
        z2_max, z2_min = a["Z2"], b["Z2"]
        r2 = max(z2_max - z2_min, 1e-9)
        step = r2 / q
        m.r2 = r2
        m.aug.activate()
        sols, i = [a], 0
        while i <= q:
            m.e2 = z2_max - i * step
            s = self._solve("obj_aug")
            if s is None:
                break
            sols.append(s)
            i += int(math.floor(s["s2"] / step + 1e-9)) + 1
        m.aug.deactivate()
        sols.append(b)
        front = {}
        for s in sols:
            key = (round(s["Z1"], 2), round(s["Z2"], 4))
            front.setdefault(key, s)
        f = sorted(front.values(), key=lambda s: s["Z1"])
        # keep non-dominated points only
        out, best2 = [], float("inf")
        for s in f:
            if s["Z2"] < best2 - 1e-9:
                out.append(s)
                best2 = s["Z2"]
        return out


def knee(front):
    z1 = np.array([s["Z1"] for s in front])
    z2 = np.array([s["Z2"] for s in front])
    n1 = (z1 - z1.min()) / max(np.ptp(z1), 1e-9)
    n2 = (z2 - z2.min()) / max(np.ptp(z2), 1e-9)
    return int(np.argmin(np.hypot(n1, n2)))
