"""Evaluation of assignments and the tables and figures for the paper."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def evaluate(assign: dict, coef: pd.DataFrame) -> dict:
    idx = pd.MultiIndex.from_tuples(list(assign.items()), names=["leg", "ac"])
    missing = idx.difference(coef.index)
    if len(missing):
        raise KeyError(f"{len(missing)} assigned (leg, type) pairs have no coefficients, e.g. {list(missing[:3])}")
    c = coef.loc[idx]
    return {"operating_cost_usd": float((c.fuel_usd + c.nonfuel_usd).sum()),
            "spill_cost_usd": float(c.spill_usd.sum()),
            "total_cost_usd": float(c.cost_usd.sum()),
            "fuel_t": float(c.fuel_kg.sum() / 1000),
            "co2_t": float(c.co2_kg.sum() / 1000),
            "net_spilled_pax": float(c.net_spill_pax.sum())}


def table3(strategies: dict, real: pd.DataFrame, ref: dict) -> pd.DataFrame:
    rows = []
    for name, a in strategies.items():
        r = evaluate(a, real)
        r["legs_reassigned_vs_S1"] = sum(a[l] != ref[l] for l in a) if name != "S1 Static" else 0
        rows.append({"strategy": name, **r})
    return pd.DataFrame(rows)


def table4(pf: pd.DataFrame) -> pd.DataFrame:
    """Marginal abatement cost between neighboring Pareto points (planned values)."""
    p = pf.sort_values("plan_cost_usd").reset_index(drop=True)
    rows = []
    for i in range(len(p) - 1):
        dc = p.plan_cost_usd[i + 1] - p.plan_cost_usd[i]
        de = p.plan_co2_t[i] - p.plan_co2_t[i + 1]
        rows.append({"segment": f"{i} -> {i + 1}", "delta_cost_usd": dc, "delta_co2_t": de,
                     "mac_usd_per_t": dc / de if de > 0 else float("nan")})
    return pd.DataFrame(rows)


def figure2(pf: pd.DataFrame, t3: pd.DataFrame, path: Path, synthetic: bool = False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(pf.plan_cost_usd / 1e3, pf.plan_co2_t, "-o", ms=3, color="#2b5c8a", label="Pareto frontier (planned)")
    ax.scatter(pf.total_cost_usd / 1e3, pf.co2_t, s=12, color="#8fb3d9", label="Frontier points, realized")
    marks = {"S1 Static": ("s", "#b5523b"), "S2 Cost-only, predicted": ("^", "#3b7d4f"),
             "S3 Knee point": ("D", "#2b5c8a")}
    for name, (mk, col) in marks.items():
        r = t3[t3.strategy == name]
        if len(r):
            ax.scatter(r.total_cost_usd / 1e3, r.co2_t, marker=mk, s=50, color=col, label=f"{name}, realized", zorder=3)
    ax.set_xlabel("Total weekly cost (thousand USD)")
    ax.set_ylabel("Weekly CO₂ (t)")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3)
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC TEST DATA\nnot results", transform=ax.transAxes, ha="center",
                va="center", fontsize=22, color="red", alpha=0.25, rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def markdown(out: Path, synthetic: bool = False):
    parts = ["# Results (generated)\n"]
    if synthetic:
        parts.append("> SYNTHETIC TEST DATA. These numbers only show that the pipeline runs. They are not findings.\n")
    for name in ["table1_prediction", "table2_calibration", "table3_assignments", "table4_mac",
                 "table5_sensitivity", "table5b_robustness_p90"]:
        p = out / f"{name}.csv"
        if p.exists():
            df = pd.read_csv(p)
            parts.append(f"## {name}\n\n" + df.to_markdown(index=False, floatfmt=",.3f") + "\n")
    (out / "results.md").write_text("\n".join(parts))
