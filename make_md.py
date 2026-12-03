"""Markdown cells for the paper's tables from outputs/final/week_level_tests_all.csv."""
import sys

import pandas as pd

T = pd.read_csv("outputs/final/week_level_tests_all.csv")


def f(x):
    r = round(x)
    return ("+" if r > 0 else "−" if r < 0 else "") + format(abs(r), ",")


def cell(period, variant, scoring, comp, unit="t"):
    r = T[(T.period == period) & (T.variant == variant) & (T.scoring == scoring) & (T.comparison == comp) & (T.unit == unit)]
    if r.empty:
        return "–"
    r = r.iloc[0]
    return f"{f(r['mean'])} [{f(r.lo)}, {f(r.hi)}]; {int(r.neg)}/{int(r.n)}"


if __name__ == "__main__":
    for line in sys.stdin:
        a = line.strip().split("|")
        if len(a) >= 4:
            print(line.strip(), "=>", cell(*a))
