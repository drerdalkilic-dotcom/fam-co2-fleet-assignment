import pandas as pd
from make_md import cell, T
o = {}
steps = [("S1m vs S1", "Median block times, catalog fuel rate (S1 → S1m)"),
         ("S1.5u vs S1m", "Route-length-aware fuel, uncalibrated OpenAP (S1m → S1.5u)"),
         ("S1.5 vs S1.5u", "Calibration αₖ (S1.5u → S1.5)"),
         ("S1.5 vs S1", "Route–type medians, all three steps (S1 → S1.5)"),
         ("S2 vs S1.5", "Condition-specific predictions (S1.5 → S2)"),
         ("S2 vs S1", "Total (S1 → S2)")]
def t5(unit):
    s = "| Step | Spring, medians | Spring, predictions | Summer, medians | Summer, predictions |\n| --- | --- | --- | --- | --- |\n"
    for c, lab in steps:
        s += f"| {lab} | {cell('spring','base_r5','asym_med',c,unit)} | {cell('spring','base_r5','asym',c,unit)} | {cell('summer','base_r5','asym_med',c,unit)} | {cell('summer','base_r5','asym',c,unit)} |\n"
    return s
o["t5"] = t5("t")
o["t5cost"] = t5("kUSD")
# Table 6: robustness
rows = [("Base case", "spring", "base_r5", "asym_med", "summer", "base_r5", "asym_med"),
        ("τ without ownership", "spring", "noown", "asym_med", "summer", "noown_r5", "asym_med"),
        ("τ without ownership, inputs lagged (predictions for counterfactual legs)", "spring", "noown_lag", "asym", None, None, None),
        ("Demand recalibrated to T-100 load factors", "spring", "demcal_r5", "asym_med", "summer", "demcal_r5", "asym_med"),
        ("Demand recalibrated, predictions for counterfactual legs", "spring", "demcal_r5", "asym", "summer", "demcal_r5", "asym"),
        ("Demand recalibrated, τ without ownership", "spring", "noown_demcal_r5", "asym_med", None, None, None),
        ("Form 41 fuel rates for scoring", "spring", "base_r5", "asym_med_f41", "summer", "base_r5", "asym_med_f41"),
        ("Uncalibrated OpenAP for scoring (stress test)", "spring", "base_r5", "asym_med_raw", "summer", "base_r5", "asym_med_raw")]
s = "| Case | S1.5 vs. S1, spring | S2 vs. S1.5, spring | S1.5 vs. S1, summer | S2 vs. S1.5, summer |\n| --- | --- | --- | --- | --- |\n"
for lab, p1, v1, s1, p2, v2, s2 in rows:
    c1 = cell(p1, v1, s1, "S1.5 vs S1"); c2 = cell(p1, v1, s1, "S2 vs S1.5")
    c3 = cell(p2, v2, s2, "S1.5 vs S1") if p2 else "–"; c4 = cell(p2, v2, s2, "S2 vs S1.5") if p2 else "–"
    s += f"| {lab} | {c1} | {c2} | {c3} | {c4} |\n"
s += f"| Block-hour caps of 110% of the hours each type flew | {cell('spring','base_r5','asym_med','S1.5_bh vs S1_bh')} | {cell('spring','base_r5','asym_med','S2_bh vs S1.5_bh')} | {cell('summer','base_r5','asym_med','S1.5_bh vs S1_bh')} | {cell('summer','base_r5','asym_med','S2_bh vs S1.5_bh')} |\n"
s += f"| Block-hour caps, predictions for counterfactual legs | {cell('spring','base_r5','asym','S1.5_bh vs S1_bh')} | {cell('spring','base_r5','asym','S2_bh vs S1.5_bh')} | {cell('summer','base_r5','asym','S1.5_bh vs S1_bh')} | {cell('summer','base_r5','asym','S2_bh vs S1.5_bh')} |\n"
s += f"| Fleet caps from the previous week | {cell('spring','base','asym_med','S1.5_prevcaps vs S1_prevcaps')} | {cell('spring','base','asym_med','S2_prevcaps vs S1.5_prevcaps')} | – | – |\n"
s += f"| Week of July 15 (IT outage) excluded | – | – | {cell('summer_ex0715','base_r5','asym_med','S1.5 vs S1')} | {cell('summer_ex0715','base_r5','asym_med','S2 vs S1.5')} |\n"
o["t6"] = s
# seasonal benchmark
s = "| Comparison | Spring, medians | Spring, predictions | Summer, medians | Summer, predictions |\n| --- | --- | --- | --- | --- |\n"
for c, lab in (("S1.5s vs S1.5", "Seasonal minus long-run medians (S1.5 → S1.5s)"), ("S2 vs S1.5s", "Predictions minus seasonal medians (S1.5s → S2)")):
    for unit in ("t", "kUSD"):
        s += f"| {lab}, {unit} | {cell('spring','base_r5','asym_med',c,unit)} | {cell('spring','base_r5','asym',c,unit)} | {cell('summer','base_r5','asym_med',c,unit)} | {cell('summer','base_r5','asym',c,unit)} |\n"
o["tseas"] = s
for k, v in o.items():
    open(f"/tmp/{k}.md", "w").write(v)
    print(k); print(v)
