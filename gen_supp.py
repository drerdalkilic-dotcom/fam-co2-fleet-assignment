import pandas as pd
from make_md import cell
S = []
H = "| Scoring | S1.5 vs. S1 | S1.5r vs. S1.5 | S2 vs. S1.5r | S2 vs. S1.5 | S2 vs. S1 |\n| --- | --- | --- | --- | --- | --- |\n"
C = ["S1.5 vs S1", "S1.5r vs S1.5", "S2 vs S1.5r", "S2 vs S1.5", "S2 vs S1"]
SC = [("Calibrated OpenAP, predictions for counterfactual legs", "asym"), ("Calibrated OpenAP, medians for counterfactual legs", "asym_med"),
      ("Calibrated OpenAP, predictions for all legs (symmetric)", "sym"), ("Form 41 rates, predictions", "asym_f41"),
      ("Form 41 rates, medians", "asym_med_f41"), ("Uncalibrated OpenAP, predictions", "asym_raw"), ("Uncalibrated OpenAP, medians", "asym_med_raw")]
def block(variant, unit, title, note, varmed=None):
    s = f"**{title}**\n\n" + H
    for lab, sc in SC:
        v = (varmed or variant) if "med" in sc else variant
        s += f"| {lab} | " + " | ".join(cell("spring", v, sc, c, unit) for c in C) + " |\n"
    return s + "\n" + note + "\n"
NOTE = "*Note.* Mean weekly difference, 95% week-block bootstrap interval (10,000 resamples, the same fixed seed for every table), and weeks with a negative difference out of all weeks. Spring weeks (April 1 – May 26, 2024)."
S.append(block("base", "t", "Table S1.** Weekly CO₂ differences between strategies (t/week) under every scoring, base cost definition, spring".replace("Table S1.**", "Table S1.**"), NOTE))
S.append(block("base", "kUSD", "Table S2. Weekly total-cost differences between strategies (USD thousand/week), base cost definition, spring", NOTE + " The base-case total cost of S1.5 is about $45.0 million a week, so $10,000 is about 0.02%."))
S.append(block("noown", "t", "Table S3. Weekly CO₂ differences (t/week), τ without ownership, spring", NOTE))
S.append(block("noown_lag", "t", "Table S4. Weekly CO₂ differences (t/week), τ without ownership and planning inputs lagged three months, spring", NOTE + " Medians were not run for this case."))
# decomposition costs & summer all scorings
steps = [("S1m vs S1", "S1 → S1m"), ("S1.5u vs S1m", "S1m → S1.5u"), ("S1.5 vs S1.5u", "S1.5u → S1.5"), ("S1.5 vs S1", "S1 → S1.5"), ("S2 vs S1.5", "S1.5 → S2"), ("S2 vs S1", "S1 → S2")]
SC5 = [("Calibrated, predictions", "asym"), ("Calibrated, medians", "asym_med"), ("Form 41, predictions", "asym_f41"), ("Form 41, medians", "asym_med_f41"), ("Uncalibrated, predictions", "asym_raw"), ("Uncalibrated, medians", "asym_med_raw")]
for per, nm, var in (("spring", "spring", "base_r5"), ("summer", "summer", "base_r5"), ("summer", "summer, τ without ownership", "noown_r5")):
    for unit, u in (("t", "CO₂ (t/week)"), ("kUSD", "total cost (USD thousand/week)")):
        s = f"**Table S{len(S)+1}. Decomposition of the step from S1 to S2, {u}, {nm}**\n\n| Scoring | " + " | ".join(l for _, l in steps) + " |\n| --- |" + " --- |" * len(steps) + "\n"
        for lab, sc in SC5:
            s += f"| {lab} | " + " | ".join(cell(per, var, sc, c, unit) for c, _ in steps) + " |\n"
        S.append(s + "\n" + NOTE.replace("Spring weeks (April 1 – May 26, 2024).", "Spring: April 1 – May 26, 2024; summer: June 3 – August 25, 2024.") + "\n")
# block caps, prevcaps, demcal all scorings
s = f"**Table S{len(S)+1}. Block-hour caps, fleet caps from the previous week and recalibrated demand, CO₂ (t/week), spring**\n\n| Case and scoring | S1.5 vs. S1 | S2 vs. S1.5 | S2 vs. S1 | Actual vs. S1 |\n| --- | --- | --- | --- | --- |\n"
for lab, sc in SC5:
    s += f"| Block-hour caps; {lab} | {cell('spring','base_r5',sc,'S1.5_bh vs S1_bh')} | {cell('spring','base_r5',sc,'S2_bh vs S1.5_bh')} | {cell('spring','base_r5',sc,'S2_bh vs S1_bh')} | {cell('spring','base_r5',sc,'Actual vs S1_bh')} |\n"
for lab, sc in [("Calibrated, predictions", "asym"), ("Calibrated, medians", "asym_med")]:
    s += f"| Previous-week fleet caps; {lab} | {cell('spring','base',sc,'S1.5_prevcaps vs S1_prevcaps')} | {cell('spring','base',sc,'S2_prevcaps vs S1.5_prevcaps')} | {cell('spring','base',sc,'S2_prevcaps vs S1_prevcaps')} | – |\n"
for v, vl in (("demcal_r5", "Recalibrated demand"), ("noown_demcal_r5", "Recalibrated demand, τ without ownership")):
    for lab, sc in SC5:
        s += f"| {vl}; {lab} | {cell('spring',v,sc,'S1.5 vs S1')} | {cell('spring',v,sc,'S2 vs S1.5')} | {cell('spring',v,sc,'S2 vs S1')} | – |\n"
S.append(s + "\n" + NOTE + "\n")
open("/tmp/supp_tables.md", "w").write("\n".join(S))
print(len(S), len(open("/tmp/supp_tables.md").read()))
