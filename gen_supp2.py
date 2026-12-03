"""Supplementary Tables S14-S16 (summer realism checks, seasonal benchmark, type-specific deviations)."""
import pandas as pd
from make_md import cell
SC5 = [("Calibrated, predictions", "asym"), ("Calibrated, medians", "asym_med"), ("Form 41, predictions", "asym_f41"),
       ("Form 41, medians", "asym_med_f41"), ("Uncalibrated, predictions", "asym_raw"), ("Uncalibrated, medians", "asym_med_raw")]
NOTE = ("*Note.* Mean weekly difference, 95% week-block bootstrap interval (10,000 resamples, the same fixed seed for every "
        "table), and weeks with a negative difference out of all weeks.")
S = []
s = ("**Table S14. Block-hour caps, recalibrated demand and the week of July 15 excluded, CO₂ (t/week), summer**\n\n"
     "| Case and scoring | S1.5 vs. S1 | S2 vs. S1.5 | S2 vs. S1 | Actual vs. S1 |\n| --- | --- | --- | --- | --- |\n")
for lab, sc in SC5:
    s += (f"| Block-hour caps; {lab} | {cell('summer','base_r5',sc,'S1.5_bh vs S1_bh')} | {cell('summer','base_r5',sc,'S2_bh vs S1.5_bh')} | "
          f"{cell('summer','base_r5',sc,'S2_bh vs S1_bh')} | {cell('summer','base_r5',sc,'Actual vs S1_bh')} |\n")
for lab, sc in SC5:
    s += f"| Recalibrated demand; {lab} | {cell('summer','demcal_r5',sc,'S1.5 vs S1')} | {cell('summer','demcal_r5',sc,'S2 vs S1.5')} | {cell('summer','demcal_r5',sc,'S2 vs S1')} | – |\n"
for lab, sc in SC5:
    s += f"| July 15 week excluded; {lab} | {cell('summer_ex0715','base_r5',sc,'S1.5 vs S1')} | {cell('summer_ex0715','base_r5',sc,'S2 vs S1.5')} | {cell('summer_ex0715','base_r5',sc,'S2 vs S1')} | – |\n"
S.append(s + "\n" + NOTE + " Summer: June 3 – August 25, 2024 (eleven weeks when the week of July 15 is excluded).\n")
for unit, u in (("t", "CO₂ (t/week)"), ("kUSD", "total cost (USD thousand/week)")):
    s = (f"**Table S{15 if unit == 't' else 16}. Seasonal median benchmark S1.5s, {u}**\n\n| Season and scoring | S1.5s vs. S1.5 | S2 vs. S1.5s | S1.5s vs. S1 |\n| --- | --- | --- | --- |\n")
    for per, v, pl in (("spring", "base_r5", "Spring"), ("summer", "base_r5", "Summer"), ("summer", "demcal_r5", "Summer, recalibrated demand")):
        for lab, sc in SC5:
            s += f"| {pl}; {lab} | {cell(per,v,sc,'S1.5s vs S1.5',unit)} | {cell(per,v,sc,'S2 vs S1.5s',unit)} | {cell(per,v,sc,'S1.5s vs S1',unit)} |\n"
    S.append(s + "\n" + NOTE + (" S1.5s shifts the long-run route–type medians by the median deviation, phase by phase, of flights in the same "
             "calendar months of 2023 (April–May for spring, June–August for summer); the shift is estimated by route and type "
             "where the type flew the route at least 30 times in that window, and by route otherwise.") + "\n")
d = pd.read_csv("outputs/final/type_differential.csv")
s = ("**Table S17. Type-specific deviations from route–type medians on route-days flown by two or more types (minutes)**\n\n"
     "| Season | Days | Phase | Route-days | SD, type-specific part | SD, common part | Share of variance, type-specific |\n| --- | --- | --- | --- | --- | --- | --- |\n")
for r in d.itertuples():
    s += f"| {r.season} | {r.days} | {r.phase.replace('_', '-')} | {r.route_days:,} | {r.sd_type_specific:.2f} | {r.sd_common:.2f} | {r.share_type_specific:.2f} |\n"
S.append(s + "\n*Note.* Deviation of each flight's phase duration from its route–type median of January 2023 – March 2024, averaged by route, day and type. The common part is the mean over the types that flew the route that day; the type-specific part is each type's deviation minus it. \"Thunder\" route-days have a thunderstorm reported at the origin or destination at the scheduled departure hour of at least one flight. Spring: April 1 – May 26, 2024; summer: June 3 – August 25, 2024. results/type_differential.csv.\n")
open("/tmp/supp2.md", "w").write("\n".join(S))
print(open("/tmp/supp2.md").read()[:3000])
