# Calibrated, route-specific fuel coefficients for cost–carbon fleet assignment

Code and result tables for the paper *Calibrated, Route-Specific Fuel Coefficients from Open Data for Cost–Carbon Fleet Assignment* (Erdal Kılıç). The scripts download the public data, build the analysis dataset, train the duration models, compute fuel and CO₂, solve the fleet assignment model, and write every table in the paper.

**The raw data are not included.** Each source publishes its data under its own terms, and the files are several gigabytes. The scripts below download them (or tell you which tables to save by hand) and rebuild the analysis dataset. All result tables are in `results/`.

## 1. Setup

Python 3.11 or newer:

```bash
pip install -r requirements.txt
```

The default solver is HiGHS (free, installed with the requirements), run with a relative MIP gap of 1e-6.

## 2. Data

### Automatic downloads

`python run.py --steps download` fetches:

| Source | What | Where it goes |
| --- | --- | --- |
| BTS On-Time (PREZIP monthly files) | every domestic flight | `data/raw/ontime/` |
| FAA Aircraft Registry | tail number to aircraft model | `data/raw/faa/` |
| Iowa Environmental Mesonet | hourly airport weather (ASOS) | `data/raw/asos/` |

Upper-air weather comes from the Open-Meteo Historical Forecast API (wind and temperature at 300 hPa on a 2° grid, no account needed):

```bash
python fetch_winds.py 2022-12-31 2024-05-31     # writes data/raw/winds/upper_winds.csv
```

The paper uses Open-Meteo for upper-air weather. `fam/dataset.py` also contains an ERA5 reader (`era5_headwind`), kept as an alternative; ERA5 needs a Copernicus account and is not used for the results in the paper.

### Manual downloads (one time)

TranStats does not offer stable file links for these tables. Download them as CSV (all fields) and save them in the folders below.

| Table | Filter | Save to |
| --- | --- | --- |
| T-100 Domestic Segment (U.S. Carriers) | each month of the study period | `data/raw/manual/t100/` |
| Form 41, Schedule P-5.2 | the study period | `data/raw/manual/p52/` |
| Form 41, Schedule P-12(a) | the study period | `data/raw/manual/p12a/` |
| Lookup table L_AIRCRAFT_TYPE | none | `data/raw/manual/L_AIRCRAFT_TYPE.csv` |
| DOT Consumer Airfare Report, Table 6 (data.transportation.gov) | study quarters; columns a1, a2, fare | `data/raw/manual/fares/fares.csv` |

If a TranStats column name differs from what the code expects, the program stops and prints the columns it found; add the new name to the candidate list in `fam/manual.py`.

## 3. Run

```bash
python run.py                                  # download, build, train, optimize
python revision.py week 2024-05-06             # S1, S1.5, S2 and the Pareto front for one test week
python revision.py summarize
python revision2.py week 2024-04-01            # S1.5r, four fuel scorings, net CO2, test-week accuracy, type mix
python revision2.py week 2024-04-01 noown      # same, tau without ownership costs
python revision2.py week 2024-04-01 noown_lag  # same, planning inputs lagged three months
python revision2.py sens 2024-05-06            # fleet-cap and ownership-cost sensitivity
python table1_extra.py                         # route x type median baseline, within-group R2
python revision3.py knee 2024-05-06 noown      # Pareto front and knee with tau without ownership
python revision4.py week 2024-04-01 [noown]    # medians for counterfactual legs, type-match shares,
                                               # fleet caps from the previous week, spill scoring sensitivity
python revision4_summary.py                    # week-level tests for the revision4 runs
python summer_build.py <folder>                # add June-August 2024 (on-time zips, ASOS, Open-Meteo winds)
python revision5.py week 2024-06-03 [variant]  # S1 -> S1m -> S1.5u -> S1.5 -> S2 decomposition, seasonal medians S1.5s, block-hour caps,
                                               # variants: base, noown, demcal, noown_demcal
python revision3.py knee 2024-07-29 base       # Pareto front and knee for a summer week
python spill_check.py                          # demand and spill model against T-100 load factors
python engine_check.py                         # 757-200 calibration factor with OpenAP's PW2037 engine
python type_differential.py                     # type-specific deviations from route-type medians, by season and thunderstorm days
python knee_summary.py                         # summer knee and emission-minimizing points vs S2
python tables_final.py                         # every week-level test in the paper, one fixed seed
python gen_tables.py; python gen_supp.py; python gen_supp2.py   # markdown for Tables 5-6 and Supplementary Tables S1-S17
python figs_r8.py fig1 | fig3                  # Figures 1 and 3
```

Block-hour caps and seasonal medians are stored in separate files per week: `OUTSUFFIX=_caps python revision5.py week <w> base` (with caps) and `SKIPCAP=1 OUTSUFFIX=_seas2 python revision5.py week <w> base|demcal` (seasonal medians); `tables_final.py` merges them and checks that strategies present in both agree. Run `revision2.py week`, `revision4.py week` and `revision5.py week` for each spring test week (2024-04-01 to 2024-05-20) and `revision5.py week` for each summer test week (2024-06-03 to 2024-08-19), every 7 days. `tables_final.py` then computes every interval in the paper and the Supplementary Material from the same 10,000 week-block resamples (fixed seed) and writes `week_level_tests_all.csv`.

## 4. Where each table comes from

| Paper | File in `results/` |
| --- | --- |
| Table 2, prediction accuracy | `table1_prediction.csv`, `table1_extra_folds.csv` |
| Figure 1, SHAP | `shap_importance_air_time.csv` (figures are rebuilt by `figs_r8.py`) |
| Table 3, calibration factors | `table2_calibration.csv` |
| Table 4, results by strategy | `scores_by_week.csv` |
| Tables 5 and 6, Supplementary Tables S1-S11 and S14-S16 (all week-level tests, weekly values) | `week_level_tests_all.csv` |
| Section 5.2, share of legs keeping the type that flew | `type_match_share.csv` |
| Section 5.5 and Supplementary Table S13, demand model against T-100 | `spill_check_summary.csv` |
| Section 5.6, spill scoring sensitivity and knee without ownership | `spill_scoring_sensitivity.csv`, `knee_noown_2024-05-06.csv` |
| Table A1, type mix | `type_mix.csv` |
| Supplementary Table S12 and Figure 2, within-route wind slopes | `within_route_wind.csv` |
| Figure 3 and Table 8, Pareto front and abatement cost | `pareto_front.csv`, `table4_mac.csv`, `strategies_by_week.csv` |
| Bi-objective runs, summer weeks | `knee_summer.csv` |
| Section 6.1 and Supplementary Table S17, type-specific deviations | `type_differential.csv` |
| Table 9, sensitivity | `table5_sensitivity.csv`, `table5b_robustness_p90.csv` |

Older files (`week_level_tests.csv`, `week_level_tests_variants.csv`, `week_level_tests_r4.csv`) are kept for reference; the paper's intervals all come from `week_level_tests_all.csv`.

## 5. Pipeline test with synthetic data

```bash
python run.py --synthetic
```

Writes made-up data in the format of every source and runs the pipeline on it. It only checks that the code works; its numbers are not findings.
