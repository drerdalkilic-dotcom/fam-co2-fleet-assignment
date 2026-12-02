# ML-assisted fleet assignment: code for the paper

This folder has the full analysis for *A Machine Learning-Assisted Fleet Assignment Model for Jointly Minimizing Operating Cost and Carbon Emissions*. One command runs everything, from downloading the data to writing every table and figure in the paper.

## 1. Setup

You need Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

The default solver is HiGHS, which is free and installs with the requirements. If you have a Gurobi license, set `solver: gurobi_persistent` in `config.yaml`.

## 2. Data

### Automatic downloads

`python run.py --steps download` fetches four sources:

| Source | What | Where it goes |
| --- | --- | --- |
| BTS On-Time (PREZIP monthly files) | every domestic flight | `data/raw/ontime/` |
| FAA Aircraft Registry | tail number to aircraft model | `data/raw/faa/` |
| Iowa Environmental Mesonet | hourly airport weather (ASOS) | `data/raw/asos/` |
| ERA5 (Copernicus CDS) | winds and temperature at 300 hPa | `data/raw/era5/` |

ERA5 needs a free Copernicus account. Create one at cds.climate.copernicus.eu, accept the ERA5 license, and put your key in `~/.cdsapirc` as the CDS documentation explains. The key stays on your computer.

### Manual downloads (one time)

TranStats does not offer stable file links for these tables, so download them from the website and save them as CSV in the folders below. Select **all fields** when the page asks.

| Table on transtats.bts.gov | Filter | Save to |
| --- | --- | --- |
| Air Carrier Statistics (Form 41 Traffic), **T-100 Domestic Segment (U.S. Carriers)** | each month of the study period | `data/raw/manual/t100/` |
| Airline Origin and Destination Survey, **DB1B Market** | each quarter of the study period | `data/raw/manual/db1b/` |
| Air Carrier Financial Reports (Form 41), **Schedule P-5.2** | the study period | `data/raw/manual/p52/` |
| Air Carrier Financial Reports (Form 41), **Schedule P-12(a)** | the study period | `data/raw/manual/p12a/` |
| Lookup table **L_AIRCRAFT_TYPE** (link on the T-100 download page) | none | `data/raw/manual/L_AIRCRAFT_TYPE.csv` |

DB1B files are large. You can filter them to markets that touch ATL before saving.

If a column name on TranStats differs from what the code expects, the program stops and prints the columns it found. Add the new name to the candidate list in `fam/manual.py`.

## 3. Run

```bash
python run.py                       # all steps: download, build, train, optimize
python run.py --steps train optimize   # rerun only some steps
```

Outputs land in `outputs/`:

| File | Paper |
| --- | --- |
| `table1_prediction.csv` | Table 1, prediction accuracy (rolling-origin) |
| `figures/fig1_shap_summary_air_time.png`, `fig1b_headwind_by_type_air_time.png` | Figure 1 |
| `table2_calibration.csv` | Table 2, calibration factors |
| `table3_assignments.csv` | Table 3, out-of-sample results by strategy |
| `pareto_front.csv`, `figures/fig2_pareto.png` | Figure 2 |
| `table4_mac.csv` | Table 4, marginal abatement cost |
| `table5_sensitivity.csv`, `table5b_robustness_p90.csv` | Section 5.6 |
| `results.md` | all tables in one file |
| `run_meta.json` | fleet caps, fuel price, cost rates and other values to report |

## 4. Pipeline test with synthetic data

```bash
python run.py --synthetic
```

This writes made-up data in the exact format of every source to `synthetic_test/` and runs the whole pipeline on it. It only checks that the code works. **Numbers from this run are not findings and must not appear in the paper.**

## 5. Settings worth checking before the real run

- `aircraft_map` and `fleet_types`: the regex patterns that match FAA and BTS model names to aircraft types. After `build`, check the printed type list.
- `seats`: Delta's seat counts per type. Compare with T-100 (SEATS / DEPARTURES_PERFORMED).
- `periods`: the training, validation and test dates.
- `economics`: recapture rate, demand variability and the service-level cap θ.
