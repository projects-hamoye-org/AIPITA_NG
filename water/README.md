# AIPITA Water: water point functionality and nominal capacity screening

Code for the paper

> R. A. Badekale, *Screening Communal Water Point Functionality and Nominal Capacity in Rural Nigeria: A Geospatial Machine Learning Approach Using an Open Water Point Registry*, arXiv:2611.35761, 2026. https://arxiv.org/abs/2611.35761

The pipeline estimates the probability that each mapped communal water point in Nigeria was functional when its status was recorded, sums those probabilities by Local Government Area (LGA), and ranks rural and peri-urban LGAs by a nominal capacity ratio. One run reproduces every number, table and data figure in the paper.

The outputs are screening indicators for inspection and registry improvement. They do not measure access to safe drinking water or the number of people served. See the paper's limitations section before using the rankings.

## Folder layout

```
water/
├── README.md                    this file
├── requirements.txt             Python packages
├── data/
│   └── README.md                where to get each input, and the files the pipeline expects
├── scripts/
│   ├── prep/                    stage 1: build the prepared tables from the raw data
│   │   ├── 01_prepare_points.py          water point table with all model inputs
│   │   ├── 02_prepare_lga_population.py  LGA population, density and study scope
│   │   └── 03_mics_table.py              MICS 2021 state table
│   ├── run_analysis.py          stage 2: model, validation, LGA ranking, data figures, numbers
│   ├── make_context_figures.py  stage 3: workflow, management and scope figures
│   ├── check_reproduction.py    compares your run with the published numbers
│   └── label_audit.py           optional diagnostic of the WPDx status labels
├── expected/
│   └── paper_numbers_published.tex   every number in the published paper
└── outputs/                     created by the scripts (not tracked by git)
```

No data are included in this repository, because of file size and the providers' licence terms. `data/README.md` lists where to obtain each dataset and where to save it.

## Setup

Python 3.11 was used. From the `water/` folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`geopandas` and `rasterio` install from pre-built wheels on macOS (Intel and Apple Silicon), Linux and Windows. If installation fails while building GDAL, install GDAL first (macOS: `brew install gdal`).

## Running the pipeline

Run every command from the `water/` folder.

**1. Get the raw data.** Follow `data/README.md`.

**2. Prepare the inputs (stage 1).**

```bash
python scripts/prep/01_prepare_points.py           # data/processed/wpdx_points.csv
python scripts/prep/02_prepare_lga_population.py   # data/processed/lga_settlement_class.csv, lga_in_scope.csv
python scripts/prep/03_mics_table.py               # data/raw/mics/mics_wash_state_access.csv
```

Step 01 takes the longest (the distance to settlement step reads the full GRID3 layer). The analysis also accepts the older file names `wpdx_with_predictions.csv`, `lga_rural_gap_concentration_final.csv` and `lga_full_scoped.csv` if you already have them.

**3. Annual rainfall.** The model aligns rainfall to the year each status was recorded, using annual CHIRPS totals:

```bash
python scripts/run_analysis.py --list-years        # report years in the data
python scripts/run_analysis.py --download-chirps   # saves data/raw/chirps_annual/chirps-v2.0.<year>.tif
```

If the download is blocked on your network, download the files for the listed years from https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/ and save them in `data/raw/chirps_annual/`.

**4. Main analysis (stage 2).**

```bash
python scripts/run_analysis.py
```

**5. Remaining figures (stage 3).**

```bash
python scripts/make_context_figures.py
```

**6. Check the result.**

```bash
python scripts/check_reproduction.py
```

It reports how many of the published values your run reproduced and lists any that differ. Two runs on the same machine give identical numbers (all random steps use seed 42). On a different machine or with different package versions, AUC and error values may differ in the third decimal place; use `--tol 0.002` to allow for that. Differences in counts (points, LGAs, overlaps) mean the input data differ, most often a different WPDx-Plus download.

Rebuilding the prepared tables from the raw data with `scripts/prep/` reproduces 157 of the 159 values exactly. The other two are the tables of lowest-ranked LGAs, where the 2025 population of Ahoada East comes out as 294,953 instead of 294,952. This is floating-point rounding in the population sum; no ratio, range or rank changes.

## What each script produces

| Paper item | Produced by | Output |
|---|---|---|
| Every number in the text, and the generated tables (lowest-ranked LGAs, LGAs below the threshold, state AUC) | `run_analysis.py` | `outputs/paper_numbers.tex`, `outputs/tables/*.csv` |
| Figures 2 to 7, 9 to 12 and 14 (files fig03 to fig05 and fig09 to fig16) | `run_analysis.py` | `outputs/figures/` |
| Figures 1, 8 and 13: workflow, scope map, management types (files fig01, fig08, fig06) | `make_context_figures.py` | `outputs/figures/` |
| Status label diagnostics (Section "Status Labels and the 2015 Survey Round") | `label_audit.py` | `outputs/label_audit/` |

Main tables in `outputs/tables/`:

- `lga_screening.csv`: one row per in-scope LGA, with points, record age, expected functional points, nominal capacity ratio and residual range
- `lga_registry_improvement_list.csv`: LGAs below the ten-point threshold
- `verification_sample.csv`: the stratified field verification sample
- `points.csv`: every water point with its predicted probability

`outputs/paper_numbers.tex` holds every number as a LaTeX macro. To write them into a LaTeX file between its `% >>> GENERATED NUMBERS START` and `% <<< GENERATED NUMBERS END` markers, add `--fill-tex path/to/main.tex`.

## Key settings

Set at the top of `scripts/run_analysis.py`:

| Setting | Value | Meaning |
|---|---|---|
| `K_PEOPLE` | 300 | people served per functional point (Sphere range 250 to 500) |
| `N_SPARSE` | 10 | minimum mapped points for an LGA to be ranked |
| `REF_YEAR` | 2025 | reference year for record age and the age-to-2025 sensitivity |
| `BLOCK_DEG` | 1.0 | spatial block size (degrees) for cross-validation |
| `N_FOLDS` | 5 | cross-validation folds |
| `SEED` | 42 | random seed for every random step |

## Citation

```bibtex
@misc{badekale2026water,
  author = {Badekale, Rafiu Adekoya},
  title  = {Screening Communal Water Point Functionality and Nominal Capacity in Rural Nigeria:
            A Geospatial Machine Learning Approach Using an Open Water Point Registry},
  year   = {2026},
  eprint = {2611.35761},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CY}
}
```

## Licence

The code is released under the MIT licence in the repository root. Each dataset keeps its provider's licence; see `data/README.md`.
