# Data

No data are stored in this repository. Download each dataset from its provider, save it at the path shown, and keep the provider's licence terms. This folder is excluded from git (see `water/.gitignore`), except this file.

## Raw data (`data/raw/`)

| Dataset | Used for | Where to get it | Save as |
|---|---|---|---|
| WPDx-Plus, Nigeria water points (Water Point Data Exchange) | Point locations, status labels, report dates, installation years, contributor and the `status_id` field | https://www.waterpointdata.org | `raw/wpdx/wpdx_water_points.csv` |
| OCHA Common Operational Dataset, Nigeria administrative boundaries (COD-AB), LGA level | LGA polygons and codes (`adm2_pcode`) | https://data.humdata.org/dataset/cod-ab-nga | `raw/boundaries/nga_admin_boundaries.geojson` |
| WorldPop R2025A, constrained age-sex population, 1 km, 2025 and 2030 (doi:10.5258/SOTON/WP00842) | LGA population (stage 1) | https://hub.worldpop.org/doi/10.5258/SOTON/WP00842 | every age-sex band file for each year in `raw/worldpop/2025/` and `raw/worldpop/2030/` |
| GRID3 Nigeria Settlement Extents v4.1 | Distance to settlement, inside-settlement flag (stage 1) | https://data.grid3.org | `raw/grid3/nga_settlement_extents.gpkg` |
| CHIRPS v2.0 monthly rainfall, 2023 | `rainfall` column (stage 1; used only if the annual files below are absent) | https://data.chc.ucsb.edu/products/CHIRPS-2.0/africa_monthly/tifs/ | `raw/chirps/chirps-v2.0.2023.<MM>.tif` (12 files, unzipped) |
| CHIRPS v2.0 annual rainfall totals | Rainfall in the report year and long-term mean | https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/ (or `run_analysis.py --download-chirps`) | `raw/chirps_annual/chirps-v2.0.<year>.tif` |
| VIIRS Black Marble VNP46A3 monthly nighttime lights | Nightlight trend, used only in a sensitivity test (stage 1) | https://ladsweb.modaps.eosdis.nasa.gov | `raw/blackmarble/` (files `VNP46A3.A2018213.*.h5` and `VNP46A3.A2023213.*.h5`, tiles h18v07, h18v08, h19v07, h19v08) |
| Nigeria MICS 2021 (NBS and UNICEF), state share of household members using a basic drinking water service | State-level context figure | https://mics.unicef.org (state values typed from the survey report table) | `raw/mics/mics_wash_state_access.csv` |

The MICS file is written by `scripts/prep/03_mics_table.py`, which holds the 37 state values typed from the published report (columns `state` and `mics_basic_access_pct`).

The results in the paper used the WPDx-Plus Nigeria export with 99,245 points. Later exports may hold more or different records, which would change the counts and the rankings.

## Prepared tables (`data/processed/`), made by `scripts/prep/`

The analysis scripts read three prepared tables. If a file under the current name is absent, the older name is used. Any preparation that produces these columns will work with them.

**`wpdx_points.csv`** (from `01_prepare_points.py`; older name `wpdx_with_predictions.csv`): one row per water point whose `status_clean` label maps to functional or non-functional.

| Column | Meaning |
|---|---|
| `row_id` or `wpdx_id` | WPDx identifier, used to join back to the raw export |
| `lat_deg`, `lon_deg` | coordinates (WGS84) |
| `adm1_name`, `adm2_pcode` | state name and LGA code from a spatial join to the OCHA boundaries |
| `status_clean` | WPDx cleaned status label |
| `is_functional` | 1 for Functional, Functional (needs repair) and Functional (not in use); 0 otherwise |
| `report_date`, `install_year`, `rehab_year` | from WPDx (if missing here they are read from the raw export) |
| `management_clean` | WPDx management type |
| `dist_to_settlement_m` | distance in metres to the nearest GRID3 settlement boundary, computed in UTM zone 32N |
| `inside_settlement` | 1 if the point lies inside a GRID3 settlement, else 0 |
| `rainfall` | 2023 CHIRPS total (used only if annual CHIRPS files are absent) |
| `nightlight_trend_capped` | optional; nightlight trend for the sensitivity test |

**`lga_in_scope.csv`** (from `02_prepare_lga_population.py`; older name `lga_rural_gap_concentration_final.csv`): one row per in-scope (rural or peri-urban) LGA.

| Column | Meaning |
|---|---|
| `adm2_pcode` | LGA code; the set of codes in this file defines the study scope |
| `population_2025`, `population_2030` | WorldPop R2025A totals summed over the LGA |

**`lga_settlement_class.csv`** (from `02_prepare_lga_population.py`; older name `lga_full_scoped.csv`): one row for each of the 774 LGAs, with `adm2_pcode` and `settlement_class` (urban, or rural and peri-urban, at 1,000 people per km²). Used only for the scope map.
