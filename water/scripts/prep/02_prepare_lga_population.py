"""
02_prepare_lga_population.py
Stage 1, step 2: LGA population and the rural / peri-urban study scope.

  1. Sums the WorldPop R2025A age-sex rasters into total population for 2025 and 2030.
     A cell is no-data only if every age-sex band is no-data there.
  2. Sums population over each LGA polygon (zonal sum).
  3. Computes LGA area in UTM zone 32N and population density in 2025.
  4. Classes an LGA as urban at 1,000 or more people per km2, otherwise rural or
     peri-urban, and prints the counts at other thresholds (paper's threshold table).

Inputs (data/raw/, see data/README.md)
  worldpop/2025/*.tif, worldpop/2030/*.tif   all age-sex band rasters for each year
  boundaries/nga_admin_boundaries.geojson

Outputs (data/processed/)
  nga_total_pop_2025.tif, nga_total_pop_2030.tif   summed rasters
  lga_settlement_class.csv   all 774 LGAs: population, area, density, class
  lga_in_scope.csv           rural and peri-urban LGAs (the study scope, Bakassi included;
                             the analysis excludes Bakassi)

Run (from the water/ folder):  python scripts/prep/02_prepare_lga_population.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

URBAN_THRESHOLD = 1000          # people per km2
SENSITIVITY = [750, 1000, 1250, 1500, 2000]
UTM = 32632


def need(path):
    if not Path(path).exists():
        sys.exit(f"Missing file or folder: {path}  (see data/README.md)")
    return Path(path)


def sum_age_bands(folder):
    import rasterio
    files = sorted(need(folder).glob("*.tif"))
    if not files:
        sys.exit(f"No .tif files in {folder}")
    arrays, valid = [], []
    for f in files:
        with rasterio.open(f) as src:
            a = src.read(1).astype(np.float32)
            nd = src.nodata
        bad = np.isclose(a, nd, atol=1) if nd is not None else (a <= -9999)
        arrays.append(np.where(bad, np.nan, a))
        valid.append(~bad)
    total = np.nansum(np.stack(arrays), axis=0)
    total = np.where(np.any(np.stack(valid), axis=0), total, np.nan)
    with rasterio.open(files[0]) as src:
        profile = src.profile
    profile.update(dtype="float32")
    print(f"  {folder.name}: {len(files)} band files, national total {np.nansum(total):,.0f}")
    return total, profile


def main():
    import geopandas as gpd
    import rasterio
    from rasterstats import zonal_stats

    lga = gpd.read_file(need(RAW / "boundaries" / "nga_admin_boundaries.geojson")).to_crs(4326)
    lga = lga[["adm1_name", "adm2_name", "adm2_pcode", "geometry"]].drop_duplicates("adm2_pcode").reset_index(drop=True)
    print(f"{len(lga)} LGAs")

    PROC.mkdir(parents=True, exist_ok=True)
    for year in (2025, 2030):
        total, profile = sum_age_bands(RAW / "worldpop" / str(year))
        tif = PROC / f"nga_total_pop_{year}.tif"
        with rasterio.open(tif, "w", **profile) as dst:
            dst.write(total.astype(np.float32), 1)
        stats = []
        for i in range(0, len(lga), 100):
            stats += zonal_stats(lga.iloc[i:i + 100], str(tif), stats=["sum"])
        lga[f"population_{year}"] = [s["sum"] for s in stats]

    lga["area_km2"] = lga.to_crs(UTM).geometry.area / 1e6
    lga["pop_density_2025"] = lga["population_2025"] / lga["area_km2"]
    lga["settlement_class"] = np.where(lga["pop_density_2025"] >= URBAN_THRESHOLD, "urban", "rural_periurban")

    print("Urban threshold sensitivity (people per km2):")
    for t in SENSITIVITY:
        n = int((lga["pop_density_2025"] >= t).sum())
        print(f"  {t:>5}: {n} urban ({n / len(lga):.1%}), {len(lga) - n} rural or peri-urban")

    cols = ["adm1_name", "adm2_name", "adm2_pcode", "population_2025", "population_2030",
            "area_km2", "pop_density_2025", "settlement_class"]
    lga[cols].to_csv(PROC / "lga_settlement_class.csv", index=False)
    scope = lga[lga["settlement_class"] == "rural_periurban"]
    scope[cols].to_csv(PROC / "lga_in_scope.csv", index=False)
    print(f"Saved lga_settlement_class.csv and lga_in_scope.csv ({len(scope)} LGAs in scope)")


if __name__ == "__main__":
    main()
