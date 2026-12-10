"""
01_prepare_points.py
Stage 1, step 1: builds the water point table that the analysis reads.

For every WPDx-Plus water point in Nigeria it
  1. maps WPDx's cleaned status label to a binary target (is_functional),
  2. assigns the point to the LGA polygon it falls inside (OCHA COD-AB),
  3. measures the distance to the nearest GRID3 settlement boundary (UTM zone 32N)
     and flags points inside a settlement,
  4. samples the 2023 CHIRPS annual rainfall total (from the 12 monthly files),
  5. computes point age in 2025 and management-type indicator columns,
  6. samples VIIRS Black Marble (VNP46A3) radiance for 2018 and 2023 and derives the
     nightlight trend (sensitivity test only; skipped if the files are absent).

Inputs (data/raw/, see data/README.md)
  wpdx/wpdx_water_points.csv                   WPDx-Plus Nigeria export
  boundaries/nga_admin_boundaries.geojson      OCHA LGA boundaries
  grid3/nga_settlement_extents.gpkg            GRID3 settlement extents v4.1
  chirps/chirps-v2.0.2023.<MM>.tif             CHIRPS monthly totals for 2023
  blackmarble/VNP46A3.A2018213.*.h5            Black Marble, tiles h18v07 h18v08 h19v07 h19v08
  blackmarble/VNP46A3.A2023213.*.h5            (optional)

Output
  data/processed/wpdx_points.csv

Run (from the water/ folder):  python scripts/prep/01_prepare_points.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = PROC / "wpdx_points.csv"

REF_YEAR = 2025
UTM = 32632                       # UTM zone 32N, metres
STATUS_MAP = {                    # WPDx cleaned label -> functional (1) or not (0)
    "Functional": 1,
    "Functional, needs repair": 1,
    "Functional, not in use": 1,
    "Non-Functional": 0,
    "Non-Functional, dry season": 0,
    "Abandoned/Decommissioned": 0,
}
TILES = ["h18v07", "h18v08", "h19v07", "h19v08"]   # Black Marble tiles covering Nigeria


def say(msg):
    print(msg, flush=True)


def need(path):
    if not Path(path).exists():
        sys.exit(f"Missing file: {path}  (see data/README.md)")
    return Path(path)


def read_wpdx():
    path = RAW / "wpdx" / "wpdx_water_points.csv"
    if not path.exists():
        files = sorted((RAW / "wpdx").glob("*.csv"))
        if not files:
            sys.exit(f"No WPDx CSV found in {RAW / 'wpdx'}  (see data/README.md)")
        path = files[0]
    first = pd.read_csv(path, nrows=1, low_memory=False)
    hxl = first.astype(str).iloc[0].str.startswith("#").mean() > 0.5     # second row of HXL tags
    df = pd.read_csv(path, skiprows=[1] if hxl else None, low_memory=False)
    df.columns = [c.lstrip("#") for c in df.columns]
    say(f"  {path.name}: {len(df):,} records")
    return df


def chirps_2023(lon, lat):
    import rasterio
    files = [RAW / "chirps" / f"chirps-v2.0.2023.{m:02d}.tif" for m in range(1, 13)]
    if not all(f.exists() for f in files):
        say("  CHIRPS monthly files for 2023 not all present; rainfall column left empty")
        return np.full(len(lon), np.nan)
    arrays = []
    for f in files:
        with rasterio.open(f) as src:
            a = src.read(1).astype(np.float32)
            arrays.append(np.where(a <= -9999, np.nan, a))       # mask the fill value before summing
            transform, shape = src.transform, a.shape
    total = np.nansum(arrays, axis=0)
    rows, cols = rasterio.transform.rowcol(transform, lon, lat)
    rows, cols = np.asarray(rows), np.asarray(cols)
    ok = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    out = np.full(len(lon), np.nan)
    out[ok] = total[rows[ok], cols[ok]]
    return out


def blackmarble(lon, lat, year_tag):
    """Nearest-pixel radiance from the first tile whose extent contains each point."""
    import h5py
    base = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/"
    out = np.full(len(lon), np.nan)
    done = np.zeros(len(lon), bool)
    found = 0
    for tile in TILES:
        files = sorted((RAW / "blackmarble").glob(f"VNP46A3.{year_tag}.{tile}.*.h5"))
        if not files:
            continue
        found += 1
        with h5py.File(files[0], "r") as f:
            data = f[base + "NearNadir_Composite_Snow_Free"][:].astype(float)
            tlat, tlon = f[base + "lat"][:], f[base + "lon"][:]
        data = np.where(data <= -999, np.nan, data)
        inside = (~done & (lat >= tlat.min()) & (lat <= tlat.max())
                  & (lon >= tlon.min()) & (lon <= tlon.max()))
        idx = np.flatnonzero(inside)
        for s in range(0, len(idx), 5000):
            i = idx[s:s + 5000]
            r = np.abs(tlat[None, :] - lat[i, None]).argmin(axis=1)
            c = np.abs(tlon[None, :] - lon[i, None]).argmin(axis=1)
            out[i] = data[r, c]
        done |= inside
    return out, found


def main():
    import geopandas as gpd

    say("1. WPDx points and status target")
    df = read_wpdx()
    df["is_functional"] = df["status_clean"].map(STATUS_MAP)
    df = df.dropna(subset=["is_functional"]).copy()
    df["is_functional"] = df["is_functional"].astype(int)
    say(f"  {len(df):,} points with a mapped status: "
        f"{int(df['is_functional'].sum()):,} functional, {int((1 - df['is_functional']).sum()):,} non-functional")

    say("2. LGA assignment")
    lga = gpd.read_file(need(RAW / "boundaries" / "nga_admin_boundaries.geojson")).to_crs(4326)
    lga = lga[["adm1_name", "adm2_name", "adm2_pcode", "geometry"]].drop_duplicates("adm2_pcode")
    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon_deg"], df["lat_deg"]), crs=4326)
    pts = gpd.sjoin(pts, lga, how="left", predicate="within").drop(columns="index_right")
    pts = pts[~pts.index.duplicated(keep="first")]
    pts.loc[pts["adm2_name"] == "Mai'Adua", "adm2_name"] = "Mai'adua"   # spelling used elsewhere in the boundaries
    say(f"  {int(pts['adm2_pcode'].isna().sum())} points fall outside every LGA polygon "
        f"(kept, with no LGA or state)")

    say("3. Distance to settlement (GRID3)")
    st = gpd.read_file(need(RAW / "grid3" / "nga_settlement_extents.gpkg"))[["geometry"]].to_crs(UTM)
    pm = pts[["geometry"]].to_crs(UTM)
    near = gpd.sjoin_nearest(pm, st, distance_col="d")
    d_poly = near[~near.index.duplicated(keep="first")]["d"].reindex(pm.index)
    pts["inside_settlement"] = (d_poly == 0).astype(int)
    edges = st.copy()
    edges["geometry"] = edges.geometry.boundary
    near = gpd.sjoin_nearest(pm, edges, distance_col="d")
    pts["dist_to_settlement_m"] = near[~near.index.duplicated(keep="first")]["d"].reindex(pm.index).values
    say(f"  {pts['inside_settlement'].mean():.1%} of points inside a settlement; "
        f"median distance to boundary {pts['dist_to_settlement_m'].median():.0f} m")

    lon, lat = pts["lon_deg"].to_numpy(float), pts["lat_deg"].to_numpy(float)

    say("4. CHIRPS rainfall 2023")
    pts["rainfall"] = chirps_2023(lon, lat)

    say("5. Point age and management type")
    age = REF_YEAR - pd.to_numeric(pts["install_year"], errors="coerce")
    age = age.where(age >= 0)                                  # installed after 2025: invalid
    pts["point_age_years"] = age.fillna(age.median())
    mg = pd.get_dummies(pts["management_clean"], prefix="mgmt")  # no category for missing values
    pts = pd.concat([pts, mg], axis=1)
    say(f"  management columns: {list(mg.columns)}")

    say("6. Nightlight trend (Black Marble, 2018 to 2023)")
    nl18, n18 = blackmarble(lon, lat, "A2018213")
    nl23, n23 = blackmarble(lon, lat, "A2023213")
    if n18 and n23:
        pts["nightlight_2018"], pts["nightlight_2023"] = nl18, nl23
        trend = pd.Series(nl23 - nl18, index=pts.index)
        pts["nightlight_trend"] = trend
        pts["nightlight_trend_capped"] = trend.clip(trend.quantile(0.01), trend.quantile(0.99))
        say(f"  trend available for {trend.notna().mean():.1%} of points")
    else:
        say("  Black Marble files not found; nightlight sensitivity test will be skipped")

    PROC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pts.drop(columns="geometry")).to_csv(OUT, index=False)
    say(f"Saved {OUT} ({len(pts):,} rows)")


if __name__ == "__main__":
    main()
