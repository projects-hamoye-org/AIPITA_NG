"""
run_analysis.py
Main analysis for "Screening Communal Water Point Functionality and Nominal
Capacity in Rural Nigeria" (AIPITA Water). One run reproduces every number,
table and data figure in the paper.

Steps
  0  Load the prepared water point table and add WPDx's own status field.
  1  Date each status; align point age and rainfall to the report year.
  2  XGBoost functionality model: spatial block, leave-one-state-out, random
     and temporal validation; calibration; sensitivity feature sets.
  3  LGA aggregation: direct sum of point probabilities against kriging.
  4  LGA screening table: record-count threshold, record age, nominal
     capacity ratio, empirical residual ranges (with held-out coverage),
     sensitivity rankings.
  4b The dominant (2015) survey round analysed on its own.
  5  Relative stress index and MICS 2021 state context.
  6  Field verification sample.
  7  Figures.  8  Numbers for the paper.

Inputs (see data/README.md)
  data/processed/wpdx_with_predictions.csv        prepared water points
  data/processed/lga_rural_gap_concentration_final.csv   in-scope LGAs, population
  data/raw/wpdx/<WPDx-Plus Nigeria CSV>           report dates, status_id, source
  data/raw/boundaries/nga_admin_boundaries.geojson
  data/raw/chirps_annual/chirps-v2.0.<year>.tif   annual rainfall (optional, see below)
  data/raw/mics/mics_wash_state_access.csv        MICS 2021 state values

Outputs
  outputs/tables/*.csv          LGA screening table, rankings, verification sample, points
  outputs/figures/fig03-05, fig09-16 .png
  outputs/paper_numbers.tex     every number quoted in the paper, as LaTeX macros

Run (from the water/ folder)
  python scripts/run_analysis.py --list-years       print report years and stop
  python scripts/run_analysis.py --download-chirps  fetch annual CHIRPS for those years
  python scripts/run_analysis.py                    full run
  python scripts/run_analysis.py --fill-tex PATH    also write the numbers into a LaTeX file
                                                    between its GENERATED NUMBERS markers
"""

import argparse
import json
import re
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Settings (change here if needed)
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # the water/ folder
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
REV = OUT / "tables"
FIGS = OUT / "figures"

def first_existing(*paths):
    """Current file name first; the older name from the exploratory notebooks still works."""
    for p in paths:
        if p.exists():
            return p
    return paths[0]

F_WPDX = first_existing(PROC / "wpdx_points.csv", PROC / "wpdx_with_predictions.csv")
F_GAP = first_existing(PROC / "lga_in_scope.csv", PROC / "lga_rural_gap_concentration_final.csv")  # scope + population
F_MICS = RAW / "mics" / "mics_wash_state_access.csv"
F_BOUND = RAW / "boundaries" / "nga_admin_boundaries.geojson"
CHIRPS_DIR = RAW / "chirps_annual"
CHIRPS_URL = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.{y}.tif"

REF_YEAR = 2025          # "now" for date classes and the aged scenario
K_PEOPLE = 300           # planning value, people per point (Sphere range 250-500)
N_SPARSE = 10            # fewer mapped points than this = "sparse"
RECENT_YEARS = 5         # median report within 5 years of REF_YEAR = "recent"
STALE_YEARS = 10         # median report older than 10 years = "stale"
TILE = 0.02              # degrees, tile size for the kriging comparison
BLOCK_DEG = 1.0          # spatial block size for cross-validation
N_FOLDS = 5
TEMPORAL_TRAIN_SHARE = 0.8
N_VERIFY = 300           # field verification sample size
SEED = 42
NIGERIA_BOUNDS = (2.0, 3.5, 15.5, 14.5)   # lon_min, lat_min, lon_max, lat_max

NORTH = {"adamawa", "bauchi", "benue", "borno", "gombe", "jigawa", "kaduna", "kano",
         "katsina", "kebbi", "kogi", "kwara", "nasarawa", "niger", "plateau", "sokoto",
         "taraba", "yobe", "zamfara", "fct"}

# ---------------------------------------------------------------------------
# Figure style (same as make_figures.py)
# ---------------------------------------------------------------------------
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#c9c9c9", "#222222", "#666666"
COL_W, PAGE_W = 3.3, 7.0
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def say(msg):
    print(msg, flush=True)


def need(path):
    if not Path(path).exists():
        sys.exit(f"Missing file: {path}")
    return Path(path)


def col(df, *cands, required=True):
    for c in cands:
        if c in df.columns:
            return c
    if required:
        sys.exit(f"None of {cands} found. Columns available:\n{list(df.columns)}")
    return None


def norm_state(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    s = str(s).strip().lower().replace(" state", "").strip()
    if not s or s == "nan":
        return np.nan
    return {"federal capital territory": "fct", "abuja": "fct", "fct, abuja": "fct",
            "nassarawa": "nasarawa", "akwa-ibom": "akwa ibom"}.get(s, s)


def tex_escape(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name)
    plt.close(fig)
    say(f"    figure: {name}")


def overlap_bottom(a, b, n=60):
    """How many of the n lowest values of a are also among the n lowest of b."""
    return len(set(a.nsmallest(n).index) & set(b.nsmallest(n).index))


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = a.notna() & b.notna()
    r, p = spearmanr(a[ok], b[ok])
    return float(r), float(p)


NUM = {}     # every number that goes into the paper
STORE = {}   # intermediate tables shared between steps


def put(name, value):
    NUM[name] = value


def f2(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"


def f3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def intc(x):
    return f"{int(round(x)):,}"


# ---------------------------------------------------------------------------
# STEP 0. Load points and bring in observation dates
# ---------------------------------------------------------------------------
def find_raw_wpdx():
    for p in sorted(RAW.rglob("*.csv"), key=lambda q: ("wpdx" not in q.name.lower(), q.name)):
        try:
            head = pd.read_csv(p, nrows=0)
        except Exception:
            continue
        if {"report_date", "lat_deg", "lon_deg"} <= {c.lstrip("#").lower() for c in head.columns}:
            return p
    return None


def read_wpdx_raw(path):
    first = pd.read_csv(path, nrows=1, low_memory=False)
    hxl = first.astype(str).iloc[0].str.startswith("#").mean() > 0.5
    want = ["row_id", "wpdx_id", "lat_deg", "lon_deg", "report_date", "install_year",
            "rehab_year", "status_clean", "status_id", "source", "clean_country_name", "country_name"]
    cols = [c for c in pd.read_csv(path, nrows=0).columns if c.lstrip("#").lower() in want]
    raw = pd.read_csv(path, usecols=cols, skiprows=[1] if hxl else None, low_memory=False)
    raw.columns = [c.lstrip("#").lower() for c in raw.columns]
    for c in ("clean_country_name", "country_name"):
        if c in raw.columns:
            raw = raw[raw[c].astype(str).str.lower().str.contains("nigeria")]
            break
    return raw


def load_points():
    say("STEP 0  loading points")
    w = pd.read_csv(need(F_WPDX), low_memory=False)
    have = set(w.columns)
    if not {"report_date"} <= have:
        rp = find_raw_wpdx()
        if rp is None:
            sys.exit("report_date is not in wpdx_with_predictions.csv and no raw WPDx CSV with a "
                     "report_date column was found under ../data/raw. Put the WPDx-Plus "
                     "Nigeria CSV there and run again.")
        say(f"    report dates taken from {rp.relative_to(HERE.parent)}")
        raw = read_wpdx_raw(rp)
        key = next((k for k in ("row_id", "wpdx_id") if k in raw.columns and k in w.columns), None)
        if key is None:      # no shared id: match on rounded coordinates and status
            for d in (w, raw):
                d["_key"] = (d["lat_deg"].round(5).astype(str) + "_" + d["lon_deg"].round(5).astype(str)
                             + "_" + d["status_clean"].astype(str))
            key = "_key"
        add = [c for c in ("report_date", "install_year", "rehab_year") if c in raw.columns and c not in w.columns]
        raw = raw.drop_duplicates(key)[[key] + add]
        w = w.merge(raw, on=key, how="left")
        rate = w["report_date"].notna().mean()
        say(f"    matched report dates for {rate:.1%} of points (key: {key})")
        if rate < 0.95:
            say("    WARNING: under 95% matched. Check that the raw file is the same WPDx release.")
    # WPDx's own status field (water present when assessed: Yes / No / Unknown) and the contributor
    need_cols = [c for c in ("status_id", "source") if c not in w.columns]
    if need_cols:
        rp = find_raw_wpdx()
        if rp is None:
            say("    WARNING: raw WPDx CSV not found under ../data/raw, so status_id cannot be read and "
                "records with unknown status cannot be separated.")
        else:
            raw = read_wpdx_raw(rp)
            key = next((k for k in ("row_id", "wpdx_id") if k in raw.columns and k in w.columns), None)
            add = [c for c in need_cols if c in raw.columns]
            if key and add:
                w = w.merge(raw.drop_duplicates(key)[[key] + add], on=key, how="left")
                if "status_id" in w.columns:
                    say(f"    status_id taken from {rp.name} for {w['status_id'].notna().mean():.1%} of points")
            else:
                say("    WARNING: no shared id (row_id or wpdx_id) with the raw file; status_id not added.")
    return w


# ---------------------------------------------------------------------------
# STEP 1. Observation dates and date-aligned features
# ---------------------------------------------------------------------------
def to_dt(s):
    try:
        return pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce")


def clean_year(s, lo=1950, hi=REF_YEAR + 1):
    s = pd.to_numeric(s, errors="coerce")
    return s.where((s >= lo) & (s <= hi))


def chirps_files():
    out = {}
    if CHIRPS_DIR.exists():
        for p in CHIRPS_DIR.iterdir():
            m = re.search(r"(19[89]\d|20[0-3]\d)", p.name)
            if m and p.suffix.lower() in (".tif", ".tiff", ".gz"):
                out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def sample_raster(path, lon, lat):
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.transform import rowcol
    uri = f"/vsigzip/{path}" if str(path).endswith(".gz") else str(path)
    with rasterio.open(uri) as src:
        win = from_bounds(*NIGERIA_BOUNDS, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[arr < 0] = np.nan
        r, c = rowcol(src.window_transform(win), lon, lat)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
    out = np.full(len(lon), np.nan)
    out[ok] = arr[r[ok], c[ok]]
    return out


def build_features(w):
    say("STEP 1  observation dates and date-aligned features")
    w = w.copy()
    w["report_dt"] = to_dt(w["report_date"])
    w["report_year"] = clean_year(w["report_dt"].dt.year, 1990, REF_YEAR + 1)
    inst = clean_year(w["install_year"]) if "install_year" in w.columns else pd.Series(np.nan, index=w.index)
    if "install_year" not in w.columns and "point_age_years" in w.columns:
        say("    install_year not found; point age cannot be re-aligned (check the raw file)")
    rehab = clean_year(w["rehab_year"]) if "rehab_year" in w.columns else pd.Series(np.nan, index=w.index)
    eff = np.fmax(inst, rehab)                          # age counts from the latest (re)build
    age_obs = w["report_year"] - eff
    put("NNegAge", intc((age_obs < 0).sum()))
    w["age_obs"] = age_obs.where(age_obs >= 0)          # built after the report = inconsistent
    w["age_ref"] = (REF_YEAR - eff).where(REF_YEAR - eff >= 0)
    w["years_since_report"] = REF_YEAR - w["report_year"]

    # rainfall: long-term mean and the total in the report year, if annual CHIRPS files exist
    files = chirps_files()
    lon, lat = w["lon_deg"].values, w["lat_deg"].values
    if files:
        say(f"    CHIRPS annual files found for {min(files)} to {max(files)} ({len(files)} years)")
        by_year = {y: sample_raster(p, lon, lat) for y, p in files.items()}
        stack = np.vstack(list(by_year.values()))
        w["rain_clim"] = np.nanmean(stack, axis=0)
        ro = np.full(len(w), np.nan)
        for y, v in by_year.items():
            m = (w["report_year"] == y).values
            ro[m] = v[m]
        w["rain_obs"] = ro
        cov = np.isfinite(ro)[w["report_year"].notna().values].mean()
        put("RainSource", f"annual CHIRPS totals for {min(files)} to {max(files)}")
        put("PctRainAligned", pct(cov))
        say(f"    rainfall in the report year available for {cov:.1%} of dated points")
    else:
        say("    No annual CHIRPS files in ../data/raw/chirps_annual. Using the 2023 total as the "
            "climate proxy. Run with --download-chirps to align rainfall with report years.")
        w["rain_clim"] = w[col(w, "rainfall")]
        w["rain_obs"] = np.nan
        put("RainSource", "the 2023 CHIRPS total only (annual files not supplied)")
        put("PctRainAligned", "0")

    # management dummies
    mg = [c for c in w.columns if c.startswith("mgmt_")]
    if not mg:
        d = pd.get_dummies(w[col(w, "management_clean")].fillna("Unknown"), prefix="mgmt").astype(int)
        w = pd.concat([w, d], axis=1)
        mg = list(d.columns)
    STORE["mgmt"] = mg

    # targets
    st = w[col(w, "status_clean")].astype(str).str.lower()
    w["y"] = w[col(w, "is_functional")].astype(int)
    w["not_in_use"] = st.str.contains("not in use")
    w["y_alt"] = (w["y"] == 1) & (~w["not_in_use"])
    w["y_alt"] = w["y_alt"].astype(int)
    w["block"] = (np.floor(w["lat_deg"] / BLOCK_DEG).astype(int).astype(str) + "_"
                  + np.floor(w["lon_deg"] / BLOCK_DEG).astype(int).astype(str))
    w["state_k"] = w[col(w, "adm1_name")].map(norm_state)

    # Status check: WPDx codes records whose own status field is "Unknown" as
    # "Non-Functional" in status_clean. Those statuses were never observed, so they are kept
    # out of training and validation and given a predicted probability instead.
    if "status_id" in w.columns:
        sid = w["status_id"].astype(str).str.strip().str.lower()
        w["status_known"] = sid.isin(["yes", "no"])
        conflict = ((sid == "yes") & (w["y"] == 0)) | ((sid == "no") & (w["y"] == 1))
        put("NConflict", intc(conflict.sum()))
        if "source" in w.columns:
            say("    contributor against WPDx status field:")
            say(pd.crosstab(w["source"].fillna("(blank)"), w["status_id"].fillna("(blank)")).to_string())
    else:
        w["status_known"] = True
        put("NConflict", "n/a")
    late = w["report_year"] > 2015
    put("NMapped", intc(len(w)))
    put("NUnknown", intc((~w["status_known"]).sum()))
    put("NLate", intc(late.sum()))
    put("NLateUnknown", intc((late & ~w["status_known"]).sum()))
    say(f"    {int((~w['status_known']).sum()):,} points have status Unknown in WPDx's status field "
        f"({int((late & ~w['status_known']).sum()):,} of the {int(late.sum()):,} records after 2015)")

    # numbers for the paper (status counts on points with a known status)
    kn = w[w["status_known"]]
    n = len(kn)
    dated = w["report_year"].notna()
    ry = w.loc[dated, "report_year"]
    put("NPts", intc(n))
    put("NFunc", intc(kn["y"].sum()))
    put("NNonFunc", intc(n - kn["y"].sum()))
    put("NDatedPts", intc(dated.sum()))
    put("PctDated", pct(dated.mean()))
    put("RepYearMin", str(int(ry.min())))
    put("RepYearMax", str(int(ry.max())))
    put("RepYearMedian", str(int(ry.median())))
    put("PctRecentPts", pct((ry >= REF_YEAR - RECENT_YEARS).mean()))
    put("PctStalePts", pct((ry < REF_YEAR - STALE_YEARS).mean()))
    put("RecentCut", str(REF_YEAR - RECENT_YEARS))
    put("StaleCut", str(REF_YEAR - STALE_YEARS))
    put("PctAgeMissing", pct(w["age_obs"].isna().mean()))
    put("MedAgeObs", f"{w['age_obs'].median():.0f}")
    put("NNotInUse", intc(kn["not_in_use"].sum()))
    put("PctNotInUse", pct(kn["not_in_use"].mean()))
    for name, c in (("CorrAge", "age_obs"), ("CorrDist", "dist_to_settlement_m"), ("CorrRain", "rain_clim")):
        r_ = kn[[c, "y"]].astype(float).corr().iloc[0, 1]
        put(name, "0.00" if abs(r_) < 0.005 else f"{r_:.2f}".replace("-", "$-$"))
    say(f"    {dated.mean():.1%} of points dated; reports from {int(ry.min())} to {int(ry.max())}, "
        f"median {int(ry.median())}")
    return w


# ---------------------------------------------------------------------------
# STEP 2. Functionality model: spatial, state and temporal validation
# ---------------------------------------------------------------------------
def make_model():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, tree_method="hist",
                         n_jobs=-1, eval_metric="logloss", random_state=SEED)


def ece(y, p, bins=10):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return tot


def cal_slope(y, p):
    """Calibration slope/intercept from a logistic fit on the log-odds of p.
    Returns (nan, nan) if y does not contain both classes, rather than
    crashing the run (this can happen on a small or lopsided test slice,
    e.g. a temporal hold-out where the most recent reports are mostly one
    status)."""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6).fit(lp, y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def safe_auc(y, p):
    """roc_auc_score that returns nan instead of raising when y is single-class."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return roc_auc_score(y, p)


def cv_predict(X, y, groups=None, extra=None):
    """Out-of-fold probabilities. groups=None gives stratified shuffled folds."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    oof = np.full(len(y), np.nan)
    oof_extra = {k: np.full(len(y), np.nan) for k in (extra or {})}
    split = (StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y) if groups is None
             else GroupKFold(N_FOLDS).split(X, y, groups))
    for tr, te in split:
        m = make_model().fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        for k, Xe in (extra or {}).items():
            oof_extra[k][te] = m.predict_proba(Xe.iloc[te])[:, 1]
    return oof, oof_extra


def run_models(w):
    from sklearn.metrics import roc_auc_score, brier_score_loss
    say("STEP 2  functionality model and validation")
    mg = STORE["mgmt"]
    use_obs_rain = w["rain_obs"].notna().any()
    feats = ["age_obs", "dist_to_settlement_m", "inside_settlement", "rain_clim"] + \
            (["rain_obs"] if use_obs_rain else []) + mg
    STORE["feats"] = feats
    X = w[feats].astype(float)
    y = w["y"].values
    # the "reference year" version of each point: age now, normal-year rainfall
    X_ref = X.copy()
    X_ref["age_obs"] = w["age_ref"].values
    if use_obs_rain:
        X_ref["rain_obs"] = w["rain_clim"].values

    # (a) spatial block CV: the primary probabilities used everywhere downstream
    p_block, ex = cv_predict(X, y, groups=w["block"].values, extra={"ref": X_ref})
    w["p"] = p_block
    w["p_ref"] = ex["ref"]
    # (b) same, with "functional, not in use" counted as unavailable
    p_alt, _ = cv_predict(X, w["y_alt"].values, groups=w["block"].values)
    w["p_alt"] = p_alt
    # (c) random CV for reference
    p_rand, _ = cv_predict(X, y)
    # (d) sensitivity: add nightlight trend; age to 2025 and 2023 rainfall
    nl = col(w, "nightlight_trend_capped", required=False)
    auc_nl = np.nan
    if nl:
        p_nl, _ = cv_predict(w[feats + [nl]].astype(float), y, groups=w["block"].values)
        auc_nl = safe_auc(y, p_nl)
    old = [c for c in ("point_age_years", "dist_to_settlement_m", "inside_settlement", "rainfall", nl) if c and c in w.columns] + mg
    p_old, _ = cv_predict(w[old].astype(float), y, groups=w["block"].values)

    # (e) leave-one-state-out
    n_no_state = int(w["state_k"].isna().sum())
    if n_no_state:
        say(f"    WARNING: {n_no_state} points have no recognized state (adm1_name) and are "
            f"excluded from leave-one-state-out; check whether they fell outside the boundary "
            f"polygons or have a misspelled/blank state name.")
    rows = []
    loso = np.full(len(w), np.nan)
    for s in sorted(w["state_k"].dropna().unique()):
        te = (w["state_k"] == s).values
        if te.sum() < 30 or len(np.unique(y[te])) < 2:
            continue
        m = make_model().fit(X[~te], y[~te])
        loso[te] = m.predict_proba(X[te])[:, 1]
        rows.append({"state": s, "n_points": int(te.sum()), "share_functional": y[te].mean(),
                     "auc_within_block": roc_auc_score(y[te], p_block[te]),
                     "auc_loso": roc_auc_score(y[te], loso[te])})
    st = pd.DataFrame(rows).sort_values("auc_loso")
    REV.mkdir(parents=True, exist_ok=True)
    st.to_csv(REV / "state_performance.csv", index=False)

    # (f) temporal hold-out: train on older reports, test on the most recent ones.
    # Search backward from the 80th-percentile year for a cutoff whose test
    # split actually contains both classes and a reasonable minimum count;
    # the most recent reports can otherwise be almost all one status (e.g. a
    # batch of resurveys targeting broken points), which would make the
    # split uninformative rather than wrong.
    dated = w["report_year"].notna().values
    yrs = np.sort(w.loc[dated, "report_year"].values)
    share_candidates = [TEMPORAL_TRAIN_SHARE, 0.7, 0.6, 0.5]
    cut = te = tr = None
    for share in share_candidates:
        cand_cut = int(yrs[int(share * (len(yrs) - 1))])
        cand_te = dated & (w["report_year"] > cand_cut).values
        if cand_te.sum() >= 200 and len(np.unique(y[cand_te])) == 2:
            cut, te = cand_cut, cand_te
            break
    if cut is None:
        # fall back to the widest share tried; record that the split is degenerate
        cut = int(yrs[int(share_candidates[-1] * (len(yrs) - 1))])
        te = dated & (w["report_year"] > cut).values
        say("    WARNING: temporal hold-out test set has only one class even "
            "at a 50/50 split; temporal AUC/calibration will show as n/a.")
    tr = dated & (w["report_year"] <= cut).values
    tm = make_model().fit(X[tr], y[tr])
    p_t = tm.predict_proba(X[te])[:, 1]
    w["p_temporal"] = np.nan
    w.loc[te, "p_temporal"] = p_t

    ok = np.isfinite(p_block)
    res = {
        "auc_random": safe_auc(y, p_rand), "auc_block": safe_auc(y[ok], p_block[ok]),
        "auc_loso": safe_auc(y[np.isfinite(loso)], loso[np.isfinite(loso)]),
        "auc_loso_mean": st["auc_loso"].mean() if len(st) else float("nan"),
        "auc_temporal": safe_auc(y[te], p_t), "auc_nightlight": auc_nl,
        "auc_old_block": safe_auc(y, p_old),
        "brier_block": brier_score_loss(y, p_block), "brier_temporal": brier_score_loss(y[te], p_t),
        "ece_block": ece(y, p_block), "ece_temporal": ece(y[te], p_t),
    }
    res["slope_block"], res["int_block"] = cal_slope(y, p_block)
    res["slope_temporal"], res["int_temporal"] = cal_slope(y[te], p_t)
    json.dump(res, open(REV / "model_metrics.json", "w"), indent=2)
    for k, v in res.items():
        say(f"    {k:18s} {'n/a' if v is None or not np.isfinite(v) else f'{v:.3f}'}")

    put("NBlocks", intc(w["block"].nunique()))
    put("AUCRandom", f3(res["auc_random"]))
    put("AUCBlock", f3(res["auc_block"]))
    put("AUCLoso", f3(res["auc_loso_mean"]))
    put("AUCTemporal", f3(res["auc_temporal"]))
    put("AUCOldBlock", f3(res["auc_old_block"]))
    put("AUCNight", f3(res["auc_nightlight"]) if np.isfinite(auc_nl) else "n/a")
    put("BrierBlock", f3(res["brier_block"]))
    put("BrierTemporal", f3(res["brier_temporal"]))
    put("ECEBlock", f3(res["ece_block"]))
    put("ECETemporal", f3(res["ece_temporal"]))
    put("CalSlope", f2(res["slope_block"]))
    put("CalSlopeTemporal", f2(res["slope_temporal"]))
    put("TempCutoff", str(cut))
    put("TempYears", f"{cut + 1} to {int(yrs.max())}")
    put("TempNTest", intc(te.sum()))
    put("TempMeanP", pct(p_t.mean()))
    put("TempObsRate", pct(y[te].mean()))
    put("LosoMin", f2(st["auc_loso"].min()))
    put("LosoMinState", st.iloc[0]["state"].title())
    put("LosoMax", f2(st["auc_loso"].max()))
    put("LosoMaxState", st.iloc[-1]["state"].title())
    weak = st[st["auc_loso"] < 0.70]["state"].str.title().str.replace("Fct", "FCT").tolist()
    put("LosoWeakStates", ", ".join(weak) if weak else "none")
    put("NLosoWeak", str(len(weak)))
    put("TabStateAUC", "\n".join(
        f"{tex_escape(r.state.title().replace('Fct', 'FCT'))} & {r.n_points:,} & {r.share_functional:.3f} & "
        f"{r.auc_within_block:.3f} & {r.auc_loso:.3f} \\\\ \\hline"
        for r in st.sort_values("auc_loso").itertuples()))
    STORE["metrics"] = res
    STORE["states"] = st
    return w


def predict_unknown(w, unk):
    """Points whose status is unknown get probabilities from models fitted on all known-status points."""
    if not len(unk):
        return unk
    feats = STORE["feats"]
    X, Xu = w[feats].astype(float), unk[feats].astype(float)
    m = make_model().fit(X, w["y"].values)
    unk["p"] = m.predict_proba(Xu)[:, 1]
    Xr = Xu.copy()
    Xr["age_obs"] = unk["age_ref"].values
    if "rain_obs" in feats:
        Xr["rain_obs"] = unk["rain_clim"].values
    unk["p_ref"] = m.predict_proba(Xr)[:, 1]
    ma = make_model().fit(X, w["y_alt"].values)
    unk["p_alt"] = ma.predict_proba(Xu)[:, 1]
    unk["y"] = np.nan
    unk["y_alt"] = np.nan
    unk["not_in_use"] = False
    unk["p_temporal"] = np.nan
    put("MeanPUnknown", pct(unk["p"].mean()))
    say(f"    {len(unk):,} unknown-status points: mean predicted probability {unk['p'].mean():.3f}")
    return unk


# ---------------------------------------------------------------------------
# STEP 3. LGA aggregation: direct sum against kriging
# ---------------------------------------------------------------------------
def spherical(h, nug, psill, rng):
    h = np.asarray(h, dtype=float)
    g = np.where(h < rng, nug + psill * (1.5 * h / rng - 0.5 * (h / rng) ** 3), nug + psill)
    return np.where(h == 0, 0.0, g)


def fit_variogram(xy, z, max_pts=4000, max_lag=10.0, nbins=30):
    from scipy.optimize import curve_fit
    from scipy.spatial.distance import pdist
    rs = np.random.default_rng(SEED)
    i = rs.choice(len(z), min(max_pts, len(z)), replace=False)
    d = pdist(xy[i])
    g = 0.5 * pdist(z[i].reshape(-1, 1), "sqeuclidean")
    m = d < max_lag
    edges = np.linspace(0, max_lag, nbins + 1)
    b = np.digitize(d[m], edges) - 1
    lag = np.array([d[m][b == k].mean() for k in range(nbins)])
    gam = np.array([g[m][b == k].mean() for k in range(nbins)])
    ok = np.isfinite(lag) & np.isfinite(gam)
    p0 = [max(gam[ok].min(), 1e-4), max(gam[ok].max() - gam[ok].min(), 1e-4), max_lag / 2]
    par, _ = curve_fit(lambda h, a, b_, c: spherical(h, a, b_, c) + (h == 0) * a,
                       lag[ok], gam[ok], p0=p0, bounds=([0, 1e-6, 0.05], [1, 1, 2 * max_lag]))
    return tuple(par)


def local_ok(xy, z, targets, vario, k=50, batch=3000):
    """Ordinary kriging with the k nearest tiles (fast and memory-light)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    k = min(k, len(z))
    out = np.empty(len(targets))
    for s in range(0, len(targets), batch):
        g = targets[s:s + batch]
        d, idx = tree.query(g, k=k)
        pts = xy[idx]
        dd = np.linalg.norm(pts[:, :, None, :] - pts[:, None, :, :], axis=-1)
        A = np.ones((len(g), k + 1, k + 1))
        A[:, :k, :k] = spherical(dd, *vario)
        A[:, k, k] = 0.0
        b = np.ones((len(g), k + 1))
        b[:, :k] = spherical(d, *vario)
        wts = np.linalg.solve(A, b[..., None])[..., 0][:, :k]
        out[s:s + batch] = np.einsum("bk,bk->b", wts, z[idx])
    return np.clip(out, 0, 1)


def tiles_of(pts, prob="p"):
    t = pts.assign(tx=np.floor(pts["lon_deg"] / TILE).astype(int), ty=np.floor(pts["lat_deg"] / TILE).astype(int))
    return t.groupby(["tx", "ty"]).agg(x=("lon_deg", "mean"), y=("lat_deg", "mean"),
                                       z=(prob, "mean"), n=(prob, "size")).reset_index()


def lga_centroids(lgas):
    c = lgas.to_crs(32632).geometry.centroid.to_crs(4326)
    return pd.DataFrame({"adm2_pcode": lgas["adm2_pcode"].values, "cx": c.x.values, "cy": c.y.values})


def aggregation_test(w, lgas, scope_codes):
    say("STEP 3  LGA aggregation: direct sum against kriging")
    pts = w[w["adm2_pcode"].isin(scope_codes) & w["p"].notna()].copy()
    tiles = tiles_of(pts)
    t2 = tiles[tiles["n"] >= 2]
    put("NTilesAll", intc(len(tiles)))
    put("NTilesTwo", intc(len(t2)))
    put("PctSingleTiles", pct((tiles["n"] == 1).mean()))
    vario = fit_variogram(t2[["x", "y"]].values, t2["z"].values)
    put("VarioNugget", f3(vario[0]))
    put("VarioSill", f3(vario[1]))
    put("VarioRange", f"{vario[2]:.1f}")
    say(f"    variogram nugget {vario[0]:.3f}, partial sill {vario[1]:.3f}, range {vario[2]:.1f} deg")

    cen = lga_centroids(lgas).set_index("adm2_pcode")
    g = pts.groupby("adm2_pcode").agg(n=("y", "size"), obs=("y", "mean"), direct=("p", "mean"))
    g = g.join(cen, how="left")
    ce = g[["cx", "cy"]].values
    g["k_orig"] = local_ok(t2[["x", "y"]].values, t2["z"].values, ce, vario)       # >=2 tiles, centroid
    g["k_all"] = local_ok(tiles[["x", "y"]].values, tiles["z"].values, ce, vario)  # all tiles, centroid
    at_pts = local_ok(t2[["x", "y"]].values, t2["z"].values, pts[["lon_deg", "lat_deg"]].values, vario)
    g["k_pts"] = pd.Series(at_pts, index=pts.index).groupby(pts["adm2_pcode"]).mean()

    ev = g[g["n"] >= 10]
    rows = []
    labels = {"direct": "Direct: mean of point probabilities",
              "k_orig": "Kriging, tiles with 2+ points, LGA centroid",
              "k_all": "Kriging, all tiles, LGA centroid",
              "k_pts": "Kriging, tiles with 2+ points, at the LGA's points"}
    for k, lab in labels.items():
        e = ev[k] - ev["obs"]
        r, _ = spearman(ev[k], ev["obs"])
        rows.append({"method": lab, "key": k, "mae_share": e.abs().mean(), "bias": e.mean(),
                     "rmse": np.sqrt((e ** 2).mean()), "spearman": r,
                     "mae_count": (e.abs() * ev["n"]).mean()})
    agg = pd.DataFrame(rows)

    # gap-filling test: can kriging predict an LGA it has not seen?
    from sklearn.model_selection import GroupKFold
    codes = g.index.values
    pred_k, pred_s = pd.Series(np.nan, index=codes), pd.Series(np.nan, index=codes)
    state_of = pts.groupby("adm2_pcode")["state_k"].first()
    for tr, te in GroupKFold(N_FOLDS).split(codes, groups=codes):
        trc, tec = codes[tr], codes[te]
        tt = tiles_of(pts[pts["adm2_pcode"].isin(trc)])
        tt = tt[tt["n"] >= 2]
        pred_k[tec] = local_ok(tt[["x", "y"]].values, tt["z"].values, g.loc[tec, ["cx", "cy"]].values, vario)
        smean = g.loc[trc].groupby(state_of[trc])["obs"].mean()
        pred_s[tec] = state_of[tec].map(smean).fillna(g.loc[trc, "obs"].mean()).values
    gm = g["n"] >= 10
    gap_k = (pred_k[gm] - g.loc[gm, "obs"]).abs().mean()
    gap_s = (pred_s[gm] - g.loc[gm, "obs"]).abs().mean()

    agg.to_csv(REV / "aggregation_test.csv", index=False)
    g.to_csv(REV / "aggregation_by_lga.csv")
    best = agg.sort_values("mae_share").iloc[0]
    put("NLGAEval", intc(len(ev)))
    for k, nm in (("direct", "Direct"), ("k_orig", "KOrig"), ("k_all", "KAll"), ("k_pts", "KPts")):
        r = agg.set_index("key").loc[k]
        put(f"MAE{nm}", f3(r["mae_share"]))
        put(f"Rho{nm}", f3(r["spearman"]))
        put(f"Bias{nm}", f3(r["bias"]).replace("-", "$-$"))
        put(f"MAECount{nm}", f"{r['mae_count']:.1f}")
    put("GapMAEKrig", f3(gap_k))
    put("GapMAEState", f3(gap_s))
    direct_wins = best["key"] == "direct"
    put("AggVerdict", "the direct sum had the lowest error" if direct_wins
        else "a kriging variant had the lowest error")
    put("GapVerdict", "did not improve on" if gap_k >= gap_s else "improved on")
    say(f"    lowest error: {best['method']} (MAE {best['mae_share']:.3f}); "
        f"gap-fill MAE kriging {gap_k:.3f} vs state mean {gap_s:.3f}")
    if not direct_wins:
        say("    NOTE: a kriging estimate had the lowest error in this run, unlike the published results.")
    STORE["agg"] = agg
    STORE["agg_lga"] = g
    STORE["vario"] = vario
    return w


# ---------------------------------------------------------------------------
# STEP 4. LGA screening table, labels, intervals, sensitivity
# ---------------------------------------------------------------------------
def date_class(med):
    if pd.isna(med):
        return "Unknown date"
    if med >= REF_YEAR - RECENT_YEARS:
        return "Recent"
    if med >= REF_YEAR - STALE_YEARS:
        return "Dated"
    return "Stale"


def interval_table(g):
    """90% empirical intervals for the functional share, from block-CV residuals by point-count bin."""
    bins = [1, 10, 30, 100, np.inf]
    res = g["obs"] - g["direct"]
    q = {}
    allq = (res.quantile(0.05), res.quantile(0.95))
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (g["n"] >= lo) & (g["n"] < hi)
        q[(lo, hi)] = (res[m].quantile(0.05), res[m].quantile(0.95)) if m.sum() >= 15 else allq
    return q


def interval_holdout(g, state_of):
    """Coverage of the residual ranges on LGAs not used to build them.
    'lga': LGAs assigned to five folds at random; 'state': whole states held out."""
    from sklearn.model_selection import KFold, GroupKFold
    codes = g.index.values
    st = state_of.reindex(codes).fillna("unknown").values
    splits = {"lga": list(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(codes)),
              "state": list(GroupKFold(N_FOLDS).split(codes, groups=st))}
    out = {}
    for name, folds in splits.items():
        inside = pd.Series(np.nan, index=codes)
        for tr, te in folds:
            q = interval_table(g.iloc[tr])          # ranges from the other folds only
            gt = g.iloc[te]
            for (a_, b_), (ql, qh) in q.items():
                m = ((gt["n"] >= a_) & (gt["n"] < b_)).values
                if not m.any():
                    continue
                sub = gt[m]
                ok = (sub["obs"] >= np.clip(sub["direct"] + ql, 0, 1)) & \
                     (sub["obs"] <= np.clip(sub["direct"] + qh, 0, 1))
                inside[sub.index] = ok.astype(float).values
        out[name] = inside
    return out


def lga_table(w, lgas):
    say("STEP 4  LGA screening table")
    gap = pd.read_csv(need(F_GAP))
    key = col(gap, "adm2_pcode")
    keep = [key, col(gap, "population_2025"), col(gap, "population_2030")]
    t = gap[keep].rename(columns={keep[1]: "pop25", keep[2]: "pop30"}).drop_duplicates(key)
    names = lgas[["adm2_pcode", "adm2_name", "adm1_name"]].drop_duplicates("adm2_pcode")
    t = t.merge(names, on="adm2_pcode", how="left")
    t = t[~t["adm2_name"].astype(str).str.lower().eq("bakassi")]

    allp = pd.concat([w, STORE.get("unknown", w.iloc[:0])], ignore_index=True)
    pts = allp[allp["adm2_pcode"].isin(t["adm2_pcode"])]
    a = pts.groupby("adm2_pcode").agg(
        n=("y", "size"), F=("p", "sum"), F_obs=("y", "sum"), F_alt=("p_alt", "sum"),
        F_ref=("p_ref", "sum"), share=("p", "mean"), share_obs=("y", "mean"),
        F_thr=("p", lambda s: (s >= 0.5).sum()), med_year=("report_year", "median"),
        n_recent=("report_year", lambda s: (s >= REF_YEAR - RECENT_YEARS).sum()),
        n_notinuse=("not_in_use", "sum"))
    t = t.merge(a, left_on="adm2_pcode", right_index=True, how="left")
    t["n"] = t["n"].fillna(0).astype(int)
    t["tier"] = np.where(t["n"] == 0, "Insufficient data",
                         np.where(t["n"] < N_SPARSE, "Sparse", "Adequate"))
    t["date_class"] = t["med_year"].map(date_class)
    t.loc[t["n"] == 0, "date_class"] = "No points"
    t["label"] = np.where(t["n"] == 0, "Insufficient data: verify and map",
                 np.where(t["n"] < N_SPARSE, "Sparse: verify and map",
                          "Ranked, " + t["date_class"].str.lower()))

    # intervals
    g = STORE["agg_lga"]
    q = interval_table(g)
    lo = np.full(len(t), np.nan)
    hi = np.full(len(t), np.nan)
    for (a_, b_), (ql, qh) in q.items():
        m = (t["n"] >= a_) & (t["n"] < b_)
        lo[m] = np.clip(t.loc[m, "share"] + ql, 0, 1)
        hi[m] = np.clip(t.loc[m, "share"] + qh, 0, 1)
    t["share_lo"], t["share_hi"] = lo, hi
    t["F_lo"], t["F_hi"] = t["n"] * t["share_lo"], t["n"] * t["share_hi"]
    for s, F in (("", "F"), ("_lo", "F_lo"), ("_hi", "F_hi")):
        t["R" + s] = K_PEOPLE * t[F] / t["pop25"]
    t["R_2030"] = K_PEOPLE * t["F"] / t["pop30"]
    t["beyond"] = 1 - t["R"].clip(upper=1)
    t["pts_per_1000"] = 1000 * t["n"] / t["pop25"]

    ranked = t[t["n"] >= N_SPARSE].copy()          # only adequately mapped LGAs are ranked
    ranked["rank"] = ranked["R"].rank(method="first").astype(int)
    t = t.merge(ranked[["adm2_pcode", "rank"]], on="adm2_pcode", how="left")
    t.sort_values(["rank", "adm2_name"]).to_csv(REV / "lga_screening.csv", index=False)
    insuff = t[t["n"] == 0].sort_values(["adm1_name", "adm2_name"])
    insuff.to_csv(REV / "lga_insufficient_data.csv", index=False)
    registry = t[t["n"] < N_SPARSE].sort_values(["n", "adm1_name", "adm2_name"])
    registry.to_csv(REV / "lga_registry_improvement_list.csv", index=False)

    # In-sample coverage (residuals and check from the same LGAs) is about 90% by
    # construction, so it is printed for the record only and not quoted in the paper.
    gg = g.copy()
    cover = []
    for (a_, b_), (ql, qh) in q.items():
        m = (gg["n"] >= a_) & (gg["n"] < b_)
        inside = (gg.loc[m, "obs"] >= np.clip(gg.loc[m, "direct"] + ql, 0, 1)) & \
                 (gg.loc[m, "obs"] <= np.clip(gg.loc[m, "direct"] + qh, 0, 1))
        cover.append(inside)
    cover = pd.concat(cover).mean()
    # Held-out coverage: ranges rebuilt without the LGAs being checked.
    state_of = w.groupby("adm2_pcode")["state_k"].first()
    hold = interval_holdout(g, state_of)
    ten = g.index[g["n"] >= N_SPARSE]
    put("NIntHeld", intc(hold["lga"].notna().sum()))
    put("IntCovHeldLGA", pct(hold["lga"].mean(), 0))
    put("IntCovHeldState", pct(hold["state"].mean(), 0))
    put("IntCovHeldLGATen", pct(hold["lga"][ten].mean(), 0))
    put("IntCovHeldStateTen", pct(hold["state"][ten].mean(), 0))
    pd.DataFrame({"n": g["n"], "inside_random_fold": hold["lga"], "inside_state_out": hold["state"]}) \
        .to_csv(REV / "residual_range_holdout.csv")
    say(f"    residual ranges: in-sample coverage {cover:.1%} (by construction, not quoted); "
        f"held-out LGAs {hold['lga'].mean():.1%}, held-out states {hold['state'].mean():.1%}")

    R = ranked.set_index("adm2_pcode")
    put("NScope", intc(len(t)))
    put("NInsufficient", intc((t["n"] == 0).sum()))
    put("NSparse", intc((t["tier"] == "Sparse").sum()))
    put("NAdequate", intc((t["tier"] == "Adequate").sum()))
    put("NRanked", intc(len(R)))
    for c_, nm in (("Recent", "NLgaRecent"), ("Dated", "NLgaDated"), ("Stale", "NLgaStale"),
                   ("Unknown date", "NLgaUnknown")):
        put(nm, intc((t["date_class"] == c_).sum()))
    put("MedR", f3(R["R"].median()))
    put("MedRpct", pct(R["R"].median()))
    put("MedBeyondPct", pct(R["beyond"].median()))
    put("PctBeyondNinety", pct((R["beyond"] > 0.9).mean(), 0))
    put("MedRFuture", f3(R["R_2030"].median()))
    put("MedRChange", pct(((R["R_2030"] - R["R"]) / R["R"]).median()).replace("-", "$-$"))
    put("MedPtsPerK", f2(R["pts_per_1000"].median()))
    put("MedShare", pct(R["share"].median()))
    put("MedIntWidthPct", pct((R["share_hi"] - R["share_lo"]).median(), 0))
    put("PopCorr", f3(np.corrcoef(R["pop25"] - K_PEOPLE * R["F"], R["pop25"])[0, 1]))
    clear = (R.nsmallest(30, "R")["R_hi"] < R["R"].median()).sum()
    put("NBottomClear", str(int(clear)))
    b30 = R.nsmallest(30, "R")
    vc = b30["adm1_name"].value_counts()
    put("TopStates", ", ".join(f"{s} ({n})" for s, n in vc.head(3).items()))
    put("NBottomStale", str(int((b30["date_class"] == "Stale").sum())))
    put("NBottomLate", str(int((b30["med_year"] >= 2018).sum())))

    def row(r, rank=False):
        lab = (f"{int(r.med_year)} ({REF_YEAR - int(r.med_year)})" if pd.notna(r.med_year) else "unknown")
        cells = ([str(int(r.rank))] if rank else []) + [
            tex_escape(r.adm2_name), tex_escape(r.adm1_name), f"{int(r.pop25):,}", str(int(r.n)),
            f"{r.R:.4f}", f"{r.R_lo:.4f} to {r.R_hi:.4f}", lab]
        return " & ".join(cells) + r" \\ \hline"
    put("TabBottomTen", "\n".join(row(r) for r in b30.head(10).reset_index().itertuples()))
    put("TabBottomThirty", "\n".join(row(r, True) for r in b30.reset_index().itertuples()))
    put("TabInsufficient", "\n".join(
        f"{tex_escape(r.adm2_name)} & {tex_escape(r.adm1_name)} & {int(r.pop25):,} & {int(r.n)} & "
        f"{'none' if r.n == 0 else (str(int(r.med_year)) if pd.notna(r.med_year) else 'unknown')} \\\\ \\hline"
        for r in registry.itertuples()) or r"\multicolumn{5}{|c|}{None} \\ \hline")
    put("NRegistry", intc(len(registry)))

    # sensitivity: does each choice change the ranking?
    sens = {}
    base = R["R"]
    for nm, F in (("Alt", "F_alt"), ("Obs", "F_obs"), ("Thr", "F_thr"), ("Ref", "F_ref")):
        alt = K_PEOPLE * R[F] / R["pop25"]
        sens[nm] = (spearman(base, alt)[0], overlap_bottom(base, alt))
    raw = R["n"] / R["pop25"]
    sens["Raw"] = (spearman(base, raw)[0], overlap_bottom(base, raw))
    ko = STORE["agg_lga"]["k_orig"]
    kr = K_PEOPLE * R["n"] * ko.reindex(R.index) / R["pop25"]
    sens["Krig"] = (spearman(base, kr)[0], overlap_bottom(base, kr))
    # sensitivity: unknown statuses counted as non-functional, as in WPDx's cleaned label
    put("RhoUnkSens", "n/a")
    put("OvUnk", "n/a")
    unk = STORE.get("unknown")
    if unk is not None and len(unk):
        both = pd.concat([w, unk], ignore_index=True)
        y_old = np.r_[w["y"].values, np.zeros(len(unk))].astype(int)
        p_lab, _ = cv_predict(both[STORE["feats"]].astype(float), y_old, groups=both["block"].values)
        both["p_lab"] = p_lab
        F_lab = both.groupby("adm2_pcode")["p_lab"].sum().reindex(R.index)
        alt = K_PEOPLE * F_lab / R["pop25"]
        sens["Unk"] = (spearman(base, alt)[0], overlap_bottom(base, alt))
    for nm, (r, ov) in sens.items():
        put(f"Rho{nm}Sens", f3(r))
        put(f"Ov{nm}", str(ov))
    if "Unk" in sens:
        put("OvUnk", str(sens["Unk"][1]))
    put("RefShareChange", pct((R["F_ref"].sum() - R["F"].sum()) / R["F"].sum()).replace("-", "$-$"))
    put("NotInUseShareChange", pct((R["F_alt"].sum() - R["F"].sum()) / R["F"].sum()).replace("-", "$-$"))
    say(f"    {len(R)} LGAs ranked, {int((t['n'] == 0).sum())} insufficient data; "
        f"median R {R['R'].median():.3f}; not-in-use rho {sens['Alt'][0]:.3f}")
    STORE["lga"] = t
    return w


def round_test(w):
    """Validation and LGA ranking using only the dominant survey round (most common report year)."""
    say("STEP 4b dominant survey round only")
    for k in ("NRound", "PctRound", "RoundPctFunc", "RoundPctNotInUse", "AUCRoundBlock", "AUCRoundLoso",
              "BrierRound", "ECERound", "CalSlopeRound", "NRoundRanked", "NRoundCommon", "RhoRound",
              "OvRound", "RhoRoundAlt", "OvRoundAlt"):
        put(k, "n/a")
    try:
        from sklearn.metrics import brier_score_loss
        dom = int(w["report_year"].mode().iloc[0])
        r = (w["report_year"] == dom).values
        wr = w[r].copy()
        X = wr[STORE["feats"]].astype(float)
        y = wr["y"].values
        put("NRound", intc(r.sum()))
        put("PctRound", pct(r.mean()))
        put("RoundPctFunc", pct(y.mean()))
        if (y == 1).any():
            put("RoundPctNotInUse", pct(wr.loc[y == 1, "not_in_use"].mean()))
        p, _ = cv_predict(X, y, groups=wr["block"].values)
        wr["p_round"] = p
        auc_b = safe_auc(y, p)
        put("AUCRoundBlock", f3(auc_b))
        put("BrierRound", f3(brier_score_loss(y, p)))
        put("ECERound", f3(ece(y, p)))
        put("CalSlopeRound", f2(cal_slope(y, p)[0]))
        aucs = []
        for s in sorted(wr["state_k"].dropna().unique()):
            te = (wr["state_k"] == s).values
            if te.sum() < 30 or len(np.unique(y[te])) < 2:
                continue
            m = make_model().fit(X[~te], y[~te])
            aucs.append(safe_auc(y[te], m.predict_proba(X[te])[:, 1]))
        if aucs:
            put("AUCRoundLoso", f3(float(np.nanmean(aucs))))
        say(f"    {dom} round: {r.sum():,} points ({r.mean():.1%}), {y.mean():.1%} functional; "
            f"spatial block AUC {auc_b:.3f}; mean held-out-state AUC "
            f"{np.nanmean(aucs) if aucs else float('nan'):.3f}")

        # LGA ranking from this round's points alone, compared with the main ranking
        t = STORE["lga"].set_index("adm2_pcode")
        main_R = t.loc[t["n"] >= N_SPARSE, "R"]
        a = wr.groupby("adm2_pcode").agg(n_r=("y", "size"), F_r=("p_round", "sum"))
        a = a.join(t[["pop25"]], how="inner")
        a = a[a["n_r"] >= N_SPARSE]
        Rr = K_PEOPLE * a["F_r"] / a["pop25"]
        common = main_R.index.intersection(Rr.index)
        put("NRoundRanked", intc(len(Rr)))
        put("NRoundCommon", intc(len(common)))
        put("RhoRound", f3(spearman(main_R[common], Rr[common])[0]))
        put("OvRound", str(overlap_bottom(main_R[common], Rr[common])))
        out = pd.DataFrame({"R_main": main_R.reindex(a.index), "R_round": Rr, "n_round": a["n_r"]})
        try:   # within the round: "Functional, not in use" read as unavailable
            pa, _ = cv_predict(X, wr["y_alt"].values, groups=wr["block"].values)
            wr["p_round_alt"] = pa
            Fa = wr.groupby("adm2_pcode")["p_round_alt"].sum().reindex(a.index)
            Rra = K_PEOPLE * Fa / a["pop25"]
            put("RhoRoundAlt", f3(spearman(Rr, Rra)[0]))
            put("OvRoundAlt", str(overlap_bottom(Rr, Rra)))
            out["R_round_alt"] = Rra
        except Exception as e:
            say(f"    WARNING: the 'not in use as unavailable' model could not be fitted on the {dom} round ({e})")
        out.to_csv(REV / "lga_ranking_round_only.csv")
        say(f"    {dom}-round ranking: {len(Rr)} LGAs with 10+ points; rho with main {NUM['RhoRound']}; "
            f"bottom-60 overlap {NUM['OvRound']}; not-in-use overlap within round {NUM['OvRoundAlt']}")
    except Exception as e:
        say(f"    WARNING: dominant-round test failed ({e}); its numbers will read n/a")
    return w


# ---------------------------------------------------------------------------
# STEP 5. Relative stress index and MICS context
# ---------------------------------------------------------------------------
def minmax(s):
    return (s - s.min()) / (s.max() - s.min())


def stress_and_mics(w):
    say("STEP 5  stress index and MICS context")
    t = STORE["lga"]
    R = t[t["n"] >= N_SPARSE].copy()
    g = (R["pop30"] - R["pop25"]) / R["pop25"]
    f = 1 - R["share"]
    ell = (1 / R["pts_per_1000"]).clip(upper=(1 / R["pts_per_1000"]).quantile(0.95))
    R["S"] = 100 * (0.35 * minmax(g) + 0.40 * minmax(f) + 0.25 * minmax(ell))
    R["S_eq"] = 100 * (minmax(g) + minmax(f) + minmax(ell)) / 3
    R[["adm2_pcode", "adm2_name", "adm1_name", "S", "S_eq"]].to_csv(REV / "lga_stress.csv", index=False)
    top = R.nlargest(5, "S")
    put("SMean", f"{R['S'].mean():.1f}")
    put("SSD", f"{R['S'].std():.1f}")
    put("SMin", f"{R['S'].min():.1f}")
    put("SMax", f"{R['S'].max():.1f}")
    put("STopFive", ", ".join(f"{tex_escape(a)} ({tex_escape(b)})" for a, b in zip(top["adm2_name"], top["adm1_name"])))
    put("STopOverlap", str(len(set(R.nlargest(20, "S").index) & set(R.nlargest(20, "S_eq").index))))

    if F_MICS.exists():
        m = pd.read_csv(F_MICS)
        m["k"] = m[col(m, "state")].map(norm_state)
        mv = col(m, "mics_basic_access_pct")
        R["k"] = R["adm1_name"].map(norm_state)
        s = R.groupby("k")["S"].mean()
        rain = w.groupby("state_k")["rain_clim"].mean()
        d = m.set_index("k")[[mv]].join(s.rename("S")).join(rain.rename("rain")).dropna()
        rs, ps = spearman(d["S"], d[mv])
        rr, pr = spearman(d["rain"], d[mv])
        put("MicsRhoS", f3(rs).replace("-", "$-$"))
        put("MicsPS", f3(ps))
        put("MicsRhoRain", f3(rr).replace("-", "$-$"))
        put("MicsPRain", f3(pr))
        put("MicsN", str(len(d)))
        d.to_csv(REV / "mics_context.csv")
        STORE["mics"] = (d, mv, rs, ps, rr, pr)
    STORE["stress"] = R
    return w


# ---------------------------------------------------------------------------
# STEP 6. Verification sample for field inspection
# ---------------------------------------------------------------------------
def verification_sample(w):
    say("STEP 6  verification sample")
    t = STORE["lga"]
    R = t[t["n"] >= N_SPARSE]
    priority = set(R.nsmallest(60, "R")["adm2_pcode"]) | set(R[R["date_class"] == "Stale"]["adm2_pcode"])
    frame = w[w["adm2_pcode"].isin(priority)].copy()
    frame["zone"] = np.where(frame["state_k"].isin(NORTH), "North", "South")
    frame["p_band"] = pd.cut(frame["p"], [0, 1 / 3, 2 / 3, 1.0001], labels=["Low", "Middle", "High"],
                             include_lowest=True)
    frame["stratum"] = frame["zone"] + " / " + frame["p_band"].astype(str)
    strata = frame["stratum"].dropna().unique()
    per = int(np.ceil(N_VERIFY / max(len(strata), 1)))
    parts = [g.sample(min(per, len(g)), random_state=SEED) for _, g in frame.groupby("stratum")]
    sample = pd.concat(parts).head(N_VERIFY)
    keep = [c for c in ("row_id", "wpdx_id", "lat_deg", "lon_deg", "adm1_name", "adm2_pcode", "report_date",
                        "status_clean", "p", "stratum") if c in sample.columns]
    sample[keep].rename(columns={"p": "predicted_prob_functional"}).to_csv(REV / "verification_sample.csv", index=False)
    put("NVerify", intc(len(sample)))
    put("NVerifyFrame", intc(len(frame)))
    put("NVerifyStrata", str(len(strata)))
    put("NVerifyLGAs", intc(len(priority)))
    margin = 1.96 * np.sqrt(0.25 / max(len(sample), 1))
    put("VerifyMargin", pct(margin))


# ---------------------------------------------------------------------------
# STEP 7. Figures
# ---------------------------------------------------------------------------
def place_labels(fig, ax, xs, ys, names, fontsize=4.8):
    """Place point labels without overlaps: try nearby positions, keep the first free one."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[xs, ys])
    r = 3.5 * fig.dpi / 72                                     # marker radius in pixels
    taken = [(x - r, y - r, x + r, y + r) for x, y in pts]    # point markers, then placed labels
    cands = [(3, 2, "left", "bottom"), (3, -2, "left", "top"), (-3, 2, "right", "bottom"),
             (-3, -2, "right", "top"), (4, 0, "left", "center"), (-4, 0, "right", "center"),
             (0, 4, "center", "bottom"), (0, -4, "center", "top"),
             (8, 8, "left", "bottom"), (-8, 8, "right", "bottom"), (8, -8, "left", "top"),
             (-8, -8, "right", "top"), (12, 0, "left", "center"), (-12, 0, "right", "center"),
             (0, 12, "center", "bottom"), (0, -12, "center", "top")]

    def overlap(b, i):
        return sum(max(0, min(b[2], t[2]) - max(b[0], t[0])) * max(0, min(b[3], t[3]) - max(b[1], t[1]))
                   for t in taken)

    order = np.argsort([-(np.hypot(*(pts - p_).T) < 25).sum() for p_ in pts])   # crowded points first
    for i in order:
        best = None
        for dx, dy, ha, va in cands:
            far = abs(dx) + abs(dy) > 9                          # far labels get a leader line
            t = ax.annotate(names[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=fontsize, color=MUTED, ha=ha, va=va,
                            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4, shrinkA=0, shrinkB=2.5) if far else None)
            e = t.get_window_extent(renderer=rend)
            pad = 0.5 * fig.dpi / 72                           # small gap between labels
            b = (e.x0 - pad, e.y0, e.x1 + pad, e.y1)
            ov = overlap(b, i)
            ax_b = ax.get_window_extent(renderer=rend)
            if b[0] < ax_b.x0 or b[2] > ax_b.x1 or b[1] < ax_b.y0 or b[3] > ax_b.y1:
                ov += 1e6                                        # keep labels inside the axes
            if best is None or ov < best[0]:
                if best is not None:
                    best[1].remove()
                best = (ov, t, b)
            else:
                t.remove()
            if ov == 0:
                break
        taken.append(best[2])


def figures(w, lgas):
    say("STEP 7  figures")
    t = STORE["lga"]
    import geopandas as gpd  # noqa: F401
    states = lgas.dissolve(by="adm1_name")

    def outline(ax):
        states.boundary.plot(ax=ax, color=INK, linewidth=0.3)

    # fig03 distributions
    fig, axes = plt.subplots(1, 4, figsize=(PAGE_W, 1.7))
    spec = [("age_obs", "Age at report (years)"), ("dist_to_settlement_m", "log$_{10}$(distance + 1 m)"),
            ("rain_clim", "Mean annual rainfall (mm)"), ("years_since_report", f"Years since report (to {REF_YEAR})")]
    for ax, (c, lab) in zip(axes, spec):
        v = w[c].dropna()
        if c == "dist_to_settlement_m":
            v = np.log10(v + 1)
        ax.hist(v, bins=40, color=BLUE, edgecolor="white", linewidth=0.2)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Points")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig03_feature_distributions.png")

    # fig04 by class
    fig, axes = plt.subplots(2, 2, figsize=(5.6, 3.8))
    spec = [("age_obs", "Age at report (years)", False), ("dist_to_settlement_m", "Distance, points outside settlements (log$_{10}$ m)", True),
            ("rain_clim", "Mean annual rainfall (mm)", False), ("years_since_report", "Years since report", False)]
    for ax, (c, lab, lg) in zip(axes.ravel(), spec):
        data = [w.loc[w["y"] == k, c].dropna() for k in (0, 1)]
        if lg:
            data = [np.log10(d[d > 0]) for d in data]
        bp = ax.boxplot(data, showfliers=False, widths=0.55, patch_artist=True, medianprops=dict(color=INK, lw=0.9))
        for patch, c_ in zip(bp["boxes"], (ORANGE, BLUE)):
            patch.set(facecolor=c_, alpha=0.75, edgecolor=MUTED, lw=0.6)
        ax.set_xticks([1, 2], ["Non-functional", "Functional"])
        ax.set_title(lab, fontsize=8)
    fig.tight_layout()
    save(fig, "fig04_features_by_class.png")

    # fig05 correlation
    cols = ["age_obs", "dist_to_settlement_m", "inside_settlement", "rain_clim"] + \
           (["rain_obs"] if w["rain_obs"].notna().any() else []) + ["years_since_report", "y"]
    labs = {"age_obs": "Age at report", "dist_to_settlement_m": "Distance to settlement",
            "inside_settlement": "Inside settlement", "rain_clim": "Mean rainfall",
            "rain_obs": "Rainfall, report year", "years_since_report": "Years since report", "y": "Functional (target)"}
    cm = w[cols].astype(float).corr()
    fig, ax = plt.subplots(figsize=(COL_W, 2.9))
    im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = cm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(cols)), [labs[c] for c in cols], rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), [labs[c] for c in cols])
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Pearson r", fontsize=7)
    save(fig, "fig05_correlation.png")

    # fig09 nominal capacity ratio map
    g = lgas.merge(t[["adm2_pcode", "R", "n"]], on="adm2_pcode", how="left")
    in_scope = g["adm2_pcode"].isin(t["adm2_pcode"])
    fig, ax = plt.subplots(figsize=(COL_W, 2.8))
    g[~in_scope].plot(ax=ax, color=GREY, edgecolor="white", linewidth=0.1)
    have = g[in_scope & (g["n"] >= N_SPARSE)].copy()
    g[in_scope & (g["n"] > 0) & (g["n"] < N_SPARSE)].plot(ax=ax, facecolor="#eeeeee", edgecolor=MUTED, hatch="....", linewidth=0.3)
    have["q"] = pd.qcut(have["R"], 5, labels=False, duplicates="drop")
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.2, 0.95, 5)))
    have.plot(ax=ax, column="q", cmap=cmap, edgecolor="white", linewidth=0.1)
    nd = g[in_scope & (g["n"] == 0)]
    nd.plot(ax=ax, facecolor="white", edgecolor=ORANGE, hatch="/////", linewidth=0.4)
    outline(ax)
    ax.set_axis_off()
    edges = have["R"].quantile([0, .2, .4, .6, .8, 1]).values
    handles = [Patch(color=cmap(i), label=f"{edges[i]:.3f} to {edges[i + 1]:.3f}") for i in range(5)]
    handles += [Patch(facecolor="#eeeeee", edgecolor=MUTED, hatch="....", label=f"1 to {N_SPARSE - 1} points"),
                Patch(facecolor="white", edgecolor=ORANGE, hatch="/////", label="No mapped points"),
                Patch(color=GREY, label="Urban or excluded")]
    ax.legend(handles=handles, title="Nominal capacity ratio $R$", title_fontsize=6.5, frameon=False,
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6)
    save(fig, "fig09_coverage_map.png")

    # fig10 bottom 30 with intervals
    b = t[t["n"] >= N_SPARSE].nsmallest(30, "R").iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.8, 5.4))
    y = np.arange(len(b))
    late = b["med_year"] >= 2018
    colors = [ORANGE if v else BLUE for v in late]
    ax.hlines(y, b["R_lo"], b["R_hi"], color=GREY, lw=2.2)
    ax.scatter(b["R"], y, c=colors, s=16, zorder=3)
    ax.set_yticks(y, [f"{a} ({s}), {int(m)}" if pd.notna(m) else f"{a} ({s})"
                      for a, s, m in zip(b["adm2_name"], b["adm1_name"], b["med_year"])])
    ax.tick_params(axis="y", labelsize=6)
    ax.set_xlabel("Nominal capacity ratio $R$ with empirical residual range")
    ax.legend(handles=[Patch(color=BLUE, label="Median record before 2018"),
                       Patch(color=ORANGE, label="Median record 2018 or later")],
              frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig10_top30_coverage.png")

    # fig11 state AUC
    st = STORE["states"].sort_values("auc_loso")
    yy = np.arange(len(st))
    fig, ax = plt.subplots(figsize=(PAGE_W * 0.85, 4.6))
    ax.hlines(yy, st["auc_loso"], st["auc_within_block"], color=GREY, lw=1)
    ax.scatter(st["auc_within_block"], yy, color=BLUE, s=16, zorder=3, label="Within state (spatial block CV)")
    ax.scatter(st["auc_loso"], yy, color=ORANGE, s=16, zorder=3, label="State held out")
    ax.axvline(st["auc_loso"].mean(), color=ORANGE, lw=0.7, ls=":", label=f"Mean, state held out ({st['auc_loso'].mean():.3f})")
    ax.set_yticks(yy, st["state"].str.title().str.replace("Fct", "FCT"))
    ax.set_xlabel("AUC")
    ax.set_ylim(-0.7, len(st) - 0.3)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig11_state_auc.png")

    # fig12 MICS context
    if "mics" in STORE:
        d, mv, rs, ps, rr, pr = STORE["mics"]
        fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.85, 2.5), sharey=True)
        for ax, c, lab, r, p in ((axes[0], "S", "Mean stress index", rs, ps), (axes[1], "rain", "Mean annual rainfall (mm)", rr, pr)):
            ax.scatter(d[c], d[mv], s=14, color=BLUE, edgecolor="white", lw=0.4)
            ax.set_xlabel(lab)
            ax.set_title(f"Spearman $\\rho$ = {r:.3f}, p = {p:.3f}", fontsize=7.5)
        axes[0].set_ylabel("MICS 2021 basic service (%)")
        fig.tight_layout()                       # fix the layout first, then place labels
        for ax, c in ((axes[0], "S"), (axes[1], "rain")):
            place_labels(fig, ax, d[c].values, d[mv].values,
                         [k_.title().replace("Fct", "FCT") for k_ in d.index])
        save(fig, "fig12_mics_validation.png")

    # fig13 report years
    u = STORE.get("unknown", w.iloc[:0])
    yrs = pd.concat([w["report_year"], u["report_year"]]).dropna().astype(int)
    rng = np.arange(yrs.min(), yrs.max() + 1)
    f1 = w[w["y"] == 1]["report_year"].dropna().astype(int).value_counts().reindex(rng, fill_value=0)
    f0 = w[w["y"] == 0]["report_year"].dropna().astype(int).value_counts().reindex(rng, fill_value=0)
    fu = u["report_year"].dropna().astype(int).value_counts().reindex(rng, fill_value=0)
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.bar(rng, f1.values, color=BLUE, width=0.85, label="Functional")
    ax.bar(rng, f0.values, bottom=f1.values, color=ORANGE, width=0.85, label="Non-functional")
    if fu.sum():
        ax.bar(rng, fu.values, bottom=(f1 + f0).values, color=GREY, width=0.85, label="Status unknown")
    ax.set_xlabel("Year the status was recorded")
    ax.set_ylabel("Points")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig13_report_years.png")

    # fig14 calibration
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.85, 2.6))
    ax = axes[0]
    for p, yv, lab, c in ((w["p"].values, w["y"].values, "Spatial block CV", BLUE),
                          (w["p_temporal"].values, w["y"].values, f"Temporal hold-out (after {NUM['TempCutoff']})", ORANGE)):
        ok = np.isfinite(p)
        bins = np.clip((p[ok] * 10).astype(int), 0, 9)
        mp = [p[ok][bins == b].mean() for b in range(10) if (bins == b).sum() >= 30]
        mo = [yv[ok][bins == b].mean() for b in range(10) if (bins == b).sum() >= 30]
        ax.plot(mp, mo, "-o", color=c, ms=3.5, lw=1.2, label=lab)
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("Predicted probability (decile mean)")
    ax.set_ylabel("Observed share functional")
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax = axes[1]
    gl = STORE["agg_lga"]
    gl = gl[gl["n"] >= 10]
    ax.scatter(gl["direct"], gl["obs"], s=6, color=BLUE, alpha=0.6, edgecolor="none")
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("Predicted share functional (LGA)")
    ax.set_ylabel("Observed share functional (LGA)")
    ax.set_title(f"LGAs with 10 or more points (n = {len(gl)})", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig14_calibration.png")

    # fig15 aggregation test
    agg = STORE["agg"].sort_values("mae_share", ascending=False)
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    short = {"direct": "Direct sum", "k_orig": "Kriging, centroid", "k_all": "Kriging, all tiles",
             "k_pts": "Kriging, at points"}
    ax.barh([short[k] for k in agg["key"]], agg["mae_share"],
            color=[BLUE if k == "direct" else GREY for k in agg["key"]], height=0.6)
    for i, v in enumerate(agg["mae_share"]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=6.5)
    ax.set_xlabel("Mean absolute error, LGA share functional")
    ax.set_xlim(0, agg["mae_share"].max() * 1.25)
    save(fig, "fig15_aggregation_test.png")

    # fig16 record age map: median report year of each LGA's points, shown directly
    g = lgas.merge(t[["adm2_pcode", "med_year", "n"]], on="adm2_pcode", how="left")
    fig, ax = plt.subplots(figsize=(COL_W, 2.8))
    g[~in_scope].plot(ax=ax, color=GREY, edgecolor="white", linewidth=0.1)
    yb = [(-np.inf, 2014.5, "Before 2015 (over 10 years)"), (2014.5, 2015.5, "2015 (10 years)"),
          (2015.5, 2016.5, "2016 (9 years)"), (2016.5, 2017.5, "2017 (8 years)"),
          (2017.5, 2019.5, "2018 to 2019 (6 to 7 years)"), (2019.5, np.inf, "2020 or later (5 years or less)")]
    shades = plt.get_cmap("Blues")(np.linspace(0.95, 0.25, len(yb)))
    cols_dc = {}
    for (lo_, hi_, lab_), c_ in zip(yb, shades):
        sub = g[in_scope & (g["n"] > 0) & (g["med_year"] > lo_) & (g["med_year"] <= hi_)]
        if len(sub):
            sub.plot(ax=ax, color=c_, edgecolor="white", linewidth=0.1)
            cols_dc[lab_] = c_
    g[in_scope & (g["n"] == 0)].plot(ax=ax, facecolor="white", edgecolor=ORANGE, hatch="/////", linewidth=0.4)
    g[in_scope & (g["n"] > 0) & (g["n"] < N_SPARSE)].plot(ax=ax, facecolor="none", edgecolor=INK, hatch="....", linewidth=0.3)
    outline(ax)
    ax.set_axis_off()
    hs = [Patch(color=c_, label=lab_) for lab_, c_ in cols_dc.items()] + \
         [Patch(facecolor="white", edgecolor=INK, hatch="....", label=f"1 to {N_SPARSE - 1} points (overlay)"),
          Patch(facecolor="white", edgecolor=ORANGE, hatch="/////", label="No mapped points"),
          Patch(color=GREY, label="Urban or excluded")]
    ax.legend(handles=hs, title=f"Median record year (age in {REF_YEAR})", title_fontsize=6.5,
              frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6)
    save(fig, "fig16_data_quality_map.png")


# ---------------------------------------------------------------------------
# STEP 8. Write numbers and fill main.tex
# ---------------------------------------------------------------------------
START, END = "% >>> GENERATED NUMBERS START", "% <<< GENERATED NUMBERS END"


def write_numbers(fill_tex=None):
    say("STEP 8  writing numbers")
    lines = [START, "% Written by run_analysis.py. Do not edit by hand; rerun the script."]
    for k in sorted(NUM):
        v = NUM[k]
        if isinstance(v, float) and not np.isfinite(v):
            v = "n/a"
        lines.append(f"\\renewcommand{{\\{k}}}{{{v}}}")
    lines.append(END)
    block = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paper_numbers.tex").write_text(block + "\n")
    say(f"    {len(NUM)} values written to {OUT / 'paper_numbers.tex'}")
    if fill_tex:
        tex = Path(fill_tex)
        s_ = tex.read_text()
        if START in s_ and END in s_:
            tex.with_name(tex.stem + "_before_fill.tex").write_text(s_)
            a_, b_ = s_.index(START), s_.index(END) + len(END)
            tex.write_text(s_[:a_] + block + s_[b_:])
            say(f"    {tex} filled (backup saved next to it)")
        else:
            say(f"    {tex} has no GENERATED NUMBERS markers; nothing written into it")
    missing = [k for k in EXPECTED if k not in NUM]
    if missing:
        say(f"    WARNING: no value for {missing}")


EXPECTED = []   # filled from main.tex placeholders at run time


# ---------------------------------------------------------------------------
def download_chirps(years):
    CHIRPS_DIR.mkdir(parents=True, exist_ok=True)
    for y in years:
        dest = CHIRPS_DIR / f"chirps-v2.0.{y}.tif"
        if dest.exists():
            say(f"  {y}: already there")
            continue
        url = CHIRPS_URL.format(y=y)
        say(f"  {y}: downloading {url}")
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            say(f"  {y}: failed ({e}). Download it in the browser and save it as {dest}")


def main():
    ap = argparse.ArgumentParser(description="AIPITA Water: full analysis")
    ap.add_argument("--list-years", action="store_true", help="print the report years in the data and stop")
    ap.add_argument("--download-chirps", action="store_true", help="download annual CHIRPS for the report years")
    ap.add_argument("--fill-tex", metavar="PATH", help="LaTeX file to fill between the GENERATED NUMBERS markers")
    args = ap.parse_args()
    REV.mkdir(parents=True, exist_ok=True)

    w = load_points()
    yrs = to_dt(w["report_date"]).dt.year
    yrs = sorted(int(y) for y in yrs.dropna().unique() if 1990 <= y <= REF_YEAR + 1)
    if args.list_years or args.download_chirps:
        say(f"Report years in the data: {yrs[0]} to {yrs[-1]} ({len(yrs)} years)")
        if args.download_chirps:
            download_chirps(range(max(yrs[0], 1981), min(yrs[-1], REF_YEAR) + 1))
        return

    tex = Path(args.fill_tex) if args.fill_tex else None
    if tex and tex.exists():
        EXPECTED.extend(sorted(set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{\\ph\{", tex.read_text()))))

    import geopandas as gpd
    lgas = gpd.read_file(need(F_BOUND)).to_crs(4326)
    lgas = lgas.rename(columns={col(lgas, "adm2_pcode"): "adm2_pcode", col(lgas, "adm2_name"): "adm2_name",
                                col(lgas, "adm1_name"): "adm1_name"})
    gap = pd.read_csv(need(F_GAP))
    scope = set(gap[col(gap, "adm2_pcode")])

    w = build_features(w)
    unk = w[~w["status_known"]].copy()          # status never observed: predict, do not train
    w = w[w["status_known"]].copy()
    w = run_models(w)
    STORE["unknown"] = predict_unknown(w, unk)
    w = aggregation_test(w, lgas, scope)
    w = lga_table(w, lgas)
    w = round_test(w)
    w = stress_and_mics(w)
    verification_sample(pd.concat([w, STORE["unknown"]], ignore_index=True))
    figures(w, lgas)
    keep = [c for c in ("row_id", "wpdx_id", "lat_deg", "lon_deg", "adm1_name", "adm2_pcode", "status_clean",
                        "report_date", "report_year", "age_obs", "rain_clim", "rain_obs", "y", "p", "p_alt",
                        "p_ref", "p_temporal", "status_id", "source", "status_known") if c in w.columns]
    pd.concat([w, STORE["unknown"]], ignore_index=True)[keep].to_csv(REV / "points.csv", index=False)
    write_numbers(args.fill_tex)
    say(f"Done. Outputs in {OUT}")


if __name__ == "__main__":
    main()
