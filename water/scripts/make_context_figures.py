"""
make_context_figures.py
The three paper figures that run_analysis.py does not draw:
  fig01_workflow.png     study workflow (no data needed)
  fig06_management.png   water points by management type, with the share recorded as functional
  fig08_scope_map.png    rural and peri-urban LGAs in scope, urban LGAs and Bakassi excluded

Inputs (see data/README.md)
  data/processed/wpdx_with_predictions.csv          (fig06)
  data/processed/lga_full_scoped.csv                (fig08)
  data/raw/boundaries/nga_admin_boundaries.geojson  (fig08)

Output:  outputs/figures/
Run:     python scripts/make_context_figures.py               (all three)
         python scripts/make_context_figures.py --only fig01  (one figure)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "outputs" / "figures"

def first_existing(*paths):
    """Current file name first; the older name from the exploratory notebooks still works."""
    for p in paths:
        if p.exists():
            return p
    return paths[0]

F_WPDX = first_existing(PROC / "wpdx_points.csv", PROC / "wpdx_with_predictions.csv")
F_SCOPE = first_existing(PROC / "lga_settlement_class.csv", PROC / "lga_full_scoped.csv")
F_BOUND = RAW / "boundaries" / "nga_admin_boundaries.geojson"

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#c9c9c9", "#222222", "#666666"
COL_W = 3.3
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def need(path):
    if not path.exists():
        sys.exit(f"Missing file: {path}  (see data/README.md)")
    return path


def col(df, *cands):
    for c in cands:
        if c in df.columns:
            return c
    sys.exit(f"None of {cands} found. Columns available:\n{list(df.columns)}")


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name)
    plt.close(fig)
    print(f"  saved {FIGS / name}")


def fig01():
    fig, ax = plt.subplots(figsize=(COL_W, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.set_axis_off()

    def box(x, y, w, h, t, fc="#eaf2fb", ec=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.9, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7))

    box(0.1, 11.3, 3.0, 1.4, "WPDx-Plus points\nand report dates")
    box(3.5, 11.3, 3.0, 1.4, "GRID3, CHIRPS\nannual, OCHA")
    box(6.9, 11.3, 3.0, 1.4, "WorldPop R2025A\n2025 and 2030")
    box(0.6, 9.2, 5.4, 1.3, "Quality control, spatial join,\nfeatures aligned to report date")
    box(0.6, 7.1, 5.4, 1.3, "XGBoost: spatial block, state and\n2015-round validation, calibration")
    box(0.6, 5.0, 5.4, 1.3, "Expected functional points\nper LGA (sum of probabilities)")
    box(6.6, 7.1, 3.3, 1.3, "LGA population\n(zonal sums)")
    box(1.5, 2.9, 7.0, 1.3, "Rural scope, record-count threshold, record age,\nnominal capacity, residual ranges")
    box(0.1, 0.6, 3.1, 1.4, "Ranked for\ninspection", fc="#fdeee6", ec=ORANGE)
    box(3.45, 0.6, 3.1, 1.4, "Registry\nimprovement list", fc="#fdeee6", ec=ORANGE)
    box(6.8, 0.6, 3.1, 1.4, "Field verification\nsample", fc="#fdeee6", ec=ORANGE)
    arrow(1.6, 11.3, 2.6, 10.5); arrow(5.0, 11.3, 4.2, 10.5); arrow(8.4, 11.3, 8.25, 8.4)
    arrow(3.3, 9.2, 3.3, 8.4); arrow(3.3, 7.1, 3.3, 6.3); arrow(3.3, 5.0, 4.2, 4.2)
    arrow(8.25, 7.1, 6.8, 4.2); arrow(4.0, 2.9, 1.65, 2.0); arrow(5.0, 2.9, 5.0, 2.0); arrow(6.0, 2.9, 8.35, 2.0)
    save(fig, "fig01_workflow.png")


def fig06():
    w = pd.read_csv(need(F_WPDX), low_memory=False)
    m = col(w, "management_clean", "management")
    y = col(w, "is_functional")
    t = w.groupby(m)[y].agg(["size", "mean"]).sort_values("size")
    fig, ax = plt.subplots(figsize=(4.6, 0.32 * len(t) + 0.7))
    ax.barh(t.index.astype(str), t["size"], color=BLUE, height=0.65)
    for i, (n, r) in enumerate(zip(t["size"], t["mean"])):
        ax.text(n, i, f" {n:,} ({r:.0%} functional)", va="center", fontsize=6.5, color=INK)
    ax.set_xlim(0, t["size"].max() * 1.45)
    ax.set_xlabel("Number of water points")
    save(fig, "fig06_management.png")


def fig08():
    import geopandas as gpd
    lgas = gpd.read_file(need(F_BOUND)).to_crs(4326)
    sc = pd.read_csv(need(F_SCOPE))
    key = col(sc, "adm2_pcode")
    cls = col(sc, "settlement_class", "scope_class")
    g = lgas.merge(sc[[key, cls]], on=key, how="left")
    lab = g[cls].astype(str).str.lower()
    is_urban = lab.str.contains("urban") & ~lab.str.contains("rural|peri")
    is_bakassi = g[col(g, "adm2_name")].str.lower().eq("bakassi")
    fig, ax = plt.subplots(figsize=(COL_W, 2.8))
    g[~is_urban & ~is_bakassi].plot(ax=ax, color="#9cc3ee", edgecolor="white", linewidth=0.1)
    g[is_urban].plot(ax=ax, color=ORANGE, edgecolor="white", linewidth=0.1)
    g[is_bakassi].plot(ax=ax, color=GREY, edgecolor="white", linewidth=0.1)
    lgas.dissolve(by=col(lgas, "adm1_name")).boundary.plot(ax=ax, color=INK, linewidth=0.35)
    ax.set_axis_off()
    ax.legend(handles=[Patch(color="#9cc3ee", label=f"Rural and peri-urban (n={int((~is_urban & ~is_bakassi).sum())})"),
                       Patch(color=ORANGE, label=f"Urban, excluded (n={int(is_urban.sum())})"),
                       Patch(color=GREY, label="Bakassi, excluded")],
              frameon=False, loc="lower right", fontsize=6)
    save(fig, "fig08_scope_map.png")


FIGURES = {"fig01": fig01, "fig06": fig06, "fig08": fig08}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AIPITA Water: workflow, management and scope figures")
    ap.add_argument("--only", nargs="*", choices=sorted(FIGURES), help="draw only these figures")
    args = ap.parse_args()
    for name in args.only or FIGURES:
        FIGURES[name]()
