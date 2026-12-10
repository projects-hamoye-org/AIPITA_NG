"""
label_audit.py
Diagnostic check of the WPDx status labels against the registry's own fields.
It supports Section "Status Labels and the 2015 Survey Round" of the paper and
is not needed to reproduce the numbers (run_analysis.py does that).

It reports:
  1. Which status fields the raw WPDx file holds and how they map onto each other
     (WPDx's cleaned label against its status_id field: water present Yes/No/Unknown).
  2. Whether "Functional, not in use" is tied to one survey round, contributor or date.
  3. Which contributors and dates the post-2015 records come from, and their labels.
  4. Whether report dates are visit dates or a few batch dates.

Input:   data/raw/wpdx/<WPDx-Plus Nigeria CSV> (found automatically), or a path given as argument
Run:     python scripts/label_audit.py [path/to/wpdx.csv]      (from the water/ folder)
Output:  outputs/label_audit/label_audit_*.csv and label_audit_report.txt
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "label_audit"
LINES = []


def say(x=""):
    print(x, flush=True)
    LINES.append(str(x))


def find_raw():
    for p in sorted(RAW.rglob("*.csv"), key=lambda q: ("wpdx" not in q.name.lower(), q.name)):
        try:
            head = pd.read_csv(p, nrows=0)
        except Exception:
            continue
        cols = {c.lstrip("#").lower() for c in head.columns}
        if {"report_date", "lat_deg", "lon_deg"} <= cols:
            return p
    return None


def load(path):
    first = pd.read_csv(path, nrows=1, low_memory=False)
    hxl = first.astype(str).iloc[0].str.startswith("#").mean() > 0.5      # second row of HXL tags
    d = pd.read_csv(path, skiprows=[1] if hxl else None, low_memory=False)
    d.columns = [c.lstrip("#").strip().lower() for c in d.columns]
    for c in ("clean_country_name", "country_name"):
        if c in d.columns:
            d = d[d[c].astype(str).str.lower().str.contains("nigeria")]
            break
    return d


def pick(d, *names):
    return [c for c in names if c in d.columns]


def show(title, df, name, max_rows=40):
    say(f"\n== {title}")
    say(df.head(max_rows).to_string())
    if len(df) > max_rows:
        say(f"... ({len(df)} rows; full table in label_audit_{name}.csv)")
    df.to_csv(OUT / f"label_audit_{name}.csv")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_raw()
    if path is None or not Path(path).exists():
        sys.exit("No raw WPDx CSV found. Put the original WPDx-Plus Nigeria CSV under ../data/raw "
                 "or pass its path: python label_audit.py path/to/file.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(path)
    say(f"File: {path}\nNigerian rows: {len(d):,}\n")

    status_cols = [c for c in d.columns if "status" in c or c in ("functional", "is_functional", "in_use")]
    source_cols = pick(d, "source", "data_source", "data_lnk", "orig_lnk", "subjective_quality",
                       "is_urban", "activity_id", "installer", "management", "pay", "photo_lnk")
    date_cols = [c for c in d.columns if "date" in c or "timestamp" in c or c.endswith("_year")]
    say("== 1. Fields found")
    say(f"Status-like fields: {status_cols}")
    say(f"Source fields:      {source_cols}")
    say(f"Date fields:        {date_cols}")
    if "status_clean" not in d.columns:
        sys.exit("status_clean is not in this file, so the cleaned label cannot be audited.")

    d["report_dt"] = pd.to_datetime(d["report_date"], errors="coerce")
    d["report_year"] = d["report_dt"].dt.year
    sc = d["status_clean"].fillna("(blank)")
    niu = sc.str.lower().str.contains("not in use")

    show("2. Cleaned status label (status_clean)", sc.value_counts(dropna=False).to_frame("points"), "status_clean")

    # 3. mapping: original contributor text -> WPDx cleaned label -> water-present field
    for c in ("status", "status_id", "is_functional", "functional", "in_use"):
        if c in d.columns and c != "status_clean":
            tab = pd.crosstab(d[c].fillna("(blank)").astype(str).str.slice(0, 60), sc)
            show(f"3. {c} (rows) against status_clean (columns): how WPDx mapped the label", tab, f"map_{c}")
    if "status" not in d.columns:
        say("\nNOTE: no original 'status' text column in this file. Download the full WPDx-Plus export "
            "(it includes the contributor's raw status text) to see where 'not in use' comes from.")

    # 4. labels by report year
    show("4. Report year (rows) against status_clean (columns)", pd.crosstab(d["report_year"], sc, margins=True), "by_year")

    # 5. 'not in use': which years, sources, management types
    say(f"\n== 5. 'Functional, not in use': {int(niu.sum()):,} points")
    say(niu.groupby(d["report_year"]).sum().astype(int).to_frame("not_in_use_points").to_string())
    for c in source_cols:
        tab = pd.crosstab(d[c].fillna("(blank)").astype(str).str.slice(0, 70), niu.map({True: "not in use", False: "other"}))
        tab = tab.sort_values("not in use" if "not in use" in tab.columns else tab.columns[0], ascending=False)
        show(f"5. {c} against the 'not in use' label (top rows)", tab, f"notinuse_by_{c}", 25)

    # 6. post-2015 records: where do they come from, what labels do they carry?
    late = d["report_year"] > 2015
    say(f"\n== 6. Records after 2015: {int(late.sum()):,}")
    say(sc[late].value_counts().to_string())
    for c in source_cols:
        tab = pd.crosstab(d[c].fillna("(blank)").astype(str).str.slice(0, 70), late.map({True: "after 2015", False: "2015 or before"}))
        show(f"6. {c} for records before and after 2015 (top rows)", tab.sort_values(tab.columns[0], ascending=False), f"late_by_{c}", 25)
    if "wpdx_id" in d.columns:
        dup = d["wpdx_id"].duplicated(keep=False)
        say(f"\nPoints appearing more than once (same wpdx_id): {int(dup.sum()):,}")
        if dup.any():
            say("If later records are re-visits of earlier points, compare their earlier and later labels:")
            rep = d[dup].sort_values("report_dt").groupby("wpdx_id")["status_clean"].agg(["first", "last"])
            show("6b. First and last label of re-visited points", pd.crosstab(rep["first"], rep["last"]), "revisits")

    # 7. are report dates batch stamps?
    say("\n== 7. Report dates")
    top = d["report_date"].astype(str).value_counts().head(15)
    say(f"Distinct report dates: {d['report_date'].nunique():,}. Most common:")
    say(top.to_string())
    say(f"Share of all records on the single most common date: {top.iloc[0] / len(d):.1%}")
    for c in date_cols:
        if c not in ("report_date", "report_dt") and d[c].notna().any():
            yrs = pd.to_datetime(d[c], errors="coerce").dt.year if "year" not in c else pd.to_numeric(d[c], errors="coerce")
            show(f"7. {c} (rows, year) against report year (columns)",
                 pd.crosstab(yrs, d["report_year"]).tail(20), f"dates_{c}", 20)

    say("\n== How to read this")
    say("- Section 3: if the original 'status' text says something like 'functional' or 'yes' for points\n"
        "  WPDx labels 'Functional, not in use', the label is a mapping artefact, and they can be read as functional.\n"
        "  If the original text itself says 'not in use' / 'not used' / 'abandoned', the label is genuine.")
    say("- Sections 5 and 6: if 'not in use' and the post-2015 records each come from one source or one\n"
        "  batch date, the patterns are features of those programmes, not of water point condition.")
    say("- Section 6b: if re-visited points go from 'Functional, not in use' to 'Non-Functional', later\n"
        "  rounds may have re-surveyed only failed points.")
    (OUT / "label_audit_report.txt").write_text("\n".join(LINES))
    say(f"\nSaved: {OUT / 'label_audit_report.txt'}")


if __name__ == "__main__":
    main()
