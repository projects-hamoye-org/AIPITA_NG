"""
check_reproduction.py
Compares the numbers from your run (outputs/paper_numbers.tex) with the numbers
in the published paper (expected/paper_numbers_published.tex) and lists every
difference.

Run:     python scripts/check_reproduction.py            (from the water/ folder)
         python scripts/check_reproduction.py --tol 0.002 (allow small numeric drift)
Exit code 0 if everything matches within the tolerance, 1 otherwise.

Small differences in the third decimal place can come from different package
versions (XGBoost, scikit-learn, NumPy) or CPU thread scheduling. Differences in
counts (points, LGAs, overlaps) point to different input data.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINE = ROOT / "outputs" / "paper_numbers.tex"
REF = ROOT / "expected" / "paper_numbers_published.tex"


def macros(path):
    """Read \\renewcommand{\\Name}{value} entries; values may span lines and hold braces."""
    s = path.read_text()
    out, i = {}, 0
    pat = re.compile(r"\\renewcommand\{\\([A-Za-z]+)\}\{")
    while True:
        m = pat.search(s, i)
        if not m:
            return out
        j, depth = m.end(), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        out[m.group(1)] = s[m.end():j - 1].strip()
        i = j


def as_number(v):
    v = v.replace("$-$", "-").replace(",", "").strip()
    try:
        return float(v)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Compare a run with the published numbers")
    ap.add_argument("--tol", type=float, default=0.0, help="largest numeric difference to accept")
    args = ap.parse_args()
    for p in (MINE, REF):
        if not p.exists():
            sys.exit(f"Missing {p}. Run scripts/run_analysis.py first.")
    a, b = macros(MINE), macros(REF)
    same, diffs = 0, []
    for k in sorted(b):
        if k not in a:
            diffs.append((k, b[k], "(missing)"))
            continue
        x, y = as_number(a[k]), as_number(b[k])
        if a[k] == b[k] or (x is not None and y is not None and abs(x - y) <= args.tol):
            same += 1
        else:
            diffs.append((k, b[k], a[k]))
    print(f"{same} of {len(b)} published values reproduced"
          + (f" (tolerance {args.tol})" if args.tol else " exactly"))
    for k, ref, mine in diffs:
        if "\n" in ref or "\n" in mine:          # tables: show the first differing row
            r, m = ref.splitlines(), mine.splitlines()
            row = next((i for i in range(max(len(r), len(m)))
                        if i >= len(r) or i >= len(m) or r[i] != m[i]), None)
            print(f"  {k}: table differs from row {row + 1 if row is not None else '?'}")
            if row is not None:
                print(f"      published: {r[row] if row < len(r) else '(none)'}")
                print(f"      this run:  {m[row] if row < len(m) else '(none)'}")
        else:
            print(f"  {k}: published {ref}, this run {mine}")
    extra = sorted(set(a) - set(b))
    if extra:
        print(f"({len(extra)} values in this run are not quoted in the paper and were not compared)")
    sys.exit(0 if not diffs else 1)


if __name__ == "__main__":
    main()
