"""
03_mics_table.py
Stage 1, step 3: writes the MICS 2021 state table used for the state-level context figure.

Values: share of household members using a basic drinking water service, by state,
typed from the Nigeria 2021 MICS-NICS survey findings report (National Bureau of
Statistics and UNICEF, 2022). Check them against the report table before reuse.

Output:  data/raw/mics/mics_wash_state_access.csv
Run (from the water/ folder):  python scripts/prep/03_mics_table.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "mics" / "mics_wash_state_access.csv"

MICS_2021_BASIC_WATER = {
    "Abia": 81.6, "Adamawa": 56.6, "Akwa Ibom": 72.8, "Anambra": 90.9, "Bauchi": 55.3,
    "Bayelsa": 54.2, "Benue": 51.8, "Borno": 69.2, "Cross River": 51.7, "Delta": 79.1,
    "Ebonyi": 85.7, "Edo": 93.5, "Ekiti": 82.7, "Enugu": 86.5, "Gombe": 51.0,
    "Imo": 90.8, "Jigawa": 74.6, "Kaduna": 66.0, "Kano": 66.2, "Katsina": 66.9,
    "Kebbi": 59.0, "Kogi": 71.4, "Kwara": 81.4, "Lagos": 97.9, "Nasarawa": 55.7,
    "Niger": 68.5, "Ogun": 74.8, "Ondo": 79.7, "Osun": 91.9, "Oyo": 81.9,
    "Plateau": 50.3, "Rivers": 85.5, "Sokoto": 36.1, "Taraba": 29.1, "Yobe": 66.1,
    "Zamfara": 65.0, "Federal Capital Territory": 92.9,
}

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"state": list(MICS_2021_BASIC_WATER),
                  "mics_basic_access_pct": list(MICS_2021_BASIC_WATER.values())}).to_csv(OUT, index=False)
    print(f"Saved {OUT} ({len(MICS_2021_BASIC_WATER)} states)")
