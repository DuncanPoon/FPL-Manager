from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "historical"

for path in sorted(HIST.glob("E0_*.csv")):
    df = pd.read_csv(path)
    teams = sorted(set(df["HomeTeam"]).union(df["AwayTeam"]))
    print(path.name, "matches", len(df), "teams", len(teams))
    print(" ", teams)
