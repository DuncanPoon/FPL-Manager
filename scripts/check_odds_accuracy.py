import numpy as np
import pandas as pd
from pathlib import Path


def acc_from_odds(df, home_col, draw_col, away_col):
    sub = df.dropna(subset=[home_col, draw_col, away_col]).copy()
    implied_home = 1 / sub[home_col]
    implied_draw = 1 / sub[draw_col]
    implied_away = 1 / sub[away_col]
    total = implied_home + implied_draw + implied_away
    probs = np.vstack([implied_home / total, implied_draw / total, implied_away / total]).T
    labels = np.array(["H", "D", "A"])
    pred = labels[probs.argmax(axis=1)]
    acc = float((pred == sub["FTR"].to_numpy()).mean())
    mix = pd.Series(pred).value_counts(normalize=True).round(3).to_dict()
    return len(sub), acc, mix


def main() -> None:
    folder = Path("data/historical")
    for season in ["1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]:
        frame = pd.read_csv(folder / f"E0_{season}.csv")
        frame = frame.dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
        cols = ("AvgH", "AvgD", "AvgA") if "AvgH" in frame.columns else ("B365H", "B365D", "B365A")
        n, acc, mix = acc_from_odds(frame, *cols)
        print(season, cols[0], n, round(acc, 3), mix)


if __name__ == "__main__":
    main()
