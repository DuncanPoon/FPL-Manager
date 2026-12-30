"""Try recency weights, odds blends, and closing-odds accuracy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import LAG3_FEATURE_COLUMNS, UPDATED_FEATURE_COLUMNS, _implied_probs
from scripts.improve_match_models import FEATURE_COLUMNS, load_merged, predict_probs, train_models

TRAIN_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"


def closing_odds_accuracy(season: str) -> tuple[int, float]:
    path = ROOT / "data" / "historical" / f"E0_{season}.csv"
    frame = pd.read_csv(path).dropna(subset=["HomeTeam", "AwayTeam", "FTR"])
    cols = ("AvgCH", "AvgCD", "AvgCA") if "AvgCH" in frame.columns else ("B365CH", "B365CD", "B365CA")
    if not set(cols).issubset(frame.columns):
        return 0, float("nan")
    sub = frame.dropna(subset=list(cols))
    preds = []
    for _, row in sub.iterrows():
        probs = _implied_probs(row[cols[0]], row[cols[1]], row[cols[2]])
        preds.append(["H", "D", "A"][int(np.argmax(probs))])
    return len(sub), float((np.array(preds) == sub["FTR"].to_numpy()).mean())


def recency_weights(frame: pd.DataFrame) -> np.ndarray:
    order = {season: index for index, season in enumerate(TRAIN_SEASONS)}
    return frame["season"].map(lambda season: 1.0 + 0.25 * order[season]).to_numpy()


def main() -> None:
    merged = load_merged()
    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)

    models = train_models(train, max_depth=3, learning_rate=0.05, max_iter=250)
    pred = predict_probs(models, test)
    print("tuned boosting", round(accuracy_score(test["result"], pred["result"]), 4))

    weighted = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, random_state=42)
    weighted.fit(train[FEATURE_COLUMNS], train["result"], sample_weight=recency_weights(train))
    print("recency weighted", round(accuracy_score(test["result"], weighted.predict(test[FEATURE_COLUMNS])), 4))

    odds = test[["odds_home_prob", "odds_draw_prob", "odds_away_prob"]].to_numpy()
    best = (-1.0, 0.0)
    # Choose blend weight on walk-forward seasons, not on the test season.
    for weight in np.linspace(0, 1, 11):
        scores = []
        for index in range(2, len(TRAIN_SEASONS)):
            fit = train[train["season"].isin(TRAIN_SEASONS[:index])]
            val = train[train["season"] == TRAIN_SEASONS[index]]
            fold_models = train_models(fit, max_depth=3, learning_rate=0.05, max_iter=250)
            fold_pred = predict_probs(fold_models, val)
            fold_odds = val[["odds_home_prob", "odds_draw_prob", "odds_away_prob"]].to_numpy()
            blended = weight * fold_odds + (1 - weight) * fold_pred["probs"]
            labels = np.array(["H", "D", "A"])[blended.argmax(axis=1)]
            scores.append(accuracy_score(val["result"], labels))
        score = float(np.mean(scores))
        print("blend weight", round(float(weight), 2), "walk-forward", round(score, 4))
        if score > best[0]:
            best = (score, float(weight))

    blended = best[1] * odds + (1 - best[1]) * pred["probs"]
    labels = np.array(["H", "D", "A"])[blended.argmax(axis=1)]
    print("best blend weight", best[1], "test", round(accuracy_score(test["result"], labels), 4))

    for season in ["2324", "2425", "2526", "2627"]:
        n, acc = closing_odds_accuracy(season)
        print("closing odds", season, n, None if np.isnan(acc) else round(acc, 4))


if __name__ == "__main__":
    main()
