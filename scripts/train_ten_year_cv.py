"""Train on the 10 seasons before last season, tune with walk-forward CV, test on last season."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import load_historical_matches, predict_odds_result
from scripts.improve_match_models import (
    FEATURE_COLUMNS,
    apply_draw_rule,
    load_merged,
    predict_probs,
    train_models,
)

OUT = ROOT / "data" / "models"
TRAIN_SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"
PARAM_GRID = [
    {"max_depth": 3, "learning_rate": 0.05, "max_iter": 250},
    {"max_depth": 4, "learning_rate": 0.05, "max_iter": 300},
    {"max_depth": 3, "learning_rate": 0.08, "max_iter": 200},
]


def walk_forward_folds(seasons: list[str], min_train: int = 4) -> list[tuple[list[str], str]]:
    folds = []
    for index in range(min_train, len(seasons)):
        folds.append((seasons[:index], seasons[index]))
    return folds


def score_params(train_frame: pd.DataFrame, params: dict) -> dict:
    fold_scores = []
    for fit_seasons, val_season in walk_forward_folds(TRAIN_SEASONS):
        fit = train_frame[train_frame["season"].isin(fit_seasons)]
        val = train_frame[train_frame["season"] == val_season]
        models = train_models(fit, **params)
        pred = predict_probs(models, val)
        fold_scores.append(
            {
                "val_season": val_season,
                "matches": int(len(val)),
                "accuracy": float(accuracy_score(val["result"], pred["result"])),
                "from_goals": float(accuracy_score(val["result"], pred["result_from_goals"])),
            }
        )
    return {
        **params,
        "folds": fold_scores,
        "mean_accuracy": float(np.mean([fold["accuracy"] for fold in fold_scores])),
        "mean_from_goals": float(np.mean([fold["from_goals"] for fold in fold_scores])),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    merged = load_merged()
    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)

    print("Train seasons:", TRAIN_SEASONS)
    print("Train matches:", len(train))
    print("Test season:", TEST_SEASON, "matches:", len(test))
    print("Walk-forward folds:")
    for fit_seasons, val_season in walk_forward_folds(TRAIN_SEASONS):
        print(" ", fit_seasons[0], "to", fit_seasons[-1], "->", val_season)

    trials = []
    best = None
    for params in PARAM_GRID:
        trial = score_params(train, params)
        trials.append(trial)
        print("trial", {key: trial[key] for key in ["max_depth", "learning_rate", "max_iter", "mean_accuracy", "mean_from_goals"]})
        if best is None or trial["mean_accuracy"] > best["mean_accuracy"]:
            best = trial

    final_models = train_models(
        train,
        max_depth=int(best["max_depth"]),
        learning_rate=float(best["learning_rate"]),
        max_iter=int(best["max_iter"]),
    )
    test_pred = predict_probs(final_models, test)
    odds_pred = predict_odds_result(test)["result"]

    report = {
        "train_seasons": TRAIN_SEASONS,
        "test_season": TEST_SEASON,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "cv_method": "walk_forward_by_season",
        "leakage_controls": [
            "Last season is unused during training and cross-validation.",
            "Each CV fold trains only on earlier seasons and scores the next season.",
            "Match features use only information available before kickoff.",
            "Gameweek 1-3 last-3 lag variables remain NA.",
        ],
        "best_params": {
            "max_depth": best["max_depth"],
            "learning_rate": best["learning_rate"],
            "max_iter": best["max_iter"],
            "mean_cv_accuracy": best["mean_accuracy"],
            "mean_cv_from_goals": best["mean_from_goals"],
        },
        "cv_trials": [
            {
                "max_depth": trial["max_depth"],
                "learning_rate": trial["learning_rate"],
                "max_iter": trial["max_iter"],
                "mean_accuracy": trial["mean_accuracy"],
                "mean_from_goals": trial["mean_from_goals"],
                "folds": trial["folds"],
            }
            for trial in trials
        ],
        "test_2526": {
            "model_argmax": float(accuracy_score(test["result"], test_pred["result"])),
            "model_from_goals": float(accuracy_score(test["result"], test_pred["result_from_goals"])),
            "odds_favourite": float(accuracy_score(test["result"], odds_pred)),
            "always_home": float((test["result"] == "H").mean()),
            "pred_mix": pd.Series(test_pred["result"]).value_counts(normalize=True).to_dict(),
        },
    }
    (OUT / "ten_year_cv_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["best_params"], indent=2))
    print(json.dumps(report["test_2526"], indent=2))


if __name__ == "__main__":
    main()
