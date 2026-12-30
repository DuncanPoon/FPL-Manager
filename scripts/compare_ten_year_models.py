"""Compare regression and other models trained on 10 seasons, tested on last season."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import outcomes_from_expected_goals, predict_odds_result
from scripts.improve_match_models import FEATURE_COLUMNS, load_merged

OUT = ROOT / "data" / "models"
TRAIN_SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"


def evaluate(frame: pd.DataFrame, pred_home, pred_away, pred_result) -> dict:
    outcomes = outcomes_from_expected_goals(np.asarray(pred_home), np.asarray(pred_away))
    return {
        "result_accuracy": float(accuracy_score(frame["result"], pred_result)),
        "result_from_goals": float(accuracy_score(frame["result"], outcomes["result"])),
        "home_goals_mae": float(mean_absolute_error(frame["home_goals"], pred_home)),
        "away_goals_mae": float(mean_absolute_error(frame["away_goals"], pred_away)),
        "exact_score_accuracy": float(
            np.mean((outcomes["score_home"] == frame["home_goals"].to_numpy()) & (outcomes["score_away"] == frame["away_goals"].to_numpy()))
        ),
        "matches": int(len(frame)),
    }


def scaled_pipeline(model):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def tree_pipeline(model):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def fit_goal_and_result(train, test, goal_factory, result_model):
    home = goal_factory()
    away = goal_factory()
    home.fit(train[FEATURE_COLUMNS], train["home_goals"])
    away.fit(train[FEATURE_COLUMNS], train["away_goals"])
    result_model.fit(train[FEATURE_COLUMNS], train["result"])
    pred_home = np.clip(home.predict(test[FEATURE_COLUMNS]), 0.05, None)
    pred_away = np.clip(away.predict(test[FEATURE_COLUMNS]), 0.05, None)
    pred_result = result_model.predict(test[FEATURE_COLUMNS])
    return evaluate(test, pred_home, pred_away, pred_result)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    merged = load_merged()
    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)

    results = {}

    results["linear_regression"] = fit_goal_and_result(
        train,
        test,
        lambda: scaled_pipeline(LinearRegression()),
        scaled_pipeline(LogisticRegression(max_iter=800, random_state=42)),
    )
    results["ridge_regression"] = fit_goal_and_result(
        train,
        test,
        lambda: scaled_pipeline(Ridge(alpha=1.0)),
        scaled_pipeline(LogisticRegression(max_iter=800, random_state=42)),
    )
    results["poisson_regression"] = fit_goal_and_result(
        train,
        test,
        lambda: scaled_pipeline(PoissonRegressor(alpha=0.1, max_iter=400)),
        scaled_pipeline(LogisticRegression(max_iter=800, random_state=42)),
    )
    results["random_forest"] = fit_goal_and_result(
        train,
        test,
        lambda: tree_pipeline(RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)),
        tree_pipeline(RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)),
    )
    results["gradient_boosting"] = fit_goal_and_result(
        train,
        test,
        lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, random_state=42),
        HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, random_state=42),
    )
    results["knn"] = fit_goal_and_result(
        train,
        test,
        lambda: scaled_pipeline(LinearRegression()),
        scaled_pipeline(KNeighborsClassifier(n_neighbors=25)),
    )
    results["svm"] = fit_goal_and_result(
        train,
        test,
        lambda: scaled_pipeline(Ridge(alpha=1.0)),
        scaled_pipeline(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
    )

    odds = predict_odds_result(test)
    results["odds_favourite"] = evaluate(test, odds["home"], odds["away"], odds["result"])
    results["always_home"] = evaluate(
        test,
        np.full(len(test), train["home_goals"].mean()),
        np.full(len(test), train["away_goals"].mean()),
        np.array(["H"] * len(test)),
    )

    report = {
        "train_seasons": TRAIN_SEASONS,
        "test_season": TEST_SEASON,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "cross_validation": False,
        "features": FEATURE_COLUMNS,
        "test": results,
    }
    (OUT / "ten_year_model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = []
    for name, metrics in results.items():
        rows.append(
            {
                "model": name,
                "result_accuracy": round(metrics["result_accuracy"], 3),
                "result_from_goals": round(metrics["result_from_goals"], 3),
                "home_mae": round(metrics["home_goals_mae"], 3),
                "away_mae": round(metrics["away_goals_mae"], 3),
                "exact": round(metrics["exact_score_accuracy"], 3),
            }
        )
    print(pd.DataFrame(rows).sort_values(["result_accuracy", "result_from_goals"], ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
