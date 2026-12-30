"""Walk-forward tuning and extra match-model improvements."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import (  # noqa: E402
    LAG3_FEATURE_COLUMNS,
    UPDATED_FEATURE_COLUMNS,
    build_feature_table,
    build_independent_match_table,
    load_historical_matches,
    outcomes_from_expected_goals,
    predict_odds_result,
)

HIST = ROOT / "data" / "historical"
OUT = ROOT / "data" / "models"
TRAIN_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"
FEATURE_COLUMNS = list(
    dict.fromkeys(
        UPDATED_FEATURE_COLUMNS
        + LAG3_FEATURE_COLUMNS
        + ["odds_home_prob", "odds_draw_prob", "odds_away_prob"]
    )
)


def load_merged() -> pd.DataFrame:
    matches = load_historical_matches(HIST)
    records = build_independent_match_table(matches)
    previous = build_feature_table(matches)
    extra = [column for column in UPDATED_FEATURE_COLUMNS if column not in records.columns]
    return records.merge(
        previous[["season", "date", "home_team", "away_team"] + extra],
        on=["season", "date", "home_team", "away_team"],
        how="left",
    )


def train_models(frame: pd.DataFrame, max_depth: int, learning_rate: float, max_iter: int) -> dict:
    features = frame[FEATURE_COLUMNS]
    home = HistGradientBoostingRegressor(
        max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=42
    )
    away = HistGradientBoostingRegressor(
        max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=42
    )
    result = HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter, random_state=42
    )
    home.fit(features, frame["home_goals"])
    away.fit(features, frame["away_goals"])
    result.fit(features, frame["result"])
    return {"home": home, "away": away, "result": result}


def predict_probs(models: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    features = frame[FEATURE_COLUMNS]
    class_order = list(models["result"].classes_)
    raw = models["result"].predict_proba(features)
    probs = np.zeros((len(frame), 3))
    for index, label in enumerate(["H", "D", "A"]):
        probs[:, index] = raw[:, class_order.index(label)]
    pred_home = models["home"].predict(features)
    pred_away = models["away"].predict(features)
    return {
        "home": pred_home,
        "away": pred_away,
        "probs": probs,
        "result": np.array(["H", "D", "A"])[probs.argmax(axis=1)],
        "result_from_goals": outcomes_from_expected_goals(pred_home, pred_away)["result"],
    }


def apply_draw_rule(probs: np.ndarray, draw_threshold: float, draw_margin: float) -> np.ndarray:
    labels = []
    for home, draw, away in probs:
        if draw >= draw_threshold and draw + draw_margin >= max(home, away):
            labels.append("D")
        elif home >= away:
            labels.append("H")
        else:
            labels.append("A")
    return np.array(labels)


def walk_forward_score(train_frame: pd.DataFrame, params: dict, draw_threshold: float, draw_margin: float) -> float:
    scores = []
    seasons = TRAIN_SEASONS
    for index in range(2, len(seasons)):
        fit_seasons = seasons[:index]
        val_season = seasons[index]
        fit = train_frame[train_frame["season"].isin(fit_seasons)]
        val = train_frame[train_frame["season"] == val_season]
        models = train_models(fit, **params)
        pred = predict_probs(models, val)
        labels = apply_draw_rule(pred["probs"], draw_threshold, draw_margin)
        scores.append(accuracy_score(val["result"], labels))
    return float(np.mean(scores))


def random_kfold_score(train_frame: pd.DataFrame, params: dict) -> float:
    splitter = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    features = train_frame[FEATURE_COLUMNS]
    target = train_frame["result"]
    for train_idx, val_idx in splitter.split(train_frame):
        model = HistGradientBoostingClassifier(
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            random_state=42,
        )
        model.fit(features.iloc[train_idx], target.iloc[train_idx])
        pred = model.predict(features.iloc[val_idx])
        scores.append(accuracy_score(target.iloc[val_idx], pred))
    return float(np.mean(scores))


def odds_draw_rule_score(frame: pd.DataFrame, draw_threshold: float, draw_margin: float) -> float:
    probs = frame[["odds_home_prob", "odds_draw_prob", "odds_away_prob"]].to_numpy()
    labels = apply_draw_rule(probs, draw_threshold, draw_margin)
    return float(accuracy_score(frame["result"], labels))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    merged = load_merged()
    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)

    param_grid = [
        {"max_depth": 3, "learning_rate": 0.05, "max_iter": 250},
        {"max_depth": 4, "learning_rate": 0.05, "max_iter": 300},
        {"max_depth": 5, "learning_rate": 0.04, "max_iter": 350},
        {"max_depth": 3, "learning_rate": 0.08, "max_iter": 200},
    ]
    draw_grid = [
        (1.1, 0.0),
        (0.30, 0.02),
        (0.28, 0.04),
        (0.27, 0.05),
        (0.26, 0.06),
        (0.25, 0.08),
    ]

    print("Comparing random k-fold with walk-forward CV on training seasons only...")
    default_params = {"max_depth": 4, "learning_rate": 0.05, "max_iter": 300}
    random_cv = random_kfold_score(train, default_params)
    walk_cv = walk_forward_score(train, default_params, 1.1, 0.0)
    print("Random 5-fold CV accuracy:", round(random_cv, 4))
    print("Walk-forward CV accuracy:", round(walk_cv, 4))

    best = {"score": -1.0}
    trials = []
    for params in param_grid:
        for draw_threshold, draw_margin in draw_grid:
            score = walk_forward_score(train, params, draw_threshold, draw_margin)
            trial = {
                **params,
                "draw_threshold": draw_threshold,
                "draw_margin": draw_margin,
                "walk_forward_accuracy": score,
            }
            trials.append(trial)
            print("trial", trial)
            if score > best["score"]:
                best = {"score": score, **trial}

    odds_best = {"score": -1.0}
    for draw_threshold, draw_margin in draw_grid:
        scores = []
        for season in TRAIN_SEASONS[2:]:
            fold = train[train["season"] == season]
            scores.append(odds_draw_rule_score(fold, draw_threshold, draw_margin))
        score = float(np.mean(scores))
        if score > odds_best["score"]:
            odds_best = {
                "score": score,
                "draw_threshold": draw_threshold,
                "draw_margin": draw_margin,
            }

    final_models = train_models(
        train,
        max_depth=int(best["max_depth"]),
        learning_rate=float(best["learning_rate"]),
        max_iter=int(best["max_iter"]),
    )
    test_pred = predict_probs(final_models, test)
    tuned_labels = apply_draw_rule(test_pred["probs"], best["draw_threshold"], best["draw_margin"])
    odds_probs = test[["odds_home_prob", "odds_draw_prob", "odds_away_prob"]].to_numpy()
    odds_tuned = apply_draw_rule(odds_probs, odds_best["draw_threshold"], odds_best["draw_margin"])
    odds_plain = predict_odds_result(test)["result"]

    report = {
        "cv_comparison": {
            "random_5fold_accuracy": random_cv,
            "walk_forward_accuracy": walk_cv,
            "note": "Random k-fold mixes future and past matches, so it can look better than a real future-season test.",
        },
        "best_walk_forward_model": best,
        "best_odds_draw_rule": odds_best,
        "trials": trials,
        "test_2526": {
            "tuned_boosting_argmax": float(accuracy_score(test["result"], test_pred["result"])),
            "tuned_boosting_draw_rule": float(accuracy_score(test["result"], tuned_labels)),
            "tuned_boosting_from_goals": float(accuracy_score(test["result"], test_pred["result_from_goals"])),
            "odds_favourite": float(accuracy_score(test["result"], odds_plain)),
            "odds_draw_rule": float(accuracy_score(test["result"], odds_tuned)),
            "always_home": float((test["result"] == "H").mean()),
            "tuned_pred_mix": pd.Series(tuned_labels).value_counts(normalize=True).to_dict(),
            "odds_draw_pred_mix": pd.Series(odds_tuned).value_counts(normalize=True).to_dict(),
        },
    }
    (OUT / "improved_match_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["cv_comparison"], indent=2))
    print(json.dumps(report["best_walk_forward_model"], indent=2))
    print(json.dumps(report["best_odds_draw_rule"], indent=2))
    print(json.dumps(report["test_2526"], indent=2))


if __name__ == "__main__":
    main()
