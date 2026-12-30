"""Train and evaluate season-by-season match prediction models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import (  # noqa: E402
    FEATURE_COLUMNS,
    ODDS_FEATURE_COLUMNS,
    UPDATED_FEATURE_COLUMNS,
    apply_dixon_coles,
    build_feature_table,
    evaluate_predictions,
    fit_dixon_coles_rho,
    fit_ensemble_weights,
    load_historical_matches,
    predict_boosting,
    predict_ensemble,
    predict_logistic_result,
    predict_odds_result,
    predict_poisson_walkforward,
    predict_rnn,
    train_boosting_models,
    train_logistic_result,
    train_rnn,
)

HIST = ROOT / "data" / "historical"
OUT = ROOT / "data" / "models"
# Last completed season is 2025/26. Train on the six seasons before it.
TRAIN_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425"]
VAL_SEASON = "2526"
WEIGHT_SEASON = "2425"


def majority_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    majority = train["result"].mode().iloc[0]
    pred_result = np.array([majority] * len(test))
    pred_home = np.full(len(test), train["home_goals"].mean())
    pred_away = np.full(len(test), train["away_goals"].mean())
    metrics = evaluate_predictions(
        test["home_goals"].to_numpy(),
        test["away_goals"].to_numpy(),
        test["result"].to_numpy(),
        pred_home,
        pred_away,
        pred_result,
    )
    metrics["majority_result"] = majority
    return metrics


def class_mix(labels: np.ndarray) -> dict[str, float]:
    series = pd.Series(labels).value_counts(normalize=True)
    return {label: float(series.get(label, 0.0)) for label in ["H", "D", "A"]}


def evaluate_poisson(frame: pd.DataFrame, poisson: pd.DataFrame) -> dict:
    merged = frame.merge(
        poisson,
        on=["season", "date", "home_team", "away_team"],
        how="left",
        suffixes=("", "_poisson"),
    )
    metrics = evaluate_predictions(
        merged["home_goals"].to_numpy(),
        merged["away_goals"].to_numpy(),
        merged["result"].to_numpy(),
        merged["pred_home"].to_numpy(),
        merged["pred_away"].to_numpy(),
        merged["pred_result"].to_numpy(),
    )
    metrics["predicted_result_mix"] = class_mix(merged["pred_result"].to_numpy())
    return metrics


def pack_metrics(frame: pd.DataFrame, pred_home, pred_away, pred_result) -> dict:
    metrics = evaluate_predictions(
        frame["home_goals"].to_numpy(),
        frame["away_goals"].to_numpy(),
        frame["result"].to_numpy(),
        pred_home,
        pred_away,
        pred_result,
    )
    metrics["predicted_result_mix"] = class_mix(np.asarray(pred_result))
    return metrics


def evaluate_split(
    name: str,
    frame: pd.DataFrame,
    original_boosting,
    boosting,
    odds_boosting,
    logistic,
    rnn,
    poisson: pd.DataFrame,
    dixon: pd.DataFrame,
    ensemble_weights: dict[str, float],
) -> dict:
    original = predict_boosting(original_boosting, frame)
    boost = predict_boosting(boosting, frame)
    odds_boost = predict_boosting(odds_boosting, frame)
    rnn_pred = predict_rnn(rnn, frame)
    logistic_result = predict_logistic_result(logistic, frame)
    odds = predict_odds_result(frame)
    ensemble = predict_ensemble(frame, boosting, rnn, dixon, ensemble_weights)
    return {
        "split": name,
        "actual_result_mix": class_mix(frame["result"].to_numpy()),
        "poisson": evaluate_poisson(frame, poisson),
        "dixon_coles": evaluate_poisson(frame, dixon),
        "original_boosting_result_from_goals": pack_metrics(
            frame, original["home"], original["away"], original["result_from_goals"]
        ),
        "updated_boosting_result_model": pack_metrics(frame, boost["home"], boost["away"], boost["result"]),
        "updated_boosting_result_from_goals": pack_metrics(
            frame, boost["home"], boost["away"], boost["result_from_goals"]
        ),
        "logistic_result_model": pack_metrics(frame, boost["home"], boost["away"], logistic_result),
        "rnn_result_model": pack_metrics(frame, rnn_pred["home"], rnn_pred["away"], rnn_pred["result"]),
        "odds_result_model": pack_metrics(frame, odds["home"], odds["away"], odds["result"]),
        "odds_boosting_result_model": pack_metrics(
            frame, odds_boost["home"], odds_boost["away"], odds_boost["result"]
        ),
        "odds_boosting_result_from_goals": pack_metrics(
            frame, odds_boost["home"], odds_boost["away"], odds_boost["result_from_goals"]
        ),
        "ensemble_result_model": pack_metrics(frame, ensemble["home"], ensemble["away"], ensemble["result"]),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    matches = load_historical_matches(HIST)
    features = build_feature_table(matches)
    poisson = predict_poisson_walkforward(matches)
    rho = fit_dixon_coles_rho(poisson, TRAIN_SEASONS)
    dixon = apply_dixon_coles(poisson, rho)

    train = features[features["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val = features[features["season"] == VAL_SEASON].reset_index(drop=True)
    weight_frame = features[features["season"] == WEIGHT_SEASON].reset_index(drop=True)
    rnn_monitor = train[train["season"] == WEIGHT_SEASON].reset_index(drop=True)

    print("Train/val matches:", len(train), len(val))
    print("Train seasons:", TRAIN_SEASONS)
    print("Validation season:", VAL_SEASON)
    print("Dixon-Coles rho:", rho)

    original_boosting = train_boosting_models(train, FEATURE_COLUMNS)
    boosting = train_boosting_models(train, UPDATED_FEATURE_COLUMNS)
    odds_boosting = train_boosting_models(train, ODDS_FEATURE_COLUMNS)
    logistic = train_logistic_result(train)
    print("Training RNN...")
    rnn = train_rnn(train, rnn_monitor)
    ensemble_weights = fit_ensemble_weights(weight_frame, boosting, rnn, dixon)
    print("Ensemble weights:", ensemble_weights)

    report = {
        "original_features": FEATURE_COLUMNS,
        "updated_features": UPDATED_FEATURE_COLUMNS,
        "odds_features": ODDS_FEATURE_COLUMNS,
        "train_seasons": TRAIN_SEASONS,
        "val_season": VAL_SEASON,
        "dixon_coles_rho": rho,
        "ensemble_weights": ensemble_weights,
        "baseline_val": majority_baseline(train, val),
        "val": evaluate_split(
            "val_2526",
            val,
            original_boosting,
            boosting,
            odds_boosting,
            logistic,
            rnn,
            poisson,
            dixon,
            ensemble_weights,
        ),
    }

    (OUT / "match_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    features.drop(columns=["home_seq", "away_seq"]).to_csv(OUT / "match_features.csv", index=False)
    poisson.to_csv(OUT / "match_poisson_predictions.csv", index=False)
    dixon.to_csv(OUT / "match_dixon_coles_predictions.csv", index=False)
    joblib.dump(original_boosting, OUT / "match_boosting_original.joblib")
    joblib.dump(boosting, OUT / "match_boosting.joblib")
    joblib.dump(odds_boosting, OUT / "match_odds_boosting.joblib")
    joblib.dump(logistic, OUT / "match_logistic.joblib")
    joblib.dump(rnn["scaler"], OUT / "match_rnn_scaler.joblib")
    joblib.dump(ensemble_weights, OUT / "match_ensemble_weights.joblib")
    rnn["model"].save(OUT / "match_rnn.keras")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
