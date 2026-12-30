"""Train match-level models that treat every game as one independent record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import (  # noqa: E402
    INDEPENDENT_MATCH_FEATURES,
    LAG3_FEATURE_COLUMNS,
    LAG3_MATCH_COLUMNS,
    ODDS_FEATURE_COLUMNS,
    UPDATED_FEATURE_COLUMNS,
    build_feature_table,
    build_independent_match_table,
    evaluate_predictions,
    load_historical_matches,
    outcomes_from_expected_goals,
    predict_boosting,
    predict_odds_result,
)

HIST = ROOT / "data" / "historical"
OUT = ROOT / "data" / "models"
TRAIN_SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"
WEIGHT_SEASON = "2425"


def class_mix(labels: np.ndarray) -> dict[str, float]:
    series = pd.Series(labels).value_counts(normalize=True)
    return {label: float(series.get(label, 0.0)) for label in ["H", "D", "A"]}


def majority_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    majority = train["result"].mode().iloc[0]
    metrics = evaluate_predictions(
        test["home_goals"].to_numpy(),
        test["away_goals"].to_numpy(),
        test["result"].to_numpy(),
        np.full(len(test), train["home_goals"].mean()),
        np.full(len(test), train["away_goals"].mean()),
        np.array([majority] * len(test)),
    )
    metrics["majority_result"] = majority
    return metrics


def pack(frame: pd.DataFrame, pred: dict[str, np.ndarray], result_key: str = "result") -> dict:
    metrics = evaluate_predictions(
        frame["home_goals"].to_numpy(),
        frame["away_goals"].to_numpy(),
        frame["result"].to_numpy(),
        pred["home"],
        pred["away"],
        pred[result_key],
    )
    metrics["predicted_result_mix"] = class_mix(np.asarray(pred[result_key]))
    return metrics


def train_with_columns(train: pd.DataFrame, columns: list[str]) -> dict:
    x_train = train[columns]
    home_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
    away_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
    result_model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
    home_model.fit(x_train, train["home_goals"])
    away_model.fit(x_train, train["away_goals"])
    result_model.fit(x_train, train["result"])
    return {"home": home_model, "away": away_model, "result": result_model, "columns": columns}


def evaluate_model(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> dict:
    models = train_with_columns(train, columns)
    pred = predict_boosting(models, test)
    from_goals = outcomes_from_expected_goals(pred["home"], pred["away"])
    return {
        "models": models,
        "pred": pred,
        "result_classifier": pack(test, pred, "result"),
        "result_from_goals": pack(
            test,
            {"home": pred["home"], "away": pred["away"], "result_from_goals": from_goals["result"]},
            "result_from_goals",
        ),
    }


def blend_with_odds(frame: pd.DataFrame, model_probs: np.ndarray, odds_weight: float) -> np.ndarray:
    odds_probs = frame[["odds_home_prob", "odds_draw_prob", "odds_away_prob"]].to_numpy(dtype=float)
    blended = odds_weight * odds_probs + (1.0 - odds_weight) * model_probs
    labels = np.array(["H", "D", "A"])
    return labels[blended.argmax(axis=1)]


def choose_odds_weight(frame: pd.DataFrame, model_probs: np.ndarray) -> float:
    best_weight = 0.0
    best_acc = -1.0
    y = frame["result"].to_numpy()
    for weight in np.linspace(0.0, 1.0, 11):
        pred = blend_with_odds(frame, model_probs, float(weight))
        acc = float(accuracy_score(y, pred))
        if acc > best_acc:
            best_acc = acc
            best_weight = float(weight)
    return best_weight


def predict_two_regime(early_models: dict, late_models: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    early = frame["gameweek"] <= 3
    pred_home = np.zeros(len(frame))
    pred_away = np.zeros(len(frame))
    pred_result = np.empty(len(frame), dtype=object)
    probs = np.zeros((len(frame), 3))
    if early.any():
        early_pred = predict_boosting(early_models, frame.loc[early])
        pred_home[early.to_numpy()] = early_pred["home"]
        pred_away[early.to_numpy()] = early_pred["away"]
        pred_result[early.to_numpy()] = early_pred["result"]
        probs[early.to_numpy()] = early_pred["probs"]
    if (~early).any():
        late_pred = predict_boosting(late_models, frame.loc[~early])
        pred_home[(~early).to_numpy()] = late_pred["home"]
        pred_away[(~early).to_numpy()] = late_pred["away"]
        pred_result[(~early).to_numpy()] = late_pred["result"]
        probs[(~early).to_numpy()] = late_pred["probs"]
    from_goals = outcomes_from_expected_goals(pred_home, pred_away)
    return {
        "home": pred_home,
        "away": pred_away,
        "result": pred_result,
        "probs": probs,
        "result_from_goals": from_goals["result"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    matches = load_historical_matches(HIST)
    records = build_independent_match_table(matches)
    previous = build_feature_table(matches)
    extra_columns = [
        column
        for column in UPDATED_FEATURE_COLUMNS
        if column not in records.columns
    ]
    merged = records.merge(
        previous[["season", "date", "home_team", "away_team"] + extra_columns],
        on=["season", "date", "home_team", "away_team"],
        how="left",
    )

    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)
    weight_frame = merged[merged["season"] == WEIGHT_SEASON].reset_index(drop=True)

    early_train = train[train["gameweek"] <= 3].reset_index(drop=True)
    late_train = train[train["gameweek"] > 3].reset_index(drop=True)
    combined_features = list(dict.fromkeys(UPDATED_FEATURE_COLUMNS + LAG3_FEATURE_COLUMNS))
    combined_odds_features = list(dict.fromkeys(combined_features + ["odds_home_prob", "odds_draw_prob", "odds_away_prob"]))
    early_features = list(dict.fromkeys(UPDATED_FEATURE_COLUMNS + ["odds_home_prob", "odds_draw_prob", "odds_away_prob"]))

    gw_check = test[test["gameweek"] <= 3][LAG3_MATCH_COLUMNS]
    print("GW1-3 lag NA share:", float(gw_check.isna().mean().mean()))
    print("GW4+ lag NA share:", float(test[test["gameweek"] > 3][LAG3_MATCH_COLUMNS].isna().mean().mean()))
    print(
        test.loc[test["gameweek"] <= 3, ["gameweek", "home_team", "away_team", "home_pts_lag1", "home_gf_lag1", "home_ga_lag1"]]
        .head(6)
        .to_string(index=False)
    )
    print(
        test.loc[test["gameweek"] == 4, ["gameweek", "home_team", "away_team", "home_pts_lag1", "home_pts_lag2", "home_pts_lag3"]]
        .head(4)
        .to_string(index=False)
    )

    lag_only = evaluate_model(train, test, INDEPENDENT_MATCH_FEATURES)
    previous_plus_lags = evaluate_model(train, test, combined_features)
    previous_plus_lags_odds = evaluate_model(train, test, combined_odds_features)
    odds_boost = evaluate_model(train, test, ODDS_FEATURE_COLUMNS)
    odds_only = predict_odds_result(test)

    early_models = train_with_columns(early_train, early_features)
    late_models = train_with_columns(late_train, combined_odds_features)
    two_regime_pred = predict_two_regime(early_models, late_models, test)

    weight_models = train_with_columns(
        train[train["season"] != WEIGHT_SEASON].reset_index(drop=True),
        combined_odds_features,
    )
    weight_pred = predict_boosting(weight_models, weight_frame)
    odds_weight = choose_odds_weight(weight_frame, weight_pred["probs"])
    blended_result = blend_with_odds(test, previous_plus_lags_odds["pred"]["probs"], odds_weight)

    report = {
        "method": "independent_match_records_gw_na",
        "train_seasons": TRAIN_SEASONS,
        "test_season": TEST_SEASON,
        "gw1_3_lag_na_share": float(gw_check.isna().mean().mean()),
        "odds_blend_weight": odds_weight,
        "baseline_test": majority_baseline(train, test),
        "test": {
            "lag_only_result_from_goals": lag_only["result_from_goals"],
            "previous_plus_lags_result_from_goals": previous_plus_lags["result_from_goals"],
            "previous_plus_lags_odds_result_from_goals": previous_plus_lags_odds["result_from_goals"],
            "previous_plus_lags_odds_classifier": previous_plus_lags_odds["result_classifier"],
            "odds_boosting_result_from_goals": odds_boost["result_from_goals"],
            "odds_favourite": pack(
                test,
                {"home": odds_only["home"], "away": odds_only["away"], "result": odds_only["result"]},
            ),
            "two_regime_result_from_goals": pack(test, two_regime_pred, "result_from_goals"),
            "two_regime_classifier": pack(test, two_regime_pred, "result"),
            "odds_blend_classifier": pack(
                test,
                {
                    "home": previous_plus_lags_odds["pred"]["home"],
                    "away": previous_plus_lags_odds["pred"]["away"],
                    "result": blended_result,
                },
            ),
        },
    }

    (OUT / "independent_match_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    merged.to_csv(OUT / "independent_match_features.csv", index=False)
    joblib.dump(previous_plus_lags_odds["models"], OUT / "independent_match_boosting.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
