"""Train 3-class match models on 10 completed seasons and score 2026/27 so far."""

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
TRAIN_SEASONS = ["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526"]
TEST_SEASON = "2627"


def feature_catalogue() -> pd.DataFrame:
    rows = []

    def add(name: str, group: str, meaning: str) -> None:
        rows.append({"variable": name, "group": group, "meaning": meaning})

    add("home_big6", "Team identity", "1 if the home team is Arsenal, Chelsea, Liverpool, Man City, Man United, or Tottenham")
    add("away_big6", "Team identity", "1 if the away team is in the Big 6")
    add("home_promoted", "Team identity", "1 if the home team was promoted into the Premier League this season")
    add("away_promoted", "Team identity", "1 if the away team was promoted this season")
    for code in range(1, 21):
        add(f"home_code_{code}", "Team identity", f"1 if the home team's season code is {code}; codes 1-20 are alphabetical within the season")
        add(f"away_code_{code}", "Team identity", f"1 if the away team's season code is {code}")

    add("home_played", "Season to date", "Home matches already played this season before kickoff")
    add("away_played", "Season to date", "Away matches already played this season before kickoff")
    add("home_ppg", "Season to date", "Home team points per game this season before kickoff")
    add("away_ppg", "Season to date", "Away team points per game this season before kickoff")
    add("home_gf", "Season to date", "Home team goals scored per game this season before kickoff")
    add("away_gf", "Season to date", "Away team goals scored per game this season before kickoff")
    add("home_ga", "Season to date", "Home team goals conceded per game this season before kickoff")
    add("away_ga", "Season to date", "Away team goals conceded per game this season before kickoff")

    add("home_form_pts", "Recent form", "Home team average points over the last up to 5 matches")
    add("away_form_pts", "Recent form", "Away team average points over the last up to 5 matches")
    add("home_form_gf", "Recent form", "Home team average goals scored over the last up to 5 matches")
    add("away_form_gf", "Recent form", "Away team average goals scored over the last up to 5 matches")
    add("home_form_ga", "Recent form", "Home team average goals conceded over the last up to 5 matches")
    add("away_form_ga", "Recent form", "Away team average goals conceded over the last up to 5 matches")
    add("home_form_sot", "Recent form", "Home team average shots on target over the last up to 5 matches")
    add("away_form_sot", "Recent form", "Away team average shots on target over the last up to 5 matches")

    add("home_prev_ppg", "Previous season", "Home team points per game in the previous Premier League season")
    add("away_prev_ppg", "Previous season", "Away team points per game in the previous Premier League season")
    add("home_prev_gf", "Previous season", "Home team goals scored per game in the previous season")
    add("away_prev_gf", "Previous season", "Away team goals scored per game in the previous season")
    add("home_prev_ga", "Previous season", "Home team goals conceded per game in the previous season")
    add("away_prev_ga", "Previous season", "Away team goals conceded per game in the previous season")

    add("home_elo", "Strength ratings", "Home team Elo rating before kickoff")
    add("away_elo", "Strength ratings", "Away team Elo rating before kickoff")
    add("elo_diff", "Strength ratings", "Home Elo minus away Elo")
    add("elo_home_win_prob", "Strength ratings", "Elo-implied home win probability")
    add("home_sot", "Shots", "Home team shots on target per game this season before kickoff")
    add("away_sot", "Shots", "Away team shots on target per game this season before kickoff")
    add("home_shots", "Shots", "Home team shots per game this season before kickoff")
    add("away_shots", "Shots", "Away team shots per game this season before kickoff")

    for side, label in (("home", "Home"), ("away", "Away")):
        add(f"{side}_rest_days", "Rest and ranking", f"{label} team days since previous match; gaps over 120 days are capped at 80")
        add(f"{side}_rank_now", "Rest and ranking", f"{label} team league rank before kickoff")
        add(f"{side}_opp_rank_now", "Rest and ranking", f"Opponent league rank before kickoff, from the {label.lower()} team's view")
        for lag in (1, 2, 3):
            add(f"{side}_pts_lag{lag}", "Last 3 matches", f"{label} team points from {lag} match(es) ago; NA in gameweeks 1-3")
            add(f"{side}_gf_lag{lag}", "Last 3 matches", f"{label} team goals scored {lag} match(es) ago; NA in gameweeks 1-3")
            add(f"{side}_ga_lag{lag}", "Last 3 matches", f"{label} team goals conceded {lag} match(es) ago; NA in gameweeks 1-3")
            add(f"{side}_opp_rank_lag{lag}", "Last 3 matches", f"Opponent rank for the {label.lower()} team {lag} match(es) ago; NA in gameweeks 1-3")

    add("odds_home_prob", "Pre-match odds", "Implied home-win probability from average pre-match odds")
    add("odds_draw_prob", "Pre-match odds", "Implied draw probability from average pre-match odds")
    add("odds_away_prob", "Pre-match odds", "Implied away-win probability from average pre-match odds")

    catalogue = pd.DataFrame(rows)
    missing = [column for column in FEATURE_COLUMNS if column not in set(catalogue["variable"])]
    extra = [column for column in catalogue["variable"] if column not in FEATURE_COLUMNS]
    if missing or extra:
        raise ValueError(f"Feature catalogue mismatch. missing={missing} extra={extra}")
    return catalogue.set_index("variable").loc[FEATURE_COLUMNS].reset_index()


def evaluate(frame: pd.DataFrame, pred_home, pred_away, pred_result) -> dict:
    outcomes = outcomes_from_expected_goals(np.asarray(pred_home), np.asarray(pred_away))
    return {
        "result_accuracy": float(accuracy_score(frame["result"], pred_result)),
        "result_from_goals": float(accuracy_score(frame["result"], outcomes["result"])),
        "home_goals_mae": float(mean_absolute_error(frame["home_goals"], pred_home)),
        "away_goals_mae": float(mean_absolute_error(frame["away_goals"], pred_away)),
        "exact_score_accuracy": float(
            np.mean(
                (outcomes["score_home"] == frame["home_goals"].to_numpy())
                & (outcomes["score_away"] == frame["away_goals"].to_numpy())
            )
        ),
        "matches": int(len(frame)),
        "predicted_home": int(np.sum(np.asarray(pred_result) == "H")),
        "predicted_draw": int(np.sum(np.asarray(pred_result) == "D")),
        "predicted_away": int(np.sum(np.asarray(pred_result) == "A")),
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


def score_current_season() -> dict:
    merged = load_merged()
    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)

    results = {
        "linear_regression": fit_goal_and_result(
            train,
            test,
            lambda: scaled_pipeline(LinearRegression()),
            scaled_pipeline(LogisticRegression(max_iter=800, random_state=42)),
        ),
        "ridge_regression": fit_goal_and_result(
            train,
            test,
            lambda: scaled_pipeline(Ridge(alpha=1.0)),
            scaled_pipeline(LogisticRegression(max_iter=800, random_state=42)),
        ),
        "poisson_regression": fit_goal_and_result(
            train,
            test,
            lambda: scaled_pipeline(PoissonRegressor(alpha=0.1, max_iter=400)),
            scaled_pipeline(LogisticRegression(max_iter=800, random_state=42)),
        ),
        "random_forest": fit_goal_and_result(
            train,
            test,
            lambda: tree_pipeline(RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)),
            tree_pipeline(RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)),
        ),
        "gradient_boosting": fit_goal_and_result(
            train,
            test,
            lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250, random_state=42),
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, random_state=42),
        ),
        "knn": fit_goal_and_result(
            train,
            test,
            lambda: scaled_pipeline(LinearRegression()),
            scaled_pipeline(KNeighborsClassifier(n_neighbors=25)),
        ),
        "svm": fit_goal_and_result(
            train,
            test,
            lambda: scaled_pipeline(Ridge(alpha=1.0)),
            scaled_pipeline(SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
        ),
    }

    odds = predict_odds_result(test)
    results["odds_favourite"] = evaluate(test, odds["home"], odds["away"], odds["result"])
    results["always_home"] = evaluate(
        test,
        np.full(len(test), train["home_goals"].mean()),
        np.full(len(test), train["away_goals"].mean()),
        np.array(["H"] * len(test)),
    )

    report = {
        "target": "home/draw/away",
        "train_seasons": TRAIN_SEASONS,
        "test_season": TEST_SEASON,
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "test_start": str(pd.to_datetime(test["date"]).min().date()),
        "test_end": str(pd.to_datetime(test["date"]).max().date()),
        "actual_home": int((test["result"] == "H").sum()),
        "actual_draw": int((test["result"] == "D").sum()),
        "actual_away": int((test["result"] == "A").sum()),
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "test": results,
    }
    return report


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = score_current_season()
    (OUT / "current_season_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = []
    for name, metrics in report["test"].items():
        rows.append(
            {
                "model": name,
                "result_accuracy": round(metrics["result_accuracy"], 3),
                "matches": metrics["matches"],
                "pred_H": metrics["predicted_home"],
                "pred_D": metrics["predicted_draw"],
                "pred_A": metrics["predicted_away"],
            }
        )
    print(
        f"Train {report['train_matches']} matches, test {report['test_matches']} "
        f"from {report['test_start']} to {report['test_end']}"
    )
    print(pd.DataFrame(rows).sort_values("result_accuracy", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
