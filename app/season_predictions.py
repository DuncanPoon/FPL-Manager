"""Current-season match predictions scored by gameweek."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from app.analytics import team_lookup
from app.fpl_lineup import CACHE as LINEUP_CACHE
from app.fpl_lineup import FPL_LINEUP_FEATURES, attach_lineup_features
from app.match_ml import (
    LAG3_FEATURE_COLUMNS,
    UPDATED_FEATURE_COLUMNS,
    build_feature_table,
    build_independent_match_table,
    load_historical_matches,
    outcomes_from_expected_goals,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HIST = PROJECT_ROOT / "data" / "historical"
TRAIN_SEASONS = ["1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526"]
CURRENT_SEASON = "2627"
CHANGE_FEATURES = {"home_xi_changes", "away_xi_changes", "xi_changes_diff"}
FEATURE_COLUMNS = list(
    dict.fromkeys(
        UPDATED_FEATURE_COLUMNS
        + LAG3_FEATURE_COLUMNS
        + ["odds_home_prob", "odds_draw_prob", "odds_away_prob"]
        + [column for column in FPL_LINEUP_FEATURES if column not in CHANGE_FEATURES]
    )
)

FPL_TO_FOOTBALL_DATA = {
    "Coventry City": "Coventry",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
}
RESULT_LABELS = {"H": "Home win", "D": "Draw", "A": "Away win"}
_REPORT_CACHE: dict[str, Any] = {"key": None, "report": None}


def football_data_name(fpl_name: str) -> str:
    return FPL_TO_FOOTBALL_DATA.get(fpl_name, fpl_name)


def _result_from_score(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def _pct(successes: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(100.0 * successes / total, 1)


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in rows if row.get("actual_result")]
    matches = len(scored)
    result_hits = sum(1 for row in scored if row["result_hit"])
    home_hits = sum(1 for row in scored if row["home_goal_hit"])
    away_hits = sum(1 for row in scored if row["away_goal_hit"])
    return {
        "matches": matches,
        "result_accuracy": _pct(result_hits, matches),
        "home_goal_success": _pct(home_hits, matches),
        "away_goal_success": _pct(away_hits, matches),
        "result_hits": result_hits,
        "home_goal_hits": home_hits,
        "away_goal_hits": away_hits,
    }


def _tree_pipeline(model):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def build_merged_features(matches: pd.DataFrame) -> pd.DataFrame:
    records = build_independent_match_table(matches)
    previous = build_feature_table(matches)
    extra = [column for column in UPDATED_FEATURE_COLUMNS if column not in records.columns]
    merged = records.merge(
        previous[["season", "date", "home_team", "away_team"] + extra],
        on=["season", "date", "home_team", "away_team"],
        how="left",
    )
    return attach_lineup_features(merged)


def _fixture_has_score(fixture: dict[str, Any]) -> bool:
    return fixture.get("team_h_score") is not None and fixture.get("team_a_score") is not None


def _append_fpl_matches(
    matches: pd.DataFrame,
    bootstrap: dict[str, Any],
    fixtures: list[dict[str, Any]],
    include_unfinished: bool,
) -> pd.DataFrame:
    teams = team_lookup(bootstrap)
    existing_pairs = {
        (row.HomeTeam, row.AwayTeam)
        for row in matches[matches["season"] == CURRENT_SEASON][["HomeTeam", "AwayTeam"]].itertuples(index=False)
    }
    extra_rows = []
    for fixture in fixtures:
        if not fixture.get("event"):
            continue
        home = football_data_name(teams[fixture["team_h"]]["name"])
        away = football_data_name(teams[fixture["team_a"]]["name"])
        if (home, away) in existing_pairs:
            continue
        has_score = _fixture_has_score(fixture)
        if not has_score and not include_unfinished:
            continue
        kickoff = pd.to_datetime(fixture.get("kickoff_time"), utc=True, errors="coerce")
        date = kickoff.tz_convert(None) if pd.notna(kickoff) else pd.NaT
        if has_score:
            home_goals = int(fixture["team_h_score"])
            away_goals = int(fixture["team_a_score"])
            result = _result_from_score(home_goals, away_goals)
        else:
            home_goals = 0
            away_goals = 0
            result = "D"
        extra_rows.append(
            {
                "season": CURRENT_SEASON,
                "Date": date,
                "HomeTeam": home,
                "AwayTeam": away,
                "FTHG": home_goals,
                "FTAG": away_goals,
                "FTR": result,
                "HS": np.nan,
                "AS": np.nan,
                "HST": np.nan,
                "AST": np.nan,
                "odds_home": np.nan,
                "odds_draw": np.nan,
                "odds_away": np.nan,
            }
        )
        existing_pairs.add((home, away))
    if not extra_rows:
        return matches
    extra = pd.DataFrame(extra_rows)
    combined = pd.concat([matches, extra], ignore_index=True)
    return combined.sort_values(["season", "Date", "HomeTeam"]).reset_index(drop=True)


def _gameweek_lookup(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    teams = team_lookup(bootstrap)
    lookup = {}
    for fixture in fixtures:
        if not fixture.get("event"):
            continue
        home = football_data_name(teams[fixture["team_h"]]["name"])
        away = football_data_name(teams[fixture["team_a"]]["name"])
        lookup[(home, away)] = {
            "gameweek": int(fixture["event"]),
            "kickoff_time": fixture.get("kickoff_time"),
            "finished": bool(fixture.get("finished") or fixture.get("finished_provisional")),
            "home_fpl": teams[fixture["team_h"]]["name"],
            "away_fpl": teams[fixture["team_a"]]["name"],
            "home_short": teams[fixture["team_h"]]["short_name"],
            "away_short": teams[fixture["team_a"]]["short_name"],
            "actual_home_goals": fixture.get("team_h_score"),
            "actual_away_goals": fixture.get("team_a_score"),
        }
    return lookup


def evaluate_current_season(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    cache_key = "|".join(
        [
            str(len(fixtures)),
            str(sum(1 for fixture in fixtures if _fixture_has_score(fixture))),
            str(max((fixture.get("event") or 0) for fixture in fixtures)),
            str(LINEUP_CACHE.stat().st_mtime if LINEUP_CACHE.exists() else 0),
        ]
    )
    if _REPORT_CACHE["key"] == cache_key and _REPORT_CACHE["report"] is not None:
        return _REPORT_CACHE["report"]

    matches = load_historical_matches(HIST)
    completed_matches = _append_fpl_matches(matches, bootstrap, fixtures, include_unfinished=False)
    features = build_merged_features(completed_matches)
    train = features[features["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    current = features[features["season"] == CURRENT_SEASON].reset_index(drop=True)

    home_model = _tree_pipeline(RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1))
    away_model = _tree_pipeline(RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1))
    result_model = _tree_pipeline(RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1))
    home_model.fit(train[FEATURE_COLUMNS], train["home_goals"])
    away_model.fit(train[FEATURE_COLUMNS], train["away_goals"])
    result_model.fit(train[FEATURE_COLUMNS], train["result"])

    lookup = _gameweek_lookup(bootstrap, fixtures)
    scored_rows = _predict_rows(current, home_model, away_model, result_model, lookup, scored=True)

    current_events = [
        int(fixture["event"])
        for fixture in fixtures
        if fixture.get("event") and not fixture.get("finished")
    ]
    current_event = min(current_events) if current_events else None
    unfinished = [
        fixture
        for fixture in fixtures
        if fixture.get("event") == current_event and not _fixture_has_score(fixture)
    ]
    upcoming_rows: list[dict[str, Any]] = []
    if unfinished:
        upcoming_matches = _append_fpl_matches(
            completed_matches, bootstrap, unfinished, include_unfinished=True
        )
        upcoming_features = build_merged_features(upcoming_matches)
        upcoming_current = upcoming_features[upcoming_features["season"] == CURRENT_SEASON].copy()
        scored_pairs = {
            (football_data_name(row["home"]), football_data_name(row["away"]))
            for row in scored_rows
        }
        upcoming_current = upcoming_current[
            ~upcoming_current.apply(
                lambda row: (row["home_team"], row["away_team"]) in scored_pairs,
                axis=1,
            )
        ]
        upcoming_rows = _predict_rows(
            upcoming_current.reset_index(drop=True),
            home_model,
            away_model,
            result_model,
            lookup,
            scored=False,
        )

    all_rows = scored_rows + upcoming_rows
    gameweeks = []
    for gameweek in sorted({row["gameweek"] for row in all_rows if row.get("gameweek")}):
        week_rows = [row for row in all_rows if row["gameweek"] == gameweek]
        week_rows = sorted(week_rows, key=lambda row: (row.get("kickoff_time") or "", row["home"]))
        gameweeks.append(
            {
                "gameweek": gameweek,
                "metrics": _metrics(week_rows),
                "matches": week_rows,
            }
        )

    report = {
        "model": "random_forest_depth8_starting_xi",
        "train_seasons": TRAIN_SEASONS,
        "season": "2026/27",
        "indicators": [
            "Match result accuracy",
            "Home goal success rate",
            "Away goal success rate",
        ],
        "season_metrics": _metrics(scored_rows),
        "gameweeks": gameweeks,
    }
    _REPORT_CACHE["key"] = cache_key
    _REPORT_CACHE["report"] = report
    return report


def _predict_rows(frame, home_model, away_model, result_model, lookup, scored: bool) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    pred_home = np.clip(home_model.predict(frame[FEATURE_COLUMNS]), 0.05, None)
    pred_away = np.clip(away_model.predict(frame[FEATURE_COLUMNS]), 0.05, None)
    pred_result = result_model.predict(frame[FEATURE_COLUMNS])
    scores = outcomes_from_expected_goals(pred_home, pred_away)
    rows = []
    for index, match in frame.iterrows():
        info = lookup.get((match["home_team"], match["away_team"]), {})
        position = list(frame.index).index(index)
        predicted_home = int(scores["score_home"][position])
        predicted_away = int(scores["score_away"][position])
        predicted_result = str(pred_result[position])
        actual_home = info.get("actual_home_goals")
        actual_away = info.get("actual_away_goals")
        has_actual = scored and actual_home is not None and actual_away is not None
        actual_result = _result_from_score(int(actual_home), int(actual_away)) if has_actual else None
        rows.append(
            {
                "gameweek": info.get("gameweek"),
                "kickoff_time": info.get("kickoff_time"),
                "home": info.get("home_fpl", match["home_team"]),
                "away": info.get("away_fpl", match["away_team"]),
                "home_short": info.get("home_short", match["home_team"]),
                "away_short": info.get("away_short", match["away_team"]),
                "predicted_home_goals": predicted_home,
                "predicted_away_goals": predicted_away,
                "predicted_result": predicted_result,
                "predicted_result_label": RESULT_LABELS[predicted_result],
                "actual_home_goals": None if not has_actual else int(actual_home),
                "actual_away_goals": None if not has_actual else int(actual_away),
                "actual_result": actual_result,
                "actual_result_label": None if actual_result is None else RESULT_LABELS[actual_result],
                "result_hit": bool(has_actual and predicted_result == actual_result),
                "home_goal_hit": bool(has_actual and predicted_home == int(actual_home)),
                "away_goal_hit": bool(has_actual and predicted_away == int(actual_away)),
                "finished": bool(has_actual),
            }
        )
    return rows
