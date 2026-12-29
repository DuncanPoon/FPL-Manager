"""Match-score and fantasy-player prediction models."""

from __future__ import annotations

from collections import defaultdict
from math import exp, factorial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from app.analytics import POSITIONS, STATUS_LABELS, _to_float, player_lookup, team_lookup

FEATURE_COLUMNS = [
    "avg_points_5",
    "avg_minutes_5",
    "avg_xg_5",
    "avg_xa_5",
    "avg_starts_5",
    "season_ppg",
    "was_home",
    "difficulty",
    "is_gkp",
    "is_def",
    "is_mid",
    "is_fwd",
]


def _poisson(k: int, lam: float) -> float:
    lam = max(lam, 0.05)
    return exp(-lam) * lam**k / factorial(k)


def _shrink(value: float, games: int, league_avg: float, strength: float = 3.0) -> float:
    return (value + strength * league_avg) / (games + strength)


def predict_matches(
    bootstrap: dict[str, Any],
    fixtures: list[dict[str, Any]],
    next_event_id: int,
) -> list[dict[str, Any]]:
    teams = team_lookup(bootstrap)
    finished = [
        fixture
        for fixture in fixtures
        if fixture.get("finished") and fixture.get("team_h_score") is not None
    ]
    if not finished:
        return []

    home_goals = sum(int(fixture["team_h_score"]) for fixture in finished)
    away_goals = sum(int(fixture["team_a_score"]) for fixture in finished)
    avg_home = home_goals / len(finished)
    avg_away = away_goals / len(finished)

    stats = {
        team_id: {
            "home_played": 0,
            "away_played": 0,
            "home_gf": 0,
            "home_ga": 0,
            "away_gf": 0,
            "away_ga": 0,
        }
        for team_id in teams
    }
    for fixture in finished:
        home = stats[fixture["team_h"]]
        away = stats[fixture["team_a"]]
        hg = int(fixture["team_h_score"])
        ag = int(fixture["team_a_score"])
        home["home_played"] += 1
        home["home_gf"] += hg
        home["home_ga"] += ag
        away["away_played"] += 1
        away["away_gf"] += ag
        away["away_ga"] += hg

    def rates(team_id: int) -> dict[str, float]:
        row = stats[team_id]
        home_played = row["home_played"]
        away_played = row["away_played"]
        return {
            "home_attack": _shrink(row["home_gf"], home_played, avg_home) / avg_home,
            "home_defence": _shrink(row["home_ga"], home_played, avg_away) / avg_away,
            "away_attack": _shrink(row["away_gf"], away_played, avg_away) / avg_away,
            "away_defence": _shrink(row["away_ga"], away_played, avg_home) / avg_home,
        }

    predictions = []
    upcoming = [fixture for fixture in fixtures if fixture.get("event") == next_event_id]
    upcoming.sort(key=lambda fixture: fixture.get("kickoff_time") or "")

    for fixture in upcoming:
        home_id = fixture["team_h"]
        away_id = fixture["team_a"]
        home_rates = rates(home_id)
        away_rates = rates(away_id)
        lambda_home = home_rates["home_attack"] * away_rates["away_defence"] * avg_home
        lambda_away = away_rates["away_attack"] * home_rates["home_defence"] * avg_away

        score_probs = []
        home_win = draw = away_win = 0.0
        for home_score in range(0, 7):
            for away_score in range(0, 7):
                probability = _poisson(home_score, lambda_home) * _poisson(away_score, lambda_away)
                score_probs.append((probability, home_score, away_score))
                if home_score > away_score:
                    home_win += probability
                elif home_score == away_score:
                    draw += probability
                else:
                    away_win += probability
        score_probs.sort(reverse=True)
        best_prob, best_home, best_away = score_probs[0]
        total = home_win + draw + away_win

        predictions.append(
            {
                "fixture_id": fixture["id"],
                "kickoff_time": fixture.get("kickoff_time"),
                "home": teams[home_id]["name"],
                "away": teams[away_id]["name"],
                "home_short": teams[home_id]["short_name"],
                "away_short": teams[away_id]["short_name"],
                "home_difficulty": fixture.get("team_h_difficulty"),
                "away_difficulty": fixture.get("team_a_difficulty"),
                "expected_home_goals": round(lambda_home, 2),
                "expected_away_goals": round(lambda_away, 2),
                "predicted_home": best_home,
                "predicted_away": best_away,
                "score_probability": round(best_prob * 100, 1),
                "home_win_pct": round(100 * home_win / total, 1),
                "draw_pct": round(100 * draw / total, 1),
                "away_win_pct": round(100 * away_win / total, 1),
            }
        )
    return predictions


def _history_frame(histories: dict[int, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for player_id, payload in histories.items():
        for item in payload.get("history", []):
            rows.append(
                {
                    "player_id": player_id,
                    "round": int(item["round"]),
                    "kickoff_time": item.get("kickoff_time"),
                    "minutes": int(item["minutes"]),
                    "starts": int(item.get("starts") or 0),
                    "total_points": int(item["total_points"]),
                    "xg": _to_float(item.get("expected_goals")),
                    "xa": _to_float(item.get("expected_assists")),
                    "was_home": 1 if item.get("was_home") else 0,
                    "opponent_team": int(item["opponent_team"]),
                    "fixture": int(item["fixture"]),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["player_id", "kickoff_time", "round"]).reset_index(drop=True)


def _rolling_features(history: pd.DataFrame) -> dict[str, float]:
    recent = history.tail(5)
    season_minutes = history["minutes"].sum()
    season_points = history["total_points"].sum()
    appearances = max(int((history["minutes"] > 0).sum()), 1)
    return {
        "avg_points_5": float(recent["total_points"].mean()) if len(recent) else 0.0,
        "avg_minutes_5": float(recent["minutes"].mean()) if len(recent) else 0.0,
        "avg_xg_5": float(recent["xg"].mean()) if len(recent) else 0.0,
        "avg_xa_5": float(recent["xa"].mean()) if len(recent) else 0.0,
        "avg_starts_5": float(recent["starts"].mean()) if len(recent) else 0.0,
        "season_ppg": float(season_points / appearances),
        "season_minutes": float(season_minutes),
    }


def _difficulty_map(fixtures: list[dict[str, Any]]) -> dict[tuple[int, int], int]:
    mapping = {}
    for fixture in fixtures:
        mapping[(fixture["id"], fixture["team_h"])] = int(fixture.get("team_h_difficulty") or 3)
        mapping[(fixture["id"], fixture["team_a"])] = int(fixture.get("team_a_difficulty") or 3)
    return mapping


def train_player_model(
    bootstrap: dict[str, Any],
    histories: dict[int, dict[str, Any]],
    fixtures: list[dict[str, Any]],
) -> dict[str, Any]:
    players = player_lookup(bootstrap)
    history = _history_frame(histories)
    difficulty = _difficulty_map(fixtures)
    samples = []

    if history.empty:
        raise RuntimeError("No player history available for training")

    for player_id, group in history.groupby("player_id"):
        player = players.get(int(player_id))
        if not player:
            continue
        group = group.reset_index(drop=True)
        for index in range(3, len(group)):
            prior = group.iloc[:index]
            current = group.iloc[index]
            features = _rolling_features(prior)
            position = player["element_type"]
            samples.append(
                {
                    **features,
                    "was_home": int(current["was_home"]),
                    "difficulty": difficulty.get((int(current["fixture"]), int(player["team"])), 3),
                    "is_gkp": 1 if position == 1 else 0,
                    "is_def": 1 if position == 2 else 0,
                    "is_mid": 1 if position == 3 else 0,
                    "is_fwd": 1 if position == 4 else 0,
                    "target": float(current["total_points"]),
                    "round": int(current["round"]),
                }
            )

    dataset = pd.DataFrame(samples)
    train = dataset[dataset["round"] < dataset["round"].max()]
    test = dataset[dataset["round"] == dataset["round"].max()]
    scaler = StandardScaler()
    model = Ridge(alpha=2.0)
    x_train = scaler.fit_transform(train[FEATURE_COLUMNS])
    model.fit(x_train, train["target"])

    metrics = {"train_rows": int(len(train)), "test_rows": int(len(test)), "mae": None}
    if len(test):
        predicted = model.predict(scaler.transform(test[FEATURE_COLUMNS]))
        metrics["mae"] = round(float(mean_absolute_error(test["target"], predicted)), 3)

    return {"model": model, "scaler": scaler, "metrics": metrics, "history": history}


def _availability_multiplier(player: dict[str, Any]) -> float:
    status = player.get("status")
    chance = player.get("chance_of_playing_next_round")
    if status in {"i", "s", "u", "n"}:
        return 0.0
    if chance is None:
        return 0.85 if status == "d" else 1.0
    return max(min(float(chance) / 100.0, 1.0), 0.0)


def predict_players(
    bootstrap: dict[str, Any],
    fixtures: list[dict[str, Any]],
    trained: dict[str, Any],
    next_event_id: int,
    limit: int = 25,
) -> dict[str, Any]:
    players = player_lookup(bootstrap)
    teams = team_lookup(bootstrap)
    history = trained["history"]
    model = trained["model"]
    scaler = trained["scaler"]

    next_fixtures = [fixture for fixture in fixtures if fixture.get("event") == next_event_id]
    team_fixtures = defaultdict(list)
    for fixture in next_fixtures:
        team_fixtures[fixture["team_h"]].append(
            {
                "opponent": fixture["team_a"],
                "was_home": 1,
                "difficulty": int(fixture.get("team_h_difficulty") or 3),
                "kickoff_time": fixture.get("kickoff_time"),
            }
        )
        team_fixtures[fixture["team_a"]].append(
            {
                "opponent": fixture["team_h"],
                "was_home": 0,
                "difficulty": int(fixture.get("team_a_difficulty") or 3),
                "kickoff_time": fixture.get("kickoff_time"),
            }
        )

    rows = []
    for player_id, player in players.items():
        fixtures_for_team = team_fixtures.get(player["team"], [])
        if not fixtures_for_team:
            continue
        player_history = history[history["player_id"] == player_id]
        features = _rolling_features(player_history) if len(player_history) else {
            "avg_points_5": _to_float(player.get("form")),
            "avg_minutes_5": 0.0,
            "avg_xg_5": 0.0,
            "avg_xa_5": 0.0,
            "avg_starts_5": 0.0,
            "season_ppg": _to_float(player.get("points_per_game")),
            "season_minutes": float(player.get("minutes") or 0),
        }
        predicted_points = 0.0
        fixture_labels = []
        for fixture in fixtures_for_team:
            position = player["element_type"]
            vector = pd.DataFrame(
                [
                    {
                        **features,
                        "was_home": fixture["was_home"],
                        "difficulty": fixture["difficulty"],
                        "is_gkp": 1 if position == 1 else 0,
                        "is_def": 1 if position == 2 else 0,
                        "is_mid": 1 if position == 3 else 0,
                        "is_fwd": 1 if position == 4 else 0,
                    }
                ]
            )
            raw = float(model.predict(scaler.transform(vector[FEATURE_COLUMNS]))[0])
            predicted_points += max(raw, 0.0)
            opponent = teams[fixture["opponent"]]["short_name"]
            venue = "H" if fixture["was_home"] else "A"
            fixture_labels.append(f"{opponent} ({venue})")

        availability = _availability_multiplier(player)
        predicted_points *= availability
        rows.append(
            {
                "id": player_id,
                "name": player["web_name"],
                "team": teams[player["team"]]["short_name"],
                "position": POSITIONS.get(player["element_type"], "?"),
                "price": player["now_cost"] / 10,
                "form": _to_float(player.get("form")),
                "ep_next": _to_float(player.get("ep_next")),
                "status": STATUS_LABELS.get(player.get("status"), player.get("status")),
                "chance": player.get("chance_of_playing_next_round"),
                "fixture": ", ".join(fixture_labels),
                "predicted_points": round(predicted_points, 2),
                "availability": round(availability, 2),
            }
        )

    rows.sort(key=lambda row: (-row["predicted_points"], -row["form"], row["name"]))
    by_position = {position: [row for row in rows if row["position"] == position][:8] for position in ["GKP", "DEF", "MID", "FWD"]}
    captains = rows[:5]
    return {
        "gameweek": next_event_id,
        "top": rows[:limit],
        "by_position": by_position,
        "captains": captains,
        "metrics": trained["metrics"],
    }
