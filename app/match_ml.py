"""Season-by-season match goal and result models."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

BIG_SIX = {"Arsenal", "Chelsea", "Man United", "Man City", "Tottenham", "Liverpool"}
SEQ_LEN = 6
RESULT_TO_ID = {"H": 0, "D": 1, "A": 2}
ID_TO_RESULT = {0: "H", 1: "D", 2: "A"}


def load_historical_matches(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("E0_*.csv")):
        season = path.stem.split("_")[1]
        frame = pd.read_csv(path)
        frame = frame.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]).copy()
        frame["season"] = season
        frame["Date"] = pd.to_datetime(frame["Date"], dayfirst=True, format="mixed", errors="coerce")
        frame["FTHG"] = frame["FTHG"].astype(int)
        frame["FTAG"] = frame["FTAG"].astype(int)
        for column in ["HS", "AS", "HST", "AST"]:
            if column not in frame.columns:
                frame[column] = np.nan
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if {"AvgH", "AvgD", "AvgA"}.issubset(frame.columns):
            odds_home, odds_draw, odds_away = "AvgH", "AvgD", "AvgA"
        else:
            odds_home, odds_draw, odds_away = "B365H", "B365D", "B365A"
        frame["odds_home"] = pd.to_numeric(frame[odds_home], errors="coerce")
        frame["odds_draw"] = pd.to_numeric(frame[odds_draw], errors="coerce")
        frame["odds_away"] = pd.to_numeric(frame[odds_away], errors="coerce")
        frames.append(
            frame[
                [
                    "season",
                    "Date",
                    "HomeTeam",
                    "AwayTeam",
                    "FTHG",
                    "FTAG",
                    "FTR",
                    "HS",
                    "AS",
                    "HST",
                    "AST",
                    "odds_home",
                    "odds_draw",
                    "odds_away",
                ]
            ]
        )
    matches = pd.concat(frames, ignore_index=True)
    return matches.sort_values(["season", "Date", "HomeTeam"]).reset_index(drop=True)


def season_team_maps(matches: pd.DataFrame) -> dict[str, dict[str, int]]:
    maps = {}
    for season, group in matches.groupby("season"):
        teams = sorted(set(group["HomeTeam"]).union(group["AwayTeam"]))
        maps[season] = {team: index for index, team in enumerate(teams, start=1)}
    return maps


def promoted_teams(matches: pd.DataFrame) -> dict[str, set[str]]:
    seasons = sorted(matches["season"].unique())
    teams_by_season = {
        season: set(group["HomeTeam"]).union(group["AwayTeam"])
        for season, group in matches.groupby("season")
    }
    promoted = {}
    for index, season in enumerate(seasons):
        if index == 0:
            promoted[season] = set()
            continue
        previous = teams_by_season[seasons[index - 1]]
        promoted[season] = teams_by_season[season] - previous
    return promoted


def _points(result: str, home: bool) -> int:
    if result == "D":
        return 1
    if home and result == "H":
        return 3
    if (not home) and result == "A":
        return 3
    return 0


def previous_season_strength(matches: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    seasons = sorted(matches["season"].unique())
    strength = {}
    for season, group in matches.groupby("season"):
        table = defaultdict(
            lambda: {
                "played": 0,
                "points": 0,
                "gf": 0,
                "ga": 0,
                "home_played": 0,
                "away_played": 0,
                "home_gf": 0,
                "home_ga": 0,
                "away_gf": 0,
                "away_ga": 0,
            }
        )
        for _, match in group.iterrows():
            home = match["HomeTeam"]
            away = match["AwayTeam"]
            table[home]["played"] += 1
            table[away]["played"] += 1
            table[home]["gf"] += int(match["FTHG"])
            table[home]["ga"] += int(match["FTAG"])
            table[away]["gf"] += int(match["FTAG"])
            table[away]["ga"] += int(match["FTHG"])
            table[home]["home_played"] += 1
            table[away]["away_played"] += 1
            table[home]["home_gf"] += int(match["FTHG"])
            table[home]["home_ga"] += int(match["FTAG"])
            table[away]["away_gf"] += int(match["FTAG"])
            table[away]["away_ga"] += int(match["FTHG"])
            table[home]["points"] += _points(match["FTR"], True)
            table[away]["points"] += _points(match["FTR"], False)
        strength[season] = {
            team: {
                "ppg": values["points"] / values["played"],
                "gf": values["gf"] / values["played"],
                "ga": values["ga"] / values["played"],
                "home_gf": values["home_gf"] / values["home_played"],
                "home_ga": values["home_ga"] / values["home_played"],
                "away_gf": values["away_gf"] / values["away_played"],
                "away_ga": values["away_ga"] / values["away_played"],
            }
            for team, values in table.items()
        }

    previous = {}
    for index, season in enumerate(seasons):
        previous[season] = strength[seasons[index - 1]] if index else {}
    return previous


def _prev_stat(previous: dict[str, dict[str, float]], team: str, key: str, default: float) -> float:
    if team not in previous:
        return default
    return float(previous[team][key])


def _implied_probs(odds_home: float, odds_draw: float, odds_away: float) -> tuple[float, float, float]:
    values = [odds_home, odds_draw, odds_away]
    if any(pd.isna(value) or float(value) <= 1.0 for value in values):
        return 0.45, 0.27, 0.28
    implied = np.array([1.0 / float(odds_home), 1.0 / float(odds_draw), 1.0 / float(odds_away)], dtype=float)
    implied = implied / implied.sum()
    return float(implied[0]), float(implied[1]), float(implied[2])


def _elo_expected(home_elo: float, away_elo: float, home_advantage: float = 60.0) -> float:
    return 1.0 / (1.0 + 10 ** ((away_elo - home_elo - home_advantage) / 400.0))


def build_feature_table(matches: pd.DataFrame) -> pd.DataFrame:
    codes = season_team_maps(matches)
    promoted = promoted_teams(matches)
    previous_strength = previous_season_strength(matches)
    rows = []
    elo = defaultdict(lambda: 1500.0)

    for season, group in matches.groupby("season", sort=True):
        history = defaultdict(list)
        season_codes = codes[season]
        season_promoted = promoted[season]
        group = group.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
        for team in season_codes:
            if team in season_promoted:
                elo[team] = 1420.0
            else:
                elo[team] = 0.75 * elo[team] + 0.25 * 1500.0

        for _, match in group.iterrows():
            home = match["HomeTeam"]
            away = match["AwayTeam"]
            home_hist = history[home]
            away_hist = history[away]

            def summarize(items: list[dict[str, Any]]) -> dict[str, float]:
                recent = items[-5:]
                played = len(items)
                return {
                    "played": played,
                    "ppg": np.mean([item["points"] for item in items]) if items else 0.0,
                    "gf": np.mean([item["gf"] for item in items]) if items else 0.0,
                    "ga": np.mean([item["ga"] for item in items]) if items else 0.0,
                    "sot": np.mean([item["sot"] for item in items]) if items else 0.0,
                    "shots": np.mean([item["shots"] for item in items]) if items else 0.0,
                    "form_pts": np.mean([item["points"] for item in recent]) if recent else 0.0,
                    "form_gf": np.mean([item["gf"] for item in recent]) if recent else 0.0,
                    "form_ga": np.mean([item["ga"] for item in recent]) if recent else 0.0,
                    "form_sot": np.mean([item["sot"] for item in recent]) if recent else 0.0,
                }

            home_sum = summarize(home_hist)
            away_sum = summarize(away_hist)
            prev = previous_strength.get(season, {})
            odds_h, odds_d, odds_a = _implied_probs(match["odds_home"], match["odds_draw"], match["odds_away"])
            row = {
                "season": season,
                "date": match["Date"],
                "home_team": home,
                "away_team": away,
                "home_code": season_codes[home],
                "away_code": season_codes[away],
                "home_big6": int(home in BIG_SIX),
                "away_big6": int(away in BIG_SIX),
                "home_promoted": int(home in season_promoted),
                "away_promoted": int(away in season_promoted),
                "home_played": home_sum["played"],
                "away_played": away_sum["played"],
                "home_ppg": home_sum["ppg"],
                "away_ppg": away_sum["ppg"],
                "home_gf": home_sum["gf"],
                "away_gf": away_sum["gf"],
                "home_ga": home_sum["ga"],
                "away_ga": away_sum["ga"],
                "home_form_pts": home_sum["form_pts"],
                "away_form_pts": away_sum["form_pts"],
                "home_form_gf": home_sum["form_gf"],
                "away_form_gf": away_sum["form_gf"],
                "home_form_ga": home_sum["form_ga"],
                "away_form_ga": away_sum["form_ga"],
                "home_prev_ppg": _prev_stat(prev, home, "ppg", 1.0),
                "away_prev_ppg": _prev_stat(prev, away, "ppg", 1.0),
                "home_prev_gf": _prev_stat(prev, home, "gf", 1.2),
                "away_prev_gf": _prev_stat(prev, away, "gf", 1.2),
                "home_prev_ga": _prev_stat(prev, home, "ga", 1.4),
                "away_prev_ga": _prev_stat(prev, away, "ga", 1.4),
                "home_elo": float(elo[home]),
                "away_elo": float(elo[away]),
                "elo_diff": float(elo[home] - elo[away]),
                "elo_home_win_prob": _elo_expected(elo[home], elo[away]),
                "home_sot": home_sum["sot"],
                "away_sot": away_sum["sot"],
                "home_shots": home_sum["shots"],
                "away_shots": away_sum["shots"],
                "home_form_sot": home_sum["form_sot"],
                "away_form_sot": away_sum["form_sot"],
                "odds_home_prob": odds_h,
                "odds_draw_prob": odds_d,
                "odds_away_prob": odds_a,
                "home_goals": int(match["FTHG"]),
                "away_goals": int(match["FTAG"]),
                "result": match["FTR"],
                "home_seq": home_hist[-SEQ_LEN:],
                "away_seq": away_hist[-SEQ_LEN:],
            }
            for code in range(1, 21):
                row[f"home_code_{code}"] = int(season_codes[home] == code)
                row[f"away_code_{code}"] = int(season_codes[away] == code)
            rows.append(row)

            home_goals = int(match["FTHG"])
            away_goals = int(match["FTAG"])
            home_sot = 0.0 if pd.isna(match["HST"]) else float(match["HST"])
            away_sot = 0.0 if pd.isna(match["AST"]) else float(match["AST"])
            home_shots = 0.0 if pd.isna(match["HS"]) else float(match["HS"])
            away_shots = 0.0 if pd.isna(match["AS"]) else float(match["AS"])
            history[home].append(
                {
                    "gf": home_goals,
                    "ga": away_goals,
                    "points": _points(match["FTR"], True),
                    "was_home": 1,
                    "opp_code": season_codes[away],
                    "opp_big6": int(away in BIG_SIX),
                    "opp_promoted": int(away in season_promoted),
                    "sot": home_sot,
                    "shots": home_shots,
                }
            )
            history[away].append(
                {
                    "gf": away_goals,
                    "ga": home_goals,
                    "points": _points(match["FTR"], False),
                    "was_home": 0,
                    "opp_code": season_codes[home],
                    "opp_big6": int(home in BIG_SIX),
                    "opp_promoted": int(home in season_promoted),
                    "sot": away_sot,
                    "shots": away_shots,
                }
            )
            expected_home = _elo_expected(elo[home], elo[away])
            actual_home = 1.0 if match["FTR"] == "H" else 0.5 if match["FTR"] == "D" else 0.0
            elo[home] = elo[home] + 20.0 * (actual_home - expected_home)
            elo[away] = elo[away] + 20.0 * ((1.0 - actual_home) - (1.0 - expected_home))

    return pd.DataFrame(rows)


BASE_FEATURE_COLUMNS = [
    "home_big6",
    "away_big6",
    "home_promoted",
    "away_promoted",
    "home_played",
    "away_played",
    "home_ppg",
    "away_ppg",
    "home_gf",
    "away_gf",
    "home_ga",
    "away_ga",
    "home_form_pts",
    "away_form_pts",
    "home_form_gf",
    "away_form_gf",
    "home_form_ga",
    "away_form_ga",
    "home_prev_ppg",
    "away_prev_ppg",
    "home_prev_gf",
    "away_prev_gf",
    "home_prev_ga",
    "away_prev_ga",
]
TEAM_CODE_COLUMNS = [f"home_code_{code}" for code in range(1, 21)] + [
    f"away_code_{code}" for code in range(1, 21)
]
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + TEAM_CODE_COLUMNS
UPDATED_FEATURE_COLUMNS = FEATURE_COLUMNS + [
    "home_elo",
    "away_elo",
    "elo_diff",
    "elo_home_win_prob",
    "home_sot",
    "away_sot",
    "home_shots",
    "away_shots",
    "home_form_sot",
    "away_form_sot",
]
ODDS_FEATURE_COLUMNS = UPDATED_FEATURE_COLUMNS + [
    "odds_home_prob",
    "odds_draw_prob",
    "odds_away_prob",
]


def _pad_sequence(items: list[dict[str, Any]]) -> np.ndarray:
    sequence = np.zeros((SEQ_LEN, 7), dtype=np.float32)
    trimmed = items[-SEQ_LEN:]
    for index, item in enumerate(trimmed):
        sequence[SEQ_LEN - len(trimmed) + index] = [
            item["gf"],
            item["ga"],
            item["points"],
            item["was_home"],
            item["opp_code"] / 20.0,
            item["opp_big6"],
            item["opp_promoted"],
        ]
    return sequence


def make_sequences(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    home_seq = np.stack(frame["home_seq"].map(_pad_sequence))
    away_seq = np.stack(frame["away_seq"].map(_pad_sequence))
    static = frame[UPDATED_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    return home_seq, away_seq, static


def result_from_goals(home_goals: np.ndarray, away_goals: np.ndarray) -> np.ndarray:
    results = []
    for home, away in zip(home_goals, away_goals):
        if home > away:
            results.append("H")
        elif home < away:
            results.append("A")
        else:
            results.append("D")
    return np.array(results)


def _poisson_pmf(k: int, lam: float) -> float:
    lam = max(float(lam), 0.05)
    value = np.exp(-lam)
    for index in range(1, k + 1):
        value *= lam / index
    return float(value)


def _dixon_coles_tau(home_goals: int, away_goals: int, lambda_home: float, lambda_away: float, rho: float) -> float:
    if home_goals == 0 and away_goals == 0:
        return 1.0 - lambda_home * lambda_away * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + lambda_home * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + lambda_away * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def poisson_score_and_result(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 6,
    rho: float = 0.0,
) -> tuple[int, int, str]:
    best_score = (0, 0)
    best_prob = -1.0
    home_win = draw = away_win = 0.0
    for home in range(max_goals + 1):
        for away in range(max_goals + 1):
            prob = _poisson_pmf(home, lambda_home) * _poisson_pmf(away, lambda_away)
            prob *= max(_dixon_coles_tau(home, away, lambda_home, lambda_away, rho), 0.0)
            if prob > best_prob:
                best_prob = prob
                best_score = (home, away)
            if home > away:
                home_win += prob
            elif home == away:
                draw += prob
            else:
                away_win += prob
    total = home_win + draw + away_win
    if total > 0:
        home_win /= total
        draw /= total
        away_win /= total
    if home_win >= draw and home_win >= away_win:
        result = "H"
    elif away_win >= draw and away_win >= home_win:
        result = "A"
    else:
        result = "D"
    return best_score[0], best_score[1], result


def poisson_result_probs(lambda_home: float, lambda_away: float, rho: float = 0.0, max_goals: int = 6) -> np.ndarray:
    home_win = draw = away_win = 0.0
    for home in range(max_goals + 1):
        for away in range(max_goals + 1):
            prob = _poisson_pmf(home, lambda_home) * _poisson_pmf(away, lambda_away)
            prob *= max(_dixon_coles_tau(home, away, lambda_home, lambda_away, rho), 0.0)
            if home > away:
                home_win += prob
            elif home == away:
                draw += prob
            else:
                away_win += prob
    probs = np.array([home_win, draw, away_win], dtype=float)
    total = probs.sum()
    return probs / total if total else np.array([0.45, 0.27, 0.28])


def outcomes_from_expected_goals(pred_home: np.ndarray, pred_away: np.ndarray) -> dict[str, np.ndarray]:
    scores_home = []
    scores_away = []
    results = []
    for home, away in zip(pred_home, pred_away):
        score_home, score_away, result = poisson_score_and_result(home, away)
        scores_home.append(score_home)
        scores_away.append(score_away)
        results.append(result)
    return {
        "score_home": np.array(scores_home),
        "score_away": np.array(scores_away),
        "result": np.array(results),
    }


def evaluate_predictions(
    y_home: np.ndarray,
    y_away: np.ndarray,
    y_result: np.ndarray,
    pred_home: np.ndarray,
    pred_away: np.ndarray,
    pred_result: np.ndarray,
) -> dict[str, float]:
    outcomes = outcomes_from_expected_goals(pred_home, pred_away)
    exact = np.mean((outcomes["score_home"] == y_home) & (outcomes["score_away"] == y_away))
    return {
        "result_accuracy": float(accuracy_score(y_result, pred_result)),
        "home_goals_mae": float(mean_absolute_error(y_home, pred_home)),
        "away_goals_mae": float(mean_absolute_error(y_away, pred_away)),
        "exact_score_accuracy": float(exact),
        "matches": int(len(y_result)),
    }


def train_boosting_models(train: pd.DataFrame, columns: list[str] | None = None) -> dict[str, Any]:
    columns = columns or UPDATED_FEATURE_COLUMNS
    x_train = train[columns]
    home_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=42)
    away_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=42)
    result_model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, random_state=42)
    home_model.fit(x_train, train["home_goals"])
    away_model.fit(x_train, train["away_goals"])
    result_model.fit(x_train, train["result"])
    return {"home": home_model, "away": away_model, "result": result_model, "columns": columns}


def predict_boosting(models: dict[str, Any], frame: pd.DataFrame) -> dict[str, np.ndarray]:
    columns = models.get("columns", UPDATED_FEATURE_COLUMNS)
    features = frame[columns]
    pred_home = models["home"].predict(features)
    pred_away = models["away"].predict(features)
    pred_result = models["result"].predict(features)
    class_order = list(models["result"].classes_)
    raw_probs = models["result"].predict_proba(features)
    probs = np.zeros((len(frame), 3), dtype=float)
    for index, label in enumerate(["H", "D", "A"]):
        if label in class_order:
            probs[:, index] = raw_probs[:, class_order.index(label)]
    outcomes = outcomes_from_expected_goals(pred_home, pred_away)
    return {
        "home": pred_home,
        "away": pred_away,
        "result": pred_result,
        "probs": probs,
        "result_from_goals": outcomes["result"],
        "score_home": outcomes["score_home"],
        "score_away": outcomes["score_away"],
    }


def train_logistic_result(train: pd.DataFrame) -> dict[str, Any]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[UPDATED_FEATURE_COLUMNS])
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(x_train, train["result"])
    return {"scaler": scaler, "model": model}


def predict_logistic_result(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    features = bundle["scaler"].transform(frame[UPDATED_FEATURE_COLUMNS])
    return bundle["model"].predict(features)


def build_rnn():
    import tensorflow as tf
    from tensorflow.keras import Model, layers

    home_in = layers.Input(shape=(SEQ_LEN, 7), name="home_seq")
    away_in = layers.Input(shape=(SEQ_LEN, 7), name="away_seq")
    static_in = layers.Input(shape=(len(UPDATED_FEATURE_COLUMNS),), name="static")

    home_masked = layers.Masking(mask_value=0.0)(home_in)
    away_masked = layers.Masking(mask_value=0.0)(away_in)
    encoder = layers.LSTM(32)
    home_vec = encoder(home_masked)
    away_vec = encoder(away_masked)
    static_vec = layers.Dense(24, activation="relu")(static_in)
    merged = layers.Concatenate()([home_vec, away_vec, static_vec])
    hidden = layers.Dense(48, activation="relu")(merged)
    hidden = layers.Dropout(0.2)(hidden)
    home_goals = layers.Dense(1, name="home_goals")(hidden)
    away_goals = layers.Dense(1, name="away_goals")(hidden)
    result = layers.Dense(3, activation="softmax", name="result")(hidden)
    model = Model([home_in, away_in, static_in], [home_goals, away_goals, result])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss={"home_goals": "mse", "away_goals": "mse", "result": "sparse_categorical_crossentropy"},
        loss_weights={"home_goals": 0.5, "away_goals": 0.5, "result": 1.2},
    )
    return model


def train_rnn(train: pd.DataFrame, val: pd.DataFrame, epochs: int = 40):
    import tensorflow as tf

    tf.random.set_seed(42)
    np.random.seed(42)
    scaler = StandardScaler()
    home_seq, away_seq, static = make_sequences(train)
    val_home, val_away, val_static = make_sequences(val)
    static = scaler.fit_transform(static).astype(np.float32)
    val_static = scaler.transform(val_static).astype(np.float32)
    model = build_rnn()
    y_result = train["result"].map(RESULT_TO_ID).to_numpy()
    val_result = val["result"].map(RESULT_TO_ID).to_numpy()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    ]
    model.fit(
        [home_seq, away_seq, static],
        {
            "home_goals": train["home_goals"].to_numpy(),
            "away_goals": train["away_goals"].to_numpy(),
            "result": y_result,
        },
        validation_data=(
            [val_home, val_away, val_static],
            {
                "home_goals": val["home_goals"].to_numpy(),
                "away_goals": val["away_goals"].to_numpy(),
                "result": val_result,
            },
        ),
        epochs=epochs,
        batch_size=32,
        verbose=0,
        callbacks=callbacks,
    )
    return {"model": model, "scaler": scaler}


def predict_rnn(bundle, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    home_seq, away_seq, static = make_sequences(frame)
    if isinstance(bundle, dict):
        static = bundle["scaler"].transform(static).astype(np.float32)
    pred_home, pred_away, pred_result = model.predict([home_seq, away_seq, static], verbose=0)
    pred_home = np.clip(pred_home.reshape(-1), 0.05, None)
    pred_away = np.clip(pred_away.reshape(-1), 0.05, None)
    result_ids = pred_result.argmax(axis=1)
    result_labels = np.array([ID_TO_RESULT[index] for index in result_ids])
    outcomes = outcomes_from_expected_goals(pred_home, pred_away)
    return {
        "home": pred_home,
        "away": pred_away,
        "result": result_labels,
        "probs": pred_result,
        "result_from_goals": outcomes["result"],
        "score_home": outcomes["score_home"],
        "score_away": outcomes["score_away"],
    }


def _shrink(total: float, played: int, prior: float, strength: float = 4.0) -> float:
    return (total + strength * prior) / (played + strength)


def predict_poisson_walkforward(matches: pd.DataFrame) -> pd.DataFrame:
    previous_strength = previous_season_strength(matches)
    rows = []
    league_home = 1.50
    league_away = 1.20

    for season, group in matches.groupby("season", sort=True):
        group = group.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
        prev = previous_strength.get(season, {})
        stats = defaultdict(
            lambda: {
                "home_played": 0,
                "away_played": 0,
                "home_gf": 0.0,
                "home_ga": 0.0,
                "away_gf": 0.0,
                "away_ga": 0.0,
            }
        )
        season_home_goals = 0.0
        season_away_goals = 0.0
        season_matches = 0

        for _, match in group.iterrows():
            home = match["HomeTeam"]
            away = match["AwayTeam"]
            avg_home = (season_home_goals + 12 * league_home) / (season_matches + 12)
            avg_away = (season_away_goals + 12 * league_away) / (season_matches + 12)
            home_prior_gf = _prev_stat(prev, home, "home_gf", league_home)
            home_prior_ga = _prev_stat(prev, home, "home_ga", league_away)
            away_prior_gf = _prev_stat(prev, away, "away_gf", league_away)
            away_prior_ga = _prev_stat(prev, away, "away_ga", league_home)

            home_stats = stats[home]
            away_stats = stats[away]
            home_attack = _shrink(home_stats["home_gf"], home_stats["home_played"], home_prior_gf) / avg_home
            home_defence = _shrink(home_stats["home_ga"], home_stats["home_played"], home_prior_ga) / avg_away
            away_attack = _shrink(away_stats["away_gf"], away_stats["away_played"], away_prior_gf) / avg_away
            away_defence = _shrink(away_stats["away_ga"], away_stats["away_played"], away_prior_ga) / avg_home
            lambda_home = max(home_attack * away_defence * avg_home, 0.05)
            lambda_away = max(away_attack * home_defence * avg_away, 0.05)
            score_home, score_away, result = poisson_score_and_result(lambda_home, lambda_away, rho=0.0)
            rows.append(
                {
                    "season": season,
                    "date": match["Date"],
                    "home_team": home,
                    "away_team": away,
                    "home_goals": int(match["FTHG"]),
                    "away_goals": int(match["FTAG"]),
                    "result": match["FTR"],
                    "pred_home": lambda_home,
                    "pred_away": lambda_away,
                    "score_home": score_home,
                    "score_away": score_away,
                    "pred_result": result,
                }
            )

            hg = int(match["FTHG"])
            ag = int(match["FTAG"])
            home_stats["home_played"] += 1
            home_stats["home_gf"] += hg
            home_stats["home_ga"] += ag
            away_stats["away_played"] += 1
            away_stats["away_gf"] += ag
            away_stats["away_ga"] += hg
            season_home_goals += hg
            season_away_goals += ag
            season_matches += 1

    return pd.DataFrame(rows)


def apply_dixon_coles(poisson: pd.DataFrame, rho: float) -> pd.DataFrame:
    rows = poisson.copy()
    scores_home = []
    scores_away = []
    results = []
    probs = []
    for _, match in rows.iterrows():
        score_home, score_away, result = poisson_score_and_result(
            match["pred_home"], match["pred_away"], rho=rho
        )
        scores_home.append(score_home)
        scores_away.append(score_away)
        results.append(result)
        probs.append(poisson_result_probs(match["pred_home"], match["pred_away"], rho=rho))
    rows["score_home"] = scores_home
    rows["score_away"] = scores_away
    rows["pred_result"] = results
    rows["prob_home"] = [prob[0] for prob in probs]
    rows["prob_draw"] = [prob[1] for prob in probs]
    rows["prob_away"] = [prob[2] for prob in probs]
    return rows


def fit_dixon_coles_rho(poisson: pd.DataFrame, train_seasons: list[str]) -> float:
    train = poisson[poisson["season"].isin(train_seasons)]
    best_rho = 0.0
    best_acc = -1.0
    for rho in np.linspace(-0.2, 0.05, 26):
        adjusted = apply_dixon_coles(train, float(rho))
        acc = float((adjusted["pred_result"] == adjusted["result"]).mean())
        if acc > best_acc:
            best_acc = acc
            best_rho = float(rho)
    return best_rho


def predict_odds_result(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    probs = frame[["odds_home_prob", "odds_draw_prob", "odds_away_prob"]].to_numpy(dtype=float)
    labels = np.array(["H", "D", "A"])
    pred = labels[probs.argmax(axis=1)]
    total_goals = 2.65
    home_share = np.clip(probs[:, 0] + 0.5 * probs[:, 1], 0.2, 0.8)
    pred_home = total_goals * home_share
    pred_away = total_goals - pred_home
    outcomes = outcomes_from_expected_goals(pred_home, pred_away)
    return {
        "home": pred_home,
        "away": pred_away,
        "result": pred,
        "probs": probs,
        "result_from_goals": outcomes["result"],
    }


def blend_result_probs(prob_list: list[np.ndarray], weights: list[float]) -> np.ndarray:
    stacked = np.zeros_like(prob_list[0], dtype=float)
    weight_sum = float(sum(weights))
    for probs, weight in zip(prob_list, weights):
        stacked += weight * probs
    return stacked / weight_sum


def predict_ensemble(frame: pd.DataFrame, boosting, rnn, dixon: pd.DataFrame, weights: dict[str, float]) -> dict[str, np.ndarray]:
    boost = predict_boosting(boosting, frame)
    rnn_pred = predict_rnn(rnn, frame)
    odds = predict_odds_result(frame)
    merged = frame.merge(
        dixon,
        on=["season", "date", "home_team", "away_team"],
        how="left",
        suffixes=("", "_dc"),
    )
    dc_probs = merged[["prob_home", "prob_draw", "prob_away"]].to_numpy(dtype=float)
    probs = blend_result_probs(
        [odds["probs"], boost["probs"], rnn_pred["probs"], dc_probs],
        [weights["odds"], weights["boosting"], weights["rnn"], weights["dixon_coles"]],
    )
    labels = np.array(["H", "D", "A"])
    pred_result = labels[probs.argmax(axis=1)]
    weight_sum = sum(weights.values())
    pred_home = (
        weights["odds"] * odds["home"]
        + weights["boosting"] * boost["home"]
        + weights["rnn"] * rnn_pred["home"]
        + weights["dixon_coles"] * merged["pred_home"].to_numpy()
    ) / weight_sum
    pred_away = (
        weights["odds"] * odds["away"]
        + weights["boosting"] * boost["away"]
        + weights["rnn"] * rnn_pred["away"]
        + weights["dixon_coles"] * merged["pred_away"].to_numpy()
    ) / weight_sum
    outcomes = outcomes_from_expected_goals(pred_home, pred_away)
    return {
        "home": pred_home,
        "away": pred_away,
        "result": pred_result,
        "probs": probs,
        "result_from_goals": outcomes["result"],
    }


def fit_ensemble_weights(
    frame: pd.DataFrame,
    boosting,
    rnn,
    dixon: pd.DataFrame,
) -> dict[str, float]:
    candidates = [
        {"odds": 0.55, "boosting": 0.20, "rnn": 0.10, "dixon_coles": 0.15},
        {"odds": 0.40, "boosting": 0.25, "rnn": 0.15, "dixon_coles": 0.20},
        {"odds": 0.30, "boosting": 0.30, "rnn": 0.15, "dixon_coles": 0.25},
        {"odds": 0.20, "boosting": 0.35, "rnn": 0.15, "dixon_coles": 0.30},
        {"odds": 0.70, "boosting": 0.15, "rnn": 0.05, "dixon_coles": 0.10},
        {"odds": 0.00, "boosting": 0.40, "rnn": 0.20, "dixon_coles": 0.40},
    ]
    best_weights = candidates[0]
    best_acc = -1.0
    y_result = frame["result"].to_numpy()
    for weights in candidates:
        pred = predict_ensemble(frame, boosting, rnn, dixon, weights)
        acc = float(accuracy_score(y_result, pred["result"]))
        if acc > best_acc:
            best_acc = acc
            best_weights = weights
    return best_weights


LAG3_FEATURE_COLUMNS = []
for side in ("home", "away"):
    LAG3_FEATURE_COLUMNS.append(f"{side}_rest_days")
    for lag in (1, 2, 3):
        LAG3_FEATURE_COLUMNS.extend(
            [
                f"{side}_pts_lag{lag}",
                f"{side}_gf_lag{lag}",
                f"{side}_ga_lag{lag}",
                f"{side}_opp_rank_lag{lag}",
            ]
        )
    LAG3_FEATURE_COLUMNS.append(f"{side}_rank_now")
    LAG3_FEATURE_COLUMNS.append(f"{side}_opp_rank_now")

INDEPENDENT_MATCH_FEATURES = [
    "home_big6",
    "away_big6",
    "home_promoted",
    "away_promoted",
] + LAG3_FEATURE_COLUMNS


def _table_ranks(table: dict[str, dict[str, float]]) -> dict[str, int]:
    ordered = sorted(
        table.items(),
        key=lambda item: (
            -item[1]["points"],
            -(item[1]["gf"] - item[1]["ga"]),
            -item[1]["gf"],
            item[0],
        ),
    )
    return {team: index for index, (team, _) in enumerate(ordered, start=1)}


def _lag_value(history: list[dict[str, Any]], lag: int, key: str) -> float:
    if len(history) < lag:
        return np.nan
    return float(history[-lag][key])


LAG3_MATCH_COLUMNS = []
for side in ("home", "away"):
    for lag in (1, 2, 3):
        LAG3_MATCH_COLUMNS.extend(
            [
                f"{side}_pts_lag{lag}",
                f"{side}_gf_lag{lag}",
                f"{side}_ga_lag{lag}",
                f"{side}_opp_rank_lag{lag}",
            ]
        )


def build_independent_match_table(matches: pd.DataFrame) -> pd.DataFrame:
    promoted = promoted_teams(matches)
    previous_final_rank: dict[str, int] = {}
    last_date: dict[str, pd.Timestamp] = {}
    rows = []

    matches = matches.sort_values(["Date", "season", "HomeTeam"]).reset_index(drop=True)
    for season, season_matches in matches.groupby("season", sort=True):
        teams = sorted(set(season_matches["HomeTeam"]).union(season_matches["AwayTeam"]))
        table = {
            team: {"played": 0, "points": 0, "gf": 0, "ga": 0}
            for team in teams
        }
        season_promoted = promoted.get(season, set())
        season_history: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for _, match in season_matches.sort_values(["Date", "HomeTeam"]).iterrows():
            home = match["HomeTeam"]
            away = match["AwayTeam"]
            home_played = int(table[home]["played"])
            away_played = int(table[away]["played"])
            gameweek = max(home_played, away_played) + 1
            live_ranks = _table_ranks(table)
            ranks = {}
            for team in teams:
                if table[team]["played"] == 0:
                    if team in previous_final_rank:
                        ranks[team] = previous_final_rank[team]
                    elif team in season_promoted:
                        ranks[team] = 18
                    else:
                        ranks[team] = live_ranks[team]
                else:
                    ranks[team] = live_ranks[team]

            def rest_days(team: str) -> float:
                if team not in last_date or pd.isna(match["Date"]) or pd.isna(last_date[team]):
                    return np.nan
                days = float((match["Date"] - last_date[team]).days)
                # A gap longer than a normal mid-season break is treated as a summer/return rest.
                if days > 120:
                    return 80.0
                return days

            row = {
                "season": season,
                "date": match["Date"],
                "home_team": home,
                "away_team": away,
                "home_big6": int(home in BIG_SIX),
                "away_big6": int(away in BIG_SIX),
                "home_promoted": int(home in season_promoted),
                "away_promoted": int(away in season_promoted),
                "home_rest_days": rest_days(home),
                "away_rest_days": rest_days(away),
                "home_rank_now": ranks[home],
                "away_rank_now": ranks[away],
                "home_opp_rank_now": ranks[away],
                "away_opp_rank_now": ranks[home],
                "home_played": home_played,
                "away_played": away_played,
                "gameweek": gameweek,
                "home_goals": int(match["FTHG"]),
                "away_goals": int(match["FTAG"]),
                "result": match["FTR"],
                "odds_home_prob": _implied_probs(match["odds_home"], match["odds_draw"], match["odds_away"])[0],
                "odds_draw_prob": _implied_probs(match["odds_home"], match["odds_draw"], match["odds_away"])[1],
                "odds_away_prob": _implied_probs(match["odds_home"], match["odds_draw"], match["odds_away"])[2],
            }
            for lag in (1, 2, 3):
                # First 3 gameweeks do not yet have a full current-season last-3 history.
                if gameweek <= 3:
                    row[f"home_pts_lag{lag}"] = np.nan
                    row[f"home_gf_lag{lag}"] = np.nan
                    row[f"home_ga_lag{lag}"] = np.nan
                    row[f"home_opp_rank_lag{lag}"] = np.nan
                    row[f"away_pts_lag{lag}"] = np.nan
                    row[f"away_gf_lag{lag}"] = np.nan
                    row[f"away_ga_lag{lag}"] = np.nan
                    row[f"away_opp_rank_lag{lag}"] = np.nan
                else:
                    row[f"home_pts_lag{lag}"] = _lag_value(season_history[home], lag, "points")
                    row[f"home_gf_lag{lag}"] = _lag_value(season_history[home], lag, "gf")
                    row[f"home_ga_lag{lag}"] = _lag_value(season_history[home], lag, "ga")
                    row[f"home_opp_rank_lag{lag}"] = _lag_value(season_history[home], lag, "opp_rank")
                    row[f"away_pts_lag{lag}"] = _lag_value(season_history[away], lag, "points")
                    row[f"away_gf_lag{lag}"] = _lag_value(season_history[away], lag, "gf")
                    row[f"away_ga_lag{lag}"] = _lag_value(season_history[away], lag, "ga")
                    row[f"away_opp_rank_lag{lag}"] = _lag_value(season_history[away], lag, "opp_rank")
            rows.append(row)

            home_goals = int(match["FTHG"])
            away_goals = int(match["FTAG"])
            season_history[home].append(
                {
                    "points": _points(match["FTR"], True),
                    "gf": home_goals,
                    "ga": away_goals,
                    "opp_rank": ranks[away],
                }
            )
            season_history[away].append(
                {
                    "points": _points(match["FTR"], False),
                    "gf": away_goals,
                    "ga": home_goals,
                    "opp_rank": ranks[home],
                }
            )
            last_date[home] = match["Date"]
            last_date[away] = match["Date"]
            table[home]["played"] += 1
            table[away]["played"] += 1
            table[home]["gf"] += home_goals
            table[home]["ga"] += away_goals
            table[away]["gf"] += away_goals
            table[away]["ga"] += home_goals
            table[home]["points"] += _points(match["FTR"], True)
            table[away]["points"] += _points(match["FTR"], False)

        previous_final_rank = _table_ranks(table)

    return pd.DataFrame(rows)


def train_independent_match_models(train: pd.DataFrame) -> dict[str, Any]:
    x_train = train[INDEPENDENT_MATCH_FEATURES]
    home_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
    away_model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
    result_model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
    home_model.fit(x_train, train["home_goals"])
    away_model.fit(x_train, train["away_goals"])
    result_model.fit(x_train, train["result"])
    return {"home": home_model, "away": away_model, "result": result_model, "columns": INDEPENDENT_MATCH_FEATURES}
