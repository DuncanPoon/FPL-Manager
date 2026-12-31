"""Starting-XI FPL features known before kickoff."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FPL_HISTORY = PROJECT_ROOT / "data" / "fpl_history"
RAW = PROJECT_ROOT / "data" / "raw"
HIST = PROJECT_ROOT / "data" / "historical"
CACHE = PROJECT_ROOT / "data" / "models" / "fpl_lineup_features.csv"

SEASON_FOLDERS = {
    "1617": "2016-17",
    "1718": "2017-18",
    "1819": "2018-19",
    "1920": "2019-20",
    "2021": "2020-21",
    "2122": "2021-22",
    "2223": "2022-23",
    "2324": "2023-24",
    "2425": "2024-25",
    "2526": "2025-26",
    "2627": "2026-27",
}

FPL_TO_FOOTBALL_DATA = {
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
    "Coventry City": "Coventry",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Sheffield Utd": "Sheffield United",
}

POSITION_FROM_TYPE = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

XI_FIELDS = [
    "xi_value",
    "xi_value_trend",
    "xi_form",
    "xi_ppg",
    "xi_ict",
    "xi_selected",
    "xi_xp",
    "xi_gk_value",
    "xi_def_value",
    "xi_mid_value",
    "xi_fwd_value",
    "xi_missing_value",
    "xi_starters",
    "xi_changes",
]

FPL_LINEUP_FEATURES = (
    [f"home_{field}" for field in XI_FIELDS]
    + [f"away_{field}" for field in XI_FIELDS]
    + ["xi_value_diff", "xi_form_diff", "xi_value_trend_diff", "xi_changes_diff"]
)


def football_data_name(name: str) -> str:
    return FPL_TO_FOOTBALL_DATA.get(str(name), str(name))


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="latin-1")


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _football_matches() -> pd.DataFrame:
    from app.match_ml import load_historical_matches

    matches = load_historical_matches(HIST)
    matches["date"] = pd.to_datetime(matches["Date"]).dt.normalize()
    return matches


def _team_name_map(season: str) -> dict[int, str]:
    folder = FPL_HISTORY / SEASON_FOLDERS[season]
    teams_path = folder / "teams.csv"
    if teams_path.exists() and teams_path.stat().st_size > 20:
        teams = _read_csv(teams_path)
        return {int(row["id"]): football_data_name(row["name"]) for _, row in teams.iterrows()}
    return {}


def _player_lookup(season: str) -> tuple[dict[int, int], dict[int, str]]:
    players = _read_csv(FPL_HISTORY / SEASON_FOLDERS[season] / "players_raw.csv")
    team_ids = {}
    positions = {}
    for _, row in players.iterrows():
        player_id = int(row["id"])
        if pd.notna(row.get("team")):
            team_ids[player_id] = int(row["team"])
        if pd.notna(row.get("element_type")):
            positions[player_id] = POSITION_FROM_TYPE.get(int(row["element_type"]), "MID")
    return team_ids, positions


def _infer_team_names(season: str, football: pd.DataFrame) -> dict[int, str]:
    known = {team_id: football_data_name(name) for team_id, name in _team_name_map(season).items()}
    if len(known) == 20:
        return known
    season_matches = football[football["season"] == season]
    names = sorted(set(season_matches["HomeTeam"]).union(season_matches["AwayTeam"]))
    if len(names) == 20:
        # FPL team IDs are assigned alphabetically at the start of each season.
        return {index: name for index, name in enumerate(names, start=1)}
    return known


def _load_season_players(season: str, football: pd.DataFrame) -> pd.DataFrame:
    folder = FPL_HISTORY / SEASON_FOLDERS[season]
    frame = _read_csv(folder / "merged_gw.csv")
    team_ids, positions = _player_lookup(season)
    frame["element"] = pd.to_numeric(frame["element"], errors="coerce")
    frame = frame.dropna(subset=["element"]).copy()
    frame["element"] = frame["element"].astype(int)
    frame["team_id"] = frame["element"].map(team_ids)
    frame["team_name"] = pd.Series(pd.NA, index=frame.index, dtype="object")
    if "team" in frame.columns and frame["team"].dtype == object:
        frame["team_name"] = frame["team"].map(football_data_name)
    if "position" in frame.columns:
        frame["position"] = frame["position"].astype(str)
    else:
        frame["position"] = frame["element"].map(positions)
    frame["opponent_id"] = pd.to_numeric(frame["opponent_team"], errors="coerce")
    frame["kickoff_time"] = pd.to_datetime(frame["kickoff_time"], utc=True, errors="coerce")
    frame["date"] = frame["kickoff_time"].dt.tz_convert(None).dt.normalize()
    if "team" not in frame.columns:
        # players_raw stores the end-of-season club, so recover the match-day club by majority vote.
        side = ["date", "kickoff_time", "was_home", "opponent_id"]
        majority = (
            frame.groupby(side)["team_id"]
            .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else np.nan)
            .rename("fixture_team_id")
            .reset_index()
        )
        frame = frame.merge(majority, on=side, how="left")
        frame["team_id"] = frame["fixture_team_id"]
    frame["value"] = _to_float(frame["value"])
    frame["minutes"] = _to_float(frame["minutes"]).fillna(0)
    frame["total_points"] = _to_float(frame["total_points"]).fillna(0)
    frame["ict_index"] = _to_float(frame["ict_index"]) if "ict_index" in frame.columns else np.nan
    frame["selected"] = _to_float(frame["selected"]) if "selected" in frame.columns else np.nan
    frame["xp"] = _to_float(frame["xP"]) if "xP" in frame.columns else np.nan
    frame["was_home"] = frame["was_home"].astype(str).str.lower().isin(["true", "1"])
    frame["team_h_score"] = _to_float(frame["team_h_score"])
    frame["team_a_score"] = _to_float(frame["team_a_score"])
    if "starts" in frame.columns:
        frame["starts"] = _to_float(frame["starts"]).fillna(0)
        frame["has_starts"] = True
    else:
        frame["starts"] = np.nan
        frame["has_starts"] = False
    if "fixture" not in frame.columns:
        frame["fixture"] = frame.groupby(["date", "team_id", "was_home"]).ngroup()
    name_map = _infer_team_names(season, football)
    mapped_names = frame["team_id"].map(name_map)
    missing_name = frame["team_name"].isna() | (frame["team_name"] == "nan") | (frame["team_name"] == "")
    frame.loc[missing_name, "team_name"] = mapped_names[missing_name]
    frame["team_name"] = frame["team_name"].map(football_data_name)
    frame["opponent_name"] = frame["opponent_id"].map(name_map)
    frame["season"] = season
    frame["round"] = pd.to_numeric(frame.get("round", frame.get("GW")), errors="coerce")
    return frame.dropna(subset=["team_name", "date"])


def _load_current_season_from_api() -> pd.DataFrame:
    bootstrap_path = RAW / "bootstrap-static.json"
    fixtures_path = RAW / "fixtures.json"
    history_dir = RAW / "element-summary"
    if not bootstrap_path.exists() or not fixtures_path.exists() or not history_dir.exists():
        return pd.DataFrame()
    bootstrap = json.loads(bootstrap_path.read_text(encoding="utf-8"))
    fixtures = {item["id"]: item for item in json.loads(fixtures_path.read_text(encoding="utf-8"))}
    teams = {team["id"]: football_data_name(team["name"]) for team in bootstrap["teams"]}
    players = {
        player["id"]: {
            "team_id": player["team"],
            "team_name": teams[player["team"]],
            "position": POSITION_FROM_TYPE.get(player["element_type"], "MID"),
            "now_cost": player.get("now_cost"),
            "selected": player.get("selected_by_percent"),
            "form": player.get("form"),
            "xp": player.get("ep_this"),
        }
        for player in bootstrap["elements"]
    }
    rows = []
    seen_fixtures = set()
    for path in history_dir.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        player_id = int(path.stem)
        info = players.get(player_id)
        if not info:
            continue
        for item in payload.get("history", []):
            fixture = fixtures.get(item.get("fixture"), {})
            was_home = bool(item.get("was_home"))
            team_id = fixture.get("team_h") if was_home else fixture.get("team_a")
            opponent_id = fixture.get("team_a") if was_home else fixture.get("team_h")
            if team_id is None:
                team_id = info["team_id"]
                opponent_id = item.get("opponent_team")
            rows.append(
                {
                    "element": player_id,
                    "team_id": team_id,
                    "team_name": teams.get(team_id, info["team_name"]),
                    "position": info["position"],
                    "opponent_id": opponent_id,
                    "opponent_name": teams.get(opponent_id),
                    "fixture": item.get("fixture"),
                    "round": item.get("round"),
                    "kickoff_time": item.get("kickoff_time"),
                    "was_home": was_home,
                    "minutes": item.get("minutes", 0),
                    "starts": item.get("starts", 0),
                    "value": item.get("value"),
                    "total_points": item.get("total_points", 0),
                    "ict_index": item.get("ict_index"),
                    "selected": item.get("selected"),
                    "xp": np.nan,
                    "team_h_score": item.get("team_h_score"),
                    "team_a_score": item.get("team_a_score"),
                    "has_starts": True,
                    "season": "2627",
                }
            )
            if item.get("fixture") is not None:
                seen_fixtures.add(int(item["fixture"]))

    live_dir = RAW / "event-live"
    live_by_event = {}
    if live_dir.exists():
        for path in live_dir.glob("event-*-live.json"):
            event_id = int(path.stem.split("-")[1])
            live_by_event[event_id] = {
                element["id"]: element.get("stats") or {}
                for element in json.loads(path.read_text(encoding="utf-8")).get("elements", [])
            }

    for fixture in fixtures.values():
        fixture_id = fixture.get("id")
        event_id = fixture.get("event")
        if fixture_id in seen_fixtures or not event_id:
            continue
        if not (fixture.get("started") or fixture.get("finished") or fixture.get("finished_provisional")):
            continue
        live = live_by_event.get(int(event_id), {})
        if not live:
            continue
        starter_count = sum(int((stats or {}).get("starts") or 0) for stats in live.values())
        if starter_count < 16:
            continue
        home_id = fixture["team_h"]
        away_id = fixture["team_a"]
        for player_id, info in players.items():
            if info["team_id"] not in {home_id, away_id}:
                continue
            stats = live.get(player_id, {})
            was_home = info["team_id"] == home_id
            rows.append(
                {
                    "element": player_id,
                    "team_id": info["team_id"],
                    "team_name": info["team_name"],
                    "position": info["position"],
                    "opponent_id": away_id if was_home else home_id,
                    "opponent_name": teams[away_id if was_home else home_id],
                    "fixture": fixture_id,
                    "round": event_id,
                    "kickoff_time": fixture.get("kickoff_time"),
                    "was_home": was_home,
                    "minutes": stats.get("minutes", 0),
                    "starts": stats.get("starts", 0),
                    "value": info["now_cost"],
                    "total_points": stats.get("total_points", 0),
                    "ict_index": stats.get("ict_index"),
                    "selected": info["selected"],
                    "xp": info["xp"],
                    "team_h_score": fixture.get("team_h_score"),
                    "team_a_score": fixture.get("team_a_score"),
                    "has_starts": True,
                    "season": "2627",
                }
            )

    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["kickoff_time"] = pd.to_datetime(frame["kickoff_time"], utc=True, errors="coerce")
    frame["date"] = frame["kickoff_time"].dt.tz_convert(None).dt.normalize()
    frame["value"] = _to_float(frame["value"])
    frame["minutes"] = _to_float(frame["minutes"]).fillna(0)
    frame["starts"] = _to_float(frame["starts"]).fillna(0)
    frame["total_points"] = _to_float(frame["total_points"]).fillna(0)
    frame["ict_index"] = _to_float(frame["ict_index"])
    frame["selected"] = _to_float(frame["selected"])
    frame["xp"] = _to_float(frame["xp"])
    return frame.dropna(subset=["team_name", "date"])


def load_player_gameweeks() -> pd.DataFrame:
    football = _football_matches()
    frames = []
    for season in SEASON_FOLDERS:
        if season == "2627":
            current = _load_current_season_from_api()
            if not current.empty:
                frames.append(current)
                continue
        path = FPL_HISTORY / SEASON_FOLDERS[season] / "merged_gw.csv"
        if path.exists():
            frames.append(_load_season_players(season, football))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _add_pre_match_player_stats(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["season", "element", "kickoff_time", "round"]).copy()
    grouped = frame.groupby(["season", "element"], sort=False)
    frame["prev_value"] = grouped["value"].shift(1)
    frame["form"] = grouped["total_points"].transform(lambda series: series.shift(1).rolling(5, min_periods=1).mean())
    frame["ppg"] = grouped["total_points"].transform(lambda series: series.shift(1).expanding(min_periods=1).mean())
    frame["ict_form"] = grouped["ict_index"].transform(lambda series: series.shift(1).rolling(5, min_periods=1).mean())
    frame["value_trend"] = frame["value"] - frame["prev_value"]
    frame["prev_minutes"] = grouped["minutes"].shift(1)
    return frame


def _complete_xi(starters: pd.DataFrame, squad: pd.DataFrame) -> pd.DataFrame:
    starters = starters.drop_duplicates("element")
    if len(starters) > 11:
        sort_cols = [column for column in ["starts", "minutes", "value"] if column in starters.columns]
        starters = starters.sort_values(sort_cols, ascending=False).head(11)
    if len(starters) < 11:
        extra = squad[~squad["element"].isin(starters["element"])].sort_values("value", ascending=False)
        starters = pd.concat([starters, extra.head(11 - len(starters))], ignore_index=True)
    return starters


def _choose_starters(team_rows: pd.DataFrame, previous_ids: set[int] | None) -> pd.DataFrame:
    if bool(team_rows["has_starts"].iloc[0]) and float(team_rows["starts"].fillna(0).sum()) >= 8:
        starters = team_rows[team_rows["starts"] >= 1].copy()
        return _complete_xi(starters, team_rows)
    if previous_ids:
        proxy = team_rows[team_rows["element"].isin(previous_ids)].copy()
        if len(proxy) >= 8:
            return _complete_xi(proxy, team_rows)
    chosen = []
    for position, count in (("GK", 1), ("DEF", 4), ("MID", 4), ("FWD", 2)):
        block = team_rows[team_rows["position"] == position].sort_values("value", ascending=False).head(count)
        chosen.append(block)
    fallback = pd.concat(chosen, ignore_index=True) if chosen else team_rows.head(0)
    return _complete_xi(fallback, team_rows)


def _xi_summary(starters: pd.DataFrame, squad: pd.DataFrame, previous_starters: set[int] | None) -> dict[str, float]:
    if starters.empty:
        return {field: np.nan for field in XI_FIELDS}
    top11 = squad.sort_values("value", ascending=False).head(11)
    current_ids = set(starters["element"].astype(int))
    changes = np.nan if not previous_starters else float(len(current_ids - previous_starters))
    return {
        "xi_value": float(starters["value"].sum()),
        "xi_value_trend": float(starters["value_trend"].fillna(0).sum()),
        "xi_form": float(starters["form"].mean()) if starters["form"].notna().any() else np.nan,
        "xi_ppg": float(starters["ppg"].mean()) if starters["ppg"].notna().any() else np.nan,
        "xi_ict": float(starters["ict_form"].mean()) if starters["ict_form"].notna().any() else np.nan,
        "xi_selected": float(starters["selected"].mean()) if starters["selected"].notna().any() else np.nan,
        "xi_xp": float(starters["xp"].mean()) if starters["xp"].notna().any() else np.nan,
        "xi_gk_value": float(starters.loc[starters["position"] == "GK", "value"].sum()),
        "xi_def_value": float(starters.loc[starters["position"] == "DEF", "value"].sum()),
        "xi_mid_value": float(starters.loc[starters["position"] == "MID", "value"].sum()),
        "xi_fwd_value": float(starters.loc[starters["position"] == "FWD", "value"].sum()),
        "xi_missing_value": float(top11["value"].sum() - starters["value"].sum()),
        "xi_starters": float(len(starters)),
        "xi_changes": changes,
    }


def build_lineup_match_features(player_gw: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = load_player_gameweeks() if player_gw is None else player_gw.copy()
    if frame.empty:
        return pd.DataFrame()
    frame = _add_pre_match_player_stats(frame)
    rows = []
    previous_ids: dict[tuple[str, str], set[int]] = {}
    previous_starters: dict[tuple[str, str], set[int]] = {}
    keys = (
        frame[["season", "date", "kickoff_time", "team_name", "was_home", "fixture", "opponent_name"]]
        .drop_duplicates()
        .sort_values(["season", "kickoff_time", "team_name"])
    )
    grouped = {
        key: group
        for key, group in frame.groupby(["season", "fixture", "team_name", "was_home"], sort=False)
    }
    for item in keys.itertuples(index=False):
        team_rows = grouped.get((item.season, item.fixture, item.team_name, item.was_home))
        if team_rows is None or team_rows.empty:
            continue
        starters = _choose_starters(team_rows, previous_ids.get((item.season, item.team_name)))
        previous_minutes = team_rows[team_rows["minutes"] >= 60]["element"]
        if previous_minutes.empty:
            previous_minutes = starters["element"]
        previous_ids[(item.season, item.team_name)] = set(previous_minutes.astype(int))
        summary = _xi_summary(starters, team_rows, previous_starters.get((item.season, item.team_name)))
        previous_starters[(item.season, item.team_name)] = set(starters["element"].astype(int))
        rows.append(
            {
                "season": item.season,
                "date": item.date,
                "team": item.team_name,
                "opponent": item.opponent_name,
                "was_home": bool(item.was_home),
                **summary,
            }
        )
    team_features = pd.DataFrame(rows)
    if team_features.empty:
        return team_features
    home = team_features[team_features["was_home"]].copy()
    away = team_features[~team_features["was_home"]].copy()
    matches = home.merge(
        away,
        left_on=["season", "date", "team", "opponent"],
        right_on=["season", "date", "opponent", "team"],
        suffixes=("_home", "_away"),
    )
    out = pd.DataFrame(
        {
            "season": matches["season"],
            "date": matches["date"],
            "home_team": matches["team_home"],
            "away_team": matches["team_away"],
        }
    )
    for field in XI_FIELDS:
        out[f"home_{field}"] = matches[f"{field}_home"]
        out[f"away_{field}"] = matches[f"{field}_away"]
    out["xi_value_diff"] = out["home_xi_value"] - out["away_xi_value"]
    out["xi_form_diff"] = out["home_xi_form"] - out["away_xi_form"]
    out["xi_value_trend_diff"] = out["home_xi_value_trend"] - out["away_xi_value_trend"]
    out["xi_changes_diff"] = out["home_xi_changes"] - out["away_xi_changes"]
    return out.drop_duplicates(["season", "date", "home_team", "away_team"])


def _cache_is_fresh() -> bool:
    if not CACHE.exists():
        return False
    cache_mtime = CACHE.stat().st_mtime
    watched = [RAW / "fixtures.json", RAW / "bootstrap-static.json"]
    live_dir = RAW / "event-live"
    if live_dir.exists():
        watched.extend(live_dir.glob("event-*-live.json"))
    history_dir = RAW / "element-summary"
    if history_dir.exists():
        newest_history = max((path.stat().st_mtime for path in history_dir.glob("*.json")), default=0)
        if newest_history > cache_mtime:
            return False
    return all((not path.exists()) or path.stat().st_mtime <= cache_mtime for path in watched)


def lineup_feature_table(force: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not force and _cache_is_fresh():
        cached = pd.read_csv(CACHE)
        cached["date"] = pd.to_datetime(cached["date"]).dt.normalize()
        cached["season"] = cached["season"].astype(str)
        return cached
    table = build_lineup_match_features()
    if not table.empty:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(CACHE, index=False)
    return table


def attach_lineup_features(matches: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    lineup = lineup_feature_table(force=force)
    out = matches.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["season"] = out["season"].astype(str)
    if lineup.empty:
        for column in FPL_LINEUP_FEATURES:
            out[column] = np.nan
        return out
    lineup = lineup.copy()
    lineup["date"] = pd.to_datetime(lineup["date"]).dt.normalize()
    lineup["season"] = lineup["season"].astype(str)
    merged = out.merge(lineup, on=["season", "date", "home_team", "away_team"], how="left")
    missing = merged["home_xi_value"].isna()
    if missing.any():
        nearby = lineup.copy()
        for delta in (-1, 1):
            shifted = nearby.copy()
            shifted["date"] = shifted["date"] + pd.Timedelta(days=delta)
            filled = merged.loc[missing, ["season", "date", "home_team", "away_team"]].merge(
                shifted,
                on=["season", "date", "home_team", "away_team"],
                how="left",
            )
            still_missing = filled["home_xi_value"].isna()
            for column in FPL_LINEUP_FEATURES:
                values = filled[column].to_numpy()
                current = merged.loc[missing, column].to_numpy()
                merged.loc[missing, column] = np.where(pd.isna(current), values, current)
            missing = merged["home_xi_value"].isna()
            if not missing.any():
                break
    if missing.any():
        fallback = lineup.drop(columns=["date"]).drop_duplicates(["season", "home_team", "away_team"], keep="last")
        filled = merged.loc[missing, ["season", "home_team", "away_team"]].merge(
            fallback,
            on=["season", "home_team", "away_team"],
            how="left",
        )
        for column in FPL_LINEUP_FEATURES:
            merged.loc[missing, column] = filled[column].to_numpy()
    return merged
