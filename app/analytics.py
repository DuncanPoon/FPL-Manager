"""Standings, weekly summaries, and season trends from cached FPL data."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
STATUS_LABELS = {
    "a": "Available",
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Not available",
}


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def team_lookup(bootstrap: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {team["id"]: team for team in bootstrap["teams"]}


def player_lookup(bootstrap: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {player["id"]: player for player in bootstrap["elements"]}


def fixture_has_score(fixture: dict[str, Any]) -> bool:
    return fixture.get("team_h_score") is not None and fixture.get("team_a_score") is not None


def fixture_is_complete(fixture: dict[str, Any]) -> bool:
    return fixture_has_score(fixture) and bool(
        fixture.get("finished") or fixture.get("finished_provisional") or fixture.get("started")
    )


def completed_gameweek_ids(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]] | None = None) -> list[int]:
    finished = {int(event["id"]) for event in bootstrap["events"] if event.get("finished")}
    if fixtures:
        by_event: dict[int, list[dict[str, Any]]] = {}
        for fixture in fixtures:
            event_id = fixture.get("event")
            if event_id:
                by_event.setdefault(int(event_id), []).append(fixture)
        for event_id, rows in by_event.items():
            if rows and all(fixture_is_complete(fixture) for fixture in rows):
                finished.add(event_id)
    return sorted(finished)


def next_open_gameweek(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    events = {int(event["id"]): event for event in bootstrap["events"]}
    open_ids = sorted(
        {
            int(fixture["event"])
            for fixture in fixtures
            if fixture.get("event") and not fixture_has_score(fixture)
        }
    )
    if open_ids:
        return events[open_ids[0]]
    nxt = next((event for event in bootstrap["events"] if event.get("is_next")), None)
    current = next(event for event in bootstrap["events"] if event.get("is_current"))
    return nxt or current


def season_context(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    events = bootstrap["events"]
    current = next(event for event in events if event["is_current"])
    nxt = next((event for event in events if event["is_next"]), None)
    previous = next((event for event in events if event["is_previous"]), None)
    completed_ids = completed_gameweek_ids(bootstrap, fixtures)
    last_finished_id = completed_ids[-1] if completed_ids else current["id"]
    last_finished = next(event for event in events if event["id"] == last_finished_id)
    next_open = next_open_gameweek(bootstrap, fixtures) if fixtures is not None else (nxt or current)
    return {
        "current": current,
        "next": nxt,
        "previous": previous,
        "last_finished": last_finished,
        "next_open": next_open,
        "total_managers": bootstrap.get("total_players"),
    }


def league_standings(bootstrap: dict[str, Any], fixtures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    teams = team_lookup(bootstrap)
    table = {
        team_id: {
            "id": team_id,
            "name": team["name"],
            "short_name": team["short_name"],
            "played": 0,
            "win": 0,
            "draw": 0,
            "loss": 0,
            "gf": 0,
            "ga": 0,
            "gd": 0,
            "points": 0,
            "form": [],
        }
        for team_id, team in teams.items()
    }

    finished = [
        fixture
        for fixture in fixtures
        if fixture_is_complete(fixture)
    ]
    finished.sort(key=lambda fixture: (fixture.get("event") or 0, fixture.get("kickoff_time") or ""))

    for fixture in finished:
        home = table[fixture["team_h"]]
        away = table[fixture["team_a"]]
        home_goals = int(fixture["team_h_score"])
        away_goals = int(fixture["team_a_score"])

        home["played"] += 1
        away["played"] += 1
        home["gf"] += home_goals
        home["ga"] += away_goals
        away["gf"] += away_goals
        away["ga"] += home_goals

        if home_goals > away_goals:
            home["win"] += 1
            home["points"] += 3
            away["loss"] += 1
            home["form"].append("W")
            away["form"].append("L")
        elif home_goals < away_goals:
            away["win"] += 1
            away["points"] += 3
            home["loss"] += 1
            home["form"].append("L")
            away["form"].append("W")
        else:
            home["draw"] += 1
            away["draw"] += 1
            home["points"] += 1
            away["points"] += 1
            home["form"].append("D")
            away["form"].append("D")

    rows = list(table.values())
    for row in rows:
        row["gd"] = row["gf"] - row["ga"]
        row["form"] = row["form"][-5:]

    rows.sort(key=lambda row: (-row["points"], -row["gd"], -row["gf"], row["name"]))
    for index, row in enumerate(rows, start=1):
        row["position"] = index
    return rows


def previous_gameweek_summary(
    bootstrap: dict[str, Any],
    live: dict[int, dict[str, Any]],
    last_finished_id: int,
    limit: int = 20,
) -> dict[str, Any]:
    players = player_lookup(bootstrap)
    teams = team_lookup(bootstrap)
    payload = live.get(last_finished_id) or {"elements": []}
    rows = []
    for item in payload.get("elements", []):
        player = players.get(item["id"])
        if not player:
            continue
        stats = item.get("stats") or {}
        rows.append(
            {
                "id": player["id"],
                "name": player["web_name"],
                "full_name": f"{player['first_name']} {player['second_name']}",
                "team": teams[player["team"]]["short_name"],
                "position": POSITIONS.get(player["element_type"], "?"),
                "price": player["now_cost"] / 10,
                "minutes": stats.get("minutes", 0),
                "goals": stats.get("goals_scored", 0),
                "assists": stats.get("assists", 0),
                "clean_sheets": stats.get("clean_sheets", 0),
                "bonus": stats.get("bonus", 0),
                "bps": stats.get("bps", 0),
                "points": stats.get("total_points", 0),
                "xg": _to_float(stats.get("expected_goals")),
                "xa": _to_float(stats.get("expected_assists")),
            }
        )

    rows.sort(key=lambda row: (-row["points"], -row["bps"], row["name"]))
    top = rows[:limit]
    by_position = {}
    for position in ["GKP", "DEF", "MID", "FWD"]:
        by_position[position] = [row for row in rows if row["position"] == position][:5]
    return {"gameweek": last_finished_id, "top": top, "by_position": by_position}


def season_trends(
    bootstrap: dict[str, Any],
    histories: dict[int, dict[str, Any]],
    last_finished_id: int,
    limit: int = 8,
) -> dict[str, Any]:
    teams = team_lookup(bootstrap)
    ranked = sorted(bootstrap["elements"], key=lambda player: (-player["total_points"], player["web_name"]))
    top_players = ranked[:limit]
    gameweeks = list(range(1, last_finished_id + 1))
    series = []

    for player in top_players:
        history = histories.get(player["id"], {}).get("history", [])
        points_by_gw = defaultdict(int)
        minutes_by_gw = defaultdict(int)
        for row in history:
            round_id = int(row["round"])
            points_by_gw[round_id] += int(row["total_points"])
            minutes_by_gw[round_id] += int(row["minutes"])
        weekly = [points_by_gw.get(gw, 0) for gw in gameweeks]
        cumulative = []
        running = 0
        for value in weekly:
            running += value
            cumulative.append(running)
        series.append(
            {
                "id": player["id"],
                "name": player["web_name"],
                "team": teams[player["team"]]["short_name"],
                "position": POSITIONS.get(player["element_type"], "?"),
                "total_points": player["total_points"],
                "price": player["now_cost"] / 10,
                "form": _to_float(player["form"]),
                "weekly": weekly,
                "cumulative": cumulative,
                "minutes": [minutes_by_gw.get(gw, 0) for gw in gameweeks],
            }
        )

    return {"gameweeks": gameweeks, "players": series}
