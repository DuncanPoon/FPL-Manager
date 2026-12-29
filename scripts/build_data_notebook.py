"""Create the collected-data exploration notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_collected_fpl_data.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


cells = [
    md(
        """
# Collected Fantasy Premier League data

This notebook inspects the snapshot saved from `https://fantasy.premierleague.com/api/`.
It is a frozen copy of the live 2026/27 season, taken after Gameweek 17.

The live website should **not** call FPL every time a user opens a page.
A scheduled job should refresh this snapshot, store it, and let the site read the stored copy.
"""
    ),
    md("## 1. Setup"),
    code(
        """
from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data" / "raw" / "bootstrap-static.json").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

RAW = PROJECT_ROOT / "data" / "raw"
INVENTORY = PROJECT_ROOT / "data" / "inventory"

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 120)
pd.set_option("display.max_rows", 30)

print("Project root:", PROJECT_ROOT)
print("Raw data folder:", RAW)
"""
    ),
    md("## 2. What files were collected"),
    code(
        """
probe = json.loads((INVENTORY / "endpoint_probe.json").read_text(encoding="utf-8"))
download = json.loads((INVENTORY / "element_summary_download.json").read_text(encoding="utf-8"))

file_rows = []
for path in sorted(RAW.rglob("*")):
    if path.is_file():
        file_rows.append(
            {
                "file": str(path.relative_to(RAW)).replace("\\\\", "/"),
                "size_kb": round(path.stat().st_size / 1024, 1),
            }
        )

files = pd.DataFrame(file_rows)
print("Snapshot fetched at:", probe["fetched_at"])
print("Player histories downloaded:", download["saved"], "/", download["requested"])
print("Failed player downloads:", download["failed"])
print("Raw files:", len(files))
print("Total raw size MB:", round(files["size_kb"].sum() / 1024, 2))
files.head(20)
"""
    ),
    code(
        """
folder_summary = (
    files.assign(folder=files["file"].str.split("/").str[0])
    .groupby("folder", as_index=False)
    .agg(files=("file", "count"), size_kb=("size_kb", "sum"))
    .sort_values("size_kb", ascending=False)
)
folder_summary["size_mb"] = (folder_summary["size_kb"] / 1024).round(2)
folder_summary
"""
    ),
    md("## 3. Which API endpoints worked"),
    code(
        """
endpoints = pd.DataFrame(probe["endpoints"])[
    ["path", "status", "ok", "bytes", "elapsed_ms", "cors"]
]
endpoints["path"] = endpoints["path"].replace("", "(base URL /api/)")
print(endpoints["status"].value_counts(dropna=False).rename("count"))
endpoints
"""
    ),
    md(
        """
Public endpoints returned JSON with no API key.
Login-only endpoints such as `my-team/` returned 403.
The API root, `bootstrap-dynamic/`, and `set-piece-notes/` returned 404.
No response included a CORS header, so a browser cannot call FPL directly.
"""
    ),
    md("## 4. Season snapshot"),
    code(
        """
boot = json.loads((RAW / "bootstrap-static.json").read_text(encoding="utf-8"))
players = pd.DataFrame(boot["elements"])
teams = pd.DataFrame(boot["teams"])
events = pd.DataFrame(boot["events"])
fixtures = pd.DataFrame(json.loads((RAW / "fixtures.json").read_text(encoding="utf-8")))

current = events.loc[events["is_current"]].iloc[0]
nxt = events.loc[events["is_next"]].iloc[0]

season = pd.Series(
    {
        "managers": boot["total_players"],
        "players": len(players),
        "teams": len(teams),
        "gameweeks": len(events),
        "finished_gameweeks": int(events["finished"].sum()),
        "fixtures": len(fixtures),
        "finished_fixtures": int(fixtures["finished"].sum()),
        "current_gameweek": int(current["id"]),
        "next_gameweek": int(nxt["id"]),
        "next_deadline_utc": nxt["deadline_time"],
        "gw17_average_score": int(current["average_entry_score"]),
        "gw17_highest_score": int(current["highest_score"]),
    }
)
season
"""
    ),
    md("## 5. Players"),
    code(
        """
position_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
status_map = {
    "a": "Available",
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Not available",
}

players = players.copy()
players["position"] = players["element_type"].map(position_map)
players["status_label"] = players["status"].map(status_map).fillna(players["status"])
players["price"] = players["now_cost"] / 10
players["team_name"] = players["team"].map(teams.set_index("id")["short_name"])

numeric_as_string = [
    "form",
    "points_per_game",
    "selected_by_percent",
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "ict_index",
    "influence",
    "creativity",
    "threat",
    "ep_next",
    "ep_this",
    "value_form",
    "value_season",
]
for column in numeric_as_string:
    players[column] = pd.to_numeric(players[column], errors="coerce")

print("Player fields:", players.shape[1])
print("Positions:")
print(players["position"].value_counts().reindex(["GKP", "DEF", "MID", "FWD"]))
print("\\nAvailability:")
print(players["status_label"].value_counts())
players[
    [
        "id",
        "web_name",
        "team_name",
        "position",
        "price",
        "total_points",
        "form",
        "minutes",
        "goals_scored",
        "assists",
        "expected_goals",
        "expected_assists",
        "selected_by_percent",
        "status_label",
        "ep_next",
    ]
].sort_values("total_points", ascending=False).head(15)
"""
    ),
    code(
        """
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

players["position"].value_counts().reindex(["GKP", "DEF", "MID", "FWD"]).plot(
    kind="bar", ax=axes[0], color="#37003c"
)
axes[0].set_title("Players by position")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=0)

players["status_label"].value_counts().plot(kind="bar", ax=axes[1], color="#00ff85")
axes[1].set_title("Availability")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=30)

axes[2].hist(players["total_points"], bins=25, color="#04f5ff", edgecolor="white")
axes[2].set_title("Season points distribution")
axes[2].set_xlabel("Total points")

fig.tight_layout()
plt.show()
"""
    ),
    md("## 6. Teams"),
    code(
        """
team_view = teams[
    [
        "id",
        "name",
        "short_name",
        "played",
        "win",
        "draw",
        "loss",
        "points",
        "position",
        "strength_overall_home",
        "strength_overall_away",
        "strength_attack_home",
        "strength_attack_away",
        "strength_defence_home",
        "strength_defence_away",
        "strength",
        "form",
    ]
].sort_values("position")
print("Team strength and form are currently empty:", teams["strength"].isna().all(), teams["form"].isna().all())
team_view
"""
    ),
    md("## 7. Gameweeks"),
    code(
        """
events[
    [
        "id",
        "name",
        "deadline_time",
        "finished",
        "is_previous",
        "is_current",
        "is_next",
        "average_entry_score",
        "highest_score",
        "most_captained",
        "most_selected",
        "transfers_made",
    ]
]
"""
    ),
    code(
        """
finished_events = events.loc[events["finished"]].copy()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(finished_events["id"], finished_events["average_entry_score"], marker="o", label="Average score")
ax.plot(finished_events["id"], finished_events["highest_score"], marker="o", label="Highest score")
ax.set_title("Gameweek scores so far")
ax.set_xlabel("Gameweek")
ax.set_ylabel("Points")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
"""
    ),
    md("## 8. Fixtures"),
    code(
        """
fixture_view = fixtures.merge(
    teams[["id", "short_name"]].rename(columns={"id": "team_h", "short_name": "home"}),
    on="team_h",
).merge(
    teams[["id", "short_name"]].rename(columns={"id": "team_a", "short_name": "away"}),
    on="team_a",
)
print("Finished fixtures:", int(fixtures["finished"].sum()))
print("Unfinished fixtures:", int((~fixtures["finished"]).sum()))
print("Gameweeks with a blank event id:", int(fixtures["event"].isna().sum()))
fixture_view[
    [
        "id",
        "event",
        "kickoff_time",
        "home",
        "away",
        "team_h_score",
        "team_a_score",
        "team_h_difficulty",
        "team_a_difficulty",
        "finished",
    ]
].head(12)
"""
    ),
    code(
        """
upcoming = fixture_view.loc[~fixture_view["finished"], ["event", "home", "away", "team_h_difficulty", "team_a_difficulty"]]
print("Next gameweek fixtures:")
upcoming.loc[upcoming["event"] == int(nxt["id"])]
"""
    ),
    md("## 9. Player match history"),
    code(
        """
history_frames = []
past_frames = []
for path in sorted((RAW / "element-summary").glob("*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    player_id = int(path.stem)
    if payload.get("history"):
        hist = pd.DataFrame(payload["history"])
        hist["player_id"] = player_id
        history_frames.append(hist)
    if payload.get("history_past"):
        past = pd.DataFrame(payload["history_past"])
        past["player_id"] = player_id
        past_frames.append(past)

history = pd.concat(history_frames, ignore_index=True)
history_past = pd.concat(past_frames, ignore_index=True) if past_frames else pd.DataFrame()

for column in [
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
    "ict_index",
    "influence",
    "creativity",
    "threat",
]:
    history[column] = pd.to_numeric(history[column], errors="coerce")

print("Match rows this season:", len(history))
print("Players with match history:", history["player_id"].nunique())
print("Past-season rows:", len(history_past))
print("Players with past-season rows:", history_past["player_id"].nunique() if len(history_past) else 0)
print("History columns:", list(history.columns))
history.head()
"""
    ),
    code(
        """
rows_by_gw = history.groupby("round").size().rename("player_match_rows")
rows_by_gw.plot(kind="bar", figsize=(10, 4), color="#37003c", title="Player-match rows by gameweek")
plt.xlabel("Gameweek")
plt.ylabel("Rows")
plt.tight_layout()
plt.show()
rows_by_gw
"""
    ),
    code(
        """
haaland_id = int(players.loc[players["web_name"] == "Haaland", "id"].iloc[0])
haaland = history.loc[history["player_id"] == haaland_id].sort_values("round")
haaland = haaland.merge(
    teams[["id", "short_name"]].rename(columns={"id": "opponent_team", "short_name": "opponent"}),
    on="opponent_team",
    how="left",
)
haaland[
    [
        "round",
        "opponent",
        "was_home",
        "minutes",
        "goals_scored",
        "assists",
        "expected_goals",
        "bonus",
        "total_points",
        "value",
        "selected",
    ]
]
"""
    ),
    md("## 10. Past seasons"),
    code(
        """
if history_past.empty:
    print("No past-season rows found.")
else:
    season_counts = (
        history_past.groupby("season_name")
        .agg(players=("player_id", "nunique"), avg_points=("total_points", "mean"))
        .reset_index()
    )
    display(season_counts)
    history_past.loc[history_past["player_id"] == haaland_id, [
        "season_name",
        "start_cost",
        "end_cost",
        "total_points",
        "minutes",
        "goals_scored",
        "assists",
        "expected_goals",
    ]]
"""
    ),
    md("## 11. Live gameweek data"),
    code(
        """
live_rows = []
for path in sorted((RAW / "event-live").glob("event-*-live.json")):
    gw = int(path.stem.split("-")[1])
    payload = json.loads(path.read_text(encoding="utf-8"))
    live_rows.append({"gameweek": gw, "players": len(payload.get("elements", []))})

live_index = pd.DataFrame(live_rows).sort_values("gameweek").reset_index(drop=True)
gw17 = json.loads((RAW / "event-17-live.json").read_text(encoding="utf-8"))
gw17_stats = pd.json_normalize(gw17["elements"])
print("GW18 live payload is empty until matches start.")
print("GW17 live columns:", list(gw17_stats.columns)[:12], "...")
live_index
"""
    ),
    code(
        """
gw17_points = gw17_stats[["id", "stats.total_points", "stats.minutes", "stats.goals_scored", "stats.assists", "stats.bonus"]].rename(
    columns={
        "id": "player_id",
        "stats.total_points": "gw17_points",
        "stats.minutes": "minutes",
        "stats.goals_scored": "goals",
        "stats.assists": "assists",
        "stats.bonus": "bonus",
    }
)
gw17_points = gw17_points.merge(
    players[["id", "web_name", "team_name", "position"]],
    left_on="player_id",
    right_on="id",
    how="left",
)
gw17_points.sort_values("gw17_points", ascending=False).head(10)[
    ["web_name", "team_name", "position", "minutes", "goals", "assists", "bonus", "gw17_points"]
]
"""
    ),
    md("## 12. Fields that need cleaning before modeling"),
    code(
        """
quality = pd.Series(
    {
        "players": len(players),
        "null chance_of_playing_next_round": int(players["chance_of_playing_next_round"].isna().sum()),
        "null birth_date": int(players["birth_date"].isna().sum()),
        "squad_number always null": bool(players["squad_number"].isna().all()),
        "string-like numeric fields": ", ".join(numeric_as_string),
        "team strength empty": bool(teams["strength"].isna().all()),
        "history rows": len(history),
        "double gameweek extra rows": int(len(history) - history[["player_id", "round"]].drop_duplicates().shape[0]),
    }
)
quality
"""
    ),
    md(
        """
## 13. What this means for the live website

The collected files are enough to train a weekly player model:

- player attributes and availability from `bootstrap-static`
- upcoming opponents and difficulty from `fixtures`
- match-level training rows from `element-summary`
- official weekly points from `event/{gw}/live`

For a live site, refresh should happen on a schedule, not when a user opens the app:

1. Every 10-15 minutes: `bootstrap-static`, `fixtures`, `event-status`
2. During live matches: `event/{current_gw}/live`
3. After a gameweek is checked: all `element-summary/{id}` histories
4. The website reads the stored snapshot or database, never FPL directly

Fetching everything on page load would be slow, would repeat 700+ requests per visitor, and could get the site blocked by FPL.
"""
    ),
]


def main() -> None:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    NOTEBOOK.write_text(nbf.writes(notebook), encoding="utf-8")
    print(f"Wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
