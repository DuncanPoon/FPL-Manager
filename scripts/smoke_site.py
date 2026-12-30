"""Smoke-test standings, summaries, and prediction models from cached data."""

from app.analytics import league_standings, previous_gameweek_summary, season_context, season_trends
from app.models import predict_players, train_player_model
from app.season_predictions import evaluate_current_season
from app.store import load_from_disk, snapshot


def main() -> None:
    load_from_disk()
    data = snapshot()
    context = season_context(data["bootstrap"])
    last_gw = context["last_finished"]["id"]
    next_gw = (context["next"] or context["current"])["id"]

    standings = league_standings(data["bootstrap"], data["fixtures"])
    print("Standings leader:", standings[0]["name"], standings[0]["points"], "pts", "played", standings[0]["played"])
    print("Bottom:", standings[-1]["name"], standings[-1]["points"])

    summary = previous_gameweek_summary(data["bootstrap"], data["live"], last_gw)
    print("GW", last_gw, "top:", [(row["name"], row["points"]) for row in summary["top"][:5]])

    trends = season_trends(data["bootstrap"], data["histories"], last_gw)
    print("Trend players:", [player["name"] for player in trends["players"]])

    report = evaluate_current_season(data["bootstrap"], data["fixtures"])
    print("Season result accuracy:", report["season_metrics"]["result_accuracy"])
    print("Home goal success:", report["season_metrics"]["home_goal_success"])
    print("Away goal success:", report["season_metrics"]["away_goal_success"])
    print("Gameweeks:", [week["gameweek"] for week in report["gameweeks"]])

    trained = train_player_model(data["bootstrap"], data["histories"], data["fixtures"])
    print("Player model:", trained["metrics"])
    players = predict_players(data["bootstrap"], data["fixtures"], trained, next_gw)
    print("Top predicted:", [(row["name"], row["predicted_points"], row["fixture"]) for row in players["top"][:8]])


if __name__ == "__main__":
    main()
