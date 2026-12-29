"""Smoke-test standings, summaries, and prediction models from cached data."""

from app.analytics import league_standings, previous_gameweek_summary, season_context, season_trends
from app.models import predict_matches, predict_players, train_player_model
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

    matches = predict_matches(data["bootstrap"], data["fixtures"], next_gw)
    print("Match predictions:", len(matches))
    for match in matches[:3]:
        print(f"  {match['home_short']} {match['predicted_home']}-{match['predicted_away']} {match['away_short']}")

    trained = train_player_model(data["bootstrap"], data["histories"], data["fixtures"])
    print("Player model:", trained["metrics"])
    players = predict_players(data["bootstrap"], data["fixtures"], trained, next_gw)
    print("Top predicted:", [(row["name"], row["predicted_points"], row["fixture"]) for row in players["top"][:8]])


if __name__ == "__main__":
    main()
