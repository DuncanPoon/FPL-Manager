"""Render the FPL website into docs/ for GitHub Pages."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analytics import (  # noqa: E402
    league_standings,
    previous_gameweek_summary,
    season_context,
    season_trends,
)
from app.main import format_utc  # noqa: E402
from app.models import predict_players, train_player_model  # noqa: E402
from app.season_predictions import evaluate_current_season  # noqa: E402
from app.store import load_from_disk, refresh_from_api, snapshot  # noqa: E402

DOCS = PROJECT_ROOT / "docs"
TEMPLATES = PROJECT_ROOT / "templates"


def static_context(current_page: str) -> dict:
    data = snapshot()
    context = season_context(data["bootstrap"], data["fixtures"])
    next_event = context["next_open"]
    return {
        "data": data,
        "loaded_at": data["loaded_at"],
        "refreshed_at": data["refreshed_at"],
        "current_gw": context["current"]["id"],
        "last_finished_gw": context["last_finished"]["id"],
        "next_gw": next_event["id"],
        "next_deadline": next_event.get("deadline_time"),
        "managers": context["total_managers"],
        "current_page": current_page,
        "asset_prefix": "static",
        "home_href": "index.html",
        "gameweek_href": "gameweek.html",
        "trends_href": "trends.html",
        "matches_href": "matches.html",
        "players_href": "players.html",
    }


def main() -> None:
    load_from_disk()
    try:
        previous_complete = season_context(snapshot()["bootstrap"], snapshot()["fixtures"])["last_finished"]["id"]
        refresh_from_api(include_histories=False)
        current_complete = season_context(snapshot()["bootstrap"], snapshot()["fixtures"])["last_finished"]["id"]
        if current_complete > previous_complete:
            refresh_from_api(include_histories=True)
    except Exception as exc:  # noqa: BLE001
        print(f"Refresh failed, building from cached snapshot: {exc}")

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES)),
        autoescape=select_autoescape(["html"]),
    )
    env.filters["utc"] = format_utc

    if DOCS.exists():
        shutil.rmtree(DOCS)
    DOCS.mkdir(parents=True)
    shutil.copytree(PROJECT_ROOT / "static", DOCS / "static")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    pages = {
        "standings": ("standings.html", "index.html"),
        "gameweek": ("gameweek.html", "gameweek.html"),
        "trends": ("trends.html", "trends.html"),
        "matches": ("matches.html", "matches.html"),
        "players": ("players.html", "players.html"),
    }

    standings_ctx = static_context("standings")
    data = standings_ctx.pop("data")
    standings_ctx["standings"] = league_standings(data["bootstrap"], data["fixtures"])

    gameweek_ctx = static_context("gameweek")
    gameweek_ctx.pop("data")
    gameweek_ctx["summary"] = previous_gameweek_summary(
        data["bootstrap"], data["live"], gameweek_ctx["last_finished_gw"]
    )

    trends_ctx = static_context("trends")
    trends_ctx.pop("data")
    trends_ctx["trends"] = season_trends(
        data["bootstrap"], data["histories"], trends_ctx["last_finished_gw"]
    )

    matches_ctx = static_context("matches")
    matches_ctx.pop("data")
    report = evaluate_current_season(data["bootstrap"], data["fixtures"])
    matches_ctx["season_metrics"] = report["season_metrics"]
    matches_ctx["gameweeks"] = report["gameweeks"]

    players_ctx = static_context("players")
    players_ctx.pop("data")
    trained = train_player_model(data["bootstrap"], data["histories"], data["fixtures"])
    players_ctx["predictions"] = predict_players(
        data["bootstrap"], data["fixtures"], trained, players_ctx["next_gw"]
    )

    rendered = {
        "standings": standings_ctx,
        "gameweek": gameweek_ctx,
        "trends": trends_ctx,
        "matches": matches_ctx,
        "players": players_ctx,
    }

    for page, (template_name, output_name) in pages.items():
        html = env.get_template(template_name).render(**rendered[page])
        (DOCS / output_name).write_text(html, encoding="utf-8")
        print(f"Wrote {output_name}")

    print(f"Static site ready in {DOCS}")


if __name__ == "__main__":
    main()
