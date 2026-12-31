"""FastAPI website for standings, weekly summaries, trends, and predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.analytics import (
    league_standings,
    previous_gameweek_summary,
    season_context,
    season_trends,
)
from app.models import predict_players, train_player_model
from app.season_predictions import evaluate_current_season
from app.store import load_from_disk, refresh_from_api, snapshot, start_refresh_loop

PROJECT_ROOT = Path(__file__).resolve().parents[1]
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))


def format_utc(value: Any) -> str:
    if not value:
        return "TBC"
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return str(value)
    return parsed.strftime("%d %b %Y, %H:%M UTC")


templates.env.filters["utc"] = format_utc

_cache: dict[str, Any] = {"model": None, "model_key": None}


def _model_key(data: dict[str, Any]) -> str:
    context = season_context(data["bootstrap"], data["fixtures"])
    return f"{context['last_finished']['id']}:{data['loaded_at']}:{len(data['histories'])}"


def get_trained_model(data: dict[str, Any]) -> dict[str, Any]:
    key = _model_key(data)
    if _cache["model"] is None or _cache["model_key"] != key:
        _cache["model"] = train_player_model(data["bootstrap"], data["histories"], data["fixtures"])
        _cache["model_key"] = key
    return _cache["model"]


def page_context(request: Request, current_page: str) -> dict[str, Any]:
    data = snapshot()
    context = season_context(data["bootstrap"], data["fixtures"])
    next_event = context["next_open"]
    return {
        "request": request,
        "loaded_at": data["loaded_at"],
        "refreshed_at": data["refreshed_at"],
        "current_gw": context["current"]["id"],
        "last_finished_gw": context["last_finished"]["id"],
        "next_gw": next_event["id"],
        "next_deadline": next_event.get("deadline_time"),
        "managers": context["total_managers"],
        "current_page": current_page,
        "asset_prefix": "/static",
        "home_href": "/",
        "gameweek_href": "/gameweek",
        "trends_href": "/trends",
        "matches_href": "/matches",
        "players_href": "/players",
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_from_disk()
    try:
        refresh_from_api(include_histories=False)
    except Exception as exc:  # noqa: BLE001
        print(f"Startup refresh failed, using cached snapshot: {exc}")
    start_refresh_loop()
    yield


app = FastAPI(title="FPL Manager", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
async def standings_page(request: Request):
    data = snapshot()
    context = page_context(request, "standings")
    context["standings"] = league_standings(data["bootstrap"], data["fixtures"])
    return templates.TemplateResponse("standings.html", context)


@app.get("/gameweek", response_class=HTMLResponse)
async def gameweek_page(request: Request):
    data = snapshot()
    context = page_context(request, "gameweek")
    context["summary"] = previous_gameweek_summary(
        data["bootstrap"], data["live"], context["last_finished_gw"]
    )
    return templates.TemplateResponse("gameweek.html", context)


@app.get("/trends", response_class=HTMLResponse)
async def trends_page(request: Request):
    data = snapshot()
    context = page_context(request, "trends")
    context["trends"] = season_trends(
        data["bootstrap"], data["histories"], context["last_finished_gw"]
    )
    return templates.TemplateResponse("trends.html", context)


@app.get("/matches", response_class=HTMLResponse)
async def matches_page(request: Request):
    data = snapshot()
    context = page_context(request, "matches")
    report = evaluate_current_season(data["bootstrap"], data["fixtures"])
    context["season_metrics"] = report["season_metrics"]
    context["gameweeks"] = report["gameweeks"]
    return templates.TemplateResponse("matches.html", context)


@app.get("/players", response_class=HTMLResponse)
async def players_page(request: Request):
    data = snapshot()
    context = page_context(request, "players")
    trained = get_trained_model(data)
    context["predictions"] = predict_players(
        data["bootstrap"], data["fixtures"], trained, context["next_gw"]
    )
    return templates.TemplateResponse("players.html", context)


@app.get("/api/health")
async def health():
    data = snapshot()
    context = season_context(data["bootstrap"], data["fixtures"])
    return {
        "ok": True,
        "loaded_at": data["loaded_at"],
        "refreshed_at": data["refreshed_at"],
        "last_finished_gw": context["last_finished"]["id"],
        "next_gw": context["next_open"]["id"],
        "players": len(data["bootstrap"]["elements"]),
        "histories": len(data["histories"]),
    }
