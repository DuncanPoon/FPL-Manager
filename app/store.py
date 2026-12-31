"""Load cached FPL snapshots and refresh them from the public API."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw"
API = "https://fantasy.premierleague.com/api/"
REFRESH_SECONDS = 15 * 60

_lock = threading.Lock()
_state: dict[str, Any] = {
    "loaded_at": None,
    "refreshed_at": None,
    "bootstrap": None,
    "fixtures": None,
    "event_status": None,
    "histories": {},
    "live": {},
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "FPL-Manager-Project/0.1 (personal website cache)",
            "Accept": "application/json",
        }
    )
    return session


def _fetch_json(session: requests.Session, path: str) -> Any:
    response = session.get(API + path, timeout=45)
    response.raise_for_status()
    return response.json()


def load_from_disk() -> None:
    bootstrap = _read_json(RAW / "bootstrap-static.json")
    fixtures = _read_json(RAW / "fixtures.json")
    event_status = _read_json(RAW / "event-status.json") if (RAW / "event-status.json").exists() else {}

    histories = {}
    history_dir = RAW / "element-summary"
    if history_dir.exists():
        for path in history_dir.glob("*.json"):
            histories[int(path.stem)] = _read_json(path)

    live = {}
    live_dir = RAW / "event-live"
    if live_dir.exists():
        for path in live_dir.glob("event-*-live.json"):
            event_id = int(path.stem.split("-")[1])
            live[event_id] = _read_json(path)

    with _lock:
        _state["bootstrap"] = bootstrap
        _state["fixtures"] = fixtures
        _state["event_status"] = event_status
        _state["histories"] = histories
        _state["live"] = live
        _state["loaded_at"] = datetime.now(timezone.utc).isoformat()


def snapshot() -> dict[str, Any]:
    with _lock:
        if _state["bootstrap"] is None:
            raise RuntimeError("FPL data has not been loaded")
        return {
            "loaded_at": _state["loaded_at"],
            "refreshed_at": _state["refreshed_at"],
            "bootstrap": _state["bootstrap"],
            "fixtures": _state["fixtures"],
            "event_status": _state["event_status"],
            "histories": _state["histories"],
            "live": _state["live"],
        }


def current_and_next_events(bootstrap: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    events = bootstrap["events"]
    current = next(event for event in events if event["is_current"])
    nxt = next((event for event in events if event["is_next"]), None)
    return current, nxt


def refresh_from_api(include_histories: bool = False) -> dict[str, Any]:
    session = _session()
    bootstrap = _fetch_json(session, "bootstrap-static/")
    time.sleep(0.3)
    fixtures = _fetch_json(session, "fixtures/")
    time.sleep(0.3)
    event_status = _fetch_json(session, "event-status/")

    current, nxt = current_and_next_events(bootstrap)
    live_ids = {current["id"]}
    if nxt:
        live_ids.add(nxt["id"])
    scored_events = {
        int(fixture["event"])
        for fixture in fixtures
        if fixture.get("event") and fixture.get("team_h_score") is not None
    }
    live_ids.update(scored_events)
    finished_ids = [event["id"] for event in bootstrap["events"] if event.get("finished")]
    live_ids.update(finished_ids)

    live = dict(snapshot()["live"]) if _state["bootstrap"] is not None else {}
    for event_id in sorted(live_ids):
        time.sleep(0.25)
        live[event_id] = _fetch_json(session, f"event/{event_id}/live/")
        _write_json(RAW / "event-live" / f"event-{event_id}-live.json", live[event_id])

    histories = dict(snapshot()["histories"]) if _state["bootstrap"] is not None else {}
    if include_histories or not histories:
        for player in bootstrap["elements"]:
            time.sleep(0.2)
            player_id = player["id"]
            histories[player_id] = _fetch_json(session, f"element-summary/{player_id}/")
            _write_json(RAW / "element-summary" / f"{player_id}.json", histories[player_id])

    _write_json(RAW / "bootstrap-static.json", bootstrap)
    _write_json(RAW / "fixtures.json", fixtures)
    _write_json(RAW / "event-status.json", event_status)

    refreshed_at = datetime.now(timezone.utc).isoformat()
    with _lock:
        _state["bootstrap"] = bootstrap
        _state["fixtures"] = fixtures
        _state["event_status"] = event_status
        _state["histories"] = histories
        _state["live"] = live
        _state["loaded_at"] = refreshed_at
        _state["refreshed_at"] = refreshed_at

    return {"refreshed_at": refreshed_at, "players": len(bootstrap["elements"])}


def start_refresh_loop() -> None:
    def loop() -> None:
        while True:
            time.sleep(REFRESH_SECONDS)
            try:
                from app.analytics import completed_gameweek_ids

                previous = snapshot()
                previous_finished = set(completed_gameweek_ids(previous["bootstrap"], previous["fixtures"]))
                refresh_from_api(include_histories=False)
                current = snapshot()
                current_finished = set(completed_gameweek_ids(current["bootstrap"], current["fixtures"]))
                if current_finished - previous_finished:
                    refresh_from_api(include_histories=True)
            except Exception as exc:  # noqa: BLE001 - keep the site alive if FPL is down
                print(f"Background FPL refresh failed: {exc}")

    thread = threading.Thread(target=loop, name="fpl-refresh", daemon=True)
    thread.start()
