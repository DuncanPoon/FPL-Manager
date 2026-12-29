"""Probe public Fantasy Premier League API endpoints and save a live inventory."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://fantasy.premierleague.com/api/"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INVENTORY = ROOT / "data" / "inventory"
PAUSE_SECONDS = 0.4

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "FPL-Manager-Project/0.1 (personal research; contact local)",
        "Accept": "application/json,text/plain,*/*",
    }
)


def fetch(path: str) -> dict:
    url = API + path.lstrip("/")
    started = time.time()
    try:
        response = SESSION.get(url, timeout=45)
        elapsed_ms = int((time.time() - started) * 1000)
        content_type = response.headers.get("content-type", "")
        body = None
        parse_error = None
        if "json" in content_type or response.text[:1] in "{[":
            try:
                body = response.json()
            except ValueError as exc:
                parse_error = str(exc)
        shape = describe(body)
        return {
            "path": path,
            "url": url,
            "status": response.status_code,
            "ok": response.ok,
            "elapsed_ms": elapsed_ms,
            "bytes": len(response.content),
            "content_type": content_type,
            "cache_control": response.headers.get("cache-control"),
            "cors": response.headers.get("access-control-allow-origin"),
            "shape": shape,
            "parse_error": parse_error,
            "body": body,
            "text_preview": None if body is not None else response.text[:300],
        }
    except requests.RequestException as exc:
        return {
            "path": path,
            "url": url,
            "status": None,
            "ok": False,
            "error": str(exc),
            "body": None,
        }


def describe(body):
    if body is None:
        return None
    if isinstance(body, list):
        sample = body[0] if body else None
        return {
            "type": "list",
            "length": len(body),
            "item_type": type(sample).__name__ if sample is not None else None,
            "item_keys": sorted(sample.keys()) if isinstance(sample, dict) else None,
        }
    if isinstance(body, dict):
        nested = {}
        for key, value in body.items():
            if isinstance(value, list):
                sample = value[0] if value else None
                nested[key] = {
                    "type": "list",
                    "length": len(value),
                    "item_keys": sorted(sample.keys()) if isinstance(sample, dict) else None,
                }
            elif isinstance(value, dict):
                nested[key] = {"type": "object", "keys": sorted(value.keys())}
            else:
                nested[key] = {"type": type(value).__name__, "value": value}
        return {"type": "object", "keys": sorted(body.keys()), "fields": nested}
    return {"type": type(body).__name__, "value": body}


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def public_record(result: dict) -> dict:
    record = {k: v for k, v in result.items() if k != "body"}
    return record


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    INVENTORY.mkdir(parents=True, exist_ok=True)

    results = []

    bootstrap = fetch("bootstrap-static/")
    results.append(public_record(bootstrap))
    if not bootstrap.get("body"):
        save_json(INVENTORY / "endpoint_probe.json", results)
        raise SystemExit("bootstrap-static failed; cannot continue")
    save_json(RAW / "bootstrap-static.json", bootstrap["body"])

    boot = bootstrap["body"]
    events = boot["events"]
    current = next((e for e in events if e.get("is_current")), None)
    previous = next((e for e in events if e.get("is_previous")), None)
    nxt = next((e for e in events if e.get("is_next")), None)
    finished_ids = [e["id"] for e in events if e.get("finished")]
    latest_finished = max(finished_ids) if finished_ids else (previous["id"] if previous else 1)
    current_id = current["id"] if current else latest_finished
    player = max(boot["elements"], key=lambda p: p["total_points"])
    player_id = player["id"]

    print(
        json.dumps(
            {
                "players": len(boot["elements"]),
                "teams": len(boot["teams"]),
                "events": len(events),
                "current_event": current_id,
                "latest_finished": latest_finished,
                "next_event": nxt["id"] if nxt else None,
                "sample_player": {"id": player_id, "web_name": player["web_name"]},
                "total_players": boot.get("total_players"),
            },
            indent=2,
        )
    )

    # Discover a public manager id from the Overall league.
    overall = fetch("leagues-classic/314/standings/")
    results.append(public_record(overall))
    manager_id = 1
    if overall.get("body") and overall["body"].get("standings", {}).get("results"):
        manager_id = overall["body"]["standings"]["results"][0]["entry"]
        save_json(RAW / "leagues-classic-314-standings.json", overall["body"])

    extra_paths = [
        "",
        "bootstrap-static/",
        "bootstrap-dynamic/",
        "fixtures/",
        f"fixtures/?event={current_id}",
        "fixtures/?future=1",
        f"element-summary/{player_id}/",
        "element-summary/999999/",
        f"event/{latest_finished}/live/",
        f"event/{current_id}/live/",
        "event-status/",
        f"dream-team/{latest_finished}/",
        "dream-team/",
        f"entry/{manager_id}/",
        f"entry/{manager_id}/history/",
        f"entry/{manager_id}/event/{latest_finished}/picks/",
        f"entry/{manager_id}/event/{current_id}/picks/",
        f"entry/{manager_id}/transfers/",
        f"entry/{manager_id}/transfers-latest/",
        "entry/0/",
        "leagues-classic/314/standings/",
        "leagues-classic/314/standings/?page_standings=2",
        "leagues-h2h/314/standings/",
        "leagues-h2h-matches/league/314/",
        "league/314/cup-status/",
        "team/set-piece-notes/",
        "set-piece-notes/",
        "regions/",
        "stats/most-valuable-teams/",
        "stats/best-classic-private-leagues/",
        "me/",
        f"my-team/{manager_id}/",
        "my-team/1/",
        "transfers/",
        "watchlist/",
        f"event/{latest_finished}/",
        "game-settings/",
        "elements/",
        "teams/",
    ]

    seen = {r["path"] for r in results}
    raw_names = {
        "fixtures/": "fixtures.json",
        "fixtures/?future=1": "fixtures-future.json",
        f"fixtures/?event={current_id}": f"fixtures-event-{current_id}.json",
        f"element-summary/{player_id}/": f"element-summary-{player_id}.json",
        f"event/{latest_finished}/live/": f"event-{latest_finished}-live.json",
        "event-status/": "event-status.json",
        f"dream-team/{latest_finished}/": f"dream-team-{latest_finished}.json",
        "dream-team/": "dream-team-season.json",
        f"entry/{manager_id}/": f"entry-{manager_id}.json",
        f"entry/{manager_id}/history/": f"entry-{manager_id}-history.json",
        f"entry/{manager_id}/event/{latest_finished}/picks/": f"entry-{manager_id}-event-{latest_finished}-picks.json",
        f"entry/{manager_id}/transfers/": f"entry-{manager_id}-transfers.json",
        "team/set-piece-notes/": "team-set-piece-notes.json",
        "regions/": "regions.json",
        "stats/most-valuable-teams/": "stats-most-valuable-teams.json",
        "stats/best-classic-private-leagues/": "stats-best-classic-private-leagues.json",
        "me/": "me.json",
    }

    for path in extra_paths:
        if path in seen:
            continue
        result = fetch(path)
        results.append(public_record(result))
        seen.add(path)
        status = result.get("status")
        shape = result.get("shape")
        print(f"{status}  {path:<55} {json.dumps(shape)[:140] if shape else result.get('text_preview') or result.get('error')}")
        if result.get("ok") and result.get("body") is not None and path in raw_names:
            save_json(RAW / raw_names[path], result["body"])
        time.sleep(PAUSE_SECONDS)

    # Pull live data for every finished gameweek so a weekly model has match-level points.
    live_dir = RAW / "event-live"
    live_dir.mkdir(parents=True, exist_ok=True)
    live_index = []
    for event_id in finished_ids or [latest_finished]:
        result = fetch(f"event/{event_id}/live/")
        live_index.append(public_record(result))
        if result.get("ok") and result.get("body") is not None:
            save_json(live_dir / f"event-{event_id}-live.json", result["body"])
        print(f"{result.get('status')}  event/{event_id}/live/  elements={((result.get('shape') or {}).get('fields') or {}).get('elements', {}).get('length')}")
        time.sleep(PAUSE_SECONDS)

    snapshot = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "base_url": API,
        "season_context": {
            "players": len(boot["elements"]),
            "teams": len(boot["teams"]),
            "events": len(events),
            "current_event": current,
            "previous_event": previous,
            "next_event": nxt,
            "finished_event_ids": finished_ids,
            "sample_player_id": player_id,
            "sample_manager_id": manager_id,
            "total_fpl_managers": boot.get("total_players"),
        },
        "endpoints": results,
        "event_live": live_index,
    }
    save_json(INVENTORY / "endpoint_probe.json", snapshot)
    print(f"Wrote inventory to {INVENTORY / 'endpoint_probe.json'}")


if __name__ == "__main__":
    main()
