"""Download element-summary history for every current FPL player."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://fantasy.premierleague.com/api/"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = RAW / "element-summary"
PAUSE_SECONDS = 0.25

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "FPL-Manager-Project/0.1 (personal research; contact local)",
        "Accept": "application/json",
    }
)


def main() -> None:
    boot = json.loads((RAW / "bootstrap-static.json").read_text(encoding="utf-8"))
    players = boot["elements"]
    OUT.mkdir(parents=True, exist_ok=True)

    ok = 0
    failed = []
    for index, player in enumerate(players, start=1):
        player_id = player["id"]
        path = OUT / f"{player_id}.json"
        if path.exists():
            ok += 1
            continue
        url = f"{API}element-summary/{player_id}/"
        try:
            response = SESSION.get(url, timeout=45)
            if response.status_code != 200:
                failed.append({"id": player_id, "status": response.status_code})
            else:
                path.write_text(response.text, encoding="utf-8")
                ok += 1
        except requests.RequestException as exc:
            failed.append({"id": player_id, "error": str(exc)})
        if index % 50 == 0 or index == len(players):
            print(f"{index}/{len(players)} saved={ok} failed={len(failed)}")
        time.sleep(PAUSE_SECONDS)

    summary = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "requested": len(players),
        "saved": ok,
        "failed": failed,
    }
    (ROOT / "data" / "inventory" / "element_summary_download.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
