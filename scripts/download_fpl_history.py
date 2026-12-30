"""Download historical FPL gameweek, team, and player files."""

from __future__ import annotations

from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "fpl_history"
SEASONS = [
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
]
BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"


def download(url: str, path: Path) -> None:
    response = requests.get(url, timeout=60)
    print(path.name if path.parent == OUT else f"{path.parent.name}/{path.name}", response.status_code, len(response.content))
    if response.ok and response.content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for season in SEASONS:
        folder = OUT / season
        download(f"{BASE}/{season}/gws/merged_gw.csv", folder / "merged_gw.csv")
        download(f"{BASE}/{season}/teams.csv", folder / "teams.csv")
        download(f"{BASE}/{season}/players_raw.csv", folder / "players_raw.csv")


if __name__ == "__main__":
    main()
