"""Download historical Premier League results from football-data.co.uk."""

from __future__ import annotations

from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "historical"
SEASONS = [
    "1617",
    "1718",
    "1819",
    "1920",
    "2021",
    "2122",
    "2223",
    "2324",
    "2425",
    "2526",
    "2627",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "FPL-Manager-Project/0.1"
    for season in SEASONS:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
        response = session.get(url, timeout=45)
        print(season, response.status_code, len(response.content))
        if response.ok and response.content:
            (OUT / f"E0_{season}.csv").write_bytes(response.content)


if __name__ == "__main__":
    main()
