"""Print current-season prediction accuracy by gameweek."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.season_predictions import evaluate_current_season
from app.store import load_from_disk, snapshot

OUT = ROOT / "data" / "models" / "season_gameweek_results.json"


def main() -> None:
    load_from_disk()
    data = snapshot()
    print("Loaded FPL snapshot", flush=True)
    report = evaluate_current_season(data["bootstrap"], data["fixtures"])
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("season", report["season_metrics"])
    for week in report["gameweeks"]:
        metrics = week["metrics"]
        print(
            f"GW{week['gameweek']}: listed {len(week['matches'])} "
            f"scored {metrics['matches']} result {metrics['result_accuracy']} "
            f"homeG {metrics['home_goal_success']} awayG {metrics['away_goal_success']}"
        )


if __name__ == "__main__":
    main()
