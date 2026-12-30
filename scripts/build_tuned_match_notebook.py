"""Create the tuned historical match-prediction notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "03_tuned_match_prediction.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


cells = [
    md(
        """
# Tuned match prediction

This notebook scores 2026/27 with three indicators only:

1. Match result accuracy: home win, draw, or away win
2. Home goal success rate: predicted home goals equal actual home goals
3. Away goal success rate: predicted away goals equal actual away goals

Training uses 2016/17 to 2025/26. Gameweeks come from the FPL fixtures API.
"""
    ),
    md("## 1. Setup"),
    code(
        """
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data" / "historical").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.season_predictions import FEATURE_COLUMNS, evaluate_current_season
from app.store import load_from_disk, snapshot
from scripts.score_current_season import feature_catalogue

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 120)

load_from_disk()
data = snapshot()
report = evaluate_current_season(data["bootstrap"], data["fixtures"])

print("Season:", report["season"])
print("Training variables:", len(FEATURE_COLUMNS))
print("Scored matches:", report["season_metrics"]["matches"])
print("Match result accuracy:", report["season_metrics"]["result_accuracy"], "%")
print("Home goal success:", report["season_metrics"]["home_goal_success"], "%")
print("Away goal success:", report["season_metrics"]["away_goal_success"], "%")
"""
    ),
    md("## 2. Training variables"),
    code(
        """
variables = feature_catalogue()
print("Variable count:", len(variables))
variables
"""
    ),
    md("## 3. Season indicators"),
    code(
        """
pd.DataFrame([
    {
        "indicator": "Match result accuracy",
        "success_rate": report["season_metrics"]["result_accuracy"],
        "hits": report["season_metrics"]["result_hits"],
        "matches": report["season_metrics"]["matches"],
    },
    {
        "indicator": "Home goal success",
        "success_rate": report["season_metrics"]["home_goal_success"],
        "hits": report["season_metrics"]["home_goal_hits"],
        "matches": report["season_metrics"]["matches"],
    },
    {
        "indicator": "Away goal success",
        "success_rate": report["season_metrics"]["away_goal_success"],
        "hits": report["season_metrics"]["away_goal_hits"],
        "matches": report["season_metrics"]["matches"],
    },
])
"""
    ),
    md("## 4. Gameweek results"),
    code(
        """
rows = []
for week in report["gameweeks"]:
    rows.append({
        "gameweek": week["gameweek"],
        "scored_matches": week["metrics"]["matches"],
        "result_accuracy": week["metrics"]["result_accuracy"],
        "home_goal_success": week["metrics"]["home_goal_success"],
        "away_goal_success": week["metrics"]["away_goal_success"],
    })
pd.DataFrame(rows)
"""
    ),
    md("## 5. Match list"),
    code(
        """
match_rows = []
for week in report["gameweeks"]:
    for match in week["matches"]:
        match_rows.append({
            "gameweek": week["gameweek"],
            "home": match["home"],
            "away": match["away"],
            "predicted_result": match["predicted_result"],
            "actual_result": match["actual_result"],
            "predicted_score": f"{match['predicted_home_goals']}-{match['predicted_away_goals']}",
            "actual_score": None if not match["finished"] else f"{match['actual_home_goals']}-{match['actual_away_goals']}",
            "result_hit": match["result_hit"] if match["finished"] else None,
            "home_goal_hit": match["home_goal_hit"] if match["finished"] else None,
            "away_goal_hit": match["away_goal_hit"] if match["finished"] else None,
        })
pd.DataFrame(match_rows)
"""
    ),
]


def main() -> None:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    NOTEBOOK.write_text(nbf.writes(notebook), encoding="utf-8")
    print(f"Wrote {NOTEBOOK}")


if __name__ == "__main__":
    main()
