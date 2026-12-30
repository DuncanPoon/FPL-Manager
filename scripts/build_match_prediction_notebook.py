"""Create the match-prediction illustration notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "02_match_score_prediction.ipynb"


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


cells = [
    md(
        """
# Match score prediction

This notebook explains the current method used on the Match predictions page.
It predicts a score for every fixture in the next gameweek.

The model is a **home/away Poisson expected-goals model**.
It does **not** use player data, injuries, FPL fixture difficulty, or the FPL team-strength ratings.
"""
    ),
    md("## 1. Setup"),
    code(
        """
from math import exp, factorial
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data" / "raw" / "fixtures.json").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.models import predict_matches

RAW = PROJECT_ROOT / "data" / "raw"
bootstrap = json.loads((RAW / "bootstrap-static.json").read_text(encoding="utf-8"))
fixtures = json.loads((RAW / "fixtures.json").read_text(encoding="utf-8"))
teams = {team["id"]: team for team in bootstrap["teams"]}

events = bootstrap["events"]
next_event = next(event for event in events if event["is_next"])
print("Next gameweek:", next_event["id"], next_event["deadline_time"])
print("Finished fixtures used for training:", sum(1 for fixture in fixtures if fixture.get("finished")))
"""
    ),
    md(
        """
## 2. Variables used now

### Raw inputs from the FPL API

| Variable | Source | Role in the model |
|---|---|---|
| `fixture.finished` | `fixtures/` | Keep only completed matches when estimating team strength |
| `fixture.team_h` | `fixtures/` | Home team id |
| `fixture.team_a` | `fixtures/` | Away team id |
| `fixture.team_h_score` | `fixtures/` | Home goals in a finished match |
| `fixture.team_a_score` | `fixtures/` | Away goals in a finished match |
| `fixture.event` | `fixtures/` | Select the gameweek being predicted |
| `team.id`, `team.name`, `team.short_name` | `bootstrap-static/` | Label the prediction |

### Derived variables

| Variable | Meaning |
|---|---|
| `avg_home` | League average home goals per finished match |
| `avg_away` | League average away goals per finished match |
| `home_played`, `away_played` | Matches a team has played at home or away |
| `home_gf`, `home_ga` | Goals scored and conceded at home |
| `away_gf`, `away_ga` | Goals scored and conceded away |
| `home_attack` | Home scoring rate relative to the league home average, after shrinkage |
| `home_defence` | Home conceding rate relative to the league away average, after shrinkage |
| `away_attack` | Away scoring rate relative to the league away average, after shrinkage |
| `away_defence` | Away conceding rate relative to the league home average, after shrinkage |
| `lambda_home` | Expected goals for the home team in the upcoming match |
| `lambda_away` | Expected goals for the away team in the upcoming match |

### Shown on the website, but **not** used in the calculation

| Variable | Why it appears |
|---|---|
| `kickoff_time` | Display only |
| `team_h_difficulty`, `team_a_difficulty` | FPL fixture difficulty, stored but unused |
| Team `strength_*` fields | Available in bootstrap, unused |
| Player xG, form, injuries | Not part of the match-score model |
"""
    ),
    md(
        """
## 3. Prediction method

For each team, the model estimates four rates from finished matches only:

1. Home attack
2. Home defence
3. Away attack
4. Away defence

Small samples are pulled toward the league average with shrinkage strength `3`:

```text
shrunk_rate = (goals + 3 * league_average) / (matches_played + 3)
strength = shrunk_rate / league_average
```

Then the upcoming match expected goals are:

```text
lambda_home = home_attack_home_team * away_defence_away_team * avg_home
lambda_away = away_attack_away_team * home_defence_home_team * avg_away
```

Home and away goals are treated as independent Poisson variables.
The model scores every result from 0-0 to 6-6 and picks the most likely scoreline.
Win / draw / loss percentages are the summed probabilities of those scorelines.
"""
    ),
    md("## 4. League averages from finished matches"),
    code(
        """
finished = [
    fixture for fixture in fixtures
    if fixture.get("finished") and fixture.get("team_h_score") is not None
]
avg_home = sum(int(fixture["team_h_score"]) for fixture in finished) / len(finished)
avg_away = sum(int(fixture["team_a_score"]) for fixture in finished) / len(finished)

print(f"Finished matches: {len(finished)}")
print(f"Average home goals: {avg_home:.3f}")
print(f"Average away goals: {avg_away:.3f}")
print(f"Home advantage: {avg_home - avg_away:.3f} goals")
"""
    ),
    md("## 5. Team strength table"),
    code(
        """
SHRINK = 3.0

def shrink(value, games, league_avg, strength=SHRINK):
    return (value + strength * league_avg) / (games + strength)

rows = {
    team_id: {
        "team": team["short_name"],
        "home_played": 0, "away_played": 0,
        "home_gf": 0, "home_ga": 0,
        "away_gf": 0, "away_ga": 0,
    }
    for team_id, team in teams.items()
}

for fixture in finished:
    home = rows[fixture["team_h"]]
    away = rows[fixture["team_a"]]
    hg = int(fixture["team_h_score"])
    ag = int(fixture["team_a_score"])
    home["home_played"] += 1
    home["home_gf"] += hg
    home["home_ga"] += ag
    away["away_played"] += 1
    away["away_gf"] += ag
    away["away_ga"] += hg

strengths = []
for team_id, row in rows.items():
    strengths.append({
        "team": row["team"],
        "home_played": row["home_played"],
        "away_played": row["away_played"],
        "home_gf": row["home_gf"],
        "home_ga": row["home_ga"],
        "away_gf": row["away_gf"],
        "away_ga": row["away_ga"],
        "home_attack": shrink(row["home_gf"], row["home_played"], avg_home) / avg_home,
        "home_defence": shrink(row["home_ga"], row["home_played"], avg_away) / avg_away,
        "away_attack": shrink(row["away_gf"], row["away_played"], avg_away) / avg_away,
        "away_defence": shrink(row["away_ga"], row["away_played"], avg_home) / avg_home,
    })

strength_df = pd.DataFrame(strengths).sort_values("home_attack", ascending=False)
strength_df.round(3)
"""
    ),
    code(
        """
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ordered = strength_df.sort_values("home_attack")
axes[0].barh(ordered["team"], ordered["home_attack"], color="#1f6b45")
axes[0].axvline(1.0, color="#8a6a3b", linestyle="--")
axes[0].set_title("Home attack strength")
axes[0].set_xlabel("1.0 = league average")

ordered = strength_df.sort_values("away_defence", ascending=False)
axes[1].barh(ordered["team"], ordered["away_defence"], color="#7a332c")
axes[1].axvline(1.0, color="#8a6a3b", linestyle="--")
axes[1].set_title("Away defence strength")
axes[1].set_xlabel("Higher = concedes more")
fig.tight_layout()
plt.show()
"""
    ),
    md("## 6. Worked example: one upcoming match"),
    code(
        """
upcoming = [fixture for fixture in fixtures if fixture.get("event") == next_event["id"]]
upcoming = sorted(upcoming, key=lambda fixture: fixture.get("kickoff_time") or "")
example = upcoming[0]
home = teams[example["team_h"]]
away = teams[example["team_a"]]
home_row = strength_df.loc[strength_df["team"] == home["short_name"]].iloc[0]
away_row = strength_df.loc[strength_df["team"] == away["short_name"]].iloc[0]

lambda_home = home_row["home_attack"] * away_row["away_defence"] * avg_home
lambda_away = away_row["away_attack"] * home_row["home_defence"] * avg_away

print(f"{home['name']} vs {away['name']}")
print(f"Home attack {home['short_name']}: {home_row['home_attack']:.3f}")
print(f"Away defence {away['short_name']}: {away_row['away_defence']:.3f}")
print(f"League avg home goals: {avg_home:.3f}")
print(f"lambda_home = {home_row['home_attack']:.3f} * {away_row['away_defence']:.3f} * {avg_home:.3f} = {lambda_home:.3f}")
print()
print(f"Away attack {away['short_name']}: {away_row['away_attack']:.3f}")
print(f"Home defence {home['short_name']}: {home_row['home_defence']:.3f}")
print(f"League avg away goals: {avg_away:.3f}")
print(f"lambda_away = {away_row['away_attack']:.3f} * {home_row['home_defence']:.3f} * {avg_away:.3f} = {lambda_away:.3f}")
"""
    ),
    md("## 7. Poisson score matrix for that match"),
    code(
        """
def poisson(k, lam):
    lam = max(lam, 0.05)
    return exp(-lam) * lam**k / factorial(k)

matrix = pd.DataFrame(
    [
        [poisson(h, lambda_home) * poisson(a, lambda_away) for a in range(0, 7)]
        for h in range(0, 7)
    ],
    index=[f"Home {h}" for h in range(0, 7)],
    columns=[f"Away {a}" for a in range(0, 7)],
)

best = matrix.stack().idxmax()
best_prob = matrix.stack().max()
home_win = draw = away_win = 0.0
for h in range(0, 7):
    for a in range(0, 7):
        p = matrix.iloc[h, a]
        if h > a:
            home_win += p
        elif h == a:
            draw += p
        else:
            away_win += p
total = home_win + draw + away_win

print("Most likely score:", best, f"({best_prob:.1%})")
print(f"Home win {home_win/total:.1%} | Draw {draw/total:.1%} | Away win {away_win/total:.1%}")
(matrix * 100).round(2)
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(matrix.values, cmap="YlGn")
ax.set_xticks(range(7), range(7))
ax.set_yticks(range(7), range(7))
ax.set_xlabel(f"{away['short_name']} goals")
ax.set_ylabel(f"{home['short_name']} goals")
ax.set_title(f"Score probabilities: {home['short_name']} vs {away['short_name']}")
for h in range(7):
    for a in range(7):
        ax.text(a, h, f"{matrix.iloc[h, a]*100:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(image, ax=ax, fraction=0.046)
fig.tight_layout()
plt.show()
"""
    ),
    md("## 8. All next-gameweek predictions"),
    code(
        """
predictions = pd.DataFrame(predict_matches(bootstrap, fixtures, next_event["id"]))
predictions[
    [
        "home_short",
        "away_short",
        "expected_home_goals",
        "expected_away_goals",
        "predicted_home",
        "predicted_away",
        "score_probability",
        "home_win_pct",
        "draw_pct",
        "away_win_pct",
        "home_difficulty",
        "away_difficulty",
    ]
]
"""
    ),
    md(
        """
`home_difficulty` and `away_difficulty` are listed only to show that FPL already publishes a fixture rating.
The current score model does not use those values.
"""
    ),
    md("## 9. Simple backtest on earlier gameweeks"),
    code(
        """
def predict_with_history(history_fixtures, target_fixtures):
    temp_bootstrap = bootstrap
    # Reuse the production function by marking only earlier matches as finished.
    history_ids = {fixture["id"] for fixture in history_fixtures}
    cloned = []
    for fixture in fixtures:
        item = dict(fixture)
        if item["id"] in history_ids:
            item["finished"] = True
        elif item.get("event") == target_fixtures[0]["event"]:
            item["finished"] = False
        else:
            item["finished"] = False
            item["event"] = -1
        cloned.append(item)
    return predict_matches(temp_bootstrap, cloned, target_fixtures[0]["event"])

records = []
for gw in range(6, 18):
    history = [fixture for fixture in finished if fixture.get("event") and fixture["event"] < gw]
    target = [fixture for fixture in finished if fixture.get("event") == gw]
    if not history or not target:
        continue
    preds = predict_with_history(history, target)
    actual = {fixture["id"]: fixture for fixture in target}
    for pred in preds:
        match = actual.get(pred["fixture_id"])
        if not match:
            continue
        actual_home = int(match["team_h_score"])
        actual_away = int(match["team_a_score"])
        pred_result = "H" if pred["predicted_home"] > pred["predicted_away"] else "A" if pred["predicted_home"] < pred["predicted_away"] else "D"
        actual_result = "H" if actual_home > actual_away else "A" if actual_home < actual_away else "D"
        records.append({
            "gw": gw,
            "match": f"{pred['home_short']} vs {pred['away_short']}",
            "predicted": f"{pred['predicted_home']}-{pred['predicted_away']}",
            "actual": f"{actual_home}-{actual_away}",
            "exact": pred["predicted_home"] == actual_home and pred["predicted_away"] == actual_away,
            "result_correct": pred_result == actual_result,
            "goal_error": abs(pred["predicted_home"] - actual_home) + abs(pred["predicted_away"] - actual_away),
        })

backtest = pd.DataFrame(records)
print("Matches tested:", len(backtest))
print("Exact score accuracy:", round(backtest["exact"].mean(), 3))
print("Result accuracy (H/D/A):", round(backtest["result_correct"].mean(), 3))
print("Mean absolute goal error:", round(backtest["goal_error"].mean(), 3))
backtest.groupby("gw")[["exact", "result_correct", "goal_error"]].mean().round(3)
"""
    ),
    md(
        """
## 10. Current limitations

- Only goals scored and conceded are used.
- Home and away form are separate, but recent matches are weighted the same as early-season matches.
- Shrinkage reduces extreme rates, but there is no opponent-quality adjustment beyond those rates.
- The most likely single scoreline is often only 10-20% probable, so the displayed score is a mode, not a confident forecast.
- FPL fixture difficulty, team strength ratings, xG, injuries, and rest days are unused.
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
