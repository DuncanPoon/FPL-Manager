# FPL Manager

A live Fantasy Premier League website with standings, last-week leaders, season trends, and next-week predictions.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

Public GitHub Pages site: [https://duncanpoon.github.io/FPL-Manager/](https://duncanpoon.github.io/FPL-Manager/)

The site reads cached FPL snapshots and refreshes public endpoints in the background. Visitors never call the FPL API directly.

## Pages

1. `/` Premier League standings
2. `/gameweek` Top fantasy players from the previous match week
3. `/trends` Season trend for the top overall players
4. `/matches` 2026/27 prediction results by gameweek: match result accuracy, home-goal success, and away-goal success
5. `/players` Predicted high-scoring fantasy players
