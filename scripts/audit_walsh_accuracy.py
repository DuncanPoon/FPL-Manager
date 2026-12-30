"""Audit the 70% claim and compare binary vs 3-class accuracy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.match_ml import predict_odds_result
from scripts.improve_match_models import FEATURE_COLUMNS, load_merged

FEATURES_URL = (
    "https://raw.githubusercontent.com/JordanWalsh35/"
    "using-machine-learning-to-predict-english-premier-league-fixtures-with-scraped-data/main/Features.csv"
)
OUT = ROOT / "data" / "models"
TRAIN_SEASONS = ["1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"]
TEST_SEASON = "2526"


def binary_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "matches": int(len(y_true)),
        "home_win_rate": float(y_true.mean()),
        "always_not_home": float((y_true == 0).mean()),
        "always_home": float((y_true == 1).mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion": matrix.tolist(),
    }


def three_class_to_binary(results) -> np.ndarray:
    return (np.asarray(results) == "H").astype(int)


def main() -> None:
    walsh = pd.read_csv(FEATURES_URL)
    walsh["Date"] = pd.to_datetime(walsh["Date"])
    predictors = list(walsh.columns[4:66])
    if "Season" in predictors:
        predictors.remove("Season")

    report = {
        "walsh_rows": int(len(walsh)),
        "walsh_seasons": walsh["Season"].value_counts().sort_index().to_dict(),
        "walsh_home_win_rate": float(walsh["Output"].mean()),
        "walsh_always_not_home": float((walsh["Output"] == 0).mean()),
        "predictors": predictors,
    }

    # Their published 2021/22 second-half split, without test-set grid search.
    train_2122 = walsh[walsh["Date"] < "2022-01-01"]
    test_2122 = walsh[(walsh["Season"] == "21_22") & (walsh["Date"] >= "2022-01-01")]
    rf = RandomForestClassifier(n_estimators=100, random_state=1, min_samples_split=10)
    rf.fit(train_2122[predictors], train_2122["Output"])
    pred = rf.predict(test_2122[predictors])
    report["walsh_2122_second_half_default_rf"] = binary_metrics(test_2122["Output"], pred)

    rf_opt = RandomForestClassifier(
        n_estimators=110, random_state=1, min_samples_split=10, max_samples=20
    )
    rf_opt.fit(train_2122[predictors], train_2122["Output"])
    pred_opt = rf_opt.predict(test_2122[predictors])
    report["walsh_2122_second_half_their_tuned_rf"] = binary_metrics(test_2122["Output"], pred_opt)

    train_2223 = walsh[walsh["Date"] < "2022-08-27"]
    test_2223 = walsh[walsh["Date"] >= "2022-08-27"]
    rf_opt.fit(train_2223[predictors], train_2223["Output"])
    pred_2223 = rf_opt.predict(test_2223[predictors])
    report["walsh_2223_early_their_tuned_rf"] = binary_metrics(test_2223["Output"], pred_2223)
    report["walsh_2223_dates"] = {
        "min": str(test_2223["Date"].min().date()),
        "max": str(test_2223["Date"].max().date()),
        "matches": int(len(test_2223)),
    }

    # Honest check: tune nothing on 22/23; use default RF.
    rf.fit(train_2223[predictors], train_2223["Output"])
    pred_2223_default = rf.predict(test_2223[predictors])
    report["walsh_2223_early_default_rf"] = binary_metrics(test_2223["Output"], pred_2223_default)

    merged = load_merged()
    train = merged[merged["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    test = merged[merged["season"] == TEST_SEASON].reset_index(drop=True)
    y_train = (train["result"] == "H").astype(int)
    y_test = (test["result"] == "H").astype(int)

    binary_rf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300, max_depth=8, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    binary_rf.fit(train[FEATURE_COLUMNS], y_train)
    our_binary = binary_rf.predict(test[FEATURE_COLUMNS])
    report["our_2526_binary_rf"] = binary_metrics(y_test, our_binary)

    odds = predict_odds_result(test)
    report["our_2526_odds_binary"] = binary_metrics(y_test, three_class_to_binary(odds["result"]))
    report["our_2526_always_not_home"] = binary_metrics(y_test, np.zeros(len(test), dtype=int))
    report["our_2526_three_class_home_rate"] = float((test["result"] == "H").mean())
    report["our_2526_draw_rate"] = float((test["result"] == "D").mean())
    report["our_2526_away_rate"] = float((test["result"] == "A").mean())
    report["our_2526_always_home_three_class"] = float((test["result"] == "H").mean())

    # If we keep 3-class labels, converting a binary home-win model still cannot
    # name draws vs away wins. Score a naive mapping: home win else away win.
    naive_three = np.where(our_binary == 1, "H", "A")
    report["our_2526_binary_rf_mapped_to_three_class"] = float(
        accuracy_score(test["result"], naive_three)
    )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "walsh_accuracy_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "predictors"}, indent=2))


if __name__ == "__main__":
    main()
