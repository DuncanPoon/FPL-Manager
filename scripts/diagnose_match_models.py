import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.match_ml import (
    build_feature_table,
    load_historical_matches,
    predict_boosting,
    predict_logistic_result,
    predict_poisson_walkforward,
    predict_rnn,
)

matches = load_historical_matches(ROOT / "data" / "historical")
features = build_feature_table(matches)
features = features[features["season"] != "1516"].reset_index(drop=True)
train = features[features["season"].isin(["1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"])]
val = features[features["season"] == "2526"]
test = features[features["season"] == "2627"]
poisson = predict_poisson_walkforward(matches)

print("Result rates train")
print(train["result"].value_counts(normalize=True).round(3))
print("Result rates val")
print(val["result"].value_counts(normalize=True).round(3))
print("Result rates test")
print(test["result"].value_counts(normalize=True).round(3))

boosting = joblib.load(ROOT / "data" / "models" / "match_boosting.joblib")
logistic = joblib.load(ROOT / "data" / "models" / "match_logistic.joblib")
rnn = {
    "model": load_model(ROOT / "data" / "models" / "match_rnn.keras"),
    "scaler": joblib.load(ROOT / "data" / "models" / "match_rnn_scaler.joblib"),
}

for name, frame in [("val", val), ("test", test)]:
    pred = predict_boosting(boosting, frame)
    print(name, "boost pred", pd.Series(pred["result"]).value_counts(normalize=True).round(3).to_dict())
    print(name, "boost home mean/std", float(np.mean(pred["home"])), float(np.std(pred["home"])))
    print(name, "boost away mean/std", float(np.mean(pred["away"])), float(np.std(pred["away"])))
    logit = predict_logistic_result(logistic, frame)
    print(name, "logit pred", pd.Series(logit).value_counts(normalize=True).round(3).to_dict())
    rnn_pred = predict_rnn(rnn, frame)
    print(name, "rnn pred", pd.Series(rnn_pred["result"]).value_counts(normalize=True).round(3).to_dict())
    print(name, "rnn home mean/std", float(np.mean(rnn_pred["home"])), float(np.std(rnn_pred["home"])))
    print(name, "rnn away mean/std", float(np.mean(rnn_pred["away"])), float(np.std(rnn_pred["away"])))
    season_poisson = poisson[poisson["season"] == ("2526" if name == "val" else "2627")]
    print(name, "poisson pred", season_poisson["pred_result"].value_counts(normalize=True).round(3).to_dict())
    print(name, "poisson home mean/std", float(season_poisson["pred_home"].mean()), float(season_poisson["pred_home"].std()))
    print(name, "poisson away mean/std", float(season_poisson["pred_away"].mean()), float(season_poisson["pred_away"].std()))
