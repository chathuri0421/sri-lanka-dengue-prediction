"""Final score on 2024-2025. Run once, after every modelling choice is fixed.

All models are fitted on target weeks up to the end of 2023.
"""
import json

import numpy as np
import pandas as pd

from features import NUMERIC, ROOT, build, load
from train_baseline import scores
from tune_model import PARAMS, DengueModel, linear_predict, persistence, usable

if __name__ == "__main__":
    table = usable(build(load()))
    year = table.target_week.dt.year
    train, test = table[year <= 2023], table[year >= 2024]
    assert train.target_week.max() < test.target_week.min()

    model = DengueModel(json.loads(PARAMS.read_text())).fit(train)
    preds = pd.DataFrame({
        "same_as_this_week": persistence(test),
        "linear_regression": linear_predict(train, test),
        "lightgbm_tuned": model.predict(test),
    }, index=test.index)
    results = {k: scores(test.target, preds[k]) for k in preds}

    # Uncertainty: resample blocks of 8 weeks, since nearby weeks are alike.
    err = preds.sub(test.target, axis=0).abs()
    by_week = err.groupby(test.target_week).agg(["sum", "count"])
    gain = (by_week["same_as_this_week"]["sum"] - by_week["lightgbm_tuned"]["sum"]).to_numpy()
    n = by_week["lightgbm_tuned"]["count"].to_numpy()
    rng, block, w = np.random.default_rng(42), 8, len(gain)
    starts = rng.integers(0, w - block + 1, size=(5000, int(np.ceil(w / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(5000, -1)[:, :w]
    interval = np.percentile(gain[idx].sum(1) / n[idx].sum(1), [2.5, 97.5]).tolist()

    area = err.groupby(test.area).mean()
    area["mean_cases"] = test.groupby("area").target.mean()
    yearly = err.groupby(test.target_week.dt.year).mean()
    high = test.target >= test.target.quantile(0.9)
    out = {
        "rows": len(test), "test": results,
        "mae_gain_over_same_as_this_week_95pct": interval,
        "mae_by_year": yearly.round(3).to_dict("index"),
        "areas_better_than_same_as_this_week": int((area.lightgbm_tuned < area.same_as_this_week).sum()),
        "busiest_10pct": {"mean_actual": test.target[high].mean(), "mean_predicted": preds.lightgbm_tuned[high].mean(),
                          "mae": err[high].mean().to_dict()},
    }
    (ROOT / "results/test_scores.json").write_text(json.dumps(out, indent=2) + "\n")
    area.round(2).to_csv(ROOT / "results/test_by_area.csv")
    gains = pd.Series(model.model.booster_.feature_importance("gain"), index=NUMERIC + ["area"])
    (gains / gains.sum() * 100).round(1).sort_values(ascending=False).to_csv(
        ROOT / "results/feature_importance.csv", header=["percent_of_gain"], index_label="input")
    print(json.dumps(out, indent=1))
    print(area.sort_values("mean_cases", ascending=False).round(2))
    print((gains / gains.sum() * 100).round(1).sort_values(ascending=False).head(12))
