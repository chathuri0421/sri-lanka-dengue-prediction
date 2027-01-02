"""Make one two-week-ahead forecast from the saved model. Used by the app."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import CATEGORICAL, NUMERIC, ROOT, build

EDITABLE = ["cases", "rain_mm", "temp_c", "humidity_pct"]


def load_model():
    meta = json.loads((ROOT / "models/dengue_lightgbm.json").read_text())
    assert meta["inputs"] == NUMERIC + CATEGORICAL and meta["target_mode"] == "change"
    return lgb.Booster(model_file=str(ROOT / "models/dengue_lightgbm.txt")), meta


def forecast(booster, meta, data, area, recent):
    """`recent` holds the last weeks for `area`, indexed by week_start, possibly edited."""
    data = data.copy()
    rows = data.index[data["area"].eq(area) & data["week_start"].isin(recent.index)]
    data.loc[rows, EDITABLE] = recent.loc[data.loc[rows, "week_start"], EDITABLE].to_numpy(dtype=float)
    row = build(data).query("area == @area").tail(1)
    x = row[NUMERIC + CATEGORICAL].copy()
    x["area"] = pd.Categorical(x["area"], categories=meta["areas"])
    start = row["cases_now"].fillna(row["cases_mean4"]).iloc[0]
    change = booster.predict(x)[0]
    return max(0.0, float(np.expm1(change + np.log1p(start)))), row["target_week"].iloc[0]


def risk_level(predicted, history):
    """Compare with the area's own past weeks. A project definition, not an official one."""
    past_weeks = history.dropna()
    # Percentage of past weeks that had fewer cases than the forecast.
    share_below = float((past_weeks < predicted).mean() * 100)

    if share_below >= 90:
        level = "High"
    elif share_below >= 75:
        level = "Elevated"
    elif share_below >= 50:
        level = "Moderate"
    else:
        level = "Low"
    return level, share_below
