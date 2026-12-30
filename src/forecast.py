"""Make one two-week-ahead forecast from the saved model. Used by the app."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import CATEGORICAL, NUMERIC, ROOT, build

EDITABLE = ["cases", "rain_mm", "temp_c", "humidity_pct"]
# Share of the area's past weeks that were below the forecast.
RISK_LEVELS = [(90, "High"), (75, "Elevated"), (50, "Moderate"), (0, "Low")]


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
    share_below = float((history.dropna() < predicted).mean() * 100)
    level = next(name for floor, name in RISK_LEVELS if share_below >= floor)
    return level, share_below
