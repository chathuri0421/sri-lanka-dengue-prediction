"""Turn the weekly table into inputs for predicting cases two weeks ahead.

Every input for a row is known by the end of `week_start`'s week. The target is
the count in the same area HORIZON weeks later.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/dengue_weather.csv"
HORIZON = 2

CASE_FEATURES = ["cases_now", "cases_lag1", "cases_lag2", "cases_lag3", "cases_lag7",
                 "cases_same_season", "cases_mean4", "cases_mean12", "national_now"]
WEATHER_FEATURES = [f"{v}_{p}" for v in ("rain_mm", "temp_c", "humidity_pct")
                    for p in ("recent4", "weeks5to8", "weeks9to12")]
SEASON_FEATURES = ["season_sin", "season_cos"]
NUMERIC = CASE_FEATURES + WEATHER_FEATURES + SEASON_FEATURES
CATEGORICAL = ["area"]


def load():
    return pd.read_csv(DATA, parse_dates=["week_start", "week_end"])


def build(df):
    df = df.sort_values(["area", "week_start"]).reset_index(drop=True)
    by_area = df.groupby("area")
    cases = by_area["cases"]
    out = df[["area", "week_start"]].copy()
    # The newest weeks have no later row yet, so count forward from the week itself.
    out["target_week"] = by_area["week_start"].shift(-HORIZON).fillna(
        df["week_start"] + pd.Timedelta(weeks=HORIZON))
    out["target"] = cases.shift(-HORIZON)

    out["cases_now"] = df["cases"]
    for k in (1, 2, 3, 7):
        out[f"cases_lag{k}"] = cases.shift(k)
    out["cases_same_season"] = cases.shift(52 - HORIZON)
    for w in (4, 12):
        out[f"cases_mean{w}"] = cases.transform(lambda s: s.rolling(w, min_periods=w // 2).mean())
    # Mean, not sum, so that a few blank areas do not look like a fall in cases.
    out["national_now"] = df.groupby("week_start")["cases"].transform("mean")

    for v in ("rain_mm", "temp_c", "humidity_pct"):
        mean4 = by_area[v].transform(lambda s: s.rolling(4, min_periods=3).mean())
        shifted = mean4.groupby(df["area"])
        out[f"{v}_recent4"] = mean4
        out[f"{v}_weeks5to8"] = shifted.shift(4)
        out[f"{v}_weeks9to12"] = shifted.shift(8)

    angle = 2 * np.pi * out["target_week"].dt.dayofyear / 365.25
    out["season_sin"], out["season_cos"] = np.sin(angle), np.cos(angle)
    return out


def split(table):
    """Time-ordered split by the week being predicted."""
    t = table.dropna(subset=["target"])
    year = t["target_week"].dt.year
    return {"train": t[year <= 2022], "validation": t[year == 2023], "test": t[year >= 2024]}
