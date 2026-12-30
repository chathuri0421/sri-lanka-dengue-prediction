"""Baselines for the two-week-ahead forecast, scored on the 2023 validation year.

The 2024-2025 test set is deliberately not scored here. It is for the final model.
"""
import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CASE_FEATURES, CATEGORICAL, ROOT, SEASON_FEATURES, WEATHER_FEATURES, build, load, split


def scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
    }


def linear_model():
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    prepare = ColumnTransformer([
        ("cases", make_pipeline(SimpleImputer(strategy="median"), log, StandardScaler()), CASE_FEATURES),
        ("other", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         WEATHER_FEATURES + SEASON_FEATURES),
        ("area", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return make_pipeline(prepare, LinearRegression())


if __name__ == "__main__":
    parts = split(build(load()))
    for name, p in parts.items():
        print(f"{name}: {len(p):,} rows, target weeks {p.target_week.min():%m/%d/%y} to {p.target_week.max():%m/%d/%y}")
    train, val = parts["train"], parts["validation"]
    assert train.target_week.max() < val.target_week.min()

    model = linear_model().fit(train, np.log1p(train.target))
    linear = np.expm1(model.predict(val)).clip(min=0)
    # Where this week's count is blank, use the recent average instead.
    same = val.cases_now.fillna(val.cases_mean4)
    assert same.notna().all()

    results = {"same_as_this_week": scores(val.target, same),
               "linear_regression": scores(val.target, linear)}
    for name, r in results.items():
        print(name, {k: round(v, 3) for k, v in r.items()})
    path = ROOT / "results/baseline_validation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
