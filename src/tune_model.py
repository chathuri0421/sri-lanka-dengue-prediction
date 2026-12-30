"""Tune LightGBM for the two-week-ahead forecast.

Settings are chosen on four yearly folds (2019-2022), each trained only on
earlier weeks. 2023 is then a check that played no part in the choice.
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from features import CATEGORICAL, NUMERIC, ROOT, build, load
from train_baseline import linear_model, scores

FOLDS = (2019, 2020, 2021, 2022)
CHECK_YEAR = 2023
PARAMS = ROOT / "results/best_params.json"


def usable(table):
    return table.dropna(subset=["target"])


def persistence(t):
    """This week's count, or the recent average where it is blank."""
    return t["cases_now"].fillna(t["cases_mean4"]).fillna(t["cases_mean12"])


def inputs(t, areas):
    x = t[NUMERIC + CATEGORICAL].copy()
    x["area"] = pd.Categorical(x["area"], categories=areas)
    return x


class DengueModel:
    """LightGBM on log cases, or on the log change from the current level."""

    def __init__(self, params):
        p = dict(params)
        self.mode = p.pop("target_mode")
        self.model = lgb.LGBMRegressor(**p, subsample_freq=1, random_state=42, n_jobs=4, verbose=-1)

    def _start(self, t):
        if self.mode == "level":
            return np.zeros(len(t))
        return np.log1p(persistence(t).fillna(0).to_numpy(dtype=float))

    def fit(self, t):
        self.areas = sorted(t["area"].unique())
        self.model.fit(inputs(t, self.areas), np.log1p(t["target"]) - self._start(t))
        return self

    def predict(self, t):
        return np.expm1(self.model.predict(inputs(t, self.areas)) + self._start(t)).clip(min=0)


def before_and_in(table, year):
    y = table["target_week"].dt.year
    return table[y < year], table[y == year]


def fold_mae(table, make):
    out = []
    for year in FOLDS:
        train, val = before_and_in(table, year)
        out.append(scores(val.target, make(train, val))["MAE"])
    return out


def linear_predict(train, val):
    m = linear_model().fit(train, np.log1p(train.target))
    return np.expm1(m.predict(val)).clip(min=0)


def objective(trial, table):
    params = {
        "target_mode": trial.suggest_categorical("target_mode", ["level", "change"]),
        "objective": trial.suggest_categorical("objective", ["regression", "regression_l1"]),
        "n_estimators": trial.suggest_int("n_estimators", 80, 500, step=20),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 30, log=True),
    }
    trial.set_user_attr("params", params)
    return float(np.mean(fold_mae(table, lambda a, b: DengueModel(params).fit(a).predict(b))))


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    table = usable(build(load()))
    table = table[table.target_week.dt.year <= CHECK_YEAR]  # the test years never enter this script

    default = {"target_mode": "level", "objective": "regression"}
    tuning = {
        "same_as_this_week": fold_mae(table, lambda a, b: persistence(b)),
        "linear_regression": fold_mae(table, linear_predict),
        "lightgbm_default": fold_mae(table, lambda a, b: DengueModel(default).fit(a).predict(b)),
    }
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda t: objective(t, table), n_trials=trials)
    best = study.best_trial.user_attrs["params"]
    tuning["lightgbm_tuned"] = fold_mae(table, lambda a, b: DengueModel(best).fit(a).predict(b))

    train, val = before_and_in(table, CHECK_YEAR)
    check = {
        "same_as_this_week": scores(val.target, persistence(val)),
        "linear_regression": scores(val.target, linear_predict(train, val)),
        "lightgbm_default": scores(val.target, DengueModel(default).fit(train).predict(val)),
        "lightgbm_tuned": scores(val.target, DengueModel(best).fit(train).predict(val)),
    }
    PARAMS.write_text(json.dumps(best, indent=2) + "\n")
    (ROOT / "results/tuning.json").write_text(json.dumps(
        {"trials": trials, "tuning_mae_by_year": {k: dict(zip(FOLDS, v)) for k, v in tuning.items()},
         "check_2023": check}, indent=2) + "\n")
    print("Tuning MAE by year", FOLDS)
    for k, v in tuning.items():
        print(f"  {k:20s}", [round(x, 2) for x in v], "mean", round(np.mean(v), 3))
    print("2023 check")
    for k, v in check.items():
        print(f"  {k:20s}", {a: round(b, 3) for a, b in v.items()})
    print("Best settings", best)
    df = study.trials_dataframe()
    print(df.groupby(["params_target_mode", "params_objective"]).value.agg(["count", "min", "median"]).round(3))
