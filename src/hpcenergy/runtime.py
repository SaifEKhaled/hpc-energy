"""Predict a job's runtime at submission, for backfill planning.

Users ask for far more time than they use (median job: 3% of its limit), so a
scheduler that plans with the limit sees holes in the future that are not
there. Same rules as the power model: time split, submission-time features
only. The target is log runtime, since runtimes span seconds to a day.

The model boosts from the Tsafrir et al. (2007) estimate (mean of the user's
last two runtimes) rather than from a constant: on its own LightGBM did not
beat that baseline.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .model import CATEGORICAL, HISTORY_FEATURES, REQUEST_FEATURES, RUNTIME_HISTORY_FEATURES

FEATURES = REQUEST_FEATURES + HISTORY_FEATURES + RUNTIME_HISTORY_FEATURES


def log_target(df: pd.DataFrame) -> np.ndarray:
    return np.log(df["run_time_s"].clip(lower=1).to_numpy())


def baseline_recent2(df: pd.DataFrame) -> np.ndarray:
    """Tsafrir et al. (2007): mean of the user's last two runtimes, capped at the limit."""
    p = df["hist_recent2_run_time_s"].fillna(df["time_limit_s"]).to_numpy(float)
    return np.clip(p, 1.0, df["time_limit_s"].to_numpy())


def baseline_user_fraction(df: pd.DataFrame) -> np.ndarray:
    """The user's mean used fraction of the limit times this job's limit."""
    frac = df["hist_mean_runtime_fraction"].fillna(1.0).clip(upper=1.0).to_numpy()
    return np.maximum(frac * df["time_limit_s"].to_numpy(), 1.0)


def _init(df: pd.DataFrame) -> np.ndarray:
    return np.log(baseline_recent2(df))


def fit(train: pd.DataFrame, valid: pd.DataFrame, seed: int = 0) -> lgb.Booster:
    params = dict(objective="l1", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=seed,
                  verbose=-1, num_threads=8, deterministic=True, force_row_wise=True)
    dtrain = lgb.Dataset(train[FEATURES], log_target(train), init_score=_init(train),
                         categorical_feature=CATEGORICAL)
    dvalid = lgb.Dataset(valid[FEATURES], log_target(valid), init_score=_init(valid),
                         reference=dtrain)
    return lgb.train(params, dtrain, num_boost_round=3000, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def predict(booster: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    """Seconds, never above the limit (Slurm kills the job there anyway)."""
    raw = booster.predict(df[FEATURES], num_iteration=booster.best_iteration) + _init(df)
    return np.clip(np.exp(raw), 1.0, df["time_limit_s"].to_numpy())


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = np.abs(np.log2(p / y))
    return {
        # log error is what matters for planning: 10 min vs 20 min is as wrong as 5 h vs 10 h
        "mean_abs_log2_err": float(np.mean(err)),
        "median_abs_log2_err": float(np.median(err)),
        "within_2x": float(np.mean(err <= 1)),
        "mae_h": float(np.mean(np.abs(p - y)) / 3600),
        "underestimated": float(np.mean(p < y)),
        "planned_over_used": float(np.sum(p) / np.sum(y)),
    }
