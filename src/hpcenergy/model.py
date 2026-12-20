"""Predict a job's mean power per node at submission time.

Why per node: total power is (power per node) x (nodes), and the node count is
known at submission. What is not known is how hard the job will drive each
node, which ranges from ~430 W (GPUs idle) to over 1.5 kW.

Ground rules, because this is where these projects usually go wrong:
  * time split, not a random one: train on May-July, tune on August, test
    on September-October. Random splits leak a user's future jobs into training.
  * only features available at submission: the request itself and the
    hist_* columns, which dbt builds from jobs that had *ended* before the
    submission (ASOF join, tested).
  * compare against baselines an operator could actually run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .conformal import rolling_offsets

TARGET = "mean_w_per_node"

REQUEST_FEATURES = [
    "num_nodes_req", "num_cores_req", "mem_req_gb", "time_limit_s", "num_tasks",
    "cores_per_task", "threads_per_core", "gpus_per_node_req", "cores_per_node_req",
    "submit_hour", "submit_dow", "qos_id", "partition_id",
]
HISTORY_FEATURES = [
    "hist_n_jobs", "hist_mean_w_per_node", "hist_std_w_per_node", "hist_mean_runtime_fraction",
    "hist_completion_rate", "hist_energy_kwh", "last_w_per_node", "hist_recent10_w_per_node",
    "hist_shape_n_jobs", "hist_shape_mean_w_per_node",
]
RUNTIME_HISTORY_FEATURES = [
    "last_run_time_s", "hist_recent2_run_time_s", "hist_shape_mean_log_run_time",
    "last_shape_log_run_time",
]
CATEGORICAL = ["qos_id", "partition_id"]

TRAIN_END = "2020-08-01"
VALID_END = "2020-09-01"

CONFORMAL_ALPHA = 0.1
CONFORMAL_WINDOW = 2000
CONFORMAL_WINDOWS = (500, 1000, 2000, 5000, 10000)


def load(db: Path, all_jobs: bool = False) -> pd.DataFrame:
    """Jobs worth predicting: >= 10 minutes and with a trustworthy trace.

    all_jobs=True returns every job (same features) for scoring.
    """
    con = duckdb.connect(str(db), read_only=True)
    where = "true" if all_jobs else (
        "run_time_s >= 600 and has_full_trace and not power_trace_suspect")
    df = con.execute(f"""
        select
            job_id, user_id, submit_time, end_time, run_time_s, num_nodes_alloc, energy_kwh,
            {TARGET},
            {", ".join(f for f in REQUEST_FEATURES if f not in (
                "gpus_per_node_req", "cores_per_node_req", "submit_hour", "submit_dow"))},
            num_gpus_req / num_nodes_req           as gpus_per_node_req,
            num_cores_req / num_nodes_req          as cores_per_node_req,
            hour(submit_time)                      as submit_hour,
            dayofweek(submit_time)                 as submit_dow,
            {", ".join(HISTORY_FEATURES + RUNTIME_HISTORY_FEATURES)}
        from fct_jobs
        where {where}
        order by submit_time, job_id
    """).df()
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def split(df: pd.DataFrame):
    t = df["submit_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    train = df[t < TRAIN_END]
    valid = df[(t >= TRAIN_END) & (t < VALID_END)]
    test = df[t >= VALID_END]
    return train, valid, test


# --- baselines ---------------------------------------------------------------

def baseline_global(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    return np.full(len(test), train[TARGET].median())


def baseline_request_class(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a scheduler can do from the request alone: median by GPUs per node."""
    med = train.groupby("gpus_per_node_req", observed=True)[TARGET].median()
    return test["gpus_per_node_req"].map(med).fillna(train[TARGET].median()).to_numpy()


def baseline_user_history(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Same-shape history, then any history, then the request-class median."""
    fallback = baseline_request_class(train, test)
    pred = test["hist_shape_mean_w_per_node"].fillna(test["hist_mean_w_per_node"]).to_numpy()
    return np.where(np.isnan(pred), fallback, pred)


# --- model ---------------------------------------------------------------------

@dataclass
class Fitted:
    median: lgb.Booster
    p90: lgb.Booster
    features: list[str]


def fit(train: pd.DataFrame, valid: pd.DataFrame, seed: int = 0) -> Fitted:
    features = REQUEST_FEATURES + HISTORY_FEATURES
    common = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  seed=seed, verbose=-1,
                  # All 20 hardware threads on a hybrid laptop CPU made training
                  # ~10x slower than 8 (same oversubscription as in wavegpu's CPU
                  # solver); see README.
                  num_threads=8,
                  # bit-for-bit reproducible results across runs
                  deterministic=True, force_row_wise=True)
    boosters = {}
    for name, params in (("median", {"objective": "l1"}),
                         ("p90", {"objective": "quantile", "alpha": 0.9})):
        dtrain = lgb.Dataset(train[features], train[TARGET], categorical_feature=CATEGORICAL)
        dvalid = lgb.Dataset(valid[features], valid[TARGET], reference=dtrain)
        boosters[name] = lgb.train(
            {**common, **params}, dtrain, num_boost_round=3000, valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    return Fitted(boosters["median"], boosters["p90"], features)


def _epoch(ts: pd.Series) -> np.ndarray:
    return ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[s]").astype(np.int64)


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def mape(y, p):
    return float(np.mean(np.abs(y - p) / y))


def evaluate(db: Path, out: Path) -> dict:
    df = load(db)
    train, valid, test = split(df)
    model = fit(train, valid)
    y = test[TARGET].to_numpy()

    preds = {
        "global median": baseline_global(train, test),
        "median by GPUs/node (request only)": baseline_request_class(train, test),
        "user history (same shape, then any)": baseline_user_history(train, test),
        "LightGBM": model.median.predict(test[model.features],
                                         num_iteration=model.median.best_iteration),
    }
    p90 = model.p90.predict(test[model.features], num_iteration=model.p90.best_iteration)

    # jobs from August on, each usable once it has ended
    pool = pd.concat([valid, test])
    pool_p90 = model.p90.predict(pool[model.features], num_iteration=model.p90.best_iteration)
    pool_end = _epoch(pool["end_time"])
    pool_score = pool[TARGET].to_numpy() - pool_p90
    test_submit = _epoch(test["submit_time"])
    conformal = {}
    for w in CONFORMAL_WINDOWS:
        off = rolling_offsets(pool_end, pool_score, test_submit,
                              alpha=CONFORMAL_ALPHA, window=w)
        conformal[w] = {"coverage": float(np.mean(y <= p90 + off)),
                        "mean_offset_w": float(np.mean(off)),
                        "mean_margin_w": float(np.mean(p90 + off - preds["LightGBM"]))}
    p90_cal = p90 + rolling_offsets(pool_end, pool_score, test_submit,
                                    alpha=CONFORMAL_ALPHA, window=CONFORMAL_WINDOW)
    coverage_by_week = (
        pd.DataFrame({"week": test["submit_time"].dt.tz_convert("UTC").dt.strftime("%G-W%V"),
                      "raw": y <= p90, "conformal": y <= p90_cal})
        .groupby("week").agg(jobs=("raw", "size"), raw=("raw", "mean"),
                             conformal=("conformal", "mean"))
        .reset_index().to_dict(orient="records"))

    cold = (test["hist_n_jobs"] == 0).to_numpy()
    rows = []
    for name, p in preds.items():
        rows.append({
            "model": name,
            "mae_w": mae(y, p), "mape": mape(y, p),
            "mae_w_cold_start": mae(y[cold], p[cold]),
            "mae_w_with_history": mae(y[~cold], p[~cold]),
        })

    # Energy, the quantity an operator budgets: predicted power x nodes x
    # actual runtime (runtime predicted too: see predicted_at_submission).
    hours = test["run_time_s"].to_numpy() / 3600
    nodes = test["num_nodes_alloc"].to_numpy()
    true_mwh = float(np.sum(y * nodes * hours) / 1e6)
    pred_mwh = float(np.sum(preds["LightGBM"] * nodes * hours) / 1e6)

    gain = model.median.feature_importance("gain")
    importance = sorted(zip(model.features, gain / gain.sum(), strict=False), key=lambda t: -t[1])

    result = {
        "n_train": len(train), "n_valid": len(valid), "n_test": len(test),
        "n_test_cold_start": int(cold.sum()),
        "test_period": [str(test["submit_time"].min()), str(test["submit_time"].max())],
        "metrics": rows,
        "p90_coverage": float(np.mean(y <= p90)),
        "p90_mean_margin_w": float(np.mean(p90 - preds["LightGBM"])),
        "p90_conformal": {
            "alpha": CONFORMAL_ALPHA, "window": CONFORMAL_WINDOW,
            "coverage": float(np.mean(y <= p90_cal)),
            "mean_margin_w": float(np.mean(p90_cal - preds["LightGBM"])),
            "by_window": {str(w): v for w, v in conformal.items()},
            "by_week": coverage_by_week,
        },
        "test_energy_mwh": {"measured": true_mwh, "predicted": pred_mwh},
        "importance": [{"feature": f, "gain_share": float(g)} for f, g in importance],
        "best_iterations": {"median": model.median.best_iteration,
                            "p90": model.p90.best_iteration},
    }
    out.mkdir(parents=True, exist_ok=True)

    # Score every job (short ones too) for the scheduling study, which replays
    # the whole test-window workload. Categories must match training.
    everything = load(db, all_jobs=True)
    for c in CATEGORICAL:
        everything[c] = pd.Categorical(everything[c], categories=train[c].cat.categories)
    full = everything[["job_id"]].copy()
    full["pred_w_per_node"] = model.median.predict(
        everything[model.features], num_iteration=model.median.best_iteration)
    full["pred_p90_w_per_node"] = model.p90.predict(
        everything[model.features], num_iteration=model.p90.best_iteration)
    full["request_class_w_per_node"] = baseline_request_class(train, everything)
    full["pred_p90_conformal_w_per_node"] = full["pred_p90_w_per_node"] + rolling_offsets(
        pool_end, pool_score, _epoch(everything["submit_time"]),
        alpha=CONFORMAL_ALPHA, window=CONFORMAL_WINDOW)

    from . import runtime

    rt = everything[everything["run_time_s"] > 0]
    rt_train, rt_valid, rt_test = split(rt)
    rt_model = runtime.fit(rt_train, rt_valid)
    rt_y = rt_test["run_time_s"].to_numpy()
    rt_preds = {
        "requested limit": rt_test["time_limit_s"].to_numpy(float),
        "user's mean fraction x limit": runtime.baseline_user_fraction(rt_test),
        "mean of last two (Tsafrir 2007)": runtime.baseline_recent2(rt_test),
        "LightGBM": runtime.predict(rt_model, rt_test),
    }
    full["pred_runtime_s"] = runtime.predict(rt_model, everything)
    full["recent2_runtime_s"] = runtime.baseline_recent2(everything)
    full.to_parquet(out / "predictions.parquet")

    # energy known at submission: both power and runtime predicted
    rt_of = full.set_index("job_id")["pred_runtime_s"]
    pred_hours = test["job_id"].map(rt_of).to_numpy() / 3600
    result["test_energy_mwh"]["predicted_at_submission"] = float(
        np.sum(preds["LightGBM"] * nodes * pred_hours) / 1e6)
    result["runtime"] = {
        "n_train": len(rt_train), "n_test": len(rt_test),
        "best_iteration": rt_model.best_iteration,
        "metrics": [{"model": k, **runtime.metrics(rt_y, v)} for k, v in rt_preds.items()],
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    _plots(test, y, preds, p90, importance, out)
    return result


def _plots(test, y, preds, p90, importance, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    blue = "#257de0"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": text2, "xtick.color": text2,
                         "ytick.color": text2, "axes.labelcolor": text})

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    ax = axs[0]
    hb = ax.hexbin(y, preds["LightGBM"], gridsize=60, bins="log", cmap="Blues",
                   extent=(300, 1800, 300, 1800), mincnt=1)
    ax.plot([300, 1800], [300, 1800], color=text2, lw=1, ls=(0, (4, 3)))
    ax.set_xlabel("measured mean power per node (W)")
    ax.set_ylabel("predicted at submission (W)")
    ax.set_title("Test set, Sep-Oct 2020", loc="left", color=text)
    fig.colorbar(hb, ax=ax, label="jobs (log)")

    ax = axs[1]
    names = list(preds)
    vals = [mae(y, preds[n]) for n in names]
    ax.barh(range(len(names)), vals, color=blue, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 3, i, f"{v:.0f} W", va="center", color=text, fontsize=9)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("mean absolute error (W per node)")
    ax.set_title("Error vs baselines", loc="left", color=text)
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(out / "prediction.png", dpi=130)

    fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
    top = importance[:12][::-1]
    ax.barh([f for f, _ in top], [g for _, g in top], color=blue, height=0.6)
    ax.set_xlabel("share of total split gain")
    ax.set_title("What the model uses", loc="left", color=text)
    ax.grid(axis="x", color=grid)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(out / "importance.png", dpi=130)
