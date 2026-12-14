"""Run the power-cap study on the test window (Sep 1 - Oct 13, 2020)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .sim import Job, simulate

TOTAL_NODES = 980          # Marconi100
WINDOW_START = "2020-09-01"
TUNE_START = "2020-08-01"
CAP_FRACTIONS = (0.9, 0.8, 0.7, 0.6)
SCALES = np.round(np.arange(1.0, 1.61, 0.05), 2)
TARGET_OVER = 0.001


def load_jobs(db: Path, predictions: Path, start: str = WINDOW_START,
              end: str | None = None) -> pd.DataFrame:
    con = duckdb.connect(str(db), read_only=True)
    df = con.execute(f"""
        select j.job_id,
               epoch(j.submit_time - timestamptz '{start} 00:00:00+00') as submit,
               j.run_time_s, j.time_limit_s, j.num_nodes_alloc as nodes,
               -- the 69 traces that missed nodes would make jobs look free
               greatest(j.mean_w_per_node, 300)                as true_w_per_node,
               p.pred_w_per_node, p.pred_p90_w_per_node, p.request_class_w_per_node,
               p.pred_p90_conformal_w_per_node
        from fct_jobs j join read_parquet('{predictions}') p using (job_id)
        where j.submit_time >= timestamptz '{start} 00:00:00+00'
          {f"and j.submit_time < timestamptz '{end} 00:00:00+00'" if end else ""}
          and j.run_time_s > 0
        order by submit, j.job_id
    """).df()
    return df


def nameplate_w_per_node(db: Path) -> float:
    """Conservative budget: the 99th percentile of per-node power before the
    test window. Stands in for 'assume every job runs flat out'."""
    con = duckdb.connect(str(db), read_only=True)
    return con.execute(f"""
        select quantile_cont(mean_w_per_node, 0.99) from fct_jobs
        where submit_time < timestamptz '{WINDOW_START} 00:00:00+00'
          and has_full_trace and not power_trace_suspect and run_time_s >= 600
    """).fetchone()[0]


def make_jobs(df: pd.DataFrame, estimate_col: str | None, nameplate: float,
              scale: float = 1.0) -> list[Job]:
    est = (np.full(len(df), nameplate) if estimate_col is None
           else df[estimate_col].to_numpy() * scale)
    true = df["true_w_per_node"].to_numpy()
    if estimate_col == "true_w_per_node":
        est = true
    return [
        Job(job_id=int(r.job_id), submit=float(r.submit), run=float(r.run_time_s),
            limit=float(max(r.time_limit_s, r.run_time_s)), nodes=int(r.nodes),
            power=float(t * r.nodes), estimate=float(e * r.nodes))
        for r, t, e in zip(df.itertuples(index=False), true, est, strict=False)
    ]


ESTIMATORS = {
    "nameplate (p99 W/node)": None,
    "request class median": "request_class_w_per_node",
    "ML median": "pred_w_per_node",
    "ML p90": "pred_p90_w_per_node",
    "ML p90, conformal": "pred_p90_conformal_w_per_node",
    "oracle (measured)": "true_w_per_node",
}


def tune_scale(df: pd.DataFrame, nameplate: float, frac: float) -> float:
    """Smallest multiplier on the ML median that keeps the August replay under the cap."""
    peak = simulate(make_jobs(df, "true_w_per_node", nameplate), TOTAL_NODES).peak()
    cap = frac * peak
    for k in SCALES:
        res = simulate(make_jobs(df, "pred_w_per_node", nameplate, k), TOTAL_NODES,
                       power_cap=cap)
        if res.time_over(cap) <= TARGET_OVER:
            return float(k)
    return float(SCALES[-1])


def run_study(db: Path, predictions: Path, out: Path) -> pd.DataFrame:
    df = load_jobs(db, predictions)
    nameplate = nameplate_w_per_node(db)

    t0 = time.time()
    free = simulate(make_jobs(df, "true_w_per_node", nameplate), TOTAL_NODES)
    peak0 = free.peak()
    print(f"{len(df)} jobs, uncapped peak {peak0 / 1e3:.0f} kW "
          f"(mean wait {free.waits().mean() / 60:.1f} min), {time.time() - t0:.1f} s")

    rows = [{"cap_fraction": None, "cap_kw": None, "estimator": "no cap",
             **_metrics(free, float("inf"))}]
    tune = load_jobs(db, predictions, TUNE_START, WINDOW_START)
    scales = {}
    for frac in CAP_FRACTIONS:
        cap = frac * peak0
        scales[frac] = tune_scale(tune, nameplate, frac)
        print(f"cap {frac:.0%}: ML median x {scales[frac]:.2f} (tuned on August)")
        runs = [(name, col, 1.0) for name, col in ESTIMATORS.items()]
        runs.append(("ML median, scaled", "pred_w_per_node", scales[frac]))
        for name, col, k in runs:
            t0 = time.time()
            res = simulate(make_jobs(df, col, nameplate, k), TOTAL_NODES, power_cap=cap)
            m = _metrics(res, cap)
            rows.append({"cap_fraction": frac, "cap_kw": cap / 1e3, "estimator": name, **m})
            print(f"cap {frac:.0%} {name:24s} wait {m['mean_wait_min']:7.1f} min  "
                  f"over cap {m['time_over_cap']:6.2%}  peak/cap {m['peak_over_cap']:.3f}  "
                  f"({time.time() - t0:.1f} s)")

    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "power_cap_study.csv", index=False)
    (out / "power_cap_study.json").write_text(json.dumps({
        "jobs": len(df), "uncapped_peak_kw": peak0 / 1e3, "nameplate_w_per_node": nameplate,
        "median_scale_by_cap": {str(f): k for f, k in scales.items()},
        "total_nodes": TOTAL_NODES}, indent=2))
    _plot(table, out)
    return table


def _metrics(res, cap: float) -> dict:
    w = res.waits()
    return {
        "mean_wait_min": float(w.mean() / 60),
        "p95_wait_h": float(np.percentile(w, 95) / 3600),
        "mean_bounded_slowdown": float(res.bounded_slowdown().mean()),
        "time_over_cap": res.time_over(cap) if np.isfinite(cap) else 0.0,
        "peak_over_cap": res.peak() / cap if np.isfinite(cap) else float("nan"),
    }


def _plot(table: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"nameplate (p99 W/node)": "#257de0", "request class median": "#f47230",
              "ML median": "#00b894", "ML p90": "#f2a600",
              "ML p90, conformal": "#8e6bd8",
              "ML median, scaled": "#191919", "oracle (measured)": "#ee7fac"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": text2, "xtick.color": text2,
                         "ytick.color": text2, "axes.labelcolor": text})
    capped = table.dropna(subset=["cap_fraction"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for name, c in colors.items():
        d = capped[capped.estimator == name].sort_values("cap_fraction")
        x = d.cap_fraction * 100
        axs[0].plot(x, d.mean_wait_min, marker="o", color=c, lw=2, ms=5, label=name,
                    markeredgecolor="white")
        axs[1].plot(x, d.time_over_cap * 100, marker="o", color=c, lw=2, ms=5, label=name,
                    markeredgecolor="white")
    axs[0].set_ylabel("mean wait (min)")
    axs[0].set_yscale("log")
    axs[1].set_ylabel("time above the cap (%)")
    for ax, t in zip(axs, ("Queue wait", "Cap violations (actual draw)"), strict=False):
        ax.set_xlabel("power cap (% of uncapped peak)")
        ax.set_title(t, loc="left", color=text)
        ax.invert_xaxis()
        ax.grid(axis="y", color=grid)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    axs[1].annotate("nameplate, both ML p90 lines, scaled median\n"
                    "and oracle overlap here (< 0.4%)", (75, 0.4),
                    xytext=(78, 6), fontsize=9, color=text2,
                    arrowprops=dict(arrowstyle="-", color=text2, lw=0.8))
    fig.savefig(out / "power_cap_study.png", dpi=130)
