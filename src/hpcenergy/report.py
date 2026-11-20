"""Figures for the README, straight from the dbt marts."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, PURPLE = "#257de0", "#f47230", "#8a63d2"


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.labelcolor": TEXT})


def _clean(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_figures(db: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db), read_only=True)

    # 1. share of jobs vs share of energy, by outcome
    d = con.execute("""
        select job_state, n_jobs / sum(n_jobs) over () as job_share, share_of_energy
        from mart_energy_by_outcome order by share_of_energy
    """).df()
    fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
    y = np.arange(len(d))
    ax.barh(y + 0.19, d.job_share * 100, height=0.36, color=BLUE, label="share of jobs")
    ax.barh(y - 0.19, d.share_of_energy * 100, height=0.36, color=ORANGE,
            label="share of energy")
    for yi, js, es in zip(y, d.job_share, d.share_of_energy, strict=True):
        ax.text(js * 100 + 0.8, yi + 0.19, f"{js:.1%}", va="center", fontsize=8.5, color=TEXT)
        ax.text(es * 100 + 0.8, yi - 0.19, f"{es:.1%}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, d.job_state)
    ax.set_xlabel("%")
    ax.set_xlim(0, 88)
    ax.set_title("How jobs ended, and where the energy went (May-Oct 2020)", loc="left",
                 color=TEXT)
    ax.legend(frameon=False, loc="lower right")
    _clean(ax)
    fig.savefig(out / "energy_by_outcome.png", dpi=130)

    # 2. power timeline
    d = con.execute("select hour, mean_kw, peak_kw from mart_power_timeline order by hour").df()
    d = d.set_index("hour").resample("D").agg({"mean_kw": "mean", "peak_kw": "max"})
    fig, ax = plt.subplots(figsize=(10, 3.4), constrained_layout=True)
    ax.fill_between(d.index, d.mean_kw, d.peak_kw, color=BLUE, alpha=0.18, lw=0,
                    label="daily peak (20 s)")
    ax.plot(d.index, d.mean_kw, color=BLUE, lw=2, label="daily mean")
    ax.set_ylabel("kW")
    ax.set_ylim(0, None)
    ax.set_title("Measured power of the PM100 jobs on Marconi100", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="upper left", ncols=2)
    _clean(ax, "y")
    fig.savefig(out / "power_timeline.png", dpi=130)

    # 3. GPU-hours: likely idle vs in use, and how concentrated the idle part is
    d = con.execute("""
        select gpu_usage, gpu_hours from mart_gpu_idle where gpu_hours > 0
        order by gpu_hours desc
    """).df()
    u = con.execute("""
        select gpu_hours_likely_idle from dim_users
        where gpu_hours_likely_idle > 0 order by 1 desc
    """).df().gpu_hours_likely_idle.to_numpy()
    cum = np.cumsum(u) / u.sum()

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axs[0]
    ax.barh(d.gpu_usage, d.gpu_hours / 1e6, color=[BLUE, ORANGE][: len(d)], height=0.5)
    total = d.gpu_hours.sum()
    for i, v in enumerate(d.gpu_hours):
        ax.text(v / 1e6 + 0.05, i, f"{v / 1e6:.2f} M ({v / total:.0%})", va="center",
                fontsize=9, color=TEXT)
    ax.set_xlabel("GPU-hours (millions)")
    ax.set_xlim(0, d.gpu_hours.max() / 1e6 * 1.35)
    ax.invert_yaxis()
    ax.set_title("Allocated GPU-hours by apparent use", loc="left", color=TEXT)
    _clean(ax)

    ax = axs[1]
    ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=ORANGE, lw=2)
    k = 10
    ax.scatter([k], [cum[k - 1] * 100], color=ORANGE, s=30, zorder=3,
               edgecolor="white", linewidth=1)
    ax.annotate(f"top {k} users: {cum[k - 1]:.0%}", (k, cum[k - 1] * 100),
                xytext=(40, cum[k - 1] * 100 - 18), fontsize=9, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xscale("log")
    ax.set_xlabel("users, ranked by likely-idle GPU-hours")
    ax.set_ylabel("cumulative share (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Who holds them", loc="left", color=TEXT)
    _clean(ax, "y")
    fig.savefig(out / "gpu_idle.png", dpi=130)

    # 4. how much of the requested time limit jobs use
    d = con.execute("""
        select job_state, frac_bin, n_jobs, node_hours_requested, node_hours_used
        from mart_runtime_usage order by job_state, frac_bin
    """).df()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.3, 1]})
    med = dict(con.execute("""
        select job_state, median(runtime_fraction_of_limit) from fct_jobs
        where time_limit_s > 0 and run_time_s > 0 group by 1
    """).fetchall())
    ax = axs[0]
    for state, color in (("COMPLETED", BLUE), ("FAILED", ORANGE), ("CANCELLED", PURPLE)):
        g = d[d.job_state == state]
        # bins are lower edges; the cumulative share is reached at the upper edge
        upper = np.minimum(g.frac_bin.to_numpy() * 10 ** 0.1, 1.0)
        cum = np.cumsum(g.n_jobs.to_numpy()) / g.n_jobs.sum() * 100
        ax.step(np.r_[1e-4, upper], np.r_[0, cum], where="pre", color=color, lw=2,
                label=f"{state.lower()} (median {med[state]:.1%})")
    ax.axhline(50, color=TEXT2, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.set_ylim(0, 100)
    ax.set_xlabel("fraction of the time limit used (log)")
    ax.set_ylabel("cumulative share of jobs (%)")
    ax.set_title("Most jobs end long before their time limit", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    _clean(ax, "y")

    ax = axs[1]
    t = d.groupby("job_state")[["node_hours_requested", "node_hours_used"]].sum()
    t = t.sort_values("node_hours_requested").tail(4) / 1e6
    y = np.arange(len(t))
    ax.barh(y + 0.19, t.node_hours_requested, height=0.36, color=GRID, label="requested")
    ax.barh(y - 0.19, t.node_hours_used, height=0.36, color=BLUE, label="used")
    for yi, r, u in zip(y, t.node_hours_requested, t.node_hours_used, strict=True):
        ax.text(r + 0.08, yi + 0.19, f"{r:.2f} M", va="center", fontsize=8.5, color=TEXT)
        ax.text(u + 0.08, yi - 0.19, f"{u:.2f} M ({u / r:.0%})", va="center", fontsize=8.5,
                color=TEXT)
    ax.set_yticks(y, t.index)
    ax.set_xlim(0, t.node_hours_requested.max() * 1.3)
    ax.set_xlabel("node-hours (millions)")
    ax.set_title("Requested vs used node-hours", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="lower right")
    _clean(ax)
    fig.savefig(out / "runtime_usage.png", dpi=130)
