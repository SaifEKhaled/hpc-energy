import numpy as np

from hpcenergy.conformal import conformal_quantile, rolling_offsets


def test_quantile_is_the_conformal_order_statistic():
    s = np.arange(1, 20, dtype=float)
    assert conformal_quantile(s, 0.1) == 18.0
    assert conformal_quantile(np.array([1.0, 2.0]), 0.1) == float("inf")


def test_only_jobs_finished_before_submission_count():
    end = np.arange(1000.0)
    score = np.zeros(1000)
    score[500:] = 100.0
    off = rolling_offsets(end, score, np.array([400.0, 500.0, 999.0]),
                          window=300, min_n=50)
    assert off[0] == 0.0 and off[1] == 0.0
    assert off[2] == 100.0


def test_min_n_means_no_correction():
    off = rolling_offsets(np.arange(10.0), np.full(10, 5.0), np.array([5.0, 20.0]), min_n=20)
    assert (off == 0).all()


def test_recalibration_restores_coverage_under_drift():
    rng = np.random.default_rng(0)
    n = 20000
    t = np.sort(rng.uniform(0, 1000, n))
    y = rng.normal(0, 1, n) + t / 250
    bound = np.full(n, 1.2816)
    raw = np.mean(y <= bound)
    off = rolling_offsets(t + 1.0, y - bound, t, alpha=0.1, window=1000)
    late = t > 200
    fixed = np.mean((y <= bound + off)[late])
    assert raw < 0.5
    assert 0.87 < fixed < 0.93
