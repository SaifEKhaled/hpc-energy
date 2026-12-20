import numpy as np
import pandas as pd

from hpcenergy import runtime


def frame(**cols):
    base = {"time_limit_s": [3600, 3600, 600], "hist_recent2_run_time_s": [100.0, None, 5000.0],
            "hist_mean_runtime_fraction": [0.5, None, 2.0]}
    base.update(cols)
    return pd.DataFrame(base)


def test_recent2_falls_back_to_limit_and_is_capped():
    assert runtime.baseline_recent2(frame()).tolist() == [100.0, 3600.0, 600.0]


def test_user_fraction_capped_at_limit():
    assert runtime.baseline_user_fraction(frame()).tolist() == [1800.0, 3600.0, 600.0]


def test_metrics_perfect_and_double():
    y = np.array([10.0, 100.0])
    assert runtime.metrics(y, y)["mean_abs_log2_err"] == 0
    m = runtime.metrics(y, 2 * y)
    assert m["mean_abs_log2_err"] == 1 and m["within_2x"] == 1 and m["underestimated"] == 0
