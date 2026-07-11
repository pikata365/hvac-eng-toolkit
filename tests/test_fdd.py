"""fdd のテスト(異常検知)。"""

import os

import numpy as np
import pandas as pd
import pytest

from hvactools import fdd, weather


def test_rolling_detects_spike():
    rng = np.random.default_rng(0)
    x = rng.normal(20.0, 0.3, 500)
    x[250] = 26.0                      # スパイクを仕込む
    res = fdd.rolling_anomaly(x, window=48, k=4.0)
    assert bool(res["flag"].iloc[250])
    assert res["flag"].sum() <= 5      # 誤検知がほぼない


def test_cusum_detects_bems_drift():
    # weather.synthetic_bems は後半1/3にコイル出口温度のドリフトを含む
    bems = weather.synthetic_bems()
    res = fdd.cusum_drift(bems["tdb"])
    n = len(bems)
    assert res["警報開始"] is not None
    assert res["警報開始"] > n // 2    # 前半(正常期間)では警報しない


def test_cusum_no_alarm_on_clean_series():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, 800)
    res = fdd.cusum_drift(x, baseline_points=200)
    assert res["警報開始"] is None


def test_cusum_constant_series_raises():
    with pytest.raises(ValueError):
        fdd.cusum_drift(np.ones(100))


def test_regression_residual_anomaly():
    rng = np.random.default_rng(2)
    t = rng.uniform(20, 35, 200)
    base = pd.DataFrame({"t": t, "e": 10 + 2.0 * t + rng.normal(0, 1, 200)})
    t2 = rng.uniform(20, 35, 100)
    mon = pd.DataFrame({"t": t2, "e": 10 + 2.0 * t2 + rng.normal(0, 1, 100)})
    mon.loc[mon.index[-20]:, "e"] += 15.0   # 気温で説明できない電力増
    res = fdd.regression_residual_anomaly(base, mon, "t", "e")
    assert abs(res["b(勾配)"] - 2.0) < 0.1
    assert res["異常率 [%]"] > 10.0
    assert res["monitor"]["flag"].iloc[-5:].all()


def test_plot_renders(out_dir):
    bems = weather.synthetic_bems()
    res = fdd.cusum_drift(bems["tdb"])
    fdd.plot_anomalies(bems, "tdb", res["flag"], time_col="datetime",
                       title="コイル出口温度のドリフト検知").write_html(
        os.path.join(out_dir, "fdd.html"), include_plotlyjs="cdn")
