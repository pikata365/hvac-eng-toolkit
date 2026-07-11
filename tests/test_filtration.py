"""filtration のテスト(フィルタ・PM2.5)。"""

import os

import pytest

from hvactools import filtration as flt


def test_better_filter_lower_concentration():
    c_low = flt.steady_state_pm(135, 300, 35, eta_oa=0.05)
    c_high = flt.steady_state_pm(135, 300, 35, eta_oa=0.85)
    assert c_high < c_low * 0.3


def test_io_ratio_below_one():
    # 室内発生ゼロなら沈着・捕集のぶん室内は外気より低い
    assert flt.io_ratio(300, 135, eta_oa=0.05) < 1.0


def test_timeseries_converges():
    ss = flt.steady_state_pm(135, 300, 35, 0.65, 600, 0.85)
    df = flt.pm_timeseries(volume_m3=135, oa_m3h=300, c_out=35, eta_oa=0.65,
                           rec_m3h=600, eta_rec=0.85, initial=35)
    assert abs(df["室内PM2.5 [µg/m³]"].iloc[-1] - ss) < 0.5


def test_recirculation_filter_helps():
    base = flt.steady_state_pm(135, 300, 35, eta_oa=0.65)
    with_rec = flt.steady_state_pm(135, 300, 35, eta_oa=0.65,
                                   rec_m3h=600, eta_rec=0.85)
    assert with_rec < base


def test_fan_penalty_positive():
    pen = flt.filter_fan_penalty(airflow_m3h=300, dp_increase_pa=80)
    assert pen["追加ファン動力 [kW]"] > 0
    assert pen["年間コスト増 [円]"] > 0


def test_no_sink_raises():
    with pytest.raises(ValueError):
        flt.steady_state_pm(135, 0, 35, k_dep=0.0)


def test_pm_timeseries_zero_sink_linear_growth():
    """除去項ゼロ(換気・沈着なし)+initial指定は ZeroDivisionError にならず、

    室内発生ぶんで濃度が線形に増加する(解析解)。
    """
    df = flt.pm_timeseries(volume_m3=100, oa_m3h=0.0, c_out=0.0,
                           rec_m3h=0.0, gen_ug_h=1000.0, k_dep=0.0,
                           initial=0.0, n_steps=6, dt_min=60.0)
    c = df["室内PM2.5 [µg/m³]"].values
    # 1時間あたり 1000/100 = 10 µg/m³ ずつ増加(等差)
    diffs = [round(c[i + 1] - c[i], 3) for i in range(len(c) - 1)]
    assert all(abs(d - 10.0) < 1e-6 for d in diffs)


def test_plot_renders(out_dir):
    df = flt.pm_timeseries(135, 300, 35, eta_oa=0.65, initial=35)
    flt.plot_pm_timeseries(df).write_html(
        os.path.join(out_dir, "pm25.html"), include_plotlyjs="cdn")
