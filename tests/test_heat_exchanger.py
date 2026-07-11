"""heat_exchanger のテスト(ε-NTU法)。"""

import os

import numpy as np
import pytest

from hvactools import heat_exchanger as hx


def test_cr_zero_analytic():
    # 片側相変化(Cr=0)の解析解 ε = 1 - exp(-NTU)
    assert abs(hx.effectiveness(2.0, 0.0) - (1 - np.exp(-2.0))) < 1e-9


def test_counter_beats_parallel():
    assert (hx.effectiveness(2, 0.8, "counter")
            > hx.effectiveness(2, 0.8, "parallel"))


def test_energy_balance_both_sides():
    res = hx.solve_hx(2.0, hx.capacity_rate_water(60),
                      hx.capacity_rate_air(5000), 50, 20, flow="cross")
    q_hot = res.c_hot * (res.t_hot_in - res.t_hot_out)
    q_cold = res.c_cold * (res.t_cold_out - res.t_cold_in)
    assert abs(q_hot - q_cold) < 1e-6
    assert 0 < res.eps < 1


def test_required_ua_inverse():
    c_h, c_c = hx.capacity_rate_water(60), hx.capacity_rate_air(5000)
    fwd = hx.solve_hx(2.0, c_h, c_c, 50, 20, "cross")
    inv = hx.required_ua(fwd.q_kw, c_h, c_c, 50, 20, "cross")
    assert abs(inv.ua_kw_k - 2.0) < 0.01


def test_qmax_limit_raises():
    c_h, c_c = hx.capacity_rate_water(60), hx.capacity_rate_air(5000)
    with pytest.raises(ValueError):
        hx.required_ua(1000, c_h, c_c, 50, 20)  # 理論最大超え


def test_required_ua_parallel_cr1_unreachable_raises():
    """並流 Cr=1 は ε上限0.5。目標0.7·Qmax は達成不能で ValueError。

    旧実装は q_max=Cmin·ΔT だけを見て 0.7·Qmax を「達成可能」と誤判定し、
    上限 UA=1e4 に張り付いた誤答(実現15kW/目標21kW)を返していた。
    """
    c_h = hx.capacity_rate_air(5000)
    c_c = c_h                      # Cr=1
    q_max = min(c_h, c_c) * (50 - 20)
    with pytest.raises(ValueError):
        hx.required_ua(0.7 * q_max, c_h, c_c, 50, 20, "parallel")


def test_required_ua_parallel_reachable_returns_solution():
    """並流でも ε上限0.5 未満の目標なら従来どおり正しい UA を逆算できる。"""
    c_h = hx.capacity_rate_air(5000)
    c_c = c_h                      # Cr=1, ε上限 0.5
    fwd = hx.solve_hx(1.5, c_h, c_c, 50, 20, "parallel")
    assert fwd.eps < 0.5           # 上限未満で到達可能な点
    inv = hx.required_ua(fwd.q_kw, c_h, c_c, 50, 20, "parallel")
    assert abs(inv.ua_kw_k - 1.5) < 0.02


def test_eps_max_limit_values():
    # 並流 Cr=1 → 0.5、向流・直交流は 1.0
    assert abs(hx._eps_max_limit(1.0, "parallel") - 0.5) < 1e-9
    assert abs(hx._eps_max_limit(0.5, "parallel") - 1 / 1.5) < 1e-9
    assert hx._eps_max_limit(1.0, "counter") == 1.0
    assert hx._eps_max_limit(0.8, "cross") == 1.0


def test_result_base_str():
    """HXResult は ResultBase 継承(str() で summary が読める。verdict なし)。"""
    from hvactools.results import ResultBase

    res = hx.solve_hx(2.0, hx.capacity_rate_water(60),
                      hx.capacity_rate_air(5000), 50, 20, flow="cross")
    assert isinstance(res, ResultBase)
    assert "交換熱量" in str(res)
    assert res.verdict_rows() == []   # 合否が自然に定義できないため判定なし


def test_temperature_profile(out_dir):
    res = hx.solve_hx(2.0, hx.capacity_rate_water(60),
                      hx.capacity_rate_air(5000), 50, 20, "counter")
    fig = hx.plot_temperature_profile(res)
    fig.write_html(os.path.join(out_dir, "hx_profile.html"),
                   include_plotlyjs="cdn")
    # 直交流はプロファイル非対応
    res_x = hx.solve_hx(2.0, res.c_hot, res.c_cold, 50, 20, "cross")
    with pytest.raises(ValueError):
        hx.plot_temperature_profile(res_x)
