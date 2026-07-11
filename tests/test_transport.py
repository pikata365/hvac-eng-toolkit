"""transport のテスト(ファン・ポンプの搬送動力)。"""

import os

import numpy as np
import pytest

from hvactools import transport as tr


@pytest.fixture(scope="module")
def cmp():
    return tr.damper_vs_vfd(q0_m3h=10000, dp0_pa=800, eta=0.6)


def test_vfd_beats_damper_at_part_flow(cmp):
    row = cmp[np.isclose(cmp["流量比 [-]"], 0.6)].iloc[0]
    assert row["回転数制御: 動力 [kW]"] < row["ダンパ絞り: 動力 [kW]"] * 0.5


def test_equal_at_design_point(cmp):
    # 定格点では両者ほぼ同等(差はインバータ損失 1/0.95 のみ)
    row = cmp[np.isclose(cmp["流量比 [-]"], 1.0)].iloc[0]
    ratio = row["回転数制御: 動力 [kW]"] / row["ダンパ絞り: 動力 [kW]"]
    assert abs(ratio - 1 / 0.95) < 0.05


def test_affinity_cube_law():
    # 固定圧ゼロの系では、回転数制御の動力は概ね流量比の3乗に従う
    cmp = tr.damper_vs_vfd(10000, 800, eta=0.6, eta_vfd=1.0,
                           flow_fractions=[0.5, 1.0])
    w50 = cmp[np.isclose(cmp["流量比 [-]"], 0.5)]["回転数制御: 動力 [kW]"].iloc[0]
    w100 = cmp[np.isclose(cmp["流量比 [-]"], 1.0)]["回転数制御: 動力 [kW]"].iloc[0]
    assert abs(w50 / w100 - 0.5**3) < 0.02


def test_solve_speed_ratio_consistent():
    # 解いた回転数比でファン曲線が目標点を通ること
    n = tr.solve_speed_ratio(6000, 10000, 800, 288.0)
    assert abs(float(tr.fan_pressure(6000, 10000, 800, n)) - 288.0) < 1.0


def test_fit_fan_curve():
    # 既知係数の曲線上の点から係数を復元できる
    pts = [(q, 1000 - 5e-6 * q**2) for q in (4000, 8000, 12000)]
    c0, c2 = tr.fit_fan_curve(pts)
    assert abs(c0 - 1000) < 1e-6 and abs(c2 - 5e-6) < 1e-12


def test_invalid_eta_raises():
    with pytest.raises(ValueError):
        tr.shaft_power_kw(1000, 500, eta=0)


def test_zero_reference_flow_raises():
    """定格風量 q0_m3h=0 はゼロ除算でなく ValueError。"""
    with pytest.raises(ValueError):
        tr.fan_pressure(5000, 0, 800)
    with pytest.raises(ValueError):
        tr.system_pressure(5000, 0, 800)


def test_plot_renders(out_dir):
    tr.plot_damper_vs_vfd(10000, 800).write_html(
        os.path.join(out_dir, "transport.html"), include_plotlyjs="cdn")
