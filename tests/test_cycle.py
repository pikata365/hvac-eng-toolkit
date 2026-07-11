"""cycle / cycle_plot のテスト(冷凍サイクル計算と p-h 線図)。"""

import os

import numpy as np
import pytest

from hvactools import RefrigerationCycle, compare_refrigerants, cop_sensitivity
from hvactools.cycle_plot import plot_cop_map, plot_ph_compare


@pytest.fixture(scope="module")
def cyc():
    """標準条件(R410A, 蒸発5°C/凝縮45°C)のサイクル。"""
    return RefrigerationCycle("R410A", t_evap=5, t_cond=45, superheat=5,
                              subcool=5, eta_isentropic=0.75, capacity_kw=10)


def test_cop_in_sensible_range(cyc):
    assert 2 < cyc.cop_cooling < 6


def test_heating_cop_identity(cyc):
    # 熱力学的恒等式: 暖房COP = 冷房COP + 1
    assert abs(cyc.cop_heating - cyc.cop_cooling - 1) < 0.02


def test_compressor_power_positive(cyc):
    assert cyc.compressor_power_kw > 0


def test_discharge_above_condensing(cyc):
    assert cyc.discharge_temp > cyc.t_cond


def test_state4_is_two_phase(cyc):
    assert 0 < cyc.pt4.quality < 1


def test_heat_balance(cyc):
    # 凝縮器放熱 = 冷凍能力 + 圧縮動力
    balance = abs(cyc.condenser_heat_kw - (cyc.capacity_kw + cyc.compressor_power_kw))
    assert balance < 0.05


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        RefrigerationCycle("R410A", t_evap=50, t_cond=45)   # 蒸発 >= 凝縮
    with pytest.raises(ValueError):
        RefrigerationCycle("R744", t_evap=0, t_cond=40)     # CO2の臨界温度超え
    with pytest.raises(ValueError):
        RefrigerationCycle("R410A", 5, 45, eta_isentropic=1.5)


def test_negative_superheat_subcool_raise():
    """負の過熱度・過冷却度は黙って0扱いにせず ValueError にすること。"""
    with pytest.raises(ValueError):
        RefrigerationCycle("R410A", 5, 45, superheat=-1)
    with pytest.raises(ValueError):
        RefrigerationCycle("R410A", 5, 45, subcool=-1)


def test_extreme_subcool_quality_sentinel():
    """極端な過冷却(subcool > t_cond − t_evap)で状態4が過冷却液のままの場合、
    CoolProp の番兵値 -1.0 をそのまま乾き度として表示しないこと。

    R410A 蒸発5°C/凝縮45°C, subcool=45 K → T3 = 0°C < 蒸発温度 5°C なので
    膨張後(h4 = h3)も蒸発圧で過冷却液のまま。乾き度は NaN(表では "-")。
    """
    cyc = RefrigerationCycle("R410A", 5, 45, subcool=45)
    assert np.isnan(cyc.pt4.quality)
    row = cyc.states_table().iloc[-1]  # 最終行 = 状態点4
    assert row["乾き度 [-]"] == "-"


def test_sensitivity_monotonic():
    df = cop_sensitivity("R32", t_evap_range=np.arange(0, 11, 2.0),
                         t_cond_range=np.arange(35, 56, 5.0))
    assert df.shape == (6, 5)
    assert df.iloc[-1, 0] > df.iloc[0, 0]   # 蒸発温度が高いほどCOP大
    assert df.iloc[0, 0] > df.iloc[0, -1]   # 凝縮温度が低いほどCOP大


def test_cop_below_carnot_limit():
    """実サイクルの冷房COPは必ず逆カルノーCOP(理論上限)未満(複数冷媒×温度)。

    熱力学第二法則: どんな実サイクルも同一温度間のカルノー効率を超えられない。
    """
    for ref in ("R410A", "R32", "R134a", "R290"):
        for te, tc in ((0, 40), (5, 45), (-10, 50)):
            cyc = RefrigerationCycle(ref, te, tc)
            assert 0 < cyc.cop_cooling < cyc.cop_carnot, (ref, te, tc)


def test_r134a_standard_cycle_textbook_cop():
    """教科書標準サイクル(R134a, 蒸発−10°C/凝縮40°C, 過熱0/過冷却0,
    断熱効率1.0)の理論冷房COPをアンカーする。

    根拠: 文献の R134a 標準蒸気圧縮サイクル(−10/40°C, 理想圧縮)の
    理論COPは概ね 3.8〜4.3(冷凍工学の教科書・REFPROP系の公表値の範囲)。
    厳密値は CoolProp の飽和物性から独立に再構成して照合する
    (h1=蒸発圧の飽和蒸気, 等エントロピー圧縮 h2s, h3=凝縮圧の飽和液, h4=h3)。
    """
    from CoolProp.CoolProp import PropsSI

    ref = "R134a"
    cyc = RefrigerationCycle(ref, -10, 40, superheat=0, subcool=0,
                             eta_isentropic=1.0)
    # 文献の妥当レンジで挟む
    assert 3.8 < cyc.cop_cooling < 4.3
    # CoolProp 飽和物性から独立に組んだ理論COPと一致(実装の状態点構成の検証)
    p_e = PropsSI("P", "T", 263.15, "Q", 1, ref)   # 蒸発圧(−10°C 飽和)
    p_c = PropsSI("P", "T", 313.15, "Q", 0, ref)   # 凝縮圧(40°C 飽和)
    h1 = PropsSI("H", "P", p_e, "Q", 1, ref)
    s1 = PropsSI("S", "P", p_e, "Q", 1, ref)
    h2s = PropsSI("H", "P", p_c, "S", s1, ref)     # 等エントロピー圧縮
    h3 = PropsSI("H", "P", p_c, "Q", 0, ref)
    cop_theory = (h1 - h3) / (h2s - h1)
    assert abs(cyc.cop_cooling - cop_theory) < 1e-3


def test_capacity_scales_flow_and_power():
    """冷凍能力を2倍にすると冷媒循環量・圧縮動力が正確に2倍(比例)。

    COP・比エンタルピー差は能力によらないので、絶対量は能力に線形。
    """
    c1 = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
    c2 = RefrigerationCycle("R410A", 5, 45, capacity_kw=20)
    assert abs(c2.mass_flow / c1.mass_flow - 2.0) < 1e-9
    assert abs(c2.compressor_power_kw / c1.compressor_power_kw - 2.0) < 1e-9
    assert abs(c1.cop_cooling - c2.cop_cooling) < 1e-12   # COP は能力に不依存


def test_lower_eta_lowers_cop_monotonic():
    """断熱効率を下げると冷房COPは単調に低下する。"""
    cops = [RefrigerationCycle("R410A", 5, 45, eta_isentropic=e).cop_cooling
            for e in (0.5, 0.7, 0.9)]
    assert cops[0] < cops[1] < cops[2]


def test_basic_positivity_properties(cyc):
    """基本性質: 圧力比 > 1(昇圧している)・冷媒循環量 > 0。"""
    assert cyc.pressure_ratio > 1.0
    assert cyc.mass_flow > 0.0


def test_compare_refrigerants_no_errors():
    df = compare_refrigerants(("R410A", "R32", "R134a", "R290"))
    assert (df["エラー"] == "").all()


def test_plots_render(cyc, out_dir):
    ax = cyc.plot_ph()
    ax.figure.savefig(os.path.join(out_dir, "ph_diagram.png"), dpi=120,
                      bbox_inches="tight")
    cyc.plot_ph_plotly().write_html(
        os.path.join(out_dir, "ph_diagram.html"), include_plotlyjs="cdn")


def test_plot_ph_compare(cyc, out_dir):
    fouled = RefrigerationCycle("R410A", 5, 50, capacity_kw=10)
    ax = plot_ph_compare([cyc, fouled], labels=["清浄", "汚れ"],
                         show_isotherms=False)
    ax.figure.savefig(os.path.join(out_dir, "ph_compare.png"), dpi=120,
                      bbox_inches="tight")


def test_plot_cop_map(out_dir):
    df = cop_sensitivity("R32", t_evap_range=np.arange(0, 11, 2.0),
                         t_cond_range=np.arange(35, 56, 5.0))
    plot_cop_map(df, refrigerant="R32", current=(5, 45)).write_html(
        os.path.join(out_dir, "cop_map.html"), include_plotlyjs="cdn")
