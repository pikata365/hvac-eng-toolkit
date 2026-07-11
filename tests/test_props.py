"""props(CoolProp の薄いラッパー)のテスト。

- 乾き度の番兵値 -1.0 → NaN / strict 時 ValueError
- 飽和線 dew/bubble の使い分け(R407C の温度すべりで差が出ること)
- ゲージ圧 ⇔ 絶対圧の往復
- 既存実装との数値一致(移行前に採取した基準値と比較し、
  props 経由への移行で数値挙動が変わっていないことを固定する)
"""

import math

import pytest
from CoolProp.CoolProp import PropsSI

from hvactools import props, sizing
from hvactools.cycle import RefrigerationCycle
from hvactools.cycle_two_stage import TwoStageCycle, optimize_p_mid

_T0 = 273.15


# ---------------------------------------------------------------------------
# quality: 番兵値 -1.0 の検出
# ---------------------------------------------------------------------------
def test_quality_two_phase():
    """二相域内では CoolProp の生値(0〜1)をそのまま返す。"""
    # R410A: 蒸発圧力(5°C dew)で飽和液と飽和蒸気の中間のエンタルピー
    p = props.p_sat(5.0, "R410A", line="dew")
    h_liq = PropsSI("H", "P", p, "Q", 0, "R410A")
    h_vap = PropsSI("H", "P", p, "Q", 1, "R410A")
    h_mid = 0.5 * (h_liq + h_vap)
    x = props.quality(p, h_mid, "R410A")
    assert 0.0 < x < 1.0
    assert x == pytest.approx(PropsSI("Q", "P", p, "H", h_mid, "R410A"))


def test_quality_sentinel_returns_nan():
    """二相域外(過冷却液)では番兵値 -1.0 を NaN に変換して返す。

    発生条件は「t_sat(p) > t_cond − subcool」: 凝縮温度 40°C・過冷却 10 K の
    液(30°C)を、飽和温度が約 32°C になる圧力 1.95 MPa に減圧しても
    まだ過冷却液のまま(TwoStageCycle の x6 検証と同じ状況)。
    """
    p_cond = props.p_sat(40.0, "R410A", line="bubble")
    h_liq_30c = PropsSI("H", "P", p_cond, "T", 30.0 + _T0, "R410A")
    p_mid = 1.95e6
    # 前提の確認: この圧力の飽和温度(bubble)は 30°C より高い
    assert props.t_sat(p_mid, "R410A", line="bubble") > 30.0
    # CoolProp の生値は番兵値(範囲外)、ラッパーは NaN
    raw = PropsSI("Q", "P", p_mid, "H", h_liq_30c, "R410A")
    assert not (0.0 <= raw <= 1.0)
    assert math.isnan(props.quality(p_mid, h_liq_30c, "R410A"))


def test_quality_sentinel_strict_raises():
    """strict=True では二相域外を ValueError にする(黙った誤答の防止)。"""
    p_cond = props.p_sat(40.0, "R410A", line="bubble")
    h_liq_30c = PropsSI("H", "P", p_cond, "T", 30.0 + _T0, "R410A")
    with pytest.raises(ValueError):
        props.quality(1.95e6, h_liq_30c, "R410A", strict=True)


def test_quality_superheated_vapor_is_nan():
    """過熱蒸気側の二相域外も NaN。"""
    p = props.p_sat(5.0, "R410A", line="dew")
    h_sh = PropsSI("H", "P", p, "T", 40.0 + _T0, "R410A")  # 過熱蒸気
    assert math.isnan(props.quality(p, h_sh, "R410A"))


def test_is_two_phase():
    p = props.p_sat(5.0, "R410A", line="dew")
    h_liq = PropsSI("H", "P", p, "Q", 0, "R410A")
    h_vap = PropsSI("H", "P", p, "Q", 1, "R410A")
    assert props.is_two_phase(p, 0.5 * (h_liq + h_vap), "R410A")
    h_sh = PropsSI("H", "P", p, "T", 40.0 + _T0, "R410A")
    assert not props.is_two_phase(p, h_sh, "R410A")


# ---------------------------------------------------------------------------
# t_sat / p_sat: dew / bubble の使い分け
# ---------------------------------------------------------------------------
def test_dew_bubble_glide_r407c():
    """非共沸の R407C では露点と沸点が約 5 K ずれる(温度すべり)。"""
    p = 1.0e6  # 代表圧力 1 MPa
    t_dew = props.t_sat(p, "R407C", line="dew")
    t_bub = props.t_sat(p, "R407C", line="bubble")
    glide = t_dew - t_bub
    assert 3.0 < glide < 8.0  # 文献値 約5 K


def test_dew_bubble_nearly_equal_r410a():
    """擬似共沸の R410A では露点と沸点の差はごく小さい(< 0.5 K)。"""
    p = 1.0e6
    glide = props.t_sat(p, "R410A", line="dew") - props.t_sat(p, "R410A", line="bubble")
    assert 0.0 <= glide < 0.5


def test_p_sat_t_sat_round_trip():
    """p_sat と t_sat は同じ飽和線を指定すれば互いに逆関数になる。"""
    for line in ("dew", "bubble"):
        p = props.p_sat(5.0, "R407C", line=line)
        assert props.t_sat(p, "R407C", line=line) == pytest.approx(5.0, abs=1e-6)


def test_p_sat_matches_coolprop():
    """p_sat は CoolProp の Q=0/Q=1 指定と同じ値(移行の等価性)。"""
    assert props.p_sat(5.0, "R410A", line="dew") == pytest.approx(
        PropsSI("P", "T", 5.0 + _T0, "Q", 1, "R410A"))
    assert props.p_sat(45.0, "R410A", line="bubble") == pytest.approx(
        PropsSI("P", "T", 45.0 + _T0, "Q", 0, "R410A"))


def test_invalid_line_raises():
    with pytest.raises(ValueError):
        props.t_sat(1.0e6, "R410A", line="liquid")
    with pytest.raises(ValueError):
        props.p_sat(5.0, "R410A", line="Q=1")


# ---------------------------------------------------------------------------
# dp_dt_sat: 飽和線の勾配
# ---------------------------------------------------------------------------
def test_dp_dt_sat_matches_manual_central_difference():
    """sizing.py の既存ロジック(±0.5 K 中心差分)と一致する。"""
    p = props.p_sat(5.0, "R410A", line="dew")
    t_k = PropsSI("T", "P", p, "Q", 1, "R410A")
    manual = (PropsSI("P", "T", t_k + 0.5, "Q", 1, "R410A")
              - PropsSI("P", "T", t_k - 0.5, "Q", 1, "R410A"))
    assert props.dp_dt_sat("R410A", p_pa=p, line="dew") == manual


def test_dp_dt_sat_t_and_p_specifications_agree():
    """温度指定と(その飽和圧力の)圧力指定で同じ勾配になる。"""
    p = props.p_sat(5.0, "R410A", line="dew")
    by_t = props.dp_dt_sat("R410A", t_c=5.0, line="dew")
    by_p = props.dp_dt_sat("R410A", p_pa=p, line="dew")
    assert by_t == pytest.approx(by_p, rel=1e-6)
    # 物理的な妥当性: R410A の 5°C 近傍で dP/dT ≈ 25〜35 kPa/K
    assert 20e3 < by_t < 40e3


def test_dp_dt_sat_requires_exactly_one_of_t_or_p():
    with pytest.raises(ValueError):
        props.dp_dt_sat("R410A")                       # どちらも未指定
    with pytest.raises(ValueError):
        props.dp_dt_sat("R410A", t_c=5.0, p_pa=1.0e6)  # 両方指定


# ---------------------------------------------------------------------------
# ゲージ圧 ⇔ 絶対圧
# ---------------------------------------------------------------------------
def test_gauge_abs_round_trip():
    assert props.gauge_to_abs_mpa(0.75) == pytest.approx(0.851325)
    assert props.abs_to_gauge_mpa(0.851325) == pytest.approx(0.75)
    for p in (0.0, 0.75, 2.65):
        assert props.abs_to_gauge_mpa(props.gauge_to_abs_mpa(p)) == pytest.approx(p)


# ---------------------------------------------------------------------------
# 既存実装との数値一致(移行前に採取した基準値)
# ---------------------------------------------------------------------------
def test_optimize_p_mid_unchanged_after_migration():
    """optimize_p_mid('R410A', 0, 40, subcool=10) の最適解が移行前と一致。"""
    df = optimize_p_mid("R410A", 0, 40, subcool=10)
    best = df.loc[df["冷房COP [-]"].idxmax()]
    # 基準値は props 導入前の実装で採取(2026-07-11)
    assert len(df) == 33  # 成立した中間圧の本数(x6 検証の挙動も不変)
    assert float(best["中間圧 [MPa]"]) == pytest.approx(1.2404621210866715, rel=1e-9)
    assert float(best["冷房COP [-]"]) == pytest.approx(4.446273260459075, rel=1e-9)
    assert float(df["冷房COP [-]"].sum()) == pytest.approx(144.65111642387012, rel=1e-9)


def test_two_stage_cycle_unchanged_after_migration():
    """TwoStageCycle('R410A', -30, 40) の主要値が移行前と一致。"""
    ts = TwoStageCycle("R410A", t_evap=-30, t_cond=40)
    assert ts.cop_cooling == pytest.approx(2.057319362254067, rel=1e-9)
    assert ts.m_high == pytest.approx(1.3431593545812488, rel=1e-9)
    assert ts.states[6]["x"] == pytest.approx(0.25548670260963496, rel=1e-9)
    assert ts.states[7]["x"] == pytest.approx(0.174764793106227, rel=1e-9)
    assert ts.discharge_temp == pytest.approx(91.97436457546439, rel=1e-9)


def test_cycle_unchanged_after_migration():
    """RefrigerationCycle('R410A', 5, 45) の COP・乾き度が移行前と一致。"""
    c = RefrigerationCycle("R410A", 5, 45)
    assert c.cop_cooling == pytest.approx(4.041248471876596, rel=1e-9)
    assert c.pt4.quality == pytest.approx(0.27137021269814193, rel=1e-9)
    assert c.discharge_temp == pytest.approx(74.71741329005488, rel=1e-9)


def test_sizing_dtsat_unchanged_after_migration():
    """sizing の ΔTsat 換算(bubble/dew の使い分け)が移行前と一致。

    R410A / R407C(温度すべりあり)の3ラインの ΔTsat 列(丸め後)を
    移行前の実装で採取した値と突き合わせる。
    """
    expected = {
        ("R410A", "suction"): [402.968, 29.563, 5.399, 1.772, 0.641, 0.277,
                               0.136, 0.073, 0.044, 0.027, 0.018, 0.012],
        ("R410A", "liquid"): [7.316, 0.588, 0.114, 0.039, 0.014, 0.006,
                              0.003, 0.002, 0.001, 0.001, 0.0, 0.0],
        ("R407C", "suction"): [1032.553, 75.474, 13.738, 4.499, 1.624, 0.701,
                               0.343, 0.184, 0.11, 0.067, 0.046, 0.03],
        ("R407C", "liquid"): [10.294, 0.836, 0.163, 0.055, 0.021, 0.009,
                              0.005, 0.002, 0.001, 0.001, 0.001, 0.0],
    }
    for (ref, line), dtsat in expected.items():
        cyc = RefrigerationCycle(ref, 5, 45, capacity_kw=10)
        table = sizing.refrigerant_line_table(cyc, line=line, length_m=20)
        assert list(table["ΔTsat [K]"]) == pytest.approx(dtsat, abs=5e-4), (ref, line)


def test_diagnosis_gauge_conversion_unchanged():
    """diagnosis のゲージ圧変換(props 経由)後の逆算値が移行前と一致。"""
    from hvactools.diagnosis import CycleDiagnosis

    d = CycleDiagnosis("R410A", p_suction=0.75, t_suction=12.0,
                       p_discharge=2.65, t_discharge=85.0, t_liquid=42.0)
    assert d.t_evap_sat == pytest.approx(2.0416009799281483, rel=1e-9)
    assert d.t_cond_sat == pytest.approx(45.271811351746976, rel=1e-9)
    assert d.superheat == pytest.approx(9.958399020071852, rel=1e-9)
    assert d.subcool == pytest.approx(3.271811351746976, rel=1e-9)
    assert d.eta_isentropic == pytest.approx(0.7100857744944046, rel=1e-9)
