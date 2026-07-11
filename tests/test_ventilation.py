"""ventilation のテスト(CO2濃度・換気)。"""

import os

import numpy as np
import pytest

from hvactools import ventilation as vent


def test_required_ventilation_matches_rule_of_thumb():
    # デフォルト条件で約34 m³/h/人(慣用値「30 m³/h/人」の出どころ)
    req = vent.required_ventilation_m3h(occupants=1)
    assert 30 < req < 40


def test_timeseries_converges_to_steady_state():
    ss = vent.steady_state_ppm(vent_m3h=300, occupants=10)
    df = vent.co2_timeseries(volume_m3=135, vent_m3h=300,
                             occupants_series=[10] * 144)  # 24時間
    assert abs(df["CO2濃度 [ppm]"].iloc[-1] - ss) < 1.0


def test_clearance_time_matches_theory():
    # ACH6 の 99% 除去 ≈ 46 分(ln(100)/6 h)
    ct = vent.clearance_time_table()
    row = ct[ct["換気回数 ACH [回/h]"] == 6].iloc[0]
    assert abs(row["99%除去 [min]"] - np.log(100) / 6 * 60) <= 1


def test_variable_ventilation_series():
    # デマンド換気(換気量を配列で与える)が動くこと
    occ = [10] * 12 + [0] * 12
    q = [max(n * 35, 100) for n in occ]
    df = vent.co2_timeseries(volume_m3=135, vent_m3h=q, occupants_series=occ)
    assert len(df) == 24


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        vent.steady_state_ppm(vent_m3h=0, occupants=10)
    with pytest.raises(ValueError):
        vent.required_ventilation_m3h(10, target_ppm=400)  # 外気濃度以下


def test_judge_co2_pass_and_fail():
    """judge_co2 の合否両側。基準は建築物衛生法の 1000 ppm。"""
    ok = vent.judge_co2(800.0)
    assert ok.ok and "建築物衛生法" in ok.basis
    assert "800" in ok.reasons[0] and "1000" in ok.reasons[0]
    ng = vent.judge_co2(1200.0)
    assert not ng.ok and "超過" in ng.label and ng.basis
    # 換気計算との接続: 換気不足の定常濃度はそのまま不合格になる
    c_ss = vent.steady_state_ppm(vent_m3h=150, occupants=10)  # 約1753 ppm
    assert not vent.judge_co2(c_ss).ok
    # 基準値は引数で変更できる(学校環境衛生基準 1500 ppm など)
    assert vent.judge_co2(1200.0, limit_ppm=1500).ok


def test_wells_riley_matches_formula():
    """Wells-Riley 式 P = 1 − exp(−I·q·p·(1−m)²·t / Q) の手計算アンカー。

    I=1(感染者), q=10 quanta/h, p=0.5 m³/h(呼吸), m=0(マスクなし),
    t=2 h, Q=300 m³/h(清浄空気量)を代入:
        指数 = 1·10·0.5·1²·2 / 300 = 10/300 = 0.03333...
        P = 1 − exp(−0.03333) = 0.03279... → 3.28 %
    """
    r = vent.wells_riley_risk(300, occupants=10, duration_h=2.0, infectors=1,
                              quanta_per_h=10.0, breathing_m3h=0.5,
                              mask_efficiency=0.0)
    exponent = 1 * 10.0 * 0.5 * (1 - 0.0) ** 2 * 2.0 / 300.0
    p_expected = 1 - np.exp(-exponent)
    assert abs(r["感染確率 [%]"] - round(p_expected * 100, 2)) < 0.01
    # 感受性者数 = 在室 − 感染者 = 10 − 1 = 9、期待新規感染 = P×9
    assert r["感受性者数 [人]"] == 9
    assert abs(r["期待新規感染者数 [人]"] - round(p_expected * 9, 2)) < 0.01


def test_wells_riley_nonpositive_occupants_raise():
    """occupants≤0 は「1人あたり換気」計算のゼロ除算でなく ValueError。"""
    with pytest.raises(ValueError):
        vent.wells_riley_risk(300, occupants=0, duration_h=2.0)
    with pytest.raises(ValueError):
        vent.wells_riley_risk(300, occupants=-5, duration_h=2.0)


def test_plots_render(out_dir):
    df = vent.co2_timeseries(volume_m3=135, vent_m3h=300,
                             occupants_series=[10] * 36)
    vent.plot_co2_timeseries(df).write_html(
        os.path.join(out_dir, "co2_timeseries.html"), include_plotlyjs="cdn")
    vent.plot_decay_curves().write_html(
        os.path.join(out_dir, "decay_curves.html"), include_plotlyjs="cdn")
