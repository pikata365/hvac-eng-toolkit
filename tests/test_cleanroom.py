"""cleanroom のテスト(ISO 14644 清浄度)。"""

import os

import pytest

from hvactools import cleanroom as cr


def test_predict_invalid_inputs_raise():
    """ach≤0・volume≤0 はゼロ除算でなく ValueError。"""
    with pytest.raises(ValueError):
        cr.predict_concentration(100, 0, 1e9)
    with pytest.raises(ValueError):
        cr.predict_concentration(0, 30, 1e9)
    with pytest.raises(ValueError):
        cr.required_ach(0, 1e9, target_class=7)


def test_classify_zero_concentration_is_below_class1():
    """濃度0は「クラス下限より清浄」を意味し、実在のクラス1と混同しない。"""
    assert cr.classify(0.0) == float("-inf")
    # predict_concentration も -inf を注記文字列で返し、整数クラスは None
    res = cr.predict_concentration(100, 30, 0.0, supply_particle_per_m3=0.0)
    assert res["定常濃度 [個/m³]"] == 0.0
    assert res["達成クラス(整数)"] is None
    assert isinstance(res["ISOクラス相当"], str)   # 注記文字列(数値クラスでない)


def test_supply_particle_penetration_term():
    """定常式 C_ss = G/(V·ACH) + C_supply·(1−η) の第2項が効く。"""
    base = cr.predict_concentration(100, 30, 1e9,
                                    supply_particle_per_m3=0.0)["定常濃度 [個/m³]"]
    with_supply = cr.predict_concentration(
        100, 30, 1e9, filter_eff=0.99,
        supply_particle_per_m3=1e6)["定常濃度 [個/m³]"]
    # 給気持込(1e6·(1−0.99)=1e4)ぶん高くなる
    assert abs((with_supply - base) - 1e6 * (1 - 0.99)) < 1.0


def test_iso_class5_known_value():
    """ISO クラス5・0.5µm の許容濃度は約 3520 個/m³。"""
    assert abs(cr.iso_class_limit(5, 0.5) - 3520) < 30


def test_classify_roundtrip():
    """濃度→クラス→濃度 が整合。"""
    c = cr.iso_class_limit(6, 0.5)
    assert abs(cr.classify(c, 0.5) - 6.0) < 1e-6


def test_more_ach_cleaner():
    low = cr.predict_concentration(100, 15, 1e9)["定常濃度 [個/m³]"]
    high = cr.predict_concentration(100, 60, 1e9)["定常濃度 [個/m³]"]
    assert high < low


def test_required_ach_meets_target():
    ach = cr.required_ach(100, 1e9, target_class=7)
    res = cr.predict_concentration(100, ach, 1e9)
    # 求めた換気回数で目標クラス以下(相当)を達成
    assert res["ISOクラス相当"] <= 7 + 0.05


def test_plot(out_dir):
    fig = cr.plot_ach_sweep(100, 1e9, target_class=7)
    fig.write_html(os.path.join(out_dir, "cleanroom_ach.html"))
