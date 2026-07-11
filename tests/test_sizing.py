"""sizing のテスト(ダクト・冷媒配管)。"""

import pytest

from hvactools import RefrigerationCycle, sizing


def test_duct_pressure_drop_monotonic():
    df = sizing.duct_table(3000)
    # 径が大きいほど風速・単位圧損は下がる
    assert df["風速 [m/s]"].is_monotonic_decreasing
    assert df["単位圧損 [Pa/m]"].is_monotonic_decreasing


def test_size_round_duct():
    res = sizing.size_round_duct(3000, target_pa_per_m=1.0, v_max=8.0)
    assert res["単位圧損 [Pa/m]"] <= 1.0
    assert res["風速 [m/s]"] <= 8.0
    # ひと回り小さい径では条件を満たさない(最小径が選ばれている)
    idx = sizing.DUCT_SIZES_MM.index(res["呼び径 [mm]"])
    if idx > 0:
        smaller = sizing.duct_table(3000).iloc[idx - 1]
        assert (smaller["単位圧損 [Pa/m]"] > 1.0) or (smaller["風速 [m/s]"] > 8.0)


def test_duct_sanity_value():
    # 3000 m³/h・φ400 → 風速 6.6 m/s 程度(実務の感覚値)
    df = sizing.duct_table(3000)
    v400 = df[df["呼び径 [mm]"] == 400]["風速 [m/s]"].iloc[0]
    assert 6.0 < v400 < 7.5


def test_rect_equivalent_diameter():
    # 正方形の相当径は辺長より少し大きい(400角 → 約437mm)
    de = sizing.rect_equivalent_diameter(400, 400)
    assert 420 < de < 450


@pytest.fixture(scope="module")
def cyc():
    return RefrigerationCycle("R410A", 5, 45, capacity_kw=10)


def test_refrigerant_line_table(cyc):
    df = sizing.refrigerant_line_table(cyc, line="suction", length_m=20)
    assert len(df) == len(sizing.COPPER_TUBES)
    # 径が大きいほど流速・ΔTsat は下がる
    assert df["流速 [m/s]"].is_monotonic_decreasing
    assert df["ΔTsat [K]"].is_monotonic_decreasing


def test_recommend_suction_line(cyc):
    rec = sizing.recommend_refrigerant_line(cyc, line="suction", length_m=20)
    assert rec["判定"] == "OK"
    assert rec["ΔTsat [K]"] <= 1.0
    assert rec["流速 [m/s]"] >= 4.0        # 油戻り最低流速
    # 10kW・R410A の吸入管はおおむね 15.88〜22.22mm に収まるはず
    assert 12.0 <= rec["銅管 OD [mm]"] <= 28.6


def test_liquid_line_low_velocity(cyc):
    rec = sizing.recommend_refrigerant_line(cyc, line="liquid", length_m=20)
    assert rec["流速 [m/s]"] <= 1.5


def test_invalid_line_raises(cyc):
    with pytest.raises(ValueError):
        sizing.refrigerant_line_table(cyc, line="hot_gas_bypass")


def test_glide_refrigerant_liquid_line_uses_bubble_curve():
    """温度すべりのある非共沸冷媒(R407C)の液ラインが歪まないこと。

    液ライン=沸点(bubble, Q=0)、ガスライン=露点(dew, Q=1)と、飽和温度・
    その圧力感度を同じ飽和線で統一して評価する(旧実装は t_sat=bubble・
    dp_dt=dew の混在で ΔTsat 換算が歪んでいた)。液ラインの ΔTsat は正で
    有限、径が大きいほど単調減少すること(整合性)を確認する。
    """
    cyc = RefrigerationCycle("R407C", 5, 45, capacity_kw=10)
    df = sizing.refrigerant_line_table(cyc, line="liquid", length_m=20)
    assert df["ΔTsat [K]"].is_monotonic_decreasing
    # 全て非負(混在時のような符号反転・歪みがない)。細径は正、太径は
    # 圧損が微小で丸めると0になりうるため >= 0 で確認する。
    assert (df["ΔTsat [K]"] >= 0).all()
    assert df["ΔTsat [K]"].iloc[0] > 0        # 最小径では有意な ΔTsat
    assert df["流速 [m/s]"].is_monotonic_decreasing
