"""moist_air のテスト(湿り空気の状態量・プロセス・全熱交換器)。"""

import pytest

from hvactools import MoistAirProcess, MoistAirState


@pytest.fixture(scope="module")
def oa():
    return MoistAirState.from_rh(34, 60, name="外気")


@pytest.fixture(scope="module")
def ra():
    return MoistAirState.from_rh(26, 50, name="還気")


def test_state_values_sensible(oa):
    assert 15 < oa.w_g < 25          # 夏外気の絶対湿度の常識的範囲
    assert oa.twb < oa.tdb           # 湿球 < 乾球
    assert oa.tdp < oa.twb           # 露点 < 湿球


def test_constructors_consistent(oa):
    # 別の生成方法(湿球指定)から同じ状態を復元できる
    again = MoistAirState.from_twb(oa.tdb, oa.twb)
    assert abs(again.w - oa.w) < 1e-4


def test_mix_between_endpoints(oa, ra):
    mx = MoistAirProcess.mix(ra, oa, ratio=0.7, name="混合")
    assert ra.tdb < mx.tdb < oa.tdb
    assert ra.w < mx.w < oa.w


def test_sensible_below_dewpoint_raises(oa):
    with pytest.raises(ValueError):
        MoistAirProcess.sensible(oa, t_out=5)  # 露点未満への顕熱冷却は不可


def test_cooling_coil_and_load(oa, ra):
    mx = MoistAirProcess.mix(ra, oa, ratio=0.7)
    off = MoistAirProcess.cooling_coil(mx, t_adp=9, bypass_factor=0.15)
    assert off.tdb < mx.tdb and off.w < mx.w
    load = MoistAirProcess.coil_load(mx, off, airflow_m3h=6000)
    # 全熱 = 顕熱 + 潜熱、0 < SHF < 1
    assert abs(load["全熱負荷 [kW]"] - load["顕熱負荷 [kW]"]
               - load["潜熱負荷 [kW]"]) < 0.05
    assert 0 < load["顕熱比 SHF [-]"] < 1


def test_cooling_coil_bf_zero_reaches_adp(oa):
    """BF → 0 で出口が ADP に一致すること(docstring と実装の整合の固定化)。

    出口 = ADP + BF × (入口 − ADP) なので BF=0 なら出口は ADP そのもの。
    """
    off = MoistAirProcess.cooling_coil(oa, t_adp=9, bypass_factor=0.0)
    assert abs(off.tdb - 9.0) < 1e-9
    adp = MoistAirState.from_rh(9, 100.0, oa.pressure)
    assert abs(off.w - adp.w) < 1e-9


def test_humidify_steam(ra):
    after = MoistAirProcess.humidify_steam(ra, dw_g=2.0)
    assert abs(after.w_g - ra.w_g - 2.0) < 1e-6
    assert abs(after.tdb - ra.tdb) < 1e-9


def test_erv_outlet_between(oa, ra):
    sup = MoistAirProcess.erv(oa, ra, eff_sensible=0.7, eff_latent=0.6)
    assert ra.tdb < sup.tdb < oa.tdb
    assert ra.w < sup.w < oa.w


def test_erv_analysis_summer_recommends_exchange(oa, ra):
    res = MoistAirProcess.erv_analysis(oa, ra, airflow_m3h=3000)
    assert res["バイパス推奨"] is False
    assert res["外気負荷削減 [kW]"] > 0


def test_erv_analysis_mid_season_recommends_bypass(ra):
    cool_oa = MoistAirState.from_rh(20, 50)  # 低エンタルピー外気(中間期)
    res = MoistAirProcess.erv_analysis(cool_oa, ra, airflow_m3h=3000)
    assert res["バイパス推奨"] is True


def test_from_w_and_from_h_w_roundtrip(oa):
    """from_rh で得た w を from_w に渡すと同一状態、さらに h と w から
    from_h_w で再構成しても同じ乾球温度・絶対湿度に戻る(ラウンドトリップ)。"""
    again_w = MoistAirState.from_w(oa.tdb, oa.w, oa.pressure)
    assert abs(again_w.tdb - oa.tdb) < 1e-9
    assert abs(again_w.w - oa.w) < 1e-12
    again_hw = MoistAirState.from_h_w(oa.h, oa.w, oa.pressure)
    assert abs(again_hw.tdb - oa.tdb) < 1e-6   # h,w → tdb の逆算誤差
    assert abs(again_hw.w - oa.w) < 1e-12


def test_density_ideal_gas_range():
    """20°C 付近の湿り空気密度は理想気体近似の妥当レンジ 1.1〜1.3 kg/m³。"""
    s = MoistAirState.from_rh(20, 50)
    assert 1.1 < s.density < 1.3


def test_mix_is_mass_weighted_average(oa, ra):
    """混合後のエンタルピー・絶対湿度が質量加重平均で保存される。

    r=0.7 なら h_mix = 0.7·h_ra + 0.3·h_oa、w も同様(線図上の内分点)。
    """
    r = 0.7
    mx = MoistAirProcess.mix(ra, oa, ratio=r)
    assert abs(mx.h - (r * ra.h + (1 - r) * oa.h)) < 1e-6
    assert abs(mx.w - (r * ra.w + (1 - r) * oa.w)) < 1e-12


def test_higher_altitude_raises_humidity_ratio():
    """同じ乾球・相対湿度でも、低圧(高地 85 kPa)では絶対湿度が大きくなる。

    w ≈ 0.622·p_w/(P − p_w) で飽和水蒸気圧 p_w は圧力に依らず温度で決まるため、
    全圧 P が下がると同じ RH でも w は増える。
    """
    w_sea = MoistAirState.from_rh(30, 60, pressure=101325.0).w
    w_alt = MoistAirState.from_rh(30, 60, pressure=85000.0).w
    assert w_alt > w_sea
