"""thermal_storage のテスト(蓄熱槽サイジング・ピークシフト)。"""

import os

from hvactools import thermal_storage as ts


def test_water_tank_volume_identity():
    """水蓄熱: Q = ρ·c·V·ΔT を満たす体積が返る。"""
    r = ts.size_tank(800, "water", delta_t=7.0)
    q_check = 1000 * 4.186 * r["槽容量 [m³]"] * 7.0 / 3600  # kWh
    assert abs(q_check - 800) < 1.0


def test_ice_more_compact_than_water():
    ice = ts.size_tank(800, "ice")
    water = ts.size_tank(800, "water")
    assert ice["槽容量 [m³]"] < water["槽容量 [m³]"]


def test_peak_shift_reduces_peak():
    load = [80, 70, 60, 55, 50, 50, 60, 120, 200, 260, 300, 320,
            340, 360, 380, 360, 320, 280, 220, 180, 140, 120, 100, 90]
    res = ts.peak_shift(load, storage_kwh=800, chiller_capacity_kw=250)
    peak_load = max(load)
    peak_chiller = res.schedule["チラー電力 [kW]"].max()
    # 夜間蓄熱でチラー電力のピークが負荷ピークより下がっている
    assert peak_chiller < peak_load
    # 蓄熱でコストが下がる(夜間安価+デマンド削減)
    assert res.params["cost_shift"] < res.params["cost_base"]


def test_summary_compares_electric_peaks():
    """summary のピーク削減量は「電力同士」の差(熱負荷kWと電力kWの混同なし)。

    旧実装は熱負荷ピーク(kW)と蓄熱後の電力ピーク(kW)を直接引き、
    約COP倍だけ過大な「ピーク削減量」を表示していた。
    """
    load = [80, 70, 60, 55, 50, 50, 60, 120, 200, 260, 300, 320,
            340, 360, 380, 360, 320, 280, 220, 180, 140, 120, 100, 90]
    res = ts.peak_shift(load, storage_kwh=800, chiller_capacity_kw=250,
                        cop_day=4.0)
    summ = res.summary()
    base_power = summ[summ["項目"] == "蓄熱なしの電力ピーク"]["値"].iloc[0]
    shift_power = summ[summ["項目"] == "蓄熱運転後の最大電力"]["値"].iloc[0]
    reduction = summ[summ["項目"] == "ピーク削減量(電力)"]["値"].iloc[0]
    # 無蓄熱時の電力ピーク = 負荷ピーク/COP_day
    assert abs(base_power - max(load) / 4.0) < 0.2
    # 削減量は電力ピーク同士の差
    assert abs(reduction - (base_power - shift_power)) < 0.2
    # 削減量が負荷ピーク(熱)を超えるような非物理値でない
    assert reduction < max(load)


def test_size_tank_zero_delta_t_raises():
    """水蓄熱で delta_t=0、氷蓄熱で ipf=0 かつ delta_t=0 はゼロ除算を防ぐ。"""
    import pytest
    with pytest.raises(ValueError):
        ts.size_tank(800, "water", delta_t=0.0)
    with pytest.raises(ValueError):
        ts.size_tank(800, "ice", delta_t=0.0, ipf=0.0)


def test_peak_shift_wrong_length():
    try:
        ts.peak_shift([1, 2, 3], storage_kwh=100, chiller_capacity_kw=50)
        assert False
    except ValueError:
        pass


def test_result_base_str():
    """PeakShiftResult は ResultBase 継承(str() で summary が読める)。"""
    from hvactools.results import ResultBase

    load = [80, 70, 60, 55, 50, 50, 60, 120, 200, 260, 300, 320,
            340, 360, 380, 360, 320, 280, 220, 180, 140, 120, 100, 90]
    res = ts.peak_shift(load, storage_kwh=800, chiller_capacity_kw=250)
    assert isinstance(res, ResultBase)
    assert "ピーク削減量" in str(res)


def test_plot(out_dir):
    load = [80, 70, 60, 55, 50, 50, 60, 120, 200, 260, 300, 320,
            340, 360, 380, 360, 320, 280, 220, 180, 140, 120, 100, 90]
    res = ts.peak_shift(load, storage_kwh=800, chiller_capacity_kw=250)
    fig = ts.plot_operation(res)
    fig.write_html(os.path.join(out_dir, "thermal_storage.html"))
