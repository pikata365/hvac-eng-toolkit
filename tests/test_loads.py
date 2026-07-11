"""loads のテスト(U値・設計熱負荷)。"""

import os

import pytest

from hvactools import loads


def test_u_value_series_resistance():
    """U値 = 1/ΣR。手計算値と一致するか。"""
    # コンクリート0.15m(λ=1.6)+押出ポリスチレン0.03m(λ=0.028)
    r = 0.11 + 0.15 / 1.6 + 0.03 / 0.028 + 0.04
    assert abs(loads.u_value([("コンクリート", 0.15), ("押出ポリスチレン", 0.03)])
               - 1.0 / r) < 1e-9


def test_u_value_more_insulation_lowers_u():
    u_thin = loads.u_value([("コンクリート", 0.15), ("グラスウール", 0.05)])
    u_thick = loads.u_value([("コンクリート", 0.15), ("グラスウール", 0.10)])
    assert u_thick < u_thin


def test_u_value_unknown_material():
    with pytest.raises(ValueError):
        loads.u_value([("謎材料", 0.1)])


def test_cooling_load_positive_and_shf():
    r = loads.cooling_load(
        [{"type": "wall", "area": 30, "u": 0.5, "orientation": "W"},
         {"type": "glass", "area": 10, "u": 3.0, "orientation": "W", "sc": 0.5}],
        ventilation_m3h=400, people=10, lighting_w=1500, equipment_w=2000,
        floor_area=100)
    assert r.total_w > 0
    assert 0 < r.sensible_w / r.total_w <= 1.0     # SHF は 0〜1
    # 潜熱は換気と人体からのみ発生し、正
    assert r.latent_w > 0


def test_heating_load_no_solar_credit():
    """暖房負荷は貫流と換気顕熱のみで正。"""
    r = loads.heating_load(
        [{"type": "wall", "area": 50, "u": 0.5},
         {"type": "glass", "area": 10, "u": 3.0}],
        t_out=0, t_in=22, ventilation_m3h=300)
    assert r.sensible_w > 0
    # humidify=False なら潜熱ゼロ
    assert r.latent_w == 0


def test_glass_solar_west_greater_than_north():
    """同一のガラス面でも西面の日射取得は北面より大きい(SOLAR_PEAK の方位差)。

    ピーク日射 I_peak [W/m²](loads.SOLAR_PEAK より転記): W=400, N=60。
    貫流は方位に依らず同一なので、差は日射取得ぶんだけ生じる。
    """
    w = loads.cooling_load([{"type": "glass", "area": 10, "u": 3.0,
                             "orientation": "W", "sc": 0.5}])
    n = loads.cooling_load([{"type": "glass", "area": 10, "u": 3.0,
                             "orientation": "N", "sc": 0.5}])
    assert w.sensible_w > n.sensible_w


def test_single_glass_west_hand_golden():
    """西面ガラス1枚のみ(内部発熱・換気なし)の手計算 golden 値。

    係数はコード(loads.py)から独立に転記して構成する:
      - ピーク日射 I_peak["W"] = 400 W/m²
      - 既定 設計温度差 t_out−t_in = 33 − 26 = 7 K
    日射取得 = 面積·SC·I_peak = 10·0.5·400            = 2000 W
    ガラス貫流 = U·面積·(t_out−t_in) = 3.0·10·7        =  210 W
    → 顕熱合計 = 2210 W、潜熱 = 0(人体・換気なし)。
    """
    r = loads.cooling_load([{"type": "glass", "area": 10, "u": 3.0,
                             "orientation": "W", "sc": 0.5}])
    assert abs(r.sensible_w - (2000 + 210)) < 1e-6
    assert r.latent_w == 0


def test_unknown_orientation_raises():
    """未知の方位文字列は既定値に無言フォールバックせず ValueError。"""
    with pytest.raises(ValueError):
        loads.cooling_load([{"type": "glass", "area": 10, "u": 3.0,
                             "orientation": "ENE"}])
    with pytest.raises(ValueError):
        loads.cooling_load([{"type": "wall", "area": 30, "u": 0.5,
                             "orientation": " WSW"}])


def test_empty_surfaces_raises():
    """空の外皮リストは KeyError でなく ValueError。"""
    with pytest.raises(ValueError):
        loads.cooling_load([])
    with pytest.raises(ValueError):
        loads.heating_load([])


def test_heating_humidify_adds_latent():
    """humidify=True で外気導入分の加湿潜熱が負荷に加わる。"""
    args = dict(surfaces=[{"type": "wall", "area": 50, "u": 0.5}],
                t_out=0, t_in=22, ventilation_m3h=300)
    dry = loads.heating_load(**args, humidify=False)
    wet = loads.heating_load(**args, humidify=True)
    assert dry.latent_w == 0
    assert wet.latent_w > 0
    # 加湿潜熱 = 0.83·換気量·(x_in − x_out)
    assert abs(wet.latent_w - 0.83 * 300 * (8.0 - 2.0)) < 1e-6


def test_summary_zero_area_and_zero_load_guard():
    """床面積0・総負荷0でも summary がゼロ除算せず None を返す。"""
    r = loads.heating_load([{"type": "wall", "area": 0, "u": 0.5}],
                           t_out=22, t_in=22, floor_area=0.0)
    import pandas as pd
    summ = r.summary()   # 例外なく作れる(ゼロ除算しない)
    per_area = summ[summ["項目"] == "単位床面積あたり"]["値"].iloc[0]
    shf = summ[summ["項目"] == "顕熱比 SHF"]["値"].iloc[0]
    # None は数値列内で NaN に変換されうるので、欠測扱いであることを確認
    assert pd.isna(per_area)
    assert pd.isna(shf)


def test_result_base_str():
    """LoadResult は ResultBase 継承(str() で summary が読める)。"""
    from hvactools.results import ResultBase

    r = loads.cooling_load([{"type": "glass", "area": 10, "u": 3.0,
                             "orientation": "W", "sc": 0.5}])
    assert isinstance(r, ResultBase)
    assert "全熱負荷" in str(r)


def test_plot(out_dir):
    r = loads.cooling_load(
        [{"type": "glass", "area": 10, "u": 3.0, "orientation": "W", "sc": 0.5}],
        ventilation_m3h=400, people=10, floor_area=100)
    fig = loads.plot_breakdown(r)
    fig.write_html(os.path.join(out_dir, "loads_breakdown.html"))
