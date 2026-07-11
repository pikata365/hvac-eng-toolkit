"""cooling_tower のテスト(ε-NTU蒸発冷却モデル)。"""

import os

import pytest

from hvactools import cooling_tower as ct

# JIS 標準条件相当の定格点: 入口37/出口32°C・湿球27°C
_RATING = dict(t_water_in=37.0, t_water_out=32.0, twb=27.0,
               water_lpm=780.0, air_m3h=40000.0)


def test_ntu_roundtrip():
    # 定格点から逆算した NTU で順計算すると定格出口水温を再現する
    ntu = ct.required_ntu(**_RATING)
    res = ct.tower_performance(37.0, 780.0, 27.0, 40000.0, ntu)
    assert abs(res["出口水温 [°C]"] - 32.0) < 0.05


def test_outlet_above_wetbulb():
    ntu = ct.required_ntu(**_RATING)
    res = ct.tower_performance(37.0, 780.0, twb=20.0, air_m3h=40000.0, ntu=ntu)
    assert res["出口水温 [°C]"] > 20.0     # 湿球温度以下には冷えない
    assert res["アプローチ [K]"] > 0


def test_lower_wetbulb_gives_colder_water():
    ntu = ct.required_ntu(**_RATING)
    df = ct.performance_vs_wetbulb(780.0, 40000.0, ntu, 37.0)
    assert df["出口水温 [°C]"].is_monotonic_increasing  # 湿球が上がると出口も上がる


def test_bigger_ntu_smaller_approach():
    r1 = ct.tower_performance(37.0, 780.0, 27.0, 40000.0, ntu=0.5)
    r2 = ct.tower_performance(37.0, 780.0, 27.0, 40000.0, ntu=3.0)
    assert r2["アプローチ [K]"] < r1["アプローチ [K]"]


def test_energy_balance_evaporation():
    ntu = ct.required_ntu(**_RATING)
    res = ct.tower_performance(37.0, 780.0, 27.0, 40000.0, ntu)
    # 冷却能力を「水側」エネルギー収支から独立に検算する:
    #   Q = m_w·cp·(t_in − t_out)   (循環水量 780 L/min, 水の cp=4.186 kJ/kg·K)
    # tower_performance が返す冷却能力は空気側(エンタルピーポテンシャル)から
    # 求めたものなので、水側の顕熱収支と一致すれば両側のエネルギー保存が確認できる。
    # ※本モデルは蒸発による循環水量の減少(顕熱項)を無視する仮定
    #   (cooling_tower.py の「制約」参照)。
    m_w = 780.0 / 60.0                                    # [kg/s]
    q_water = m_w * 4.186 * (37.0 - res["出口水温 [°C]"])  # [kW]
    assert abs(res["冷却能力 [kW]"] - q_water) < 0.5
    # 蒸発量は、その水側の放熱量を蒸発潜熱(≈2450 kJ/kg)で割った独立値に一致する
    evap_from_balance = q_water / 2450.0 * 3600.0          # [kg/h]
    assert abs(res["蒸発量 [kg/h]"] - evap_from_balance) < 2.0


def test_water_loss():
    loss = ct.water_loss(q_kw=250, circulation_lpm=780, cycles_of_concentration=5)
    assert loss["補給水量 [L/h]"] > loss["蒸発損失 [L/h]"]
    with pytest.raises(ValueError):
        ct.water_loss(250, 780, cycles_of_concentration=1.0)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ct.tower_performance(25.0, 780.0, twb=27.0, air_m3h=40000.0, ntu=1.0)
    with pytest.raises(ValueError):
        ct.required_ntu(37.0, 26.0, 27.0, 780.0, 40000.0)  # 出口<湿球


def test_required_ntu_reachable_returns_solution():
    """到達可能な指定では、逆算NTUで順計算すると指定出口水温を再現する。"""
    ntu = ct.required_ntu(37.0, 32.0, 27.0, water_lpm=780.0, air_m3h=40000.0)
    assert 0 < ntu < 20.0     # 上限に張り付いていない
    res = ct.tower_performance(37.0, 780.0, 27.0, 40000.0, ntu)
    assert abs(res["出口水温 [°C]"] - 32.0) < 0.1


def test_required_ntu_unreachable_raises():
    """到達不能な指定(風量が桁違いに小さい)は ValueError を送出する。

    敵対的レビューの実測: 入口37/出口32/湿球27・水量780・風量5000 では
    NTU上限でも出口は約35°C までしか下がらず、旧実装は NTU≈20 を無警告で
    返していた(その NTU での実出口は 35.2°C)。
    """
    with pytest.raises(ValueError):
        ct.required_ntu(37.0, 32.0, 27.0, water_lpm=780.0, air_m3h=5000.0)


def test_plot_renders(out_dir):
    ntu = ct.required_ntu(**_RATING)
    ct.plot_vs_wetbulb(780.0, 40000.0, ntu, 37.0).write_html(
        os.path.join(out_dir, "cooling_tower.html"), include_plotlyjs="cdn")
