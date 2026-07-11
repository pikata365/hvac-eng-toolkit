"""room_model のテスト(1R1C室温応答)。"""

import os

import pytest

from hvactools import room_model as rm

# 共通条件: UA=0.5 kW/K, C=20000 kJ/K の事務室、猛暑日の予冷
_ARGS = dict(ua_kw_k=0.5, c_kj_k=20000, t_out=35, t_init=33,
             setpoint=26, q_internal_kw=3, duration_h=4)


def test_reaches_setpoint():
    df = rm.simulate(capacity_kw=-15, **_ARGS)
    assert rm.startup_time(df, setpoint=26) is not None


def test_bigger_capacity_faster():
    t15 = rm.startup_time(rm.simulate(capacity_kw=-15, **_ARGS), 26)
    t30 = rm.startup_time(rm.simulate(capacity_kw=-30, **_ARGS), 26)
    assert t30 < t15


def test_thermostat_cycles():
    df = rm.simulate(ua_kw_k=0.5, c_kj_k=20000, t_out=35, t_init=26,
                     setpoint=26, capacity_kw=-15, q_internal_kw=3,
                     duration_h=4, control="thermostat")
    out = df["空調出力 [kW]"]
    assert (out == 0).any() and (out == -15).any()  # 発停の両状態が現れる


def test_off_decays_to_ambient():
    # 空調なしなら室温は平衡温度(外気+内部発熱/UA)へ向かって上がる
    df = rm.simulate(ua_kw_k=0.5, c_kj_k=20000, t_out=35, t_init=26,
                     setpoint=26, capacity_kw=-15, q_internal_kw=0,
                     duration_h=8, control="off")
    assert df["室温 [°C]"].iloc[-1] > df["室温 [°C]"].iloc[0]


def test_invalid_control_raises():
    with pytest.raises(ValueError):
        rm.simulate(capacity_kw=-15, control="pid", **_ARGS)


def test_nonpositive_ua_and_capacity_raise():
    """UA≤0(断熱=時定数発散)・熱容量≤0 はクラッシュでなく明確な ValueError。"""
    args = dict(c_kj_k=20000, t_out=35, t_init=33, setpoint=26,
                capacity_kw=-15, q_internal_kw=3, duration_h=4)
    with pytest.raises(ValueError):
        rm.simulate(ua_kw_k=0.0, **args)
    with pytest.raises(ValueError):
        rm.simulate(ua_kw_k=0.5, c_kj_k=0.0, t_out=35, t_init=33, setpoint=26,
                    capacity_kw=-15, duration_h=4)


def test_plot_renders(out_dir):
    df = rm.simulate(capacity_kw=-15, **_ARGS)
    rm.plot_response(df, setpoint=26).write_html(
        os.path.join(out_dir, "room_response.html"), include_plotlyjs="cdn")
