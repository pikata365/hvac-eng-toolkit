"""solar のテスト(太陽位置・傾斜面日射・庇)。"""

import os

from hvactools import solar


def test_noon_is_highest():
    """正午に太陽高度が最大、方位はほぼ真南(0°)付近。"""
    alts = [solar.sun_position(35.0, 172, h).altitude for h in range(6, 19)]
    noon = solar.sun_position(35.0, 172, 12.0)
    assert noon.altitude == max(alts)
    assert abs(noon.azimuth) < 5   # 正午は南付近


def test_summer_higher_than_winter():
    summer = solar.sun_position(35.0, 172, 12.0)   # 夏至頃
    winter = solar.sun_position(35.0, 355, 12.0)   # 冬至頃
    assert summer.altitude > winter.altitude


def test_night_zero_irradiance():
    pos = solar.sun_position(35.0, 172, 2.0)       # 深夜
    irr = solar.surface_irradiance(pos, 0, 90)
    assert irr["合計"] == 0.0


def test_east_peaks_morning_west_afternoon():
    east_am = solar.surface_irradiance(solar.sun_position(35, 172, 8), -90, 90)["合計"]
    east_pm = solar.surface_irradiance(solar.sun_position(35, 172, 16), -90, 90)["合計"]
    west_am = solar.surface_irradiance(solar.sun_position(35, 172, 8), 90, 90)["合計"]
    west_pm = solar.surface_irradiance(solar.sun_position(35, 172, 16), 90, 90)["合計"]
    assert east_am > east_pm     # 東面は朝
    assert west_pm > west_am     # 西面は午後


def test_overhang_shades_more_at_noon():
    """正午(太陽高い)ほど庇の日影が増える。"""
    noon = solar.overhang_shading(solar.sun_position(35, 172, 12), 1.5, 0.9, 0)
    morning = solar.overhang_shading(solar.sun_position(35, 172, 9), 1.5, 0.9, 0)
    assert noon["日射の当たる割合"] <= morning["日射の当たる割合"]


def test_plot(out_dir):
    fig = solar.plot_daily_profile(35.7, 201, {"南": 0, "西": 90, "東": -90})
    fig.write_html(os.path.join(out_dir, "solar_daily.html"))
