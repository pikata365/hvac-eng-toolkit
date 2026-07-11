"""
参照値との答え合わせ(外部の公表値・解析値との照合)
======================================================

他のテストが「内部の物理恒等式」で整合を確認するのに対し、このファイルは
**外部の公表値・解析解**と実装を突き合わせます。いずれも測定データを必要と
しない参照値です。各テストのコメントに出典を明記しています。

出典が規格原本(著作権保護)の場合は、値そのものは規格で確認すべき代表値
として扱っています。
"""

import math

from hvactools import solar
from hvactools.moist_air import MoistAirState
from hvactools import heat_exchanger as hx
from hvactools.comfort import pmv_ppd
from hvactools import units


# ---------------------------------------------------------------------------
# 太陽位置: 解析式との照合(天文の基本式。データ不要・厳密)
#   南中高度 = 90 − 緯度 + 赤緯
# ---------------------------------------------------------------------------
def _noon_altitude(lat, day):
    """その日の最大太陽高度(≒南中高度)を実装から取り出す。"""
    return max(solar.sun_position(lat, day, h).altitude
               for h in [x / 20 for x in range(4 * 20, 20 * 20)])


def test_solstice_noon_altitude_matches_analytic():
    """夏至・冬至の南中高度が解析式 90−緯度+赤緯 と一致(赤緯≈±23.45°)。"""
    lat = 35.7
    # 夏至(≒6/21, 通日172): 赤緯 +23.45°
    assert abs(_noon_altitude(lat, 172) - (90 - lat + 23.45)) < 0.3
    # 冬至(≒12/21, 通日355): 赤緯 −23.45°
    assert abs(_noon_altitude(lat, 355) - (90 - lat - 23.45)) < 0.3


def test_equinox_noon_altitude_approximate():
    """分点の南中高度 ≒ 90−緯度(赤緯≈0)。ただし赤緯の近似式(Cooper)は
    分点付近で誤差が出るため、緩めの許容(±1.5°)で確認する
    (solar.py の docstring に注記済み)。"""
    lat = 35.7
    assert abs(_noon_altitude(lat, 266) - (90 - lat)) < 1.5


# ---------------------------------------------------------------------------
# 湿り空気: ASHRAE Handbook Fundamentals の代表点との照合
#   25°C 乾球, 50% RH, 101.325 kPa
#   W≈9.9 g/kg, h≈50.4 kJ/kg, 湿球≈18.0°C, 露点≈13.9°C
# ---------------------------------------------------------------------------
def test_psychrometric_reference_point():
    s = MoistAirState.from_rh(25.0, 50.0)
    assert abs(s.w_g - 9.9) < 0.15          # 絶対湿度 [g/kg]
    assert abs(s.h - 50.4) < 0.2            # 比エンタルピー [kJ/kg]
    assert abs(s.twb - 18.0) < 0.2          # 湿球温度 [°C]
    assert abs(s.tdp - 13.9) < 0.2          # 露点温度 [°C]


# ---------------------------------------------------------------------------
# ε-NTU: 教科書(Incropera 等)の閉形式解との照合
# ---------------------------------------------------------------------------
def test_entu_closed_form():
    # Cr=0(相変化側): ε = 1 − exp(−NTU)。NTU=1 → 0.6321
    assert abs(hx.effectiveness(1.0, 0.0, "counter") - (1 - math.exp(-1))) < 1e-6
    # 向流 Cr=1: ε = NTU/(1+NTU)。NTU=2 → 0.6667
    assert abs(hx.effectiveness(2.0, 1.0, "counter") - 2 / 3) < 1e-6
    # 並流 Cr=1: ε = (1 − exp(−2·NTU))/2。NTU=1 → 0.4323
    assert abs(hx.effectiveness(1.0, 1.0, "parallel") - (1 - math.exp(-2)) / 2) < 1e-6


# ---------------------------------------------------------------------------
# PMV: ISO 7730 附属書D の検証ケースとの照合
#   22°C(=tr), 60% RH, 0.1 m/s, 1.2 met, 0.5 clo → PMV=−0.75, PPD=17%
# ---------------------------------------------------------------------------
def test_iso7730_reference_case():
    r = pmv_ppd(tdb=22.0, tr=22.0, vel=0.1, rh=60.0, met=1.2, clo=0.5)
    assert abs(r["PMV"] - (-0.75)) < 0.03
    assert abs(r["PPD [%]"] - 17.0) < 1.0


# ---------------------------------------------------------------------------
# 単位換算: 定義された換算係数との照合(公表・定義値)
# ---------------------------------------------------------------------------
def test_unit_reference_constants():
    # 米国冷凍トン 1 USRt = 3.51685 kW(定義)
    assert abs(units.convert(1, "USRt", "kW") - 3.51685) < 1e-4
    # 1 kW = 859.845 kcal/h(1 kcal=4.1868 kJ の定義)
    assert abs(units.convert(1, "kW", "kcal/h") - 859.845) < 0.01
    # 1 atm = 101.325 kPa(定義)
    assert abs(units.convert(1, "atm", "kPa") - 101.325) < 1e-9
    # 電力の一次エネルギー換算 9.76 MJ/kWh(省エネ法の代表値)
    assert abs(units.to_primary_energy(1, "電力 [kWh]") - 9.76) < 1e-9
