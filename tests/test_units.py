"""units のテスト(単位換算)。"""

import pytest

from hvactools import units


def test_power_conversions():
    assert abs(units.convert(1, "USRt", "kW") - 3.51685) < 1e-4
    assert abs(units.convert(1, "kW", "kcal/h") - 859.845) < 0.01
    assert abs(units.convert(1, "JRt", "kW") - 3.86) < 1e-9


def test_roundtrip():
    x = units.convert(units.convert(12.34, "kW", "BTU/h"), "BTU/h", "kW")
    assert abs(x - 12.34) < 1e-9


def test_airflow_and_pressure():
    assert abs(units.convert(2000, "CFM", "m3/h") - 3398.0) < 1.0
    assert abs(units.convert(100, "mmAq", "Pa") - 980.665) < 1e-6
    assert abs(units.convert(1, "atm", "kPa") - 101.325) < 1e-9


def test_multi_dimension_unit_resolution():
    # m3/h は airflow / waterflow の両方に属すが、相手が L/min(水のみ)なら
    # 共通次元が一意に決まるので自動判別できる
    assert abs(units.convert(60, "m3/h", "L/min") - 1000.0) < 1e-6
    assert abs(units.convert(60, "m3/h", "L/min", dimension="waterflow")
               - 1000.0) < 1e-6
    # 明示した次元に相手の単位が属さない場合はエラー
    with pytest.raises(ValueError):
        units.convert(60, "m3/h", "CFM", dimension="waterflow")


def test_identity_conversion_same_unit():
    """from==to の恒等変換は、複数次元に属す単位でも曖昧さなく値を返す。"""
    # m3/h は airflow/waterflow の両方に属すが、同一単位なら早期リターン
    assert units.convert(5, "m3/h", "m3/h") == 5
    assert units.convert(123.4, "kW", "kW") == 123.4
    assert units.convert(0, "L/min", "L/min") == 0


def test_cross_dimension_raises():
    with pytest.raises(ValueError):
        units.convert(1, "kW", "Pa")
    with pytest.raises(ValueError):
        units.convert(1, "kW", "存在しない単位")


def test_temperature_functions():
    assert units.c_to_f(100) == 212
    assert abs(units.f_to_c(32)) < 1e-12


def test_table():
    df = units.table("power")
    assert "USRt" in df["単位"].values
    with pytest.raises(ValueError):
        units.table("length")


def test_primary_energy_and_co2():
    # 電力 1kWh = 9.76 MJ 一次エネルギー, 0.43 kgCO2
    assert abs(units.to_primary_energy(1, "電力 [kWh]") - 9.76) < 1e-9
    assert abs(units.to_co2(1, "電力 [kWh]") - 0.43) < 1e-9
    with pytest.raises(ValueError):
        units.to_primary_energy(1, "存在しない")


def test_energy_report_totals():
    df = units.energy_report({"電力 [kWh]": 120000, "都市ガス [m3]": 8000})
    total = df[df["エネルギー源"] == "合計"].iloc[0]
    # 合計は各行の和
    parts = df[df["エネルギー源"] != "合計"]
    assert abs(total["一次エネルギー [GJ]"] - parts["一次エネルギー [GJ]"].sum()) < 0.1
