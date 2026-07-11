"""refrigerant_env のテスト(GWP・CO2換算・TEWI)。"""

import os

import pytest

from hvactools import refrigerant_env as renv


def test_co2_equivalent():
    # GWP は IPCC AR5(100年値)の代表値(refrigerant_env.GWP_AR5 の出典)。
    # R410A の AR5 GWP100 = 1924(R32=675/R125=3170 の質量加重公称値)。
    # 充填 3kg → 1924×3/1000 = 5.772 tCO2-eq(フロン排出抑制法の管理単位)。
    r = renv.co2_equivalent("R410A", 3.0)
    assert abs(r["CO2換算 [tCO2-eq]"] - 5.772) < 1e-3


def test_unknown_refrigerant():
    with pytest.raises(KeyError):
        renv.gwp("架空冷媒")


def test_inspection_thresholds():
    assert "義務なし" in renv.inspection_requirement(5)["定期点検"]
    assert "3年" in renv.inspection_requirement(20)["定期点検"]
    assert "1年" in renv.inspection_requirement(60)["定期点検"]


def test_tewi_components_sum():
    res = renv.tewi("R410A", 3.0, 12000, years=15)
    assert abs(res.total - (res.direct_leak + res.direct_disposal + res.indirect)) < 1e-9
    # 空調は間接影響が支配的なのが普通
    assert res.indirect > (res.direct_leak + res.direct_disposal)


def test_tewi_summary_zero_total():
    """TEWI 合計が 0(GWP=0 の R717 + 電力 0)でも summary() が
    ZeroDivisionError にならず、割合が "-" 表示になること。"""
    res = renv.tewi("R717", 3.0, annual_energy_kwh=0, years=15)
    assert res.total == 0
    df = res.summary()
    assert (df["割合 [%]"] == "-").all()
    # tCO2 列は全て 0
    assert (df["tCO2"] == 0).all()


def test_low_gwp_reduces_direct():
    """低GWP冷媒は直接影響を減らす(同条件比較)。"""
    r410 = renv.tewi("R410A", 3.0, 12000, years=15)
    r32 = renv.tewi("R32", 3.0, 12000, years=15)
    assert (r32.direct_leak + r32.direct_disposal) < (r410.direct_leak + r410.direct_disposal)


def test_result_base_str():
    """TEWIResult は ResultBase 継承(str() で summary が読める)。"""
    from hvactools.results import ResultBase

    res = renv.tewi("R410A", 3.0, 12000, years=15)
    assert isinstance(res, ResultBase)
    assert "TEWI 合計" in str(res)


def test_plot(out_dir):
    fig = renv.plot_tewi({
        "R410A": dict(refrigerant="R410A", charge_kg=3, annual_energy_kwh=12000),
        "R32": dict(refrigerant="R32", charge_kg=2.4, annual_energy_kwh=11000),
    }, years=15)
    fig.write_html(os.path.join(out_dir, "refrigerant_env_tewi.html"))
