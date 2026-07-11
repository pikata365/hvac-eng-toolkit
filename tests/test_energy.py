"""energy のテスト(binメソッドによる年間エネルギー)。"""

import os

import pytest

from hvactools import energy, weather


@pytest.fixture(scope="module")
def wx():
    return weather.synthetic_year()


@pytest.fixture(scope="module")
def cool(wx):
    return energy.bin_method(wx, mode="cooling", design_load_kw=100,
                             capacity_kw=110, price_kwh=25)


@pytest.fixture(scope="module")
def heat(wx):
    return energy.bin_method(wx, mode="heating", design_load_kw=80,
                             capacity_kw=90, price_kwh=25)


def test_seasonal_cop_sensible(cool, heat):
    assert 2 < cool.totals["期間成績係数(負荷/電力)[-]"] < 8
    assert 2 < heat.totals["期間成績係数(負荷/電力)[-]"] < 8


def test_single_bin_analytic():
    """1温度帯だけに負荷が集中する単純な温度分布を手で構成し、bin法の
    集計(期間量・期間成績係数)を解析的に検算する。

    運転時間帯(8〜18時)を全て 30°C にすると、負荷が出る bin は 30°C の
    ひとつだけになる。このとき期間合計はその bin の値そのものになり、
    期間成績係数は単一 bin の COP に一致する(加重平均が自明)。
    """
    import pandas as pd

    df = pd.DataFrame({"hour": [12] * 100, "tdb": [30.0] * 100})
    res = energy.bin_method(df, mode="cooling", design_load_kw=100,
                            capacity_kw=110)
    assert len(res.table) == 1
    row = res.table.iloc[0]

    # 負荷線は機器モデルによらない一次式: 負荷 = 100·(30−20)/(35−20) = 66.7 kW
    # (既定 t_balance=20, t_design=35)。手計算値と一致する。
    assert abs(row["負荷 [kW]"] - 100 * (30 - 20) / (35 - 20)) < 0.1

    # 単一 bin なので期間合計 = その bin の熱量・電力量そのもの
    assert res.totals["期間熱負荷 [kWh]"] == row["熱量 [kWh]"]
    assert res.totals["期間消費電力量 [kWh]"] == row["電力量 [kWh]"]

    # 電力量 = 熱量 ÷ COP(定義)を bin の値だけで解析的に検算
    assert abs(row["電力量 [kWh]"] - row["熱量 [kWh]"] / row["COP [-]"]) < 2.0

    # 期間成績係数(負荷/電力)は単一 bin の COP に一致する
    assert abs(res.totals["期間成績係数(負荷/電力)[-]"] - row["COP [-]"]) < 0.02


def test_apf_style_summary(cool, heat):
    apf = energy.apf_style_summary(cool, heat)
    val = apf[apf["項目"].str.contains("APF風")]["値"].iloc[0]
    assert 2 < val < 8


def test_condenser_improvement_reduces_energy(wx, cool):
    improved = energy.bin_method(wx, mode="cooling", design_load_kw=100,
                                 capacity_kw=110, approach=9)  # 12K → 9K
    assert (improved.totals["期間消費電力量 [kWh]"]
            < cool.totals["期間消費電力量 [kWh]"])


def test_partload_curves():
    assert energy.partload_onoff(1.0) == 1.0
    assert energy.partload_onoff(0.5) < 1.0            # 発停ロス
    assert energy.partload_inverter(0.5) > 1.0         # 中間負荷で効率向上
    assert energy.partload_inverter(0.05) < 1.0        # 極低負荷で低下


def test_invalid_mode_raises(wx):
    with pytest.raises(ValueError):
        energy.bin_method(wx, mode="both")


def test_plot_renders(cool, out_dir):
    energy.plot_bin_result(cool).write_html(
        os.path.join(out_dir, "bin_cooling.html"), include_plotlyjs="cdn")


def test_result_inherits_resultbase(cool):
    """BinResult は ResultBase(3層規約)で、str() で読める。"""
    from hvactools.results import ResultBase
    assert isinstance(cool, ResultBase)
    assert "期間" in str(cool)               # __str__ = summary() のテキスト
