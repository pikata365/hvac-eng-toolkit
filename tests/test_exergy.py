"""exergy のテスト。エクセルギー収支の恒等式で検証する。"""

import os

import pytest

from hvactools import RefrigerationCycle, exergy


def test_exergy_balance_identity():
    """圧縮動力 = 理論最小仕事 + 総エクセルギー破壊(収支の恒等式)。"""
    cyc = RefrigerationCycle("R410A", t_evap=5, t_cond=45, capacity_kw=10)
    res = exergy.analyze(cyc, t_source=25, t_ambient=35)
    total_destruction = res.breakdown["破壊 [kW]"].sum()
    assert abs(res.w_actual_kw - (res.w_min_kw + total_destruction)) < 1e-2


def test_eta_ex_between_0_and_1():
    cyc = RefrigerationCycle("R32", t_evap=7, t_cond=45, capacity_kw=10)
    res = exergy.analyze(cyc, t_source=27, t_ambient=35)
    assert 0 < res.eta_ex < 1
    # 破壊はすべて非負
    assert (res.breakdown["破壊 [kW]"] >= -1e-6).all()


def test_source_above_ambient_raises():
    cyc = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
    try:
        exergy.analyze(cyc, t_source=40, t_ambient=35)
        assert False, "低温源>死状態でエラーになるべき"
    except ValueError:
        pass


def test_inconsistent_temperatures_raise():
    """サイクルと整合しない温度指定は ValueError にすること。

    修正前は t_source=0(< t_evap=5)で蒸発器の破壊が -0.2052 kW と
    負値(第二法則違反の表示)になっていた。
    """
    cyc = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
    # 低温源が蒸発温度より低い → 蒸発器で熱を汲めない
    with pytest.raises(ValueError):
        exergy.analyze(cyc, t_source=0, t_ambient=35)
    # 死状態が凝縮温度より高い → 凝縮器で放熱できない
    with pytest.raises(ValueError):
        exergy.analyze(cyc, t_source=25, t_ambient=50)


def test_plot(out_dir):
    cyc = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
    fig = exergy.plot_waterfall(exergy.analyze(cyc, 25, 35))
    fig.write_html(os.path.join(out_dir, "exergy_waterfall.html"))


def test_result_inherits_resultbase():
    """ExergyResult は ResultBase(3層規約)で、str() で読める。"""
    from hvactools.results import ResultBase
    cyc = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
    res = exergy.analyze(cyc, t_source=25, t_ambient=35)
    assert isinstance(res, ResultBase)
    assert "エクセルギー効率" in str(res)
