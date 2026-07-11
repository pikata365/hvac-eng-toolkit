"""hydronics のテスト(低ΔT症候群・搬送効率)。"""

import os

import pytest

from hvactools import hydronics as hy


def test_required_flow_nonpositive_delta_t_raises():
    """ΔT≤0 はゼロ除算・負流量でなく ValueError。"""
    with pytest.raises(ValueError):
        hy.required_flow_lpm(q_kw=100, delta_t=0.0)
    with pytest.raises(ValueError):
        hy.required_flow_lpm(q_kw=100, delta_t=-5.0)


def test_heat_flow_identity():
    """Q = ρ·c·流量·ΔT と required_flow が逆関数の関係。"""
    q = hy.water_heat_kw(flow_lpm=700, delta_t=5.0)
    flow = hy.required_flow_lpm(q_kw=q, delta_t=5.0)
    assert abs(flow - 700) < 1e-6


def test_low_delta_t_detected():
    # 設計5Kに対しΔT=3K(比0.6)なら低ΔT警告(閾値 0.8 は実務慣行値)
    res = hy.delta_t_diagnosis(q_kw=200, flow_lpm=900, t_supply=7, t_return=10,
                               delta_t_design=5.0)
    assert res.delta_t == 3.0
    assert not res.verdict.ok
    assert "低ΔT" in res.verdict.label
    assert "0.60" in res.verdict.reasons[0]       # ΔT比が理由に載る
    assert res.verdict.basis                       # 根拠(慣行)非空


def test_good_delta_t_ok():
    res = hy.delta_t_diagnosis(q_kw=200, flow_lpm=573, t_supply=7, t_return=12,
                               delta_t_design=5.0)
    assert res.verdict.ok and "良好" in res.verdict.label
    assert res.verdict.basis


def test_result_base_str_contains_verdict():
    """DeltaTResult は ResultBase 継承。str() に判定行(verdict_rows)が出る。"""
    from hvactools.results import ResultBase

    res = hy.delta_t_diagnosis(q_kw=200, flow_lpm=900, t_supply=7, t_return=10,
                               delta_t_design=5.0)
    assert isinstance(res, ResultBase)
    text = str(res)
    assert "判定" in text and "低ΔT" in text
    # summary の判定行は Verdict の記号を含む
    summ = res.summary()
    assert summ[summ["項目"] == "判定"]["値"].iloc[0].startswith("✗")


def test_vwv_saving_cubic_law():
    """負荷率0.5では変流量ポンプは設計の約1/8(0.5³)。"""
    df = hy.vwv_saving(700, [0.5], design_pump_kw=16, min_flow_ratio=0.0)
    assert abs(df["変流量ポンプ [kW]"].iloc[0] - 16 * 0.125) < 1e-6


def test_vwv_annual_saving():
    df = hy.vwv_saving(700, [1.0, 0.75, 0.5, 0.25],
                       hours=[500, 1500, 2000, 1000], design_pump_kw=15)
    assert df.attrs["年間削減"]["削減率 [%]"] > 0


def test_plot(out_dir):
    df = hy.vwv_saving(700, [1.0, 0.75, 0.5, 0.25],
                       hours=[500, 1500, 2000, 1000], design_pump_kw=15)
    fig = hy.plot_vwv_saving(df)
    fig.write_html(os.path.join(out_dir, "hydronics_vwv.html"))
