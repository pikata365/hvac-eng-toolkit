"""demand のテスト(電力デマンド分析)。"""

import os

import numpy as np

from hvactools import demand


def test_analyze_basic():
    p = [100, 120, 150, 130, 110]
    res = demand.analyze(p)
    assert res.peak_kw == 150
    assert abs(res.mean_kw - np.mean(p)) < 1e-9
    assert 0 < res.load_factor <= 1


def test_predict_demand_pace():
    """20分で90kWh使用 → 現ペースの平均270kW。"""
    assert abs(demand.predict_demand(20, 90) - 270.0) < 1e-9


def test_demand_alarm_levels():
    # 現ペースが目標を大きく超える → 超過見込み
    a = demand.demand_alarm(15, 100, target_kw=150)
    assert "超過" in a["判定"]
    # 十分低いペース → 正常
    b = demand.demand_alarm(15, 20, target_kw=150)
    assert b["判定"] == "正常"


def test_demand_alarm_verdict():
    """3段階の"判定"に加えて Verdict("verdict")を併記(正常のみ ok)。"""
    from hvactools.results import Verdict

    a = demand.demand_alarm(15, 100, target_kw=150)   # 400 kW >> 150 kW
    assert isinstance(a["verdict"], Verdict)
    assert not a["verdict"].ok
    assert "400.0 kW" in a["verdict"].reasons[0]      # 予測値が理由に載る
    assert "150 kW" in a["verdict"].reasons[0]        # 目標も理由に載る
    assert a["verdict"].basis                          # 根拠(実量制の慣行)非空
    b = demand.demand_alarm(15, 20, target_kw=150)    # 80 kW < 135 kW(警告閾値)
    assert b["verdict"].ok and b["verdict"].label == "正常"
    w = demand.demand_alarm(30, 70, target_kw=150)    # 140 kW → 比0.93 警告
    assert not w["verdict"].ok and "警告" in w["verdict"].label


def test_demand_alarm_projected_equals_predicted():
    """現ペース継続前提では時限末の予測デマンド=現在の平均電力(冗長解消の確認)。"""
    a = demand.demand_alarm(20, 90, target_kw=200)
    assert abs(a["予測デマンド [kW]"] - a["現在の平均電力 [kW]"]) < 1e-9
    assert abs(a["現在の平均電力 [kW]"] - 270.0) < 1e-9   # 90kWh/(20/60)


def test_demand_alarm_invalid_inputs_raise():
    """経過時間≤0・目標≤0 はゼロ除算でなく ValueError(predict_demand と同様)。"""
    import pytest
    with pytest.raises(ValueError):
        demand.demand_alarm(0, 90, target_kw=200)
    with pytest.raises(ValueError):
        demand.demand_alarm(20, 90, target_kw=0)


def test_result_base_str():
    """DemandResult は ResultBase を継承し、str() で summary が読める。"""
    from hvactools.results import ResultBase

    res = demand.analyze([100, 120, 150, 130, 110])
    assert isinstance(res, ResultBase)
    assert "最大デマンド" in str(res)


def test_contract_optimization_saves():
    res = demand.analyze(demand.synthetic_demand()["power_kw"])
    opt = demand.contract_optimization(res, unit_charge=1700)
    # synthetic_demand は突出ピークを含むため、目標(95パーセンタイル)への
    # 削減幅は必ず正になる(最大デマンド > 95%タイル)。同値パスを許さず
    # 「実際に削減が発生する」ことを厳密不等号で確認する。
    assert opt["削減幅 [kW]"] > 0
    assert opt["年間基本料金削減 [円]"] > 0


def test_plot(out_dir):
    df = demand.synthetic_demand()
    res = demand.analyze(df["power_kw"])
    fig = demand.plot_demand(df["power_kw"], target_kw=res.percentile_95_kw)
    fig.write_html(os.path.join(out_dir, "demand.html"))
