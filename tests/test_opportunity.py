"""opportunity(製品企画のための機会分析)のテスト。

閾値の根拠は hvactools/opportunity.py の AcceptanceCriteria / find_insights の
docstring 参照。ここでは (1) 判定・パレート・スコアのロジックが定義どおりか、
(2) 示唆ルールが「発火すべき条件で発火し、すべきでない条件で発火しない」ことを
実シナリオで固定する。
"""

import numpy as np
import pytest

from hvactools import opportunity as opp
from hvactools import zonesim as zs
from hvactools.results import ResultBase, Verdict


@pytest.fixture(scope="module")
def humid_study():
    """潜熱の多い代表セグメント(蒸し暑いオフィス)の比較結果。"""
    return opp.tradeoff_study("蒸し暑いオフィス")


@pytest.fixture(scope="module")
def dry_study():
    """潜熱の少ない代表セグメント(乾いたオフィス)の比較結果。"""
    return opp.tradeoff_study("乾いたオフィス")


# ---------------------------------------------------------------------------
# 判定・パレート・比較表の構造
# ---------------------------------------------------------------------------


def test_comparison_structure(humid_study):
    df = humid_study.comparison
    assert len(df) == len(zs.library())          # 全戦略が1行ずつ
    for col in ["戦略", "電力量 [kWh]", "快適時間率 [%]", "湿度過多率 [%]",
                "潜熱比率 [-]", "負荷率 [-]", "ピーク電力 [kW]",
                "判定", "不合格理由", "パレート最適"]:
        assert col in df.columns
    # 合格行が先頭側に来る(コードポイント順ソートの罠の回帰テスト)
    verdicts = df["判定"].tolist()
    if "合格" in verdicts and "不合格" in verdicts:
        assert verdicts.index("合格") < verdicts.index("不合格")


def test_pareto_flags_dominance():
    # (電力3, 快適55) は (電力2, 快適60) に支配される。他の2点はフロント上。
    energy = np.array([1.0, 2.0, 3.0])
    comfort = np.array([50.0, 60.0, 55.0])
    flags = opp._pareto_flags(energy, comfort)
    assert flags.tolist() == [True, True, False]


def test_criteria_judge_returns_verdict():
    """judge は Verdict(合否・ラベル・理由・根拠の4点セット)を返す。"""
    c = opp.AcceptanceCriteria(comfort_min_pct=80, humid_max_pct=10,
                               energy_budget_kwh=30, peak_kw_max=5)
    m = {"快適時間率 [%]": 70.0, "湿度過多率 [%]": 20.0,
         "電力量 [kWh]": 35.0, "ピーク電力 [kW]": 6.0}
    v = c.judge(m)
    assert isinstance(v, Verdict)
    assert not v.ok and v.label == "不合格"
    assert len(v.reasons) == 4                   # 4基準すべて不合格
    assert v.basis                               # 根拠が空でない
    assert "ASHRAE 55" in v.basis                # 規格ベースの根拠を明記
    v2 = c.judge({"快適時間率 [%]": 90.0, "湿度過多率 [%]": 5.0,
                  "電力量 [kWh]": 25.0, "ピーク電力 [kW]": 4.0})
    assert v2.ok and v2.label == "合格" and v2.reasons == ()
    assert v2.basis


def test_tradeoff_result_is_resultbase_with_summary(humid_study, dry_study):
    """TradeoffResult は ResultBase を継承し、summary()・verdict・str() を持つ。"""
    assert isinstance(humid_study, ResultBase)
    # verdict: 未充足セグメントは不合格+理由あり、充足セグメントは合格
    assert isinstance(humid_study.verdict, Verdict)
    assert not humid_study.verdict.ok and humid_study.verdict.reasons
    assert humid_study.verdict.basis
    assert dry_study.verdict.ok
    # summary: 推奨戦略・省エネ余地・判定行を含む(項目/値/単位 形式)
    df = humid_study.summary()
    assert set(df.columns) == {"項目", "値", "単位"}
    items = list(df["項目"])
    assert any("推奨戦略" in i for i in items)
    assert any("省エネ余地" in i for i in items)
    assert "判定" in items
    # str() で読める(ResultBase の __str__)
    assert "判定" in str(humid_study)


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        opp.tradeoff_study("存在しないセグメント")


def test_recommended_semantics(humid_study):
    """蒸し暑いオフィスは既定基準で全戦略不合格 → 推奨なし(未充足)。"""
    assert humid_study.recommended is None
    # 快適最大の戦略は必ず存在する
    assert humid_study.best_comfort in humid_study.results


def test_recommended_exists_for_easy_segment():
    """会議室(間欠)は既定基準で合格戦略があり、推奨=合格中の電力最小。"""
    study = opp.tradeoff_study("会議室(間欠)")
    assert study.recommended is not None
    df = study.comparison
    ok = df[df["判定"] == "合格"]
    assert study.recommended == ok.sort_values("電力量 [kWh]").iloc[0]["戦略"]


# ---------------------------------------------------------------------------
# 示唆ルール(発火すべき所で発火し、すべきでない所で発火しない)
# ---------------------------------------------------------------------------


def test_insights_fire_for_humid_segment(humid_study):
    titles = [i.title for i in opp.find_insights(humid_study)]
    assert any("未充足" in t for t in titles)     # R1(全戦略が目標未達)
    assert any("潜熱" in t for t in titles)       # R2(潜熱比率 0.37 > 0.30)


def test_insights_quiet_for_dry_segment(dry_study):
    titles = [i.title for i in opp.find_insights(dry_study)]
    assert not any("未充足" in t for t in titles)  # 快適 89% ≥ 80%
    assert not any("潜熱" in t for t in titles)    # 潜熱比率 0.08 << 0.30


def test_insight_has_quantitative_backing(humid_study):
    """全示唆が指標・実測値・閾値・根拠・打ち手の揃った4点セットを持つ。"""
    for ins in opp.find_insights(humid_study):
        assert ins.metric and ins.rationale and ins.solution and ins.planner_note
        assert np.isfinite(ins.value) and np.isfinite(ins.threshold)
        assert ins.opportunity in ("大", "中", "小")


def test_planner_summary_text(humid_study, dry_study):
    s1 = opp.summarize_for_planner(humid_study)
    assert "蒸し暑いオフィス" in s1 and "推奨なし" in s1   # 未充足セグメント
    s2 = opp.summarize_for_planner(dry_study)
    assert "【推奨】" in s2                                 # 充足セグメント


# ---------------------------------------------------------------------------
# クロス評価・機会マップ
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_segments():
    cat = zs.all_scenarios()
    return {k: cat[k] for k in ["蒸し暑いオフィス", "乾いたオフィス"]}


def test_cross_evaluate_shape(small_segments):
    strategies = dict(list(zs.library().items())[:2])
    df = opp.cross_evaluate(small_segments, strategies)
    assert len(df) == 2 * 2                       # セグメント×戦略の直積
    assert set(df["判定"]) <= {"合格", "不合格"}


def test_opportunity_map_scores(small_segments):
    om = opp.opportunity_map(small_segments)
    assert len(om) == 2
    # スコアは非負、製品機会スコアの降順に並ぶ
    assert (om["制御機会スコア"] >= 0).all()
    assert (om["製品機会スコア"] >= 0).all()
    assert om["製品機会スコア"].is_monotonic_decreasing
    # 蒸し暑い(未充足)の製品機会 > 乾いた(充足)の製品機会
    om_i = om.set_index("セグメント")
    assert (om_i.loc["蒸し暑いオフィス", "製品機会スコア"]
            > om_i.loc["乾いたオフィス", "製品機会スコア"])
    assert not om_i.loc["蒸し暑いオフィス", "推奨あり"]
    assert om_i.loc["乾いたオフィス", "推奨あり"]


def test_unmet_needs_text(small_segments):
    om = opp.opportunity_map(small_segments)
    text = opp.unmet_needs(om, top=2)
    assert "蒸し暑いオフィス" in text
    assert "未充足ニーズ" in text


# ---------------------------------------------------------------------------
# 可視化・インタラクティブUI(スモーク)
# ---------------------------------------------------------------------------


def test_plots_return_figures(humid_study, small_segments):
    import plotly.graph_objects as go
    assert isinstance(opp.plot_tradeoff(humid_study), go.Figure)
    cross = opp.cross_evaluate(small_segments,
                               dict(list(zs.library().items())[:2]))
    assert isinstance(opp.plot_cross_matrix(cross), go.Figure)
    om = opp.opportunity_map(small_segments)
    assert isinstance(opp.plot_opportunity_map(om), go.Figure)


def test_opportunity_explorer_smoke():
    """UI が組み上がり、初期計算が例外なく走ること(表示内容は対話でしか
    検証できないためスモークに留める — test_interactive.py と同方針)。"""
    import ipywidgets
    from hvactools.interactive import opportunity_explorer
    box = opportunity_explorer()
    assert isinstance(box, ipywidgets.VBox)
