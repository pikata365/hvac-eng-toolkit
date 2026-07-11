"""可視化(plot_*): シミュレーション・比較・解析結果を Plotly 図にする。"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ..plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .core import SimResult
from .analysis import (AnnualResult, RobustnessResult, SensitivityResult,
                       TuneResult)
from .submodels import StratifiedResult, TwoZoneResult

def plot_sustainability(report: pd.DataFrame) -> go.Figure:
    """sustainability_report を可視化: 戦略ごとの CO2(棒)と快適時間率(点)。"""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=report["戦略"], y=report["CO2 [kg]"], name="CO2 [kg]",
                         marker_color=COLORS["series"][0], yaxis="y"))
    fig.add_trace(go.Scatter(x=report["戦略"], y=report["快適時間率 [%]"], name="快適時間率 [%]",
                             mode="markers", marker=dict(size=12, color=COLORS["point"]),
                             yaxis="y2"))
    fig.update_layout(**PLOTLY_LAYOUT, title="環境価値の比較: CO2排出と快適の両立",
                      xaxis_title="戦略", yaxis=dict(title="CO2 [kg]"),
                      yaxis2=dict(title="快適時間率 [%]", overlaying="y", side="right",
                                  range=[0, 100]), legend=LEGEND_TOP)
    return fig


def plot_timeseries(result: SimResult) -> go.Figure:
    """室温・相対湿度・PMV・機器別電力の時系列(3段)。"""
    from plotly.subplots import make_subplots
    h = result.history
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.4, 0.3, 0.3],
        subplot_titles=("室温 [°C] / 相対湿度 [%]", "PMV(±0.5が快適域)",
                        "機器別 消費電力 [kW]"),
        specs=[[{"secondary_y": True}], [{}], [{}]])
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["室温 [°C]"], name="室温",
                             line=dict(color=COLORS["point"], width=2.5)),
                  row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["相対湿度 [%]"], name="相対湿度",
                             line=dict(color=COLORS["cycle"], width=2, dash="dot")),
                  row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["PMV"], name="PMV",
                             line=dict(color=COLORS["series"][3], width=2)), row=2, col=1)
    for y in (0.5, -0.5):
        fig.add_hline(y=y, row=2, col=1, line_color=COLORS["saturation"], line_dash="dash")
    power_cols = [c for c in h.columns if c.endswith("_電力 [kW]")]
    for i, c in enumerate(power_cols):
        fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h[c], name=c.replace("_電力 [kW]", ""),
                                 line=dict(color=COLORS["series"][i % len(COLORS["series"])], width=2)),
                      row=3, col=1)
    fig.update_layout(**PLOTLY_LAYOUT, height=760,
                      title=f"制御戦略シミュレーション: {result.strategy_name}",
                      legend=LEGEND_TOP)
    fig.update_yaxes(title_text="室温 [°C]", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="RH [%]", row=1, col=1, secondary_y=True)
    fig.update_xaxes(title_text="経過時間 [h]", row=3, col=1)
    return fig


def plot_pareto(comparison: pd.DataFrame) -> go.Figure:
    """快適性×省エネ性のパレート図(左上=快適で省エネが最良)。

    x=消費電力量(少ないほど良=左)、y=快適時間率(高いほど良=上)なので、
    左上に位置する戦略ほど「省エネかつ快適」で最良(タイトルの表記が正)。
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=comparison["電力量 [kWh]"], y=comparison["快適時間率 [%]"],
        mode="markers+text", text=comparison["戦略"], textposition="top center",
        marker=dict(size=13, color=comparison["湿度過多率(RH>60%)[%]"],
                    colorscale="RdYlBu_r", showscale=True,
                    colorbar=dict(title="湿度過多率<br>[%]")),
        hovertemplate="%{text}<br>電力量 %{x:.1f} kWh<br>快適 %{y:.0f}%<extra></extra>"))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="制御戦略の比較(左上=省エネ&快適が良い。色=湿度過多率)",
        xaxis_title="消費電力量 [kWh](少ないほど省エネ)",
        yaxis_title="快適時間率 [%](高いほど快適)",
        showlegend=False)
    return fig


def plot_psychro_trajectory(results, chart_kwargs=None):
    """複数戦略の室内状態の軌跡を湿り空気線図に重ねる。

    results: {戦略名: SimResult} または SimResult のリスト。
    """
    from .. import psychro_chart
    if isinstance(results, SimResult):
        results = {results.strategy_name or "戦略": results}
    elif isinstance(results, (list, tuple)):
        results = {r.strategy_name or f"戦略{i}": r for i, r in enumerate(results)}

    frames = []
    for name, res in results.items():
        df = res.history[["室温 [°C]", "絶対湿度 [g/kg]"]].copy()
        df.columns = ["tdb", "w_g"]
        df["系列"] = name
        frames.append(df)
    cloud = pd.concat(frames, ignore_index=True)
    fig = psychro_chart.plot_chart_plotly(cloud=cloud, cloud_color="系列",
                                          **(chart_kwargs or {}))
    fig.update_layout(title="室内状態の軌跡(制御戦略の比較・湿り空気線図)")
    return fig


def plot_robustness(results) -> go.Figure:
    """戦略ごとの快適時間率の分布(箱ひげ)。分布の"下ヒゲ"=外れ日の弱さ。

    results: {名前: RobustnessResult} または単一の RobustnessResult。
    """
    if isinstance(results, RobustnessResult):
        results = {results.strategy_name or "戦略": results}
    fig = go.Figure()
    for i, (name, rr) in enumerate(results.items()):
        fig.add_trace(go.Box(y=rr.runs["快適時間率 [%]"], name=name,
                             boxpoints="outliers",
                             marker_color=COLORS["series"][i % len(COLORS["series"])]))
    fig.update_layout(**PLOTLY_LAYOUT,
                      title="ロバスト性: 快適時間率の分布(多数の摂動日)",
                      yaxis_title="快適時間率 [%]", showlegend=False)
    return fig


def plot_tune(result: TuneResult) -> go.Figure:
    """探索の全試行(快適×電力)とパレート front・最適点を描く。"""
    h = result.history
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=h["電力量 [kWh]"], y=h["快適時間率 [%]"], mode="markers", name="試行",
        marker=dict(size=6, color=h["スコア"], colorscale="Viridis_r",
                    showscale=True, colorbar=dict(title="スコア<br>(小=良)"))))
    pf = result.pareto()
    fig.add_trace(go.Scatter(x=pf["電力量 [kWh]"], y=pf["快適時間率 [%]"], mode="lines",
                             name="パレート front", line=dict(color=COLORS["point"], width=2)))
    fig.add_trace(go.Scatter(
        x=[result.best_metrics["電力量 [kWh]"]], y=[result.best_metrics["快適時間率 [%]"]],
        mode="markers", name="最適", marker=dict(size=18, symbol="star",
                                                color=COLORS["series"][2])))
    fig.update_layout(**PLOTLY_LAYOUT, title="自動チューニング: 探索とパレート front",
                      xaxis_title="電力量 [kWh](少=省エネ)",
                      yaxis_title="快適時間率 [%](高=快適)", legend=LEGEND_TOP)
    return fig


def plot_sensitivity(result: SensitivityResult) -> go.Figure:
    """感度分析の可視化。oat=トルネード、morris=μ*、sobol=Si/ST の棒。"""
    t = result.table
    fig = go.Figure()
    if result.method == "oat":
        base = result.baseline or 0.0
        names = t["パラメータ"][::-1]
        lo = t["低水準出力"][::-1] - base
        hi = t["高水準出力"][::-1] - base
        fig.add_trace(go.Bar(y=names, x=lo, orientation="h", name="低水準",
                             marker_color=COLORS["series"][0]))
        fig.add_trace(go.Bar(y=names, x=hi, orientation="h", name="高水準",
                             marker_color=COLORS["series"][2]))
        fig.update_layout(**PLOTLY_LAYOUT, barmode="overlay",
                          title=f"トルネード図: {result.output_label}(基準={base:.2f}からの差)",
                          xaxis_title=f"{result.output_label} の基準からの変化",
                          legend=LEGEND_TOP)
    elif result.method == "morris":
        fig.add_trace(go.Scatter(x=t["μ*(効き)"], y=t["σ(非線形/交互作用)"],
                                 mode="markers+text", text=t["パラメータ"],
                                 textposition="top center",
                                 marker=dict(size=12, color=COLORS["point"])))
        fig.update_layout(**PLOTLY_LAYOUT, title=f"Morris スクリーニング: {result.output_label}",
                          xaxis_title="μ*(効きの大きさ)",
                          yaxis_title="σ(非線形・交互作用)")
    else:  # sobol
        fig.add_trace(go.Bar(y=t["パラメータ"][::-1], x=t["Si(1次)"][::-1],
                             orientation="h", name="Si(1次)",
                             marker_color=COLORS["series"][0]))
        fig.add_trace(go.Bar(y=t["パラメータ"][::-1], x=t["ST(全次)"][::-1],
                             orientation="h", name="ST(全次)",
                             marker_color=COLORS["series"][2]))
        fig.update_layout(**PLOTLY_LAYOUT, barmode="group",
                          title=f"Sobol 感度指数: {result.output_label}",
                          xaxis_title="感度指数 [-]", legend=LEGEND_TOP)
    return fig


def plot_sizing_sweep(df: pd.DataFrame) -> go.Figure:
    """容量掃引の可視化: 定格能力に対する発停回数(左軸)と平均COP(右軸)。"""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["定格能力 [kW]"], y=df["発停回数"], name="発停回数",
                         marker_color=COLORS["series"][0], yaxis="y"))
    fig.add_trace(go.Scatter(x=df["定格能力 [kW]"], y=df["平均COP"], name="平均COP",
                             mode="lines+markers", line=dict(color=COLORS["point"], width=2.5),
                             yaxis="y2"))
    fig.update_layout(**PLOTLY_LAYOUT, title="過大能力の短サイクル: 容量↑で発停増・COP低下",
                      xaxis_title="定格能力 [kW](負荷は一定)",
                      yaxis=dict(title="発停回数"),
                      yaxis2=dict(title="平均COP", overlaying="y", side="right"),
                      legend=LEGEND_TOP)
    return fig


def plot_annual_monthly(result: AnnualResult) -> go.Figure:
    """月別の電力量(棒)と快適時間率(線)を描く。"""
    from plotly.subplots import make_subplots
    m = result.monthly()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=m["月"], y=m["電力量 [kWh]"], name="月別電力量",
                         marker_color=COLORS["cycle"]), secondary_y=False)
    fig.add_trace(go.Scatter(x=m["月"], y=m["快適時間率 [%]"], name="快適時間率",
                             mode="lines+markers", line=dict(color=COLORS["point"], width=2.5)),
                  secondary_y=True)
    fig.update_layout(**PLOTLY_LAYOUT,
                      title=f"通年運転の月別内訳: {result.strategy_name}",
                      legend=LEGEND_TOP)
    fig.update_xaxes(title_text="月", dtick=1)
    fig.update_yaxes(title_text="電力量 [kWh]", secondary_y=False)
    fig.update_yaxes(title_text="快適時間率 [%]", secondary_y=True, range=[0, 100])
    return fig


def plot_two_zone(result: TwoZoneResult) -> "go.Figure":
    """2ゾーンの室温・電力の時系列を描く。"""
    from plotly.subplots import make_subplots
    h = result.history
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.6, 0.4],
                        subplot_titles=("ゾーン別 室温 [°C]", "ゾーン別 消費電力 [kW]"))
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["A_室温 [°C]"], name="A(ペリメータ)",
                             line=dict(color=COLORS["point"], width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["B_室温 [°C]"], name="B(インテリア)",
                             line=dict(color=COLORS["cycle"], width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["外気温 [°C]"], name="外気",
                             line=dict(color=COLORS["saturation"], width=1.5, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["A_電力 [kW]"], name="A 電力",
                             line=dict(color=COLORS["point"], width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=h["時刻 [h]"], y=h["B_電力 [kW]"], name="B 電力",
                             line=dict(color=COLORS["cycle"], width=2)), row=2, col=1)
    fig.update_layout(**PLOTLY_LAYOUT, height=620,
                      title=f"2ゾーン・シミュレーション: {result.strategy_name}",
                      legend=LEGEND_TOP)
    fig.update_xaxes(title_text="経過時間 [h]", row=2, col=1)
    return fig


def plot_stratified(result: StratifiedResult) -> go.Figure:
    """末尾時刻の鉛直温度プロファイル(高さ×温度)を描く。"""
    prof = result.profile()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prof["温度 [°C]"], y=prof["高さ [m]"], mode="lines+markers",
                             line=dict(color=COLORS["point"], width=2.5),
                             marker=dict(size=8), name="室温プロファイル"))
    fig.update_layout(**PLOTLY_LAYOUT,
                      title=f"鉛直温度分布(上下差 {result.gradient_k:.1f} K)",
                      xaxis_title="温度 [°C]", yaxis_title="高さ [m]")
    return fig
