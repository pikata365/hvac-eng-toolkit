"""
psychro_chart — 湿り空気線図の可視化
=====================================

湿り空気線図(psychrometric chart)を描き、状態点やプロセス線を
重ね描きするモジュールです。

提供する図
----------
1. :func:`plot_chart`        — 静的な湿り空気線図(matplotlib)
2. :func:`plot_chart_plotly` — インタラクティブな湿り空気線図(plotly)

いずれも、``states``(状態点のリスト)と ``processes``
(状態点ペアのリスト=プロセス線)を渡すと重ね描きできます。

線図の構成(1年後の自分のためのメモ)
--------------------------------------
- 横軸: 乾球温度 Tdb [°C]、縦軸: 絶対湿度 W [g/kg(DA)]
  (JIS 系の h-x 斜交座標ではなく、ASHRAE 式の直交座標。
   読み取り・プログラム描画が容易なためこちらを採用)
- 右下がりに湾曲した曲線群: 相対湿度一定線(10%〜100%)。
  100% 線が飽和線で、これより上(左)の状態は存在しない。
- 等比エンタルピー線: 左上がりの直線群。冷却コイルの全熱負荷の
  見積もりはエンタルピー差で行う。

使い方
------
>>> from hvactools import MoistAirState, MoistAirProcess, psychro_chart
>>> oa = MoistAirState.from_rh(34, 60, name="外気")
>>> ra = MoistAirState.from_rh(26, 50, name="還気")
>>> mx = MoistAirProcess.mix(ra, oa, 0.7, name="混合")
>>> off = MoistAirProcess.cooling_coil(mx, t_adp=9, bypass_factor=0.15, name="給気")
>>> psychro_chart.plot_chart(states=[oa, ra, mx, off],
...                          processes=[(ra, mx), (oa, mx), (mx, off)])
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import psychrolib

from .moist_air import P_ATM
from .plot_style import COLORS, PLOTLY_LAYOUT, apply_clean_style, ensure_japanese_font, LEGEND_TOP

psychrolib.SetUnitSystem(psychrolib.SI)


# ---------------------------------------------------------------------------
# 内部ヘルパ: 線図の背景データ(RH線・等エンタルピー線)の生成
# ---------------------------------------------------------------------------
def _rh_curves(t_range, rh_list, pressure):
    """相対湿度一定線の (rh, t_array, w_g_array) リストを返す。"""
    curves = []
    for rh in rh_list:
        w_g = [
            psychrolib.GetHumRatioFromRelHum(t, rh / 100.0, pressure) * 1e3
            for t in t_range
        ]
        curves.append((rh, np.asarray(t_range), np.asarray(w_g)))
    return curves


def _enthalpy_lines(h_list, t_range, w_max_g, pressure):
    """等比エンタルピー線の (h, t_array, w_g_array) リストを返す。

    h = 1.006*t + w*(2501 + 1.86*t) [kJ/kg(DA)] を w について解き、
    各乾球温度に対する絶対湿度を求める。
    """
    curves = []
    for h in h_list:
        ts, ws = [], []
        for t in t_range:
            w = (h - 1.006 * t) / (2501.0 + 1.86 * t)  # kg/kg
            w_g = w * 1e3
            if w_g < -0.01:  # 湿度が負になる領域は線図外
                continue
            # 飽和線より上には描かない
            w_sat_g = psychrolib.GetHumRatioFromRelHum(t, 1.0, pressure) * 1e3
            if w_g > min(w_sat_g, w_max_g):
                continue
            ts.append(t)
            ws.append(max(w_g, 0.0))
        if len(ts) > 1:
            curves.append((h, np.asarray(ts), np.asarray(ws)))
    return curves


# ---------------------------------------------------------------------------
# 1. matplotlib による静的湿り空気線図
# ---------------------------------------------------------------------------
def plot_chart(
    states=None,
    processes=None,
    cloud=None,
    t_min: float = -10,
    t_max: float = 50,
    w_max_g: float = 30,
    pressure: float = P_ATM,
    show_enthalpy: bool = True,
    ax=None,
    figsize=(10, 7),
):
    """湿り空気線図を matplotlib で描画する。

    Parameters
    ----------
    states : list of MoistAirState, optional
        重ね描きする状態点。``name`` がラベルとして表示される。
    processes : list of (MoistAirState, MoistAirState), optional
        プロセス線(2 状態点を結ぶ矢印)。
    cloud : pandas.DataFrame, optional
        線図に重ねる点群(気象データ・BEMS実測など)。
        列 ``tdb`` [°C] と ``w_g`` [g/kg] が必須(weather モジュールの
        出力はこの形式)。点は半透明の小さいマーカーで描く。
    t_min, t_max : float
        乾球温度軸の範囲 [°C]。
    w_max_g : float
        絶対湿度軸の上限 [g/kg]。
    pressure : float
        大気圧 [Pa]。高地では変更する。
    show_enthalpy : bool
        等比エンタルピー線を描くかどうか。
    ax : matplotlib.axes.Axes, optional
        既存 Axes への重ね描き用。
    figsize : tuple
        新規作成時の図サイズ。

    Returns
    -------
    matplotlib.axes.Axes
    """
    ensure_japanese_font()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    t_range = np.linspace(t_min, t_max, 200)

    # 点群(背景線より上、状態点より下に描く)
    if cloud is not None:
        ax.scatter(cloud["tdb"], cloud["w_g"], s=4, color=COLORS["cycle"],
                   alpha=0.15, linewidths=0, zorder=2.5, label="点群データ")

    # 相対湿度線(10%刻み。100%=飽和線は太めに)
    for rh, ts, ws in _rh_curves(t_range, range(10, 101, 10), pressure):
        is_sat = rh == 100
        mask = ws <= w_max_g  # 上限を超える部分は描かない(水平線化を防ぐ)
        ax.plot(
            ts[mask], ws[mask],
            color=COLORS["rh_line"] if is_sat else COLORS["enthalpy_line"],
            lw=1.4 if is_sat else 0.7, zorder=2 if is_sat else 1,
        )
        # RH ラベル: 線が上限に達するならその位置、達しないなら右端に置く
        if mask.all():
            ax.annotate(f"{rh}%", (ts[-1] - 0.5, ws[-1]), fontsize=7,
                        color=COLORS["rh_line"], ha="right", va="bottom")
        else:
            idx = int(np.argmax(~mask))  # 最初に上限を超えた点
            ax.annotate(f"{rh}%", (ts[idx], w_max_g * 0.99), fontsize=7,
                        color=COLORS["rh_line"], ha="left", va="top")

    # 等比エンタルピー線(20 kJ/kg 刻み)
    if show_enthalpy:
        h_list = range(0, 121, 20)
        for h, ts, ws in _enthalpy_lines(h_list, t_range, w_max_g, pressure):
            ax.plot(ts, ws, color=COLORS["enthalpy_line"], lw=0.7,
                    linestyle="--", zorder=1)
            ax.annotate(f"h={h}", (ts[0], ws[0]), fontsize=7,
                        color=COLORS["rh_line"], ha="right")

    # プロセス線(矢印)
    if processes:
        for s1, s2 in processes:
            ax.annotate(
                "", xy=(s2.tdb, s2.w_g), xytext=(s1.tdb, s1.w_g),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["process"],
                                lw=1.8, shrinkA=6, shrinkB=6),
                zorder=3,
            )

    # 状態点
    if states:
        for s in states:
            ax.plot(s.tdb, s.w_g, "o", color=COLORS["state"], ms=7, zorder=4)
            label = s.name or f"{s.tdb:.0f}°C"
            ax.annotate(
                label, (s.tdb, s.w_g),
                textcoords="offset points", xytext=(8, 6),
                fontsize=10, fontweight="bold", color=COLORS["state"], zorder=4,
            )

    ax.set_xlim(t_min, t_max)
    ax.set_ylim(0, w_max_g)
    # 慣例に合わせ、絶対湿度軸を右側に置く
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_xlabel("乾球温度 [°C]")
    ax.set_ylabel("絶対湿度 [g/kg(DA)]")
    ax.set_title(f"湿り空気線図(大気圧 {pressure/1000:.1f} kPa)")
    apply_clean_style(ax)
    return ax


# ---------------------------------------------------------------------------
# 2. plotly によるインタラクティブ湿り空気線図
# ---------------------------------------------------------------------------
def plot_chart_plotly(
    states=None,
    processes=None,
    cloud=None,
    cloud_color: str | None = None,
    cloud_name: str = "点群データ",
    t_min: float = -10,
    t_max: float = 50,
    w_max_g: float = 30,
    pressure: float = P_ATM,
    show_enthalpy: bool = True,
) -> go.Figure:
    """湿り空気線図を plotly でインタラクティブに描画する。

    背景(RH線・等エンタルピー線)にもホバーが効くため、
    線図上の任意の点の状態量を対話的に読み取れます。

    Parameters
    ----------
    cloud : pandas.DataFrame, optional
        線図に重ねる点群(年間の気象データ、BEMSの運転実測など)。
        列 ``tdb`` [°C] と ``w_g`` [g/kg] が必須。8760点程度なら
        Scattergl(WebGL)で軽快に描画できる。
    cloud_color : str, optional
        cloud の色分けに使う列名。
        - 数値列(月・時刻など)→ 単一色相のグラデーション + カラーバー
        - 文字列列(モード分類など)→ カテゴリごとに固定順の色
    cloud_name : str
        点群の凡例名。
    (その他の引数は :func:`plot_chart` と同じ)

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure()
    t_range = np.linspace(t_min, t_max, 150)

    # 相対湿度線
    first_rh = True
    for rh, ts, ws in _rh_curves(t_range, range(10, 101, 10), pressure):
        mask = ws <= w_max_g * 1.05
        is_sat = rh == 100
        fig.add_trace(
            go.Scatter(
                x=ts[mask], y=ws[mask], mode="lines",
                line=dict(
                    color=COLORS["rh_line"] if is_sat else COLORS["enthalpy_line"],
                    width=2 if is_sat else 1,
                ),
                name="飽和線(RH100%)" if is_sat else "相対湿度線(10%刻み)",
                legendgroup="rh", showlegend=is_sat or first_rh,
                hovertemplate=(
                    f"RH {rh}%<br>乾球 %{{x:.1f}} °C<br>"
                    "絶対湿度 %{y:.1f} g/kg<extra></extra>"
                ),
            )
        )
        if not is_sat:
            first_rh = False

    # 等比エンタルピー線
    if show_enthalpy:
        first_h = True
        for h, ts, ws in _enthalpy_lines(range(0, 121, 20), t_range, w_max_g, pressure):
            fig.add_trace(
                go.Scatter(
                    x=ts, y=ws, mode="lines",
                    line=dict(color=COLORS["enthalpy_line"], width=1, dash="dash"),
                    name="等比エンタルピー線(20kJ/kg刻み)",
                    legendgroup="h", showlegend=first_h,
                    hovertemplate=(
                        f"h = {h} kJ/kg<br>乾球 %{{x:.1f}} °C<br>"
                        "絶対湿度 %{y:.1f} g/kg<extra></extra>"
                    ),
                )
            )
            first_h = False

    # 点群(気象データ・BEMS実測)。Scattergl で大量点も軽快に描く
    if cloud is not None:
        hover_extra = ""
        common = dict(
            mode="markers",
            hovertemplate="乾球 %{x:.1f} °C<br>絶対湿度 %{y:.1f} g/kg"
                          + hover_extra + "<extra></extra>",
        )
        if cloud_color is None:
            fig.add_trace(go.Scattergl(
                x=cloud["tdb"], y=cloud["w_g"], name=cloud_name,
                marker=dict(size=4, color=COLORS["cycle"], opacity=0.25),
                **common,
            ))
        elif cloud[cloud_color].dtype.kind in "ifu":  # 数値 → グラデーション
            fig.add_trace(go.Scattergl(
                x=cloud["tdb"], y=cloud["w_g"], name=cloud_name,
                marker=dict(
                    size=4, opacity=0.45, color=cloud[cloud_color],
                    colorscale="Blues", showscale=True,
                    colorbar=dict(title=cloud_color, x=1.12),
                ),
                **common,
            ))
        else:  # カテゴリ → 固定順の色(凡例クリックで絞り込める)
            categories = list(dict.fromkeys(cloud[cloud_color]))  # 出現順を保持
            for i, cat in enumerate(categories):
                sub = cloud[cloud[cloud_color] == cat]
                fig.add_trace(go.Scattergl(
                    x=sub["tdb"], y=sub["w_g"], name=str(cat),
                    legendgroup="cloud",
                    marker=dict(size=4, opacity=0.45,
                                color=COLORS["series"][i % len(COLORS["series"])]),
                    **common,
                ))

    # プロセス線
    if processes:
        first_p = True
        for s1, s2 in processes:
            fig.add_trace(
                go.Scatter(
                    x=[s1.tdb, s2.tdb], y=[s1.w_g, s2.w_g],
                    mode="lines+markers",
                    line=dict(color=COLORS["process"], width=2.5),
                    marker=dict(size=4, color=COLORS["process"]),
                    name=f"{s1.name or 's1'} → {s2.name or 's2'}",
                    legendgroup="proc", showlegend=first_p,
                    hoverinfo="skip",
                )
            )
            first_p = False

    # 状態点(ホバーで全状態量を表示)
    if states:
        fig.add_trace(
            go.Scatter(
                x=[s.tdb for s in states],
                y=[s.w_g for s in states],
                mode="markers+text",
                marker=dict(color=COLORS["state"], size=11),
                text=[s.name for s in states],
                textposition="top center",
                textfont=dict(size=12, color=COLORS["state"]),
                name="状態点",
                customdata=[
                    [s.name, s.rh, s.twb, s.tdp, s.h, s.v] for s in states
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "乾球温度: %{x:.1f} °C<br>"
                    "絶対湿度: %{y:.2f} g/kg<br>"
                    "相対湿度: %{customdata[1]:.1f} %<br>"
                    "湿球温度: %{customdata[2]:.1f} °C<br>"
                    "露点温度: %{customdata[3]:.1f} °C<br>"
                    "比エンタルピー: %{customdata[4]:.1f} kJ/kg<br>"
                    "比容積: %{customdata[5]:.3f} m³/kg<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"湿り空気線図(大気圧 {pressure/1000:.1f} kPa)",
        xaxis_title="乾球温度 [°C]",
        yaxis_title="絶対湿度 [g/kg(DA)]",
        xaxis=dict(range=[t_min, t_max]),
        yaxis=dict(range=[0, w_max_g], side="right"),
        legend=LEGEND_TOP,
    )
    return fig
