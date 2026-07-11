"""
cycle_plot — 冷凍サイクルの可視化(p-h線図・COPマップ)
========================================================

``hvactools.cycle.RefrigerationCycle`` の計算結果を可視化するモジュールです。

提供する図
----------
1. :func:`plot_ph`        — p-h線図(モリエル線図)の静的描画(matplotlib)
                            報告書・資料への貼り付け向き。
2. :func:`plot_ph_plotly` — p-h線図のインタラクティブ描画(plotly)
                            ホバーで温度・圧力・エンタルピー・エントロピーを
                            確認でき、Jupyter Lab 上での検討向き。
3. :func:`plot_cop_map`   — 蒸発温度×凝縮温度のCOPマップ(plotlyヒートマップ)
                            運転条件改善の効果を面で把握する。

p-h線図の読み方(1年後の自分のためのメモ)
------------------------------------------
- 横軸: 比エンタルピー h [kJ/kg]、縦軸: 圧力 P [MPa](対数軸)
- ドーム状の曲線が飽和線。左側が飽和液線、右側が飽和蒸気線、頂点が臨界点。
- サイクルは 1→2(圧縮・右上へ)、2→3(凝縮・左へ水平)、
  3→4(膨張・下へ垂直)、4→1(蒸発・右へ水平)の閉ループ。
- 4→1 の水平距離が「冷凍効果」、1→2 の水平距離が「圧縮仕事」。
  この比が COP なので、横幅の比を見るだけで効率感が掴める。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from CoolProp.CoolProp import PropsSI

from .cycle import RefrigerationCycle, _T0
from .props import p_sat
from .plot_style import COLORS, PLOTLY_LAYOUT, apply_clean_style, ensure_japanese_font, LEGEND_TOP


# ---------------------------------------------------------------------------
# 内部ヘルパ: 飽和線(ドーム)と等温線のデータ生成
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def _saturation_dome(refrigerant: str, n: int = 200):
    """飽和液線・飽和蒸気線の (h [kJ/kg], P [MPa]) 配列を返す。

    三重点(または CoolProp の最低温度)から臨界点直下まで温度を振り、
    各温度での飽和液(Q=0)と飽和蒸気(Q=1)のエンタルピー・圧力を求める。
    冷媒ごとに結果は不変なのでキャッシュする(ダッシュボードの再描画の
    高速化)。戻り値の配列は変更しないこと。
    """
    t_min = PropsSI("Tmin", refrigerant)
    t_crit = PropsSI("Tcrit", refrigerant)
    # 臨界点のごく近傍は物性計算が不安定になるため 0.5 K 手前まで
    temps = np.linspace(t_min + 0.5, t_crit - 0.5, n)

    h_liq, p_liq, h_vap, p_vap = [], [], [], []
    for T in temps:
        try:
            h_liq.append(PropsSI("H", "T", T, "Q", 0, refrigerant) / 1e3)
            p_liq.append(p_sat(T - _T0, refrigerant, line="bubble") / 1e6)
            h_vap.append(PropsSI("H", "T", T, "Q", 1, refrigerant) / 1e3)
            p_vap.append(p_sat(T - _T0, refrigerant, line="dew") / 1e6)
        except Exception:
            # 混合冷媒の一部温度域などで失敗することがあるためスキップ
            continue
    return np.array(h_liq), np.array(p_liq), np.array(h_vap), np.array(p_vap)


def _cycle_path(cycle: RefrigerationCycle, n: int = 40):
    """サイクル 1→2→3→4→1 の経路を (h [kJ/kg], P [MPa]) で返す。

    2→3(凝縮)は等圧線に沿った実過程をそのまま直線で表現できる
    (p-h線図では等圧過程は水平線)ため、各辺は直線で結ぶ。
    1→2 の圧縮のみ、見やすさのため等圧でない直線となる。
    """
    pts = [cycle.pt1, cycle.pt2, cycle.pt3, cycle.pt4, cycle.pt1]
    h = [p.h_kj for p in pts]
    P = [p.P_mpa for p in pts]
    return h, P


def _isotherms(refrigerant: str, t_list_c, p_range_mpa, n: int = 60):
    """指定温度の等温線(過熱蒸気域〜二相域〜液域)を返す。

    Returns
    -------
    list of (t_c, h_array [kJ/kg], p_array [MPa])
    """
    curves = []
    p_min, p_max = p_range_mpa
    p_arr = np.logspace(np.log10(p_min), np.log10(p_max), n) * 1e6  # Pa
    for t_c in t_list_c:
        T = t_c + _T0
        hs, ps = [], []
        for P in p_arr:
            try:
                h = PropsSI("H", "T", T, "P", P, refrigerant) / 1e3
                hs.append(h)
                ps.append(P / 1e6)
            except Exception:
                continue
        # 二相域では T,P 指定が使えず点が抜けるが、補助線としては十分
        if len(hs) > 5:
            curves.append((t_c, np.array(hs), np.array(ps)))
    return curves


# ---------------------------------------------------------------------------
# 共通ヘルパ: 飽和線の描画と p-h 軸の体裁(二段サイクル等からも使う)
# ---------------------------------------------------------------------------
def draw_saturation_dome(ax, refrigerant: str, label: str = "飽和線"):
    """飽和液線・飽和蒸気線を Axes に描き、ドームのデータを返す。

    Returns
    -------
    (h_liq, p_liq, h_vap, p_vap) : 各 [kJ/kg], [MPa] の配列
    """
    h_liq, p_liq, h_vap, p_vap = _saturation_dome(refrigerant)
    ax.plot(h_liq, p_liq, color=COLORS["saturation"], lw=1.2, zorder=2, label=label)
    ax.plot(h_vap, p_vap, color=COLORS["saturation"], lw=1.2, zorder=2)
    return h_liq, p_liq, h_vap, p_vap


def format_ph_axes(ax) -> None:
    """p-h 線図の軸体裁(対数軸の目盛り・軸ラベル・グリッド)を適用する。"""
    from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

    ax.set_yscale("log")
    # 対数軸でも "0.5, 1, 2, 5" のような読みやすい目盛りにする
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("比エンタルピー h [kJ/kg]")
    ax.set_ylabel("圧力 P [MPa]")
    apply_clean_style(ax)


# ---------------------------------------------------------------------------
# 1. matplotlib による静的 p-h 線図
# ---------------------------------------------------------------------------
def plot_ph(
    cycle: RefrigerationCycle,
    show_isotherms: bool = True,
    ax=None,
    figsize=(9, 6),
):
    """p-h線図(モリエル線図)を matplotlib で描画する。

    Parameters
    ----------
    cycle : RefrigerationCycle
        描画対象のサイクル。
    show_isotherms : bool, default True
        等温線(補助線)を描くかどうか。
    ax : matplotlib.axes.Axes, optional
        既存の Axes に重ね描きしたい場合に指定。省略時は新規作成。
    figsize : tuple, default (9, 6)
        新規作成時の図サイズ。

    Returns
    -------
    matplotlib.axes.Axes
    """
    ensure_japanese_font()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ref = cycle.refrigerant
    h_liq, p_liq, h_vap, p_vap = _saturation_dome(ref)

    # 描画範囲: サイクルと飽和線の少し外側
    h_all = np.concatenate([h_liq, h_vap, [p.h_kj for p in (cycle.pt1, cycle.pt2, cycle.pt3, cycle.pt4)]])
    p_lo = cycle.pt1.P_mpa / 3
    p_hi = min(cycle.pt2.P_mpa * 3, PropsSI("Pcrit", ref) / 1e6 * 1.05)

    # 等温線(サイクル温度帯をカバーする 20 K 刻み)
    if show_isotherms:
        t_lo = int(np.floor((cycle.pt4.T_c - 20) / 20) * 20)
        t_hi = int(np.ceil((cycle.pt2.T_c + 20) / 20) * 20)
        for t_c, hs, ps in _isotherms(ref, range(t_lo, t_hi + 1, 20), (p_lo, p_hi)):
            ax.plot(hs, ps, color=COLORS["isotherm"], lw=0.7, zorder=1)
            # 等温線の温度ラベル(線の中央付近に表示)
            mid = len(hs) // 2
            ax.annotate(
                f"{t_c}°C", (hs[mid], ps[mid]),
                fontsize=7, color=COLORS["saturation"], ha="center",
            )

    # 飽和線(ドーム)
    draw_saturation_dome(ax, ref)

    # サイクル経路
    h_path, p_path = _cycle_path(cycle)
    ax.plot(h_path, p_path, color=COLORS["cycle"], lw=2.0, zorder=3,
            label=f"サイクル ({ref})")

    # 状態点マーカーとラベル
    for pt, dx, dy in [
        (cycle.pt1, 8, -0.03), (cycle.pt2, 8, 0.05),
        (cycle.pt3, -8, 0.05), (cycle.pt4, -8, -0.03),
    ]:
        ax.plot(pt.h_kj, pt.P_mpa, "o", color=COLORS["point"], ms=7, zorder=4)
        ax.annotate(
            pt.name.split(":")[0],  # "1", "2", ...
            (pt.h_kj, pt.P_mpa),
            textcoords="offset points", xytext=(dx, 8 if dy > 0 else -14),
            fontsize=11, fontweight="bold", color=COLORS["point"],
        )

    format_ph_axes(ax)
    ax.set_xlim(min(h_all) - 30, max(h_all) + 40)
    ax.set_ylim(p_lo, p_hi)
    ax.set_title(
        f"p-h線図: {ref}  蒸発{cycle.t_evap}°C / 凝縮{cycle.t_cond}°C  "
        f"冷房COP={cycle.cop_cooling:.2f}"
    )
    ax.legend(loc="upper left", frameon=False)
    return ax


# ---------------------------------------------------------------------------
# 2. plotly によるインタラクティブ p-h 線図
# ---------------------------------------------------------------------------
def plot_ph_plotly(cycle: RefrigerationCycle, show_isotherms: bool = True) -> go.Figure:
    """p-h線図を plotly でインタラクティブに描画する。

    ホバーすると各点の h・P、状態点では温度・エントロピー・乾き度も
    表示されます。凡例クリックで表示/非表示を切り替えられます。

    Returns
    -------
    plotly.graph_objects.Figure
        Jupyter 上では戻り値をそのまま表示(セル最終行に置く)すればよい。
    """
    ref = cycle.refrigerant
    fig = go.Figure()

    h_liq, p_liq, h_vap, p_vap = _saturation_dome(ref)
    p_lo = cycle.pt1.P_mpa / 3
    p_hi = min(cycle.pt2.P_mpa * 3, PropsSI("Pcrit", ref) / 1e6 * 1.05)

    # 等温線(補助線。凡例はまとめて1項目にする)
    if show_isotherms:
        t_lo = int(np.floor((cycle.pt4.T_c - 20) / 20) * 20)
        t_hi = int(np.ceil((cycle.pt2.T_c + 20) / 20) * 20)
        first = True
        for t_c, hs, ps in _isotherms(ref, range(t_lo, t_hi + 1, 20), (p_lo, p_hi)):
            fig.add_trace(
                go.Scatter(
                    x=hs, y=ps, mode="lines",
                    line=dict(color=COLORS["isotherm"], width=1),
                    name="等温線(20K刻み)", legendgroup="isotherm",
                    showlegend=first,
                    hovertemplate=f"等温線 {t_c}°C<br>h=%{{x:.1f}} kJ/kg<br>P=%{{y:.3f}} MPa<extra></extra>",
                )
            )
            first = False

    # 飽和線
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([h_liq, h_vap[::-1]]),
            y=np.concatenate([p_liq, p_vap[::-1]]),
            mode="lines", line=dict(color=COLORS["saturation"], width=1.5),
            name="飽和線",
            hovertemplate="飽和線<br>h=%{x:.1f} kJ/kg<br>P=%{y:.3f} MPa<extra></extra>",
        )
    )

    # サイクル経路
    h_path, p_path = _cycle_path(cycle)
    fig.add_trace(
        go.Scatter(
            x=h_path, y=p_path, mode="lines",
            line=dict(color=COLORS["cycle"], width=3),
            name=f"サイクル ({ref})",
            hoverinfo="skip",
        )
    )

    # 状態点(ホバーで詳細表示)
    pts = [cycle.pt1, cycle.pt2, cycle.pt3, cycle.pt4]
    fig.add_trace(
        go.Scatter(
            x=[p.h_kj for p in pts],
            y=[p.P_mpa for p in pts],
            mode="markers+text",
            marker=dict(color=COLORS["point"], size=11),
            text=[p.name.split(":")[0] for p in pts],
            textposition="top center",
            textfont=dict(size=13, color=COLORS["point"]),
            name="状態点",
            customdata=[
                [p.name, p.T_c, p.s / 1e3,
                 "-" if np.isnan(p.quality) else f"{p.quality:.3f}"]
                for p in pts
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "温度: %{customdata[1]:.1f} °C<br>"
                "圧力: %{y:.3f} MPa<br>"
                "比エンタルピー: %{x:.1f} kJ/kg<br>"
                "比エントロピー: %{customdata[2]:.4f} kJ/(kg·K)<br>"
                "乾き度: %{customdata[3]}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(
            f"p-h線図: {ref}  蒸発{cycle.t_evap}°C / 凝縮{cycle.t_cond}°C  "
            f"冷房COP={cycle.cop_cooling:.2f}  圧縮動力={cycle.compressor_power_kw:.2f} kW"
        ),
        xaxis_title="比エンタルピー h [kJ/kg]",
        yaxis_title="圧力 P [MPa](対数軸)",
        yaxis_type="log",
        legend=LEGEND_TOP,
    )
    fig.update_yaxes(range=[np.log10(p_lo), np.log10(p_hi)])
    return fig


# ---------------------------------------------------------------------------
# 2.5 複数サイクルの重ね描き(設計 vs 実測 の比較などに使う)
# ---------------------------------------------------------------------------
def plot_ph_compare(cycles, labels=None, show_isotherms: bool = False,
                    ax=None, figsize=(9, 6)):
    """複数の冷凍サイクルを同じ p-h 線図に重ねて描く(matplotlib)。

    設計サイクルと実測サイクルの比較(diagnosis モジュール)や、
    改善前後の比較に使います。飽和線は先頭サイクルの冷媒で描くため、
    **同一冷媒のサイクル同士の比較**を想定しています。

    Parameters
    ----------
    cycles : list of RefrigerationCycle
        重ねたいサイクル(2〜4 個程度を想定)。
    labels : list of str, optional
        凡例ラベル。省略時は「サイクル1」「サイクル2」...
    show_isotherms : bool, default False
        等温線を描くか(重ね描き時は消した方が見やすい)。

    Returns
    -------
    matplotlib.axes.Axes
    """
    if labels is None:
        labels = [f"サイクル{i+1}" for i in range(len(cycles))]
    # 1本目は通常描画(飽和線・軸などを作る)
    ax = plot_ph(cycles[0], show_isotherms=show_isotherms, ax=ax, figsize=figsize)
    # 2本目以降は経路のみ重ねる(色は固定順の系列色、線種で区別)
    styles = ["--", "-.", ":"]
    for i, cyc in enumerate(cycles[1:]):
        h_path, p_path = _cycle_path(cyc)
        ax.plot(h_path, p_path, color=COLORS["series"][1 + i % 5], lw=2.0,
                linestyle=styles[i % 3], zorder=3, label=labels[i + 1])
    # 1本目の凡例ラベルを差し替え
    handles, texts = ax.get_legend_handles_labels()
    texts = [labels[0] if t.startswith("サイクル (") else t for t in texts]
    ax.legend(handles, texts, loc="upper left", frameon=False)
    ax.set_title("p-h線図(比較): " + " / ".join(labels))
    return ax


# ---------------------------------------------------------------------------
# 3. COPマップ(感度分析結果のヒートマップ)
# ---------------------------------------------------------------------------
def plot_cop_map(df: pd.DataFrame, refrigerant: str = "", current=None) -> go.Figure:
    """cop_sensitivity() の結果を plotly ヒートマップで描画する。

    Parameters
    ----------
    df : pandas.DataFrame
        :func:`hvactools.cycle.cop_sensitivity` の戻り値
        (行=蒸発温度、列=凝縮温度、値=COP)。
    refrigerant : str
        タイトル表示用の冷媒名。
    current : tuple(float, float), optional
        現在の運転点 (蒸発温度, 凝縮温度)。指定すると×印で重ね描きし、
        「今どこにいて、どちらへ動かすと得か」が一目で分かる。

    Returns
    -------
    plotly.graph_objects.Figure
    """
    fig = go.Figure(
        go.Heatmap(
            x=df.columns.astype(float),
            y=df.index.astype(float),
            z=df.values,
            colorscale="Blues",  # 単一色相・明→暗(大小の表現)
            colorbar=dict(title="冷房COP"),
            hovertemplate=(
                "凝縮温度: %{x:.0f} °C<br>蒸発温度: %{y:.0f} °C<br>"
                "冷房COP: %{z:.2f}<extra></extra>"
            ),
        )
    )
    if current is not None:
        te, tc = current
        fig.add_trace(
            go.Scatter(
                x=[tc], y=[te], mode="markers+text",
                marker=dict(symbol="x", size=14, color=COLORS["point"],
                            line=dict(width=2)),
                text=["現在の運転点"], textposition="top center",
                textfont=dict(color=COLORS["point"]),
                name="現在の運転点", showlegend=False,
                hovertemplate=f"現在: 蒸発{te}°C / 凝縮{tc}°C<extra></extra>",
            )
        )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"冷房COPマップ {refrigerant}(上ほど蒸発温度が高い=省エネ)",
        xaxis_title="凝縮温度 [°C](左へ動かす=凝縮改善)",
        yaxis_title="蒸発温度 [°C](上へ動かす=蒸発改善)",
    )
    return fig
