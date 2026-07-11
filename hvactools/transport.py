"""
transport — ファン・ポンプの搬送動力と流量制御方式の比較
==========================================================

ファン(ポンプ)の性能曲線と系の抵抗曲線から運転点を求め、
流量を絞るときの **回転数制御(インバータ)vs ダンパ・バルブ絞り** の
消費電力差を定量化するモジュールです。

モデル(1年後の自分へ)
------------------------
- 系の抵抗曲線: Δp = Δp0·(Q/Q0)²(乱流域の二乗則)
- ファン性能曲線: Δp = Δp0·(a − b·(Q/Q0)²)
  既定 a=1.3, b=0.3(設計点でΔp0、締切で1.3Δp0 の典型形状)。
  実機のカタログ点があれば fit_fan_curve() で係数を合わせる。
- 相似則(回転数 N 倍): Q∝N, Δp∝N², 軸動力∝N³
- 軸動力: W = Q·Δp/η。効率 η は簡易のため一定とする
  (回転数制御では相似運転なので妥当。ダンパ絞りでは実際には
   効率も低下するため、ダンパ側の不利は本計算より更に大きい)。
- インバータ損失: 総合効率 η_vfd(既定 0.95)で軸動力を割る。

制御方式の物理的な違い
----------------------
- ダンパ/バルブ絞り: 系の抵抗を増やして流量を落とす。運転点は
  **ファン曲線に沿って左へ**移動 → 圧力が上がり動力はあまり減らない。
- 回転数制御: ファン曲線ごと下げる。運転点は**系の抵抗曲線に沿って**
  移動 → W ∝ Q³ で大きく減る(50%流量なら理論1/8)。

使い方
------
>>> from hvactools import transport as tr
>>> cmp = tr.damper_vs_vfd(q0_m3h=10000, dp0_pa=800, eta=0.6)
>>> cmp                      # 流量比ごとの動力比較表
>>> tr.plot_damper_vs_vfd(q0_m3h=10000, dp0_pa=800, eta=0.6)   # 曲線図
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .validation import require_positive, require_range

#: ファン曲線 Δp = Δp0·(A − B·(Q/Q0)²) の既定係数(典型形状)
FAN_A, FAN_B = 1.3, 0.3


def shaft_power_kw(q_m3h: float, dp_pa: float, eta: float = 0.6) -> float:
    """軸動力 [kW] = 流量 × 圧力 / 効率。"""
    require_positive(eta, "効率 eta")
    require_range(eta, "効率 eta", 0.0, 1.0)
    return q_m3h / 3600.0 * dp_pa / eta / 1000.0


def fan_pressure(q_m3h, q0_m3h, dp0_pa, speed_ratio=1.0, a=FAN_A, b=FAN_B):
    """回転数比 speed_ratio でのファン静圧 [Pa](相似則でスケール)。

    Δp(Q, N) = N²·Δp0·(a − b·(Q/(N·Q0))²)
    """
    require_positive(q0_m3h, "定格風量 q0_m3h", "m³/h")
    qn = np.asarray(q_m3h, float) / (speed_ratio * q0_m3h)
    return speed_ratio**2 * dp0_pa * (a - b * qn**2)


def system_pressure(q_m3h, q0_m3h, dp0_pa, dp_static_pa=0.0):
    """系の抵抗曲線 [Pa]。Δp = Δp_static + (Δp0−Δp_static)·(Q/Q0)²。

    dp_static_pa は流量によらない固定圧(高置水槽への揚程など)。
    ダクト系・密閉配管系では通常 0。
    """
    require_positive(q0_m3h, "定格風量 q0_m3h", "m³/h")
    q = np.asarray(q_m3h, float)
    return dp_static_pa + (dp0_pa - dp_static_pa) * (q / q0_m3h) ** 2


def solve_speed_ratio(q_m3h: float, q0_m3h: float, dp0_pa: float,
                      dp_target_pa: float) -> float:
    """ファン曲線が運転点 (q_m3h, dp_target_pa) を通る回転数比を二分法で解く。

    回転数制御時の必要回転数の算出に使う(damper_vs_vfd と
    plot_damper_vs_vfd の共通処理)。
    """
    lo, hi = 0.05, 1.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if fan_pressure(q_m3h, q0_m3h, dp0_pa, mid) < dp_target_pa:
            lo = mid
        else:
            hi = mid
    return hi


def fit_fan_curve(points) -> tuple:
    """カタログの (流量 [m³/h], 静圧 [Pa]) 点列からファン曲線係数を求める。

    Δp = c0 − c2·Q² の最小二乗フィット。戻り値 (c0, c2) は
    fan_pressure の (a·Δp0, b·Δp0/Q0²) に相当する生係数。
    3点以上を推奨(2点なら厳密に通る)。
    """
    pts = np.asarray(points, float)
    if len(pts) < 2:
        raise ValueError("2点以上のカタログ点を指定してください。")
    A = np.column_stack([np.ones(len(pts)), -pts[:, 0] ** 2])
    c, *_ = np.linalg.lstsq(A, pts[:, 1], rcond=None)
    return float(c[0]), float(c[1])


def damper_vs_vfd(q0_m3h: float, dp0_pa: float, eta: float = 0.6,
                  eta_vfd: float = 0.95, dp_static_pa: float = 0.0,
                  flow_fractions=np.arange(0.4, 1.01, 0.1)) -> pd.DataFrame:
    """流量を絞ったときの消費電力を、ダンパ絞りと回転数制御で比較する。

    Parameters
    ----------
    q0_m3h, dp0_pa : float
        設計点の流量 [m³/h] と圧力 [Pa](ファン曲線と抵抗曲線の交点)。
    eta : float
        ファン(ポンプ)効率 [-](一定と仮定)。
    eta_vfd : float
        インバータ・モータの総合効率 [-](回転数制御側にのみ適用)。
    dp_static_pa : float
        固定圧 [Pa](開放系の揚程など。回転数制御の削減効果を減らす)。
    flow_fractions : array-like
        評価する流量比の列。

    Returns
    -------
    pandas.DataFrame
        流量比ごとの ダンパ絞り/回転数制御 の軸動力・消費電力・削減率。
    """
    rows = []
    for fr in flow_fractions:
        q = fr * q0_m3h
        # ダンパ絞り: 運転点はファン曲線上(圧力はファン曲線の値に上がる)
        dp_damper = fan_pressure(q, q0_m3h, dp0_pa)
        w_damper = shaft_power_kw(q, dp_damper, eta)
        # 回転数制御: 運転点は系の抵抗曲線上。必要回転数比を解く
        dp_sys = system_pressure(q, q0_m3h, dp0_pa, dp_static_pa)
        n_ratio = solve_speed_ratio(q, q0_m3h, dp0_pa, float(dp_sys))
        w_vfd = shaft_power_kw(q, dp_sys, eta) / eta_vfd
        rows.append({
            "流量比 [-]": round(fr, 2),
            "ダンパ絞り: 圧力 [Pa]": round(float(dp_damper), 0),
            "ダンパ絞り: 動力 [kW]": round(w_damper, 2),
            "回転数制御: 回転数比 [-]": round(n_ratio, 3),
            "回転数制御: 動力 [kW]": round(w_vfd, 2),
            "削減率 [%]": round((1 - w_vfd / w_damper) * 100, 1),
        })
    return pd.DataFrame(rows)


def plot_damper_vs_vfd(q0_m3h: float, dp0_pa: float, eta: float = 0.6,
                       eta_vfd: float = 0.95, dp_static_pa: float = 0.0,
                       target_fraction: float = 0.6) -> go.Figure:
    """性能曲線図(上)と動力比較(下)を描く。

    上段: ファン曲線(定格・減速)、系の抵抗曲線、ダンパ絞り後の抵抗曲線と
    各運転点。下段: 流量比に対する両方式の消費電力。
    """
    from plotly.subplots import make_subplots

    q = np.linspace(0.2, 1.15, 80) * q0_m3h
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.12,
                        subplot_titles=("性能曲線と運転点", "消費電力の比較"))

    # --- 上段: 曲線群 ---
    fig.add_trace(go.Scatter(
        x=q, y=fan_pressure(q, q0_m3h, dp0_pa), mode="lines",
        name="ファン曲線(定格回転数)", line=dict(color=COLORS["cycle"], width=2),
        hovertemplate="%{x:,.0f} m³/h, %{y:.0f} Pa<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=q, y=system_pressure(q, q0_m3h, dp0_pa, dp_static_pa), mode="lines",
        name="系の抵抗曲線", line=dict(color=COLORS["saturation"], width=2),
        hovertemplate="%{x:,.0f} m³/h, %{y:.0f} Pa<extra></extra>"), row=1, col=1)

    qt = target_fraction * q0_m3h
    # ダンパ絞り: ファン曲線上の点 + 絞り後の抵抗曲線(点線)
    dp_dmp = float(fan_pressure(qt, q0_m3h, dp0_pa))
    fig.add_trace(go.Scatter(
        x=q, y=dp_dmp * (q / qt) ** 2, mode="lines", name="絞り後の抵抗曲線",
        line=dict(color=COLORS["saturation"], width=1.5, dash="dot"),
        hoverinfo="skip"), row=1, col=1)
    # 回転数制御: 減速したファン曲線
    dp_sys_t = float(system_pressure(qt, q0_m3h, dp0_pa, dp_static_pa))
    n_ratio = solve_speed_ratio(qt, q0_m3h, dp0_pa, dp_sys_t)
    fig.add_trace(go.Scatter(
        x=q, y=fan_pressure(q, q0_m3h, dp0_pa, n_ratio), mode="lines",
        name=f"ファン曲線(回転数 {n_ratio:.0%})",
        line=dict(color=COLORS["cycle"], width=1.5, dash="dash"),
        hoverinfo="skip"), row=1, col=1)
    # 運転点マーカー
    fig.add_trace(go.Scatter(
        x=[q0_m3h, qt, qt], y=[dp0_pa, dp_dmp, dp_sys_t],
        mode="markers+text", text=["設計点", "ダンパ絞り", "回転数制御"],
        textposition="top center", name="運転点",
        marker=dict(color=COLORS["point"], size=10),
        hovertemplate="%{text}: %{x:,.0f} m³/h, %{y:.0f} Pa<extra></extra>"),
        row=1, col=1)

    # --- 下段: 動力比較 ---
    cmp = damper_vs_vfd(q0_m3h, dp0_pa, eta, eta_vfd, dp_static_pa,
                        flow_fractions=np.arange(0.4, 1.01, 0.05))
    fig.add_trace(go.Scatter(
        x=cmp["流量比 [-]"], y=cmp["ダンパ絞り: 動力 [kW]"], mode="lines+markers",
        name="ダンパ絞り", line=dict(color=COLORS["point"], width=2),
        hovertemplate="流量比 %{x:.2f}: %{y:.2f} kW<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=cmp["流量比 [-]"], y=cmp["回転数制御: 動力 [kW]"], mode="lines+markers",
        name="回転数制御", line=dict(color=COLORS["cycle"], width=2),
        hovertemplate="流量比 %{x:.2f}: %{y:.2f} kW<extra></extra>"), row=2, col=1)

    w60 = cmp[np.isclose(cmp["流量比 [-]"], round(target_fraction, 2))]
    title_extra = ""
    if len(w60):
        title_extra = (f"  流量{target_fraction:.0%}時: "
                       f"{w60['ダンパ絞り: 動力 [kW]'].iloc[0]:.1f} kW → "
                       f"{w60['回転数制御: 動力 [kW]'].iloc[0]:.1f} kW")
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="流量制御方式の比較: ダンパ絞り vs 回転数制御(インバータ)" + title_extra,
        height=750,
        legend=LEGEND_TOP,
    )
    fig.update_xaxes(title_text="流量 [m³/h]", row=1, col=1)
    fig.update_yaxes(title_text="静圧 [Pa]", row=1, col=1)
    fig.update_xaxes(title_text="流量比 [-]", row=2, col=1)
    fig.update_yaxes(title_text="消費電力 [kW]", row=2, col=1)
    return fig
