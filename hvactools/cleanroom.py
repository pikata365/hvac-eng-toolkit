"""
cleanroom — クリーンルームの清浄度(ISO 14644)概算
======================================================

換気回数・フィルタ効率・室内発塵から、定常の室内粒子濃度を求めて
ISO 14644-1 の清浄度クラスに当てはめるモジュールです。
:mod:`hvactools.filtration` の粒子バランスの考え方を、クリーンルームの
高換気回数・高効率フィルタ(HEPA/ULPA)の条件に展開したものです。

清浄度クラス(1年後の自分へ)
------------------------------
ISO 14644-1 クラス N は、粒径 D [µm] 以上の 1m³ あたり許容粒子数を

    C = 10^N · (0.1/D)^2.08

で与える(D=0.1µm を基準に、大きい粒径ほど許容数が減る)。
クラス5 ≒ 旧 Class 100(0.5µm で 3520 個/m³)。半導体・製薬で常用。

定常濃度モデル(単一ゾーン・完全混合):
    発塵 G [個/h] + 給気持込 = 排気による除去(給気風量 Q=ACH·V)の釣り合い。
        C_ss = G/(V·ACH) + C_supply·(1−η_filter)
    右辺第1項が室内発塵ぶん、第2項がフィルタを通り抜けた給気粒子ぶん。
    高効率フィルタ(η≈1)で給気が清浄なら第2項はほぼ0になる。

換気回数の目安: クラス7で 15〜25、クラス5で 240〜480 回/h(乱流方式)。
クラス5以上は一方向流(層流)方式で、この完全混合モデルの前提を外れます。

使い方
------
>>> from hvactools import cleanroom as cr
>>> cr.iso_class_limit(iso_class=5, particle_um=0.5)   # 許容濃度
>>> res = cr.predict_concentration(volume_m3=100, ach=30,
...          generation_per_h=1e9, filter_eff=0.9997, particle_um=0.5)
>>> cr.required_ach(...)

制約
----
乱流(非一方向流)方式の概算です。一方向流のクラス5以上は気流の均一性が
支配的で、CFD・実測の領域になります。
"""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT
from .validation import require_positive


def iso_class_limit(iso_class: float, particle_um: float = 0.5) -> float:
    """ISO 14644-1 クラス N の粒径別 許容粒子濃度 [個/m³] を返す。

    C = 10^N · (0.1/D)^2.08
    """
    return 10 ** iso_class * (0.1 / particle_um) ** 2.08


def classify(concentration_per_m3: float, particle_um: float = 0.5) -> float:
    """粒子濃度 [個/m³] から ISO クラス(相当値)を逆算する。

    N = log10(C) − 2.08·log10(0.1/D)

    濃度0(粒子なし)は「どのクラスより清浄」を意味するため、実在の
    クラス1と混同しないよう -inf を返す(番兵 1.0 は使わない)。
    """
    if concentration_per_m3 <= 0:
        return float("-inf")   # 粒子ゼロ=クラス下限より清浄(注記扱い)
    return (math.log10(concentration_per_m3)
            - 2.08 * math.log10(0.1 / particle_um))


def predict_concentration(volume_m3: float, ach: float,
                          generation_per_h: float, filter_eff: float = 0.9997,
                          particle_um: float = 0.5,
                          supply_particle_per_m3: float = 0.0) -> dict:
    """定常の室内粒子濃度と ISO クラスを予測する。

    Parameters
    ----------
    volume_m3 : float
        室容積 [m³]。
    ach : float
        換気回数 [回/h]。
    generation_per_h : float
        室内発塵量 [個/h](作業者・装置。粒径以上の個数)。
    filter_eff : float
        給気フィルタの捕集効率 [-](HEPA 0.9997、ULPA 0.999995)。
    particle_um : float
        評価粒径 [µm]。
    supply_particle_per_m3 : float
        フィルタ**前**の給気粒子濃度 [個/m³](通常は循環+外気の粒子)。

    Returns
    -------
    dict : 定常濃度・ISO クラス相当・クラス判定など。
    """
    require_positive(volume_m3, "室容積 volume_m3", "m³")
    require_positive(ach, "換気回数 ach", "回/h")
    q_m3h = ach * volume_m3                     # 給気風量 [m³/h]
    penetration = 1 - filter_eff
    # 質量収支(定常): 発塵 + 給気持込 = 除去
    #   G + Q·C_supply·(1−η) = Q·C   (室からの排気で C を運び出す)
    c_ss = (generation_per_h + q_m3h * supply_particle_per_m3 * penetration) / q_m3h
    iso = classify(c_ss, particle_um)
    finite = math.isfinite(iso)
    return {
        "定常濃度 [個/m³]": round(c_ss, 1),
        "ISOクラス相当": round(iso, 2) if finite else "クラス下限未満(粒子ほぼ0)",
        "達成クラス(整数)": int(math.ceil(iso)) if finite else None,
        "給気風量 [m³/h]": round(q_m3h, 0),
        "評価粒径 [µm]": particle_um,
    }


def required_ach(volume_m3: float, generation_per_h: float,
                 target_class: float, particle_um: float = 0.5) -> float:
    """目標クラスを満たす最小換気回数 [回/h] を求める。

    目標濃度 C_target = クラス許容濃度。高効率フィルタ+清浄な給気を前提に
    給気持込(C_supply·(1−η))を無視すると
        C_target = G / (ACH·V)  →  ACH = G / (C_target·V)
    となり、フィルタ効率 filter_eff は式に現れないため引数から除いている
    (給気粒子を考慮する場合は predict_concentration の supply_particle_per_m3
    と filter_eff を使うこと)。
    """
    require_positive(volume_m3, "室容積 volume_m3", "m³")
    c_target = iso_class_limit(target_class, particle_um)
    return generation_per_h / (c_target * volume_m3)


def ach_sweep(volume_m3: float, generation_per_h: float,
              ach_list=(10, 20, 30, 50, 80, 120, 200),
              filter_eff: float = 0.9997, particle_um: float = 0.5
              ) -> pd.DataFrame:
    """換気回数を振って達成濃度・クラスを一覧する。"""
    rows = []
    for a in ach_list:
        r = predict_concentration(volume_m3, a, generation_per_h,
                                  filter_eff, particle_um)
        rows.append({
            "換気回数 [回/h]": a,
            "給気風量 [m³/h]": r["給気風量 [m³/h]"],
            "定常濃度 [個/m³]": r["定常濃度 [個/m³]"],
            "ISOクラス相当": r["ISOクラス相当"],
        })
    return pd.DataFrame(rows)


def plot_ach_sweep(volume_m3: float, generation_per_h: float,
                   target_class: float | None = None, **kwargs) -> go.Figure:
    """換気回数に対する ISO クラスのカーブを描く(目標クラス線つき)。"""
    df = ach_sweep(volume_m3, generation_per_h, **kwargs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["換気回数 [回/h]"], y=df["ISOクラス相当"], mode="lines+markers",
        line=dict(color=COLORS["cycle"], width=2.5), name="達成クラス"))
    if target_class is not None:
        fig.add_hline(y=target_class, line_color=COLORS["point"],
                      line_dash="dash",
                      annotation_text=f"目標 クラス{target_class}",
                      annotation_font_color=COLORS["point"])
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="換気回数と清浄度クラス(ISO 14644, 乱流方式の概算)",
        xaxis_title="換気回数 [回/h]",
        yaxis=dict(title="ISOクラス相当(小さいほど清浄)", autorange="reversed"),
        showlegend=False)
    return fig
