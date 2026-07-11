"""
ventilation — CO2濃度・換気の計算(空質)
==========================================

室内 CO2 濃度の予測・必要換気量の算定・汚染物質の排出(減衰)時間など、
換気設計と空気質(IAQ)評価の基本計算を行うモジュールです。

計算モデル: 瞬時一様拡散モデル(完全混合)
--------------------------------------------
室内の濃度が常に一様と仮定した質量収支式(単一ゾーン):

    V·dC/dt = Q·C_out + G − Q·C

    V     : 室容積 [m³]
    Q     : 換気量(外気導入量)[m³/h]
    C     : 室内濃度、C_out : 外気濃度
    G     : 室内での発生量 [m³/h](CO2 の場合)

この一階線形微分方程式は解析解を持ち、定常濃度 C_ss = C_out + G/Q に
指数関数的に漸近する:

    C(t) = C_ss + (C_0 − C_ss)·exp(−(Q/V)·t)

Q/V は換気回数(ACH: 回/h)。実際の室では気流の偏り(換気効率)により
局所的にこれより高い濃度が生じ得る点に注意。

主要な定数・目安(1年後の自分へ)
----------------------------------
- 成人 1 人の CO2 発生量: 事務作業で約 0.02 m³/h(座位安静 0.013、
  軽作業 0.03 程度。活動量に応じて変わる)
- 建築物衛生法(ビル管法)の基準: CO2 1000 ppm 以下
- 外気 CO2 濃度: 約 420 ppm(2020年代の地球平均。都市部はやや高い)
- 有名な換算: 1 人あたり約 30 m³/h の換気 ⇔ 定常 1000 ppm
  (0.02 / (1000−420)×10⁻⁶ ≈ 34 m³/h。この式で導出できる)

使い方
------
>>> from hvactools import ventilation as vent
>>> vent.required_ventilation_m3h(occupants=10)          # 必要換気量
>>> vent.steady_state_ppm(vent_m3h=300, occupants=10)    # 定常濃度
>>> df = vent.co2_timeseries(volume_m3=180, vent_m3h=300,
...                          occupants_series=[10]*36)   # 10分刻み×6時間
>>> vent.plot_co2_timeseries(df)                         # plotly 時系列
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import Verdict
from .validation import require_positive

#: 成人1人あたりの CO2 発生量 [m³/h](事務作業の目安)
CO2_GEN_OFFICE = 0.020

#: 外気 CO2 濃度のデフォルト [ppm]
OUTDOOR_PPM = 420.0

#: 建築物衛生法の CO2 基準値 [ppm]
LIMIT_PPM = 1000.0


# ---------------------------------------------------------------------------
# 1. 定常計算(手計算の代わりになる基本式)
# ---------------------------------------------------------------------------
def steady_state_ppm(vent_m3h: float, occupants: float,
                     gen_per_person: float = CO2_GEN_OFFICE,
                     outdoor_ppm: float = OUTDOOR_PPM) -> float:
    """換気量と在室人数から定常 CO2 濃度 [ppm] を計算する。

    C_ss = C_out + G/Q(発生量と換気量の釣り合い)
    """
    require_positive(vent_m3h, "換気量 vent_m3h", "m³/h")
    return outdoor_ppm + occupants * gen_per_person / vent_m3h * 1e6


def required_ventilation_m3h(occupants: float, target_ppm: float = LIMIT_PPM,
                             gen_per_person: float = CO2_GEN_OFFICE,
                             outdoor_ppm: float = OUTDOOR_PPM) -> float:
    """目標濃度以下に保つための必要換気量 [m³/h] を計算する。

    Q = G / (C_target − C_out)

    デフォルト条件(発生 0.02 m³/h/人・外気 420 ppm・目標 1000 ppm)では
    1 人あたり約 34 m³/h となり、慣用値「30 m³/h/人」とほぼ一致する。
    """
    if target_ppm <= outdoor_ppm:
        raise ValueError("目標濃度は外気濃度より高く設定してください。")
    return occupants * gen_per_person / ((target_ppm - outdoor_ppm) * 1e-6)


def judge_co2(c_ss_ppm: float, limit_ppm: float = LIMIT_PPM) -> Verdict:
    """CO2 濃度を建築物衛生法の基準値で合否判定する(判定層)。

    Parameters
    ----------
    c_ss_ppm : float
        評価する CO2 濃度 [ppm](:func:`steady_state_ppm` の結果など)。
    limit_ppm : float, default LIMIT_PPM
        基準値 [ppm](既定は建築物衛生法の 1000 ppm)。

    Returns
    -------
    Verdict
    """
    ok = c_ss_ppm <= limit_ppm
    comp = "≤" if ok else ">"
    return Verdict(
        ok, "基準内" if ok else "基準超過",
        reasons=(f"CO2 {c_ss_ppm:.0f} ppm {comp} 基準 {limit_ppm:.0f} ppm",),
        basis="建築物衛生法(CO2 1000 ppm)")


# ---------------------------------------------------------------------------
# 2. 非定常計算(時系列シミュレーション)
# ---------------------------------------------------------------------------
def co2_timeseries(
    volume_m3: float,
    vent_m3h,
    occupants_series,
    dt_min: float = 10.0,
    initial_ppm: float = OUTDOOR_PPM,
    gen_per_person: float = CO2_GEN_OFFICE,
    outdoor_ppm: float = OUTDOOR_PPM,
) -> pd.DataFrame:
    """在室人数(と換気量)のスケジュールから CO2 濃度の時間変化を計算する。

    各時間ステップ内は条件一定とみなし、解析解で厳密に進める
    (刻み幅による誤差が出ない)。

    Parameters
    ----------
    volume_m3 : float
        室容積 [m³](床面積 × 天井高)。
    vent_m3h : float or array-like
        換気量 [m³/h]。一定値、または occupants_series と同じ長さの列
        (デマンド換気のシミュレーションに使う)。
    occupants_series : array-like
        各時間ステップの在室人数の列。例: ``[10]*36`` は 10 人が
        36 ステップ(dt_min=10 なら 6 時間)在室。
    dt_min : float
        時間刻み [分]。
    initial_ppm : float
        初期濃度 [ppm]。
    gen_per_person, outdoor_ppm
        1 人あたり発生量 [m³/h]・外気濃度 [ppm]。

    Returns
    -------
    pandas.DataFrame
        列: 時刻 [h], 在室人数, 換気量 [m³/h], CO2濃度 [ppm]。
    """
    occ = np.asarray(occupants_series, dtype=float)
    n = len(occ)
    q = np.broadcast_to(np.asarray(vent_m3h, dtype=float), (n,)).copy()
    if (q <= 0).any():
        raise ValueError("換気量は正の値を指定してください(0 は不可)。")

    dt_h = dt_min / 60.0
    c = float(initial_ppm)
    rows = []
    for i in range(n):
        c_ss = outdoor_ppm + occ[i] * gen_per_person / q[i] * 1e6
        ach = q[i] / volume_m3
        c = c_ss + (c - c_ss) * np.exp(-ach * dt_h)  # ステップ内の解析解
        rows.append((round((i + 1) * dt_h, 3), occ[i], q[i], round(c, 1)))
    return pd.DataFrame(rows, columns=["時刻 [h]", "在室人数", "換気量 [m³/h]", "CO2濃度 [ppm]"])


def decay_curve(ach_list=(1, 2, 4, 6, 10), duration_min: float = 120.0,
                dt_min: float = 1.0) -> pd.DataFrame:
    """換気回数(ACH)別の汚染物質減衰曲線を計算する。

    発生が止まった後の残留汚染物質(エアロゾル・臭気・CO2 など)の
    相対濃度 C/C0 = exp(−ACH·t)。会議後の入替時間の目安などに使う。

    Returns
    -------
    pandas.DataFrame
        行: 経過時間 [min]、列: 各 ACH の相対濃度 [-](初期値 1.0)。
    """
    t = np.arange(0, duration_min + dt_min, dt_min)
    data = {f"ACH={a}": np.exp(-a * t / 60.0) for a in ach_list}
    df = pd.DataFrame(data, index=t)
    df.index.name = "経過時間 [min]"
    return df


def clearance_time_table(ach_list=(1, 2, 3, 4, 6, 8, 10, 12)) -> pd.DataFrame:
    """汚染物質の 90% / 99% / 99.9% 除去に要する時間の一覧表を返す。

    完全混合仮定での理論値 t = ln(1/(1−除去率)) / ACH。
    CDC の感染対策ガイダンスにも同じ表があり、
    「ACH 6 なら 99% 除去に約 46 分」のように読む。
    """
    rows = []
    for a in ach_list:
        rows.append({
            "換気回数 ACH [回/h]": a,
            "90%除去 [min]": round(np.log(10) / a * 60, 0),
            "99%除去 [min]": round(np.log(100) / a * 60, 0),
            "99.9%除去 [min]": round(np.log(1000) / a * 60, 0),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. 可視化
# ---------------------------------------------------------------------------
def plot_co2_timeseries(df: pd.DataFrame, limit_ppm: float = LIMIT_PPM) -> go.Figure:
    """co2_timeseries() の結果を plotly で描く(基準線・在室人数つき)。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["CO2濃度 [ppm]"], mode="lines",
        line=dict(color=COLORS["cycle"], width=2.5), name="CO2濃度",
        hovertemplate="%{x:.2f} h<br>%{y:.0f} ppm<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["在室人数"], mode="lines",
        line=dict(color=COLORS["saturation"], width=1.5, dash="dot"),
        name="在室人数", yaxis="y2",
        hovertemplate="%{x:.2f} h<br>%{y:.0f} 人<extra></extra>",
    ))
    fig.add_hline(y=limit_ppm, line_color=COLORS["point"], line_width=1.5,
                  line_dash="dash",
                  annotation_text=f"基準 {limit_ppm:.0f} ppm(建築物衛生法)",
                  annotation_font_color=COLORS["point"])
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="室内CO2濃度の時間変化",
        xaxis_title="経過時間 [h]",
        yaxis=dict(title="CO2濃度 [ppm]"),
        yaxis2=dict(title="在室人数", overlaying="y", side="right",
                    showgrid=False, rangemode="tozero"),
        legend=LEGEND_TOP,
    )
    return fig


def plot_decay_curves(df: pd.DataFrame | None = None) -> go.Figure:
    """decay_curve() の結果を plotly で描く(90%/99% 除去の補助線つき)。"""
    if df is None:
        df = decay_curve()
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], mode="lines", name=col,
            line=dict(color=COLORS["series"][i % len(COLORS["series"])], width=2),
            hovertemplate="%{x:.0f} min<br>残留 %{y:.1%}<extra></extra>",
        ))
    for frac, label in ((0.10, "90%除去"), (0.01, "99%除去")):
        fig.add_hline(y=frac, line_color=COLORS["saturation"], line_width=1,
                      line_dash="dash", annotation_text=label,
                      annotation_font_color=COLORS["saturation"])
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="汚染物質の減衰曲線(発生停止後・完全混合仮定)",
        xaxis_title="経過時間 [min]",
        yaxis=dict(title="相対濃度 C/C₀ [-]", type="log",
                   range=[-3, 0.05]),
        legend=LEGEND_TOP,
    )
    return fig


# ---------------------------------------------------------------------------
# 4. 空気感染リスク(Wells-Riley モデル)
# ---------------------------------------------------------------------------
# 感染者が出す「キューム(quantum)」= 1 個吸うと確率 (1−1/e)=63% で感染する
# 仮想的な感染性飛沫核の単位。疾患・活動で大きく変わる(下記は目安)。
QUANTA_RATE = {
    "安静・呼吸": 2.0,      # インフル/一般の目安
    "会話": 10.0,
    "軽い運動・大声": 25.0,
    "歌唱・激しい運動": 60.0,
}


def wells_riley_risk(ventilation_m3h: float, occupants: int,
                     duration_h: float, infectors: int = 1,
                     quanta_per_h: float = 10.0,
                     breathing_m3h: float = 0.5,
                     mask_efficiency: float = 0.0) -> dict:
    """Wells-Riley モデルで空気感染確率を計算する。

    P = 1 − exp( − I·q·p·(1−m)²·t / Q )

    I: 感染者数, q: キューム発生率 [quanta/h], p: 呼吸量 [m³/h],
    m: マスク効率(吸気・呼気の両方に効くので (1−m)²), t: 滞在時間 [h],
    Q: 清浄空気量 [m³/h](外気換気+ろ過等の等価換気量)。

    Parameters
    ----------
    ventilation_m3h : float
        清浄空気量 Q [m³/h](外気換気量。空気清浄機を足すなら等価換気量)。
    occupants : int
        在室人数(感受性者数の算定に使用)。
    duration_h : float
        滞在時間 [h]。
    infectors : int
        室内の感染者数。
    quanta_per_h : float
        1 感染者あたりのキューム発生率 [quanta/h](QUANTA_RATE 参照)。
    breathing_m3h : float
        1 人あたりの呼吸量 [m³/h](安静 0.5、軽作業 0.7〜1.0 目安)。
    mask_efficiency : float
        マスクの効率 [-](0〜1。吸気・呼気の両方に効くと仮定)。

    Returns
    -------
    dict : 感染確率・期待新規感染者数など。
    """
    require_positive(ventilation_m3h, "換気量 ventilation_m3h", "m³/h")
    require_positive(occupants, "在室人数 occupants", "人")
    m = mask_efficiency
    exponent = (infectors * quanta_per_h * breathing_m3h * (1 - m) ** 2
                * duration_h / ventilation_m3h)
    p_infect = 1 - np.exp(-exponent)
    susceptible = max(0, occupants - infectors)
    return {
        "感染確率 [%]": round(p_infect * 100, 2),
        "期待新規感染者数 [人]": round(p_infect * susceptible, 2),
        "感受性者数 [人]": susceptible,
        "換気量 [m³/h]": ventilation_m3h,
        "1人あたり換気 [m³/h/人]": round(ventilation_m3h / occupants, 1),
    }


def required_ventilation_for_risk(target_risk: float, occupants: int,
                                  duration_h: float, infectors: int = 1,
                                  quanta_per_h: float = 10.0,
                                  breathing_m3h: float = 0.5,
                                  mask_efficiency: float = 0.0) -> float:
    """目標感染確率以下にするための必要清浄空気量 [m³/h] を逆算する。

    Q = I·q·p·(1−m)²·t / (−ln(1−P_target))
    """
    if not (0 < target_risk < 1):
        raise ValueError("target_risk は 0〜1(例 0.01)で指定してください。")
    m = mask_efficiency
    numer = (infectors * quanta_per_h * breathing_m3h * (1 - m) ** 2
             * duration_h)
    return numer / (-np.log(1 - target_risk))


def wells_riley_table(ventilation_list, occupants: int, duration_h: float,
                      **kwargs) -> pd.DataFrame:
    """換気量を振って感染確率を一覧する(換気強化の効果を見る)。"""
    rows = []
    for q in ventilation_list:
        r = wells_riley_risk(q, occupants, duration_h, **kwargs)
        rows.append({
            "換気量 [m³/h]": q,
            "換気回数の目安(30m³/人比)": round(q / occupants / 30, 2),
            "感染確率 [%]": r["感染確率 [%]"],
            "期待新規感染者 [人]": r["期待新規感染者数 [人]"],
        })
    return pd.DataFrame(rows)


def plot_wells_riley(ventilation_list, occupants: int, duration_h: float,
                     **kwargs) -> go.Figure:
    """換気量に対する感染確率のカーブを描く。"""
    df = wells_riley_table(ventilation_list, occupants, duration_h, **kwargs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["換気量 [m³/h]"], y=df["感染確率 [%]"], mode="lines+markers",
        line=dict(color=COLORS["point"], width=2.5), name="感染確率"))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"空気感染リスク vs 換気量(Wells-Riley, {occupants}人・{duration_h}h)",
        xaxis_title="清浄空気量 [m³/h]", yaxis_title="感染確率 [%]",
        showlegend=False)
    return fig
