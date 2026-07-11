"""
filtration — フィルタと室内粉じん(PM2.5)濃度の計算
======================================================

ventilation.py(CO2)と同じ完全混合の質量収支モデルを粒子状物質に
拡張したモジュールです。フィルタ捕集・沈着があるぶん CO2 より項が
増えます。

計算モデル(単一ゾーン・完全混合)
----------------------------------
    V·dC/dt = Q_oa·(1−η_oa)·C_out + G − (Q_oa + Q_rec·η_rec + k_dep·V)·C

    C      : 室内濃度 [µg/m³]、C_out: 外気濃度 [µg/m³]
    Q_oa   : 外気導入量 [m³/h](外気フィルタ効率 η_oa)
    Q_rec  : 循環風量 [m³/h](循環フィルタ効率 η_rec。空気清浄機も同じ扱い)
    G      : 室内発生量 [µg/h](調理・喫煙・粉じん作業など)
    k_dep  : 沈着率 [1/h](PM2.5 で 0.1〜0.3 程度。床・壁への自然沈着)

定常濃度: C_ss = (Q_oa·(1−η_oa)·C_out + G) / (Q_oa + Q_rec·η_rec + k_dep·V)

フィルタ効率の目安(PM2.5 に対する概算値)
--------------------------------------------
ISO 16890 の等級は「ePM2.5 ○%」のように捕集率そのものを表す。
下の FILTER_PRESETS は代表値の目安であり、実際はメーカーの
粒径別捕集率を使うこと(粒径分布によって実効値は変わる)。

CO2 とのジレンマ
----------------
換気(外気)を増やすと CO2 は下がるが、外気 PM2.5 は入ってくる。
この綱引きの定量化がこのモジュールの主な使い所
(ventilation.py と同じ条件で並べて評価する)。

使い方
------
>>> from hvactools import filtration as flt
>>> flt.steady_state_pm(volume_m3=135, oa_m3h=300, c_out=35,
...                     eta_oa=flt.FILTER_PRESETS["ePM2.5 65%"],
...                     rec_m3h=600, eta_rec=flt.FILTER_PRESETS["ePM1 80%"])
>>> flt.filter_comparison(volume_m3=135, oa_m3h=300, c_out=35)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .validation import require_nonnegative

#: フィルタ等級ごとの PM2.5 捕集率の目安 [-](概算。実務はメーカー値で)
FILTER_PRESETS = {
    "粗じん(プレ)": 0.05,
    "ePM10 50%": 0.30,
    "ePM2.5 65%": 0.65,
    "ePM1 80%": 0.85,
    "HEPA": 0.9997,
}

#: PM2.5 の沈着率の目安 [1/h]
K_DEP_PM25 = 0.2

#: 環境基準(日本、日平均)[µg/m³]
PM25_STANDARD_DAILY = 35.0


def steady_state_pm(volume_m3: float, oa_m3h: float, c_out: float,
                    eta_oa: float = 0.0, rec_m3h: float = 0.0,
                    eta_rec: float = 0.0, gen_ug_h: float = 0.0,
                    k_dep: float = K_DEP_PM25) -> float:
    """室内 PM2.5 の定常濃度 [µg/m³] を計算する。

    Parameters
    ----------
    volume_m3 : float
        室容積 [m³]。
    oa_m3h : float
        外気導入量 [m³/h]。
    c_out : float
        外気 PM2.5 濃度 [µg/m³]。
    eta_oa : float
        外気側フィルタの PM2.5 捕集率 [-]。
    rec_m3h, eta_rec : float
        循環風量 [m³/h] とそのフィルタ捕集率(空気清浄機の
        CADR [m³/h] は rec_m3h·eta_rec に相当)。
    gen_ug_h : float
        室内発生量 [µg/h]。
    k_dep : float
        沈着率 [1/h]。
    """
    require_nonnegative(oa_m3h, "外気導入量 oa_m3h", "m³/h")
    require_nonnegative(rec_m3h, "循環風量 rec_m3h", "m³/h")
    sink = oa_m3h + rec_m3h * eta_rec + k_dep * volume_m3
    if sink <= 0:
        raise ValueError("除去項がゼロです(外気・循環・沈着のいずれかが必要)。")
    return (oa_m3h * (1 - eta_oa) * c_out + gen_ug_h) / sink


def io_ratio(oa_m3h: float, volume_m3: float, eta_oa: float = 0.0,
             rec_m3h: float = 0.0, eta_rec: float = 0.0,
             k_dep: float = K_DEP_PM25) -> float:
    """I/O比(室内/外気濃度比)[-]。室内発生ゼロのときの遮断性能の指標。"""
    return steady_state_pm(volume_m3, oa_m3h, 1.0, eta_oa, rec_m3h,
                           eta_rec, 0.0, k_dep)


def pm_timeseries(volume_m3: float, oa_m3h, c_out, eta_oa: float = 0.0,
                  rec_m3h=0.0, eta_rec: float = 0.0, gen_ug_h=0.0,
                  n_steps: int = 72, dt_min: float = 10.0,
                  initial: float | None = None,
                  k_dep: float = K_DEP_PM25) -> pd.DataFrame:
    """室内 PM2.5 濃度の時間変化を計算する(各ステップ解析解)。

    oa_m3h / c_out / rec_m3h / gen_ug_h は一定値または長さ n_steps の
    配列(外気濃度の変動・間欠運転のシミュレーションに使う)。
    """
    def series(v):
        return np.broadcast_to(np.asarray(v, float), (n_steps,))

    oa, co, rec, gen = series(oa_m3h), series(c_out), series(rec_m3h), series(gen_ug_h)
    dt_h = dt_min / 60.0
    c = float(initial) if initial is not None else steady_state_pm(
        volume_m3, oa[0], co[0], eta_oa, rec[0], eta_rec, gen[0], k_dep)
    rows = []
    for i in range(n_steps):
        sink = oa[i] + rec[i] * eta_rec + k_dep * volume_m3   # [m³/h]
        inflow = oa[i] * (1 - eta_oa) * co[i] + gen[i]        # 発生源 [µg/h 相当]
        if sink > 0:
            c_ss = inflow / sink
            c = c_ss + (c - c_ss) * np.exp(-sink / volume_m3 * dt_h)
        else:
            # 除去項ゼロ(換気・沈着なし)の極限: V·dC/dt = inflow の解析解で
            # 濃度は線形に増加する(定常値が存在しないため exp 平衡式は使えない)
            c = c + inflow / volume_m3 * dt_h
        rows.append((round((i + 1) * dt_h, 3), round(c, 2), co[i]))
    return pd.DataFrame(rows, columns=["時刻 [h]", "室内PM2.5 [µg/m³]",
                                       "外気PM2.5 [µg/m³]"])


def filter_comparison(volume_m3: float, oa_m3h: float, c_out: float,
                      rec_m3h: float = 0.0, eta_rec: float = 0.0,
                      gen_ug_h: float = 0.0,
                      presets: dict | None = None) -> pd.DataFrame:
    """外気フィルタの等級別に室内定常濃度と I/O 比を比較する。"""
    presets = presets or FILTER_PRESETS
    rows = []
    for name, eta in presets.items():
        c = steady_state_pm(volume_m3, oa_m3h, c_out, eta, rec_m3h,
                            eta_rec, gen_ug_h)
        rows.append({
            "外気フィルタ": name, "PM2.5捕集率 [-]": eta,
            "室内濃度 [µg/m³]": round(c, 1),
            "I/O比 [-]": round(c / c_out, 2) if c_out > 0 else float("nan"),
            "環境基準(35µg/m³)": "OK" if c <= PM25_STANDARD_DAILY else "超過",
        })
    return pd.DataFrame(rows)


def filter_fan_penalty(airflow_m3h: float, dp_increase_pa: float,
                       eta_fan: float = 0.6, hours_per_year: float = 3000,
                       price_kwh: float = 25.0) -> dict:
    """フィルタ高性能化による圧損増加のファン動力・年間コストを見積もる。

    高性能フィルタは捕集率と引き換えに圧損が増える。そのトレードオフの
    「コスト側」を数値化する(捕集率側は filter_comparison で)。

    Parameters
    ----------
    airflow_m3h : float
        フィルタ通過風量 [m³/h]。
    dp_increase_pa : float
        圧損の増加分 [Pa](例: ePM1級への変更で +50〜100 Pa)。
    eta_fan : float
        ファン効率 [-]。
    hours_per_year : float
        年間運転時間 [h]。
    price_kwh : float
        電力単価 [円/kWh]。
    """
    dw_kw = airflow_m3h / 3600.0 * dp_increase_pa / eta_fan / 1000.0
    kwh = dw_kw * hours_per_year
    return {
        "追加ファン動力 [kW]": round(dw_kw, 3),
        "年間電力量増 [kWh]": round(kwh, 0),
        "年間コスト増 [円]": round(kwh * price_kwh, 0),
    }


def plot_pm_timeseries(df: pd.DataFrame,
                       standard: float = PM25_STANDARD_DAILY) -> go.Figure:
    """pm_timeseries() の結果を plotly で描く(環境基準線つき)。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["室内PM2.5 [µg/m³]"], mode="lines",
        name="室内", line=dict(color=COLORS["cycle"], width=2.5),
        hovertemplate="%{x:.2f} h: %{y:.1f} µg/m³<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["外気PM2.5 [µg/m³]"], mode="lines",
        name="外気", line=dict(color=COLORS["saturation"], width=1.5, dash="dot"),
        hovertemplate="%{x:.2f} h: %{y:.1f} µg/m³<extra></extra>"))
    fig.add_hline(y=standard, line_color=COLORS["point"], line_dash="dash",
                  line_width=1.5,
                  annotation_text=f"環境基準(日平均){standard:.0f} µg/m³",
                  annotation_font_color=COLORS["point"])
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="室内PM2.5濃度の時間変化",
        xaxis_title="経過時間 [h]", yaxis_title="PM2.5濃度 [µg/m³]",
        legend=LEGEND_TOP,
    )
    return fig
