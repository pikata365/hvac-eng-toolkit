"""
room_model — RC熱回路モデルによる室温応答の簡易シミュレーション
==================================================================

建物(室)を 1 質点の熱回路(1R1C)で近似し、空調の発停・能力に対する
室温の時間変化を計算するモジュールです。予冷予熱時間の見積もり、
能力選定(立ち上がり重視かどうか)、サーモ発停の様子の確認に使います。

計算モデル(1R1C)
------------------
    C·dT/dt = Q_hvac + Q_internal − UA·(T − T_out)

    C     : 室の熱容量 [kJ/K](空気+家具+躯体表層の実効値)
    UA    : 熱損失係数 [kW/K](外皮＋換気の合計)
    Q_hvac: 空調能力 [kW](暖房が正・冷房が負)
    Q_internal: 内部発熱 [kW](人・照明・機器)

各時間ステップ内は条件一定として解析解で進める(刻み誤差なし):
    T(t+Δt) = T_eq + (T − T_eq)·exp(−Δt/τ),  τ = C/UA, T_eq = T_out + Q/UA

パラメータの目安(1年後の自分へ)
----------------------------------
- UA: 断熱の良いオフィスで 0.7〜1.5 W/(m²床·K)、古い建物で 2〜4 程度
  × 床面積 + 換気分(風量 [m³/h] × 0.34 W/K ≈ /1000 kW/K)
- C: 軽装建物で 30〜60、標準で 100〜200 kJ/(K·m²床)
  (どこまで躯体が効くかで大きく変わる。実測の冷めカーブから
   時定数 τ を逆算して合わせ込むのが実用的)

制約
----
1質点のため、放射・壁体内の温度分布・日射の時間遅れは表現できない。
壁体の蓄熱応答まで見たい場合は 2R2C 以上や動的シミュレーションへ。

使い方
------
>>> from hvactools import room_model as rm
>>> df = rm.simulate(ua_kw_k=0.5, c_kj_k=20000, t_out=35, t_init=33,
...                  setpoint=26, capacity_kw=-15, q_internal_kw=3,
...                  duration_h=4)
>>> rm.plot_response(df)
>>> rm.startup_time(df)   # 設定温度への到達時間
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .validation import require_in, require_positive


def simulate(
    ua_kw_k: float,
    c_kj_k: float,
    t_out,
    t_init: float,
    setpoint: float,
    capacity_kw: float,
    q_internal_kw=0.0,
    duration_h: float = 8.0,
    dt_min: float = 1.0,
    deadband_k: float = 0.5,
    control: str = "proportional",
) -> pd.DataFrame:
    """室温応答をシミュレーションする。

    Parameters
    ----------
    ua_kw_k : float
        熱損失係数 UA [kW/K](換気分を含む)。
    c_kj_k : float
        室の実効熱容量 [kJ/K]。
    t_out : float or array-like
        外気温度 [°C](一定値または時系列)。
    t_init : float
        初期室温 [°C]。
    setpoint : float
        設定温度 [°C]。
    capacity_kw : float
        空調の定格能力 [kW]。**暖房は正・冷房は負**で指定する。
    q_internal_kw : float or array-like
        内部発熱 [kW]。
    duration_h, dt_min : float
        計算時間 [h] と時間刻み [分]。
    deadband_k : float
        サーモの不感帯(±)[K](control="thermostat" のとき使用)。
    control : {"proportional", "thermostat", "off"}
        - "proportional": 能力を 0〜定格で連続可変(インバータ機の理想化)。
          設定温度に漸近する。
        - "thermostat": 定格能力の ON/OFF(発停サイクルが見える)。
        - "off": 空調なし(自然温度変化。冷めカーブから τ を確認する用)。

    Returns
    -------
    pandas.DataFrame
        列: 時刻 [h], 室温 [°C], 空調出力 [kW], 外気温度 [°C]。
    """
    require_positive(ua_kw_k, "熱損失係数 ua_kw_k", "kW/K",
                     hint="UA=0 の完全断熱は時定数が発散するため非対応")
    require_positive(c_kj_k, "熱容量 c_kj_k", "kJ/K")
    require_in(control, "control", ("proportional", "thermostat", "off"))
    n = int(duration_h * 60 / dt_min)
    tout = np.broadcast_to(np.asarray(t_out, float), (n,))
    qint = np.broadcast_to(np.asarray(q_internal_kw, float), (n,))
    dt_s = dt_min * 60.0
    tau = c_kj_k / ua_kw_k  # 時定数 [s](kJ/K ÷ kW/K = s)

    heating = capacity_kw > 0
    t = float(t_init)
    on = True  # thermostat 用の状態
    rows = []
    for i in range(n):
        # --- 空調出力の決定 ---
        if control == "off":
            q = 0.0
        elif control == "thermostat":
            # 不感帯つき ON/OFF(暖房: 下限で ON・上限で OFF。冷房は逆)
            if heating:
                on = True if t < setpoint - deadband_k else (
                    False if t > setpoint + deadband_k else on)
            else:
                on = True if t > setpoint + deadband_k else (
                    False if t < setpoint - deadband_k else on)
            q = capacity_kw if on else 0.0
        elif control == "proportional":
            # 設定温度を維持するのに必要な出力を計算し、0〜定格で制限
            q_need = ua_kw_k * (setpoint - tout[i]) - qint[i]
            if heating:
                q = float(np.clip(q_need, 0.0, capacity_kw))
            else:
                q = float(np.clip(q_need, capacity_kw, 0.0))
            # 設定から遠いときは全力(立ち上げ)
            if heating and t < setpoint - 0.1:
                q = capacity_kw
            if (not heating) and t > setpoint + 0.1:
                q = capacity_kw
        else:  # 到達しない(control は冒頭の require_in で検証済み)
            raise AssertionError(f"unreachable: control={control!r}")

        # --- ステップ内解析解で室温更新 ---
        t_eq = tout[i] + (q + qint[i]) / ua_kw_k  # この出力での平衡温度
        t = t_eq + (t - t_eq) * np.exp(-dt_s / tau)
        rows.append((round((i + 1) * dt_min / 60.0, 4), round(t, 3),
                     round(q, 3), tout[i]))
    return pd.DataFrame(rows, columns=["時刻 [h]", "室温 [°C]",
                                       "空調出力 [kW]", "外気温度 [°C]"])


def startup_time(df: pd.DataFrame, setpoint: float | None = None,
                 tolerance_k: float = 0.5) -> float | None:
    """設定温度 ±tolerance に初めて到達する時刻 [h] を返す(未到達なら None)。

    setpoint 省略時は最終室温を目標値とみなす。
    """
    if setpoint is None:
        setpoint = df["室温 [°C]"].iloc[-1]
    hit = df[abs(df["室温 [°C]"] - setpoint) <= tolerance_k]
    return float(hit["時刻 [h]"].iloc[0]) if len(hit) else None


def plot_response(df: pd.DataFrame, setpoint: float | None = None) -> go.Figure:
    """室温と空調出力の時系列を描く(2段サブプロット)。"""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.08, row_heights=[0.62, 0.38],
                        subplot_titles=("室温 [°C]", "空調出力 [kW]"))
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["室温 [°C]"], mode="lines", name="室温",
        line=dict(color=COLORS["cycle"], width=2.5),
        hovertemplate="%{x:.2f} h: %{y:.1f} °C<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["外気温度 [°C]"], mode="lines", name="外気",
        line=dict(color=COLORS["saturation"], width=1.5, dash="dot"),
        hovertemplate="%{x:.2f} h: %{y:.1f} °C<extra></extra>"), row=1, col=1)
    if setpoint is not None:
        fig.add_hline(y=setpoint, row=1, col=1, line_color=COLORS["point"],
                      line_dash="dash", line_width=1.5,
                      annotation_text=f"設定 {setpoint}°C",
                      annotation_font_color=COLORS["point"])
    fig.add_trace(go.Scatter(
        x=df["時刻 [h]"], y=df["空調出力 [kW]"], mode="lines", name="空調出力",
        line=dict(color=COLORS["series"][2], width=2, shape="hv"),
        hovertemplate="%{x:.2f} h: %{y:.1f} kW<extra></extra>"), row=2, col=1)
    fig.update_layout(
        **PLOTLY_LAYOUT, height=600, title="室温応答シミュレーション(1R1C)",
        legend=LEGEND_TOP,
    )
    fig.update_xaxes(title_text="経過時間 [h]", row=2, col=1)
    return fig
