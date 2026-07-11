"""
control — 制御チューニング支援(モデル同定・PID 整定・ハンチング診断)
=========================================================================

空調の温度制御ループのチューニングを支援するモジュールです。
ステップ応答から一次遅れ+むだ時間(FOPDT)モデルを同定し、IMC 法で
PID の初期パラメータを提案します。:mod:`hvactools.room_model` を制御対象
にすれば、整定結果をシミュレーションで検証できます。

一次遅れ+むだ時間(FOPDT)モデル(1年後の自分へ)
--------------------------------------------------
多くの温度プロセスは次式でよく近似できる:

    G(s) = K·exp(−L·s) / (T·s + 1)

    K: プロセスゲイン(出力変化/入力変化), T: 時定数, L: むだ時間。

ステップ応答からの同定(接線法ではなく面積法/2点法):
    2点法 — 応答が 28.3%(=1−e^-0.33 付近)と 63.2% に達する時刻 t1, t2 から
        T = 1.5·(t2 − t1),  L = t2 − T
    面積法よりノイズに素直で、実測カーブから安定して T・L が出る。

IMC(Internal Model Control)による PID:
    Kp = (T + L/2) / (K·(τc + L/2))
    Ti = T + L/2,   Td = T·L / (2T + L)
    τc(閉ループ時定数)を大きく取るほど穏やか(むだ時間の 1〜3倍が目安)。

ハンチング診断:
    整定不良や機器の発停で信号が振動する。ゼロ交差から周期を、極大・極小
    から振幅を推定し、振動の有無と大きさを返す。

使い方
------
>>> from hvactools import control
>>> model = control.identify_fopdt(time_s, response, step_size=1.0)
>>> pid = control.imc_pid(model, tau_c=None)
>>> control.hunting_index(signal, dt_s=1.0)

制約
----
FOPDT で近似できる単調な応答が対象です。逆応答・積分性(水位等)の
プロセスは別モデルが要ります。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP


@dataclass
class FOPDTModel:
    """一次遅れ+むだ時間モデル G(s)=K·e^{-Ls}/(Ts+1)。"""

    K: float       # プロセスゲイン
    T: float       # 時定数 [s]
    L: float       # むだ時間 [s]
    t0: float      # ステップ開始時刻 [s]
    y0: float      # 初期出力

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"パラメータ": "プロセスゲイン K", "値": round(self.K, 4)},
            {"パラメータ": "時定数 T [s]", "値": round(self.T, 1)},
            {"パラメータ": "むだ時間 L [s]", "値": round(self.L, 1)},
            {"パラメータ": "むだ時間比 L/T", "値": round(self.L / self.T, 3)},
        ])

    def response(self, t):
        """ステップ応答値を返す(検証・重ね描き用)。"""
        t = np.asarray(t, float)
        tp = t - self.t0 - self.L
        y = np.where(tp > 0, self.K * (1 - np.exp(-tp / self.T)), 0.0)
        return self.y0 + y


def identify_fopdt(time_s, response, step_size: float = 1.0,
                   t_step: float | None = None) -> FOPDTModel:
    """ステップ応答から FOPDT モデルを2点法で同定する。

    Parameters
    ----------
    time_s : array-like
        時刻 [s]。
    response : array-like
        出力(温度など)の時系列。
    step_size : float
        入力ステップの大きさ(ゲイン K の算定に使用)。
    t_step : float, optional
        ステップ入力の時刻 [s](省略時は先頭を 0 とみなす)。

    Returns
    -------
    FOPDTModel
    """
    t = np.asarray(time_s, float)
    y = np.asarray(response, float)
    y0 = y[0]
    y_inf = y[-1]
    dy = y_inf - y0
    if abs(dy) < 1e-12:
        raise ValueError("応答が変化していません(ステップに反応なし)。")
    t0 = t[0] if t_step is None else t_step

    # 28.3% と 63.2% に達する時刻を線形補間で求める
    frac = (y - y0) / dy
    def time_at(f):
        idx = np.argmax(frac >= f)
        if idx == 0:
            return t[0]
        x0, x1 = frac[idx - 1], frac[idx]
        return t[idx - 1] + (f - x0) / (x1 - x0) * (t[idx] - t[idx - 1])

    t1 = time_at(0.283) - t0
    t2 = time_at(0.632) - t0
    T = max(1.5 * (t2 - t1), 1e-6)
    L = max(t2 - T, 0.0)
    K = dy / step_size
    return FOPDTModel(K=K, T=T, L=L, t0=t0, y0=y0)


@dataclass
class PIDParams:
    Kp: float
    Ti: float    # 積分時間 [s]
    Td: float    # 微分時間 [s]
    tau_c: float

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"パラメータ": "比例ゲイン Kp", "値": round(self.Kp, 4)},
            {"パラメータ": "積分時間 Ti [s]", "値": round(self.Ti, 1)},
            {"パラメータ": "微分時間 Td [s]", "値": round(self.Td, 1)},
            {"パラメータ": "積分ゲイン Ki=Kp/Ti", "値": round(self.Kp / self.Ti, 5)},
            {"パラメータ": "閉ループ時定数 τc [s]", "値": round(self.tau_c, 1)},
        ])


def imc_pid(model: FOPDTModel, tau_c: float | None = None,
            aggressiveness: str = "normal") -> PIDParams:
    """FOPDT モデルから IMC 法で PID パラメータを提案する。

    Parameters
    ----------
    tau_c : float, optional
        閉ループ時定数 [s]。省略時は aggressiveness から自動設定。
    aggressiveness : {"fast", "normal", "slow"}
        τc の目安を むだ時間 L の 1倍/2倍/3倍で設定(小さいほど機敏・振動的)。
    """
    if tau_c is None:
        factor = {"fast": 1.0, "normal": 2.0, "slow": 3.0}.get(aggressiveness, 2.0)
        tau_c = max(factor * model.L, 0.1 * model.T)
    K, T, L = model.K, model.T, model.L
    Kp = (T + L / 2) / (K * (tau_c + L / 2))
    Ti = T + L / 2
    Td = T * L / (2 * T + L) if (2 * T + L) > 0 else 0.0
    return PIDParams(Kp=Kp, Ti=Ti, Td=Td, tau_c=tau_c)


def hunting_index(signal, dt_s: float = 1.0,
                  amplitude_threshold: float | None = None) -> dict:
    """信号のハンチング(振動)を診断する。

    平均まわりのゼロ交差から振動周期を、極値から振幅を推定する。

    Returns
    -------
    dict : 振動判定・周期・振幅・平均。
    """
    y = np.asarray(signal, float)
    mean = float(np.mean(y))
    dev = y - mean
    # ゼロ交差(符号反転)の位置と回数
    signs = np.sign(dev)
    signs[signs == 0] = 1
    cross_idx = np.where(signs[1:] != signs[:-1])[0]
    crossings = int(len(cross_idx))
    amplitude = float((np.max(y) - np.min(y)) / 2)
    std = float(np.std(y))

    period = None
    if crossings >= 2:
        # 1周期 = 2 交差
        period = 2 * len(y) * dt_s / crossings

    # 規則的な振動かノイズかの判別:
    # (1) 滑らかさ = std(差分)/std(信号)。なめらかな正弦波は小さく、白色
    #     ノイズは √2 前後。ただし純正弦でも 2·sin(π/P) なので周期 P が短いと
    #     0.7 を超える(周期8で0.765)。しきい値だけでは高速振動を弾いてしまう。
    # (2) ゼロ交差間隔の規則性 = std(間隔)/mean(間隔)。規則的な振動なら交差は
    #     等間隔で小さく、ノイズは不規則で大きい。周期に依存しないので高速な
    #     純振動でも正しく振動と判定できる。この2指標を併用する。
    diff_std = float(np.std(np.diff(y))) if len(y) > 1 else 0.0
    smoothness = diff_std / std if std > 1e-12 else float("inf")
    if crossings >= 3:
        intervals = np.diff(cross_idx).astype(float)
        cross_regularity = (float(np.std(intervals) / np.mean(intervals))
                            if np.mean(intervals) > 0 else float("inf"))
    else:
        cross_regularity = float("inf")

    thr = amplitude_threshold if amplitude_threshold is not None else 0.0
    # 振動と判定: 十分な交差(周期性)があり、交差間隔が規則的(周期に依存
    # しない指標)で、なおかつ純ノイズでない(smoothness が √2 に届かない)、
    # かつ振幅が指定しきい値(あれば)を超えること。
    is_hunting = (crossings >= 4 and amplitude > thr
                  and cross_regularity < 0.5 and smoothness < 1.2)
    return {
        "ハンチング": bool(is_hunting),
        "ゼロ交差回数": crossings,
        "推定周期 [s]": round(period, 1) if period else None,
        "振幅(片振幅)": round(amplitude, 3),
        "滑らかさ指標": round(smoothness, 3),
        "交差間隔ばらつき": (round(cross_regularity, 3)
                            if np.isfinite(cross_regularity) else None),
        "平均": round(mean, 3),
        "標準偏差": round(std, 3),
    }


def plot_identification(model: FOPDTModel, time_s, response) -> go.Figure:
    """実測ステップ応答と同定した FOPDT モデルを重ねて描く。"""
    t = np.asarray(time_s, float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=np.asarray(response, float), mode="markers",
                             name="実測", marker=dict(color=COLORS["point"], size=5)))
    fig.add_trace(go.Scatter(x=t, y=model.response(t), mode="lines",
                             name="FOPDTモデル", line=dict(color=COLORS["cycle"], width=2.5)))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"ステップ応答の同定(K={model.K:.2f}, T={model.T:.0f}s, "
               f"L={model.L:.0f}s)"),
        xaxis_title="時刻 [s]", yaxis_title="出力",
        legend=LEGEND_TOP)
    return fig
