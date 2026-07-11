"""
fdd — 時系列データからの異常・劣化検知(Fault Detection & Diagnostics)
========================================================================

BEMS などの時系列データから、突発異常(スパイク)と緩やかな劣化
(ドリフト)を自動検出するモジュールです。04(単発測定のサイクル診断)、
05(線図の目視でドリフト発見)を「仕組みとしての監視」に発展させます。

3つの検知手法(使い分け)
--------------------------
1. :func:`rolling_anomaly` — **突発異常**(スパイク・張り付き)
   移動中央値からの乖離を頑健な散布度(MAD)で判定する。
   センサ故障・弁のハンチング・一時的な運転異常の検出向き。
2. :func:`cusum_drift` — **緩やかな劣化**(ドリフト)
   CUSUM(累積和)法。小さな平均値のずれが累積すると警報を出すため、
   1点ずつでは気づけない徐々の変化(コイル汚れ・冷媒漏れ・
   センサドリフト)に強い。
3. :func:`regression_residual_anomaly` — **説明できない変化**
   基準期間で「電力 = f(外気温度)」等の回帰を作り、監視期間の残差が
   大きい点を検出する。気温のせいにできない電力増(=設備側の異常)を
   切り分けられる。

チューニングの目安(1年後の自分へ)
------------------------------------
- rolling: k=3(3σ相当)・窓は日周期の1〜2倍(10分値なら 144〜288)
- CUSUM: k=0.5σ(検出したい変化の半分)。警報しきい値 h は誤報間隔
  (ARL)とのトレードオフで、古典値 h=5σ は平均約500点に1回誤報する。
  さらに基準期間からのσ推定誤差(点数が少ないと過小推定しがち)で
  実効しきい値が下がるため、BEMSのような長い時系列では h=10σ 程度が
  実用的(本モジュールの既定)。検出の速さより誤報の少なさを優先する設定。
- いずれも「検知は仮説」。04 の CycleDiagnosis 等で原因の裏取りをする。

使い方
------
>>> from hvactools import fdd, weather
>>> bems = weather.synthetic_bems()           # デモ(後半にドリフトを含む)
>>> res = fdd.cusum_drift(bems["tdb"])
>>> res["警報開始"]                            # ドリフトの検出位置
>>> fdd.plot_anomalies(bems, "tdb", res["flag"], time_col="datetime")
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP


# ---------------------------------------------------------------------------
# 1. 移動中央値 + MAD による突発異常検知
# ---------------------------------------------------------------------------
def rolling_anomaly(series, window: int = 144, k: float = 3.0) -> pd.DataFrame:
    """移動中央値からの乖離で突発異常(スパイク)を検出する。

    しきい値に頑健な散布度 MAD(中央絶対偏差)を使うため、
    異常値自身に引きずられて基準が壊れない(平均±σより誤検知に強い)。

    Parameters
    ----------
    series : array-like
        検査する時系列(温度・電力など)。
    window : int
        移動窓の点数(10分値で1日なら144)。
    k : float
        判定倍率。|x − 移動中央値| > k × 1.4826×MAD で異常。
        1.4826 は MAD を正規分布のσに換算する係数。

    Returns
    -------
    pandas.DataFrame
        値・移動中央値・上下限・異常フラグ(flag)の列を持つ。
    """
    s = pd.Series(np.asarray(series, float))
    med = s.rolling(window, center=True, min_periods=window // 2).median()
    mad = (s - med).abs().rolling(window, center=True,
                                  min_periods=window // 2).median()
    sigma = 1.4826 * mad
    upper, lower = med + k * sigma, med - k * sigma
    flag = (s > upper) | (s < lower)
    return pd.DataFrame({"値": s, "移動中央値": med, "上限": upper,
                         "下限": lower, "flag": flag.fillna(False)})


# ---------------------------------------------------------------------------
# 2. CUSUM によるドリフト検知
# ---------------------------------------------------------------------------
def cusum_drift(series, baseline_points: int | None = None,
                k_sigma: float = 0.5, h_sigma: float = 10.0) -> dict:
    """CUSUM(累積和)法で平均値のドリフトを検出する。

    基準期間(先頭 baseline_points 点)の平均 μ・標準偏差 σ を求め、

        S⁺(i) = max(0, S⁺(i−1) + (x_i − μ)/σ − k)   … 上方ドリフト
        S⁻(i) = max(0, S⁻(i−1) − (x_i − μ)/σ − k)   … 下方ドリフト

    を累積し、h を超えた時点で警報とする。小さなずれでも累積するので、
    1点ごとのしきい値判定では見えない緩やかな劣化を検出できる。

    Parameters
    ----------
    series : array-like
        検査する時系列。
    baseline_points : int, optional
        基準(正常)とみなす先頭の点数。省略時は全体の 1/3。
    k_sigma : float
        許容スラック [σ](検出したい変化量の半分が目安)。
    h_sigma : float
        警報しきい値 [σ]。小さいほど敏感だが誤報が増える
        (h=5 で平均約500点に1回の誤報。σ推定誤差の裕度も見て
        長い時系列では既定の 10 を推奨)。

    Returns
    -------
    dict
        s_pos / s_neg(累積値の Series)、flag(警報フラグ)、
        警報開始(最初に h を超えたインデックス。なければ None)、
        基準平均・基準σ。
    """
    x = np.asarray(series, float)
    nb = baseline_points if baseline_points is not None else max(len(x) // 3, 10)
    mu, sigma = float(np.mean(x[:nb])), float(np.std(x[:nb], ddof=1))
    if sigma < 1e-12:
        raise ValueError("基準期間の標準偏差がゼロです(定数列には適用できません)。")
    z = (x - mu) / sigma
    s_pos = np.zeros(len(x))
    s_neg = np.zeros(len(x))
    for i in range(1, len(x)):
        s_pos[i] = max(0.0, s_pos[i - 1] + z[i] - k_sigma)
        s_neg[i] = max(0.0, s_neg[i - 1] - z[i] - k_sigma)
    flag = (s_pos > h_sigma) | (s_neg > h_sigma)
    first = int(np.argmax(flag)) if flag.any() else None
    return {"s_pos": pd.Series(s_pos), "s_neg": pd.Series(s_neg),
            "flag": pd.Series(flag), "警報開始": first,
            "基準平均": round(mu, 3), "基準σ": round(sigma, 3),
            "基準点数": nb}


# ---------------------------------------------------------------------------
# 3. 回帰残差による「説明できない変化」の検知
# ---------------------------------------------------------------------------
def regression_residual_anomaly(baseline_df: pd.DataFrame,
                                monitor_df: pd.DataFrame,
                                x_col: str, y_col: str,
                                k: float = 3.0) -> dict:
    """基準期間の回帰(y = a + b·x)からの残差で監視期間の異常を検出する。

    典型例: x=外気温度、y=消費電力。「気温相応」の電力をモデル化し、
    それで説明できない電力増(残差 > kσ)を設備異常の候補として拾う。

    Returns
    -------
    dict
        係数 (a, b)、残差σ、監視期間の DataFrame(予測・残差・flag つき)、
        異常率 [%]。
    """
    xb = baseline_df[x_col].values.astype(float)
    yb = baseline_df[y_col].values.astype(float)
    b, a = np.polyfit(xb, yb, 1)
    sigma = float(np.std(yb - (a + b * xb), ddof=2))
    if sigma < 1e-12:
        raise ValueError("基準期間の残差がゼロです(データを確認してください)。")

    mon = monitor_df.copy()
    mon["予測"] = a + b * mon[x_col].astype(float)
    mon["残差"] = mon[y_col].astype(float) - mon["予測"]
    mon["flag"] = mon["残差"].abs() > k * sigma
    return {"a(切片)": round(a, 3), "b(勾配)": round(b, 4),
            "残差σ": round(sigma, 3),
            "monitor": mon,
            "異常率 [%]": round(mon["flag"].mean() * 100, 1)}


# ---------------------------------------------------------------------------
# 可視化
# ---------------------------------------------------------------------------
def plot_anomalies(df: pd.DataFrame, value_col: str, flag,
                   time_col: str | None = None, title: str = "異常検知"):
    """時系列に異常フラグを重ねて描く(plotly。異常点を赤で強調)。"""
    import plotly.graph_objects as go

    x = df[time_col] if time_col else df.index
    y = df[value_col]
    flag = pd.Series(np.asarray(flag, bool), index=df.index)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name=value_col,
        line=dict(color=COLORS["cycle"], width=1.5),
        hovertemplate="%{x}<br>%{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=x[flag.values], y=y[flag.values], mode="markers",
        name="検知点", marker=dict(color=COLORS["point"], size=6),
        hovertemplate="%{x}<br>%{y:.2f}<extra>検知</extra>"))
    fig.update_layout(
        **PLOTLY_LAYOUT, title=f"{title}(検知 {int(flag.sum())} 点)",
        xaxis_title="時刻", yaxis_title=value_col,
        legend=LEGEND_TOP,
    )
    return fig
