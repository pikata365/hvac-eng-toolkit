"""
uncertainty — 測定不確かさの伝播計算(能力試験の精度評価)
============================================================

能力試験(空気エンタルピー法など)で、各センサの測定不確かさが
能力・COP の不確かさに何%効くかを定量化するモジュールです。
「どの計測器を良くすれば試験精度が上がるか」の優先順位付けに使います。

方法: 不確かさの伝播則(GUM の考え方)
----------------------------------------
測定量 y = f(x1, x2, ...) に対して、各入力の標準不確かさ u(xi) から

    u(y)² = Σ (∂f/∂xi)² · u(xi)²      (入力間は無相関と仮定)

合成標準不確かさ u(y) を求める。感度係数 ∂f/∂xi は数値微分
(中心差分)で計算するので、**f は任意の Python 関数でよい**。
拡張不確かさは U = k·u(y)(k=2 で信頼水準約95%)。

※ JIS B 8615 / ISO 5151 の性能試験の「許容差」判定そのものではなく、
   その前提となる測定不確かさ評価の汎用ツールという位置づけ。

使い方
------
>>> from hvactools import uncertainty as unc
>>> # 空気エンタルピー法の冷房能力: Q = 風量/v × (h_in − h_out)
>>> res = unc.capacity_uncertainty(
...     airflow_m3h=(6000, 120),      # (測定値, 標準不確かさ)= ±2%
...     tdb_in=(27.0, 0.1), twb_in=(19.0, 0.15),
...     tdb_out=(14.0, 0.1), twb_out=(13.0, 0.15),
... )
>>> res.summary()      # 合成不確かさと拡張不確かさ
>>> res.budget()       # 要因別の寄与(パレート)
>>> unc.plot_budget(res)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import psychrolib

from .moist_air import P_ATM
from .plot_style import COLORS, PLOTLY_LAYOUT
from .results import ResultBase

psychrolib.SetUnitSystem(psychrolib.SI)


@dataclass
class UncertaintyResult(ResultBase):
    """propagate() の結果。

    不確かさは測定の「幅」の叙述であり合否ではないため verdict は持たない
    (許容差判定は JIS B 8615 等の試験規格側の役割)。
    """

    value: float               # 測定量の値
    u_combined: float          # 合成標準不確かさ
    name: str                  # 測定量の名前
    unit: str
    contributions: pd.DataFrame  # 要因別の感度係数・寄与

    @property
    def u_expanded(self) -> float:
        """拡張不確かさ U = 2·u(信頼水準約95%)"""
        return 2.0 * self.u_combined

    def summary(self) -> pd.DataFrame:
        rows = [
            (f"{self.name}", round(self.value, 3), self.unit),
            ("合成標準不確かさ u", round(self.u_combined, 3), self.unit),
            ("拡張不確かさ U (k=2)", round(self.u_expanded, 3), self.unit),
            ("相対拡張不確かさ", round(self.u_expanded / abs(self.value) * 100, 2), "%"),
        ]
        return pd.DataFrame(rows, columns=["項目", "値", "単位"])

    def budget(self) -> pd.DataFrame:
        """要因別の不確かさバジェット(寄与率降順)。"""
        return self.contributions.sort_values("寄与率 [%]", ascending=False
                                              ).reset_index(drop=True)


def propagate(func, params: dict, name: str = "y", unit: str = "") -> UncertaintyResult:
    """任意の関数 func に不確かさの伝播則を適用する(数値微分)。

    Parameters
    ----------
    func : callable
        キーワード引数で入力を受け取り、測定量(float)を返す関数。
    params : dict
        {入力名: (値, 標準不確かさ)} の辞書。
        カタログの「±a」(一様分布)なら u = a/√3、
        「±a (95%)」なら u = a/2 に換算して渡すこと。
    name, unit : str
        測定量の名前・単位(表示用)。
    """
    values = {k: v[0] for k, v in params.items()}
    y0 = func(**values)
    rows = []
    u2_sum = 0.0
    for k, (x, u) in params.items():
        if u == 0:
            rows.append({"要因": k, "値": x, "標準不確かさ u(x)": 0.0,
                         "感度係数 ∂f/∂x": 0.0, "寄与 |c|·u": 0.0})
            continue
        # 中心差分(刻みは不確かさと同程度が数値的に安定)
        dx = u if u > 0 else max(abs(x) * 1e-4, 1e-6)
        hi = dict(values, **{k: x + dx})
        lo = dict(values, **{k: x - dx})
        c = (func(**hi) - func(**lo)) / (2 * dx)
        contrib = abs(c) * u
        u2_sum += contrib**2
        rows.append({"要因": k, "値": x, "標準不確かさ u(x)": u,
                     "感度係数 ∂f/∂x": round(c, 5), "寄与 |c|·u": contrib})
    df = pd.DataFrame(rows)
    u_c = float(np.sqrt(u2_sum))
    df["寄与率 [%]"] = (df["寄与 |c|·u"] ** 2 / u2_sum * 100).round(1) if u2_sum > 0 else 0.0
    df["寄与 |c|·u"] = df["寄与 |c|·u"].round(4)
    return UncertaintyResult(value=y0, u_combined=u_c, name=name, unit=unit,
                             contributions=df)


# ---------------------------------------------------------------------------
# 空気エンタルピー法の冷房能力(定番の適用例)
# ---------------------------------------------------------------------------
def _capacity_air_enthalpy(airflow_m3h, tdb_in, twb_in, tdb_out, twb_out,
                           pressure=P_ATM) -> float:
    """空気エンタルピー法の冷房能力 [kW]。

    Q = 風量/比容積(入口) × (h_in − h_out)
    """
    w_in = psychrolib.GetHumRatioFromTWetBulb(tdb_in, twb_in, pressure)
    w_out = psychrolib.GetHumRatioFromTWetBulb(tdb_out, twb_out, pressure)
    h_in = psychrolib.GetMoistAirEnthalpy(tdb_in, w_in) / 1e3
    h_out = psychrolib.GetMoistAirEnthalpy(tdb_out, w_out) / 1e3
    v_in = psychrolib.GetMoistAirVolume(tdb_in, w_in, pressure)
    m_da = airflow_m3h / v_in / 3600.0
    return m_da * (h_in - h_out)


def capacity_uncertainty(airflow_m3h, tdb_in, twb_in, tdb_out, twb_out,
                         power_kw=None) -> UncertaintyResult:
    """空気エンタルピー法の冷房能力(と COP)の不確かさを評価する。

    Parameters
    ----------
    airflow_m3h, tdb_in, twb_in, tdb_out, twb_out : tuple(float, float)
        いずれも (測定値, 標準不確かさ)。
        温度 [°C]、風量 [m³/h]。
    power_kw : tuple(float, float), optional
        消費電力 (値, 不確かさ) [kW]。指定すると COP の不確かさを返す。

    Returns
    -------
    UncertaintyResult
        power_kw 省略時は能力 [kW]、指定時は COP [-] の結果。
    """
    params = {
        "風量 [m³/h]": airflow_m3h,
        "入口乾球 [°C]": tdb_in, "入口湿球 [°C]": twb_in,
        "出口乾球 [°C]": tdb_out, "出口湿球 [°C]": twb_out,
    }
    if power_kw is None:
        def f(**kw):
            return _capacity_air_enthalpy(
                kw["風量 [m³/h]"], kw["入口乾球 [°C]"], kw["入口湿球 [°C]"],
                kw["出口乾球 [°C]"], kw["出口湿球 [°C]"])
        return propagate(f, params, name="冷房能力", unit="kW")
    params["消費電力 [kW]"] = power_kw

    def f(**kw):
        q = _capacity_air_enthalpy(
            kw["風量 [m³/h]"], kw["入口乾球 [°C]"], kw["入口湿球 [°C]"],
            kw["出口乾球 [°C]"], kw["出口湿球 [°C]"])
        return q / kw["消費電力 [kW]"]
    return propagate(f, params, name="COP", unit="-")


def plot_budget(result: UncertaintyResult) -> go.Figure:
    """不確かさバジェットのパレート図(どの計測を改善すべきかが分かる)。"""
    df = result.budget()
    fig = go.Figure(go.Bar(
        x=df["寄与率 [%]"], y=df["要因"], orientation="h",
        marker_color=COLORS["cycle"],
        hovertemplate="%{y}<br>寄与率 %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"{result.name}の不確かさバジェット  "
               f"U(k=2) = ±{result.u_expanded:.3f} {result.unit}"
               f"(±{result.u_expanded/abs(result.value)*100:.1f}%)"),
        xaxis_title="不確かさへの寄与率 [%](u²ベース)",
        yaxis=dict(autorange="reversed"),
    )
    return fig
