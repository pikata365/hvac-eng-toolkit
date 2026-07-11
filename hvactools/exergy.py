"""
exergy — 冷凍サイクルのエクセルギー(有効エネルギー)損失分析
===============================================================

「COP が低い」を「サイクルのどこで有効エネルギーを失っているか」まで
分解するモジュールです。既存の :class:`hvactools.cycle.RefrigerationCycle`
に乗せて、圧縮機・凝縮器・膨張弁・蒸発器の各要素での**エクセルギー破壊**
(=改善余地)を定量化し、滝グラフ(ウォーターフォール)で可視化します。

エクセルギーとは(1年後の自分へ)
--------------------------------
エネルギーは保存するが「質」は保存しない。エクセルギーは環境(死状態 T0)
を基準にした「取り出せる最大仕事」で、非可逆過程で必ず減る。減った分が
エクセルギー破壊で、Gouy-Stodola の関係で

    破壊 I = T0 · S_gen   [W]   (T0: 死状態の絶対温度, S_gen: エントロピー生成)

各要素のエントロピー生成(冷媒質量流量 m):
- 圧縮機(断熱)  : S_gen = m·(s2 − s1)
- 凝縮器(T0 へ放熱): S_gen = m·(s3 − s2) + Q_cond/T0
- 膨張弁(等エンタルピー): S_gen = m·(s4 − s3)
- 蒸発器(低温源 T_L から吸熱): S_gen = m·(s1 − s4) − Q_evap/T_L

理論最小仕事とエクセルギー効率:
    W_min = 冷凍能力 × (T0 − T_L)/T_L   (低温源 T_L から T0 へ熱を汲む逆カルノー)
    η_ex  = W_min / W_actual = 1 − ΣI / W_actual

読み方
------
破壊の内訳を見れば「凝縮温度を下げる(凝縮器・圧縮機の破壊を減らす)」
「膨張弁を膨張機に替える」等、**どの対策が最も効くか**が判断できます。
一般的な空調用途では圧縮機と凝縮器の破壊が支配的です。

使い方
------
>>> from hvactools import RefrigerationCycle, exergy
>>> cyc = RefrigerationCycle("R410A", t_evap=5, t_cond=45, capacity_kw=10)
>>> res = exergy.analyze(cyc, t_source=25, t_ambient=35)
>>> res.summary()
>>> exergy.plot_waterfall(res)

制約
----
死状態 T0 と低温源 T_L の取り方で絶対値は変わります。要素間の**相対比較**
(どこが大きいか)に使うのが実務的な使い方です。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from .cycle import RefrigerationCycle
from .plot_style import COLORS, PLOTLY_LAYOUT
from .results import ResultBase

_T0 = 273.15


@dataclass
class ExergyResult(ResultBase):
    """analyze() の結果。"""

    breakdown: pd.DataFrame   # 要素別のエクセルギー破壊 [kW] と割合
    w_actual_kw: float        # 実際の圧縮動力 [kW]
    w_min_kw: float           # 理論最小仕事 [kW]
    eta_ex: float             # エクセルギー効率 [-]
    t_ambient: float          # 死状態 T0 [°C]
    t_source: float           # 低温源 T_L [°C]

    def summary(self) -> pd.DataFrame:
        """主要指標の一覧。"""
        return pd.DataFrame([
            {"項目": "実圧縮動力 W", "値": round(self.w_actual_kw, 3), "単位": "kW"},
            {"項目": "理論最小仕事 W_min", "値": round(self.w_min_kw, 3), "単位": "kW"},
            {"項目": "総エクセルギー破壊 ΣI", "値": round(self.breakdown["破壊 [kW]"].sum(), 3), "単位": "kW"},
            {"項目": "エクセルギー効率 η_ex", "値": round(self.eta_ex, 3), "単位": "-"},
            {"項目": "死状態 T0", "値": self.t_ambient, "単位": "°C"},
            {"項目": "低温源 T_L", "値": self.t_source, "単位": "°C"},
        ])


def analyze(cycle: RefrigerationCycle, t_source: float,
            t_ambient: float) -> ExergyResult:
    """冷凍サイクルの要素別エクセルギー破壊を計算する。

    Parameters
    ----------
    cycle : RefrigerationCycle
        分析対象のサイクル。
    t_source : float
        低温源(冷やす対象=室内・冷水)の温度 T_L [°C]。
        蒸発器が熱を汲み上げる相手の温度。
    t_ambient : float
        死状態=環境(外気・凝縮器の放熱先)の温度 T0 [°C]。

    Returns
    -------
    ExergyResult
    """
    if t_source >= t_ambient:
        raise ValueError("低温源 t_source は死状態 t_ambient より低くしてください。")
    # サイクルとの温度整合性チェック。蒸発器は t_source から吸熱するため
    # t_source >= t_evap、凝縮器は t_ambient へ放熱するため t_ambient <= t_cond
    # が必要。破ると要素別エクセルギー破壊が負値(第二法則違反の表示)になる。
    if t_source < cycle.t_evap:
        raise ValueError(
            f"低温源 t_source({t_source}°C)が蒸発温度({cycle.t_evap}°C)より"
            "低く、蒸発器で熱を汲み上げられません(エクセルギー破壊が負に"
            "なります)。t_source >= t_evap としてください。"
        )
    if t_ambient > cycle.t_cond:
        raise ValueError(
            f"死状態 t_ambient({t_ambient}°C)が凝縮温度({cycle.t_cond}°C)より"
            "高く、凝縮器で放熱できません(エクセルギー破壊が負になります)。"
            "t_ambient <= t_cond としてください。"
        )

    m = cycle.mass_flow           # [kg/s]
    t0 = t_ambient + _T0          # 死状態 [K]
    tl = t_source + _T0           # 低温源 [K]
    q_evap = cycle.capacity_kw * 1e3      # [W]
    q_cond = cycle.condenser_heat_kw * 1e3  # [W]

    s1, s2, s3, s4 = cycle.pt1.s, cycle.pt2.s, cycle.pt3.s, cycle.pt4.s

    # 各要素のエントロピー生成 [W/K] → 破壊 I = T0·S_gen [W]
    sgen_comp = m * (s2 - s1)
    sgen_cond = m * (s3 - s2) + q_cond / t0
    sgen_expv = m * (s4 - s3)
    sgen_evap = m * (s1 - s4) - q_evap / tl

    components = {
        "圧縮機": sgen_comp,
        "凝縮器": sgen_cond,
        "膨張弁": sgen_expv,
        "蒸発器": sgen_evap,
    }
    rows, total = [], 0.0
    for name, sgen in components.items():
        i_kw = t0 * sgen / 1e3
        total += i_kw
        rows.append({"要素": name, "破壊 [kW]": round(i_kw, 4)})

    w_actual = cycle.compressor_power_kw
    # 理論最小仕事(逆カルノー): 冷凍能力を T_L から T0 へ汲むのに要する仕事
    w_min = cycle.capacity_kw * (t0 - tl) / tl
    eta_ex = w_min / w_actual

    breakdown = pd.DataFrame(rows)
    breakdown["割合 [%]"] = (breakdown["破壊 [kW]"] / w_actual * 100).round(1)

    return ExergyResult(
        breakdown=breakdown, w_actual_kw=w_actual, w_min_kw=w_min,
        eta_ex=eta_ex, t_ambient=t_ambient, t_source=t_source)


def plot_waterfall(result: ExergyResult) -> go.Figure:
    """圧縮動力→有効仕事の滝グラフ(各要素の破壊を段で表示)。"""
    names = ["実圧縮動力"] + list(result.breakdown["要素"]) + ["理論最小仕事"]
    measures = ["absolute"] + ["relative"] * len(result.breakdown) + ["total"]
    values = ([result.w_actual_kw]
              + [-v for v in result.breakdown["破壊 [kW]"]]
              + [None])

    fig = go.Figure(go.Waterfall(
        orientation="v", measure=measures, x=names, y=values,
        text=[f"{result.w_actual_kw:.2f}"]
             + [f"−{v:.2f}" for v in result.breakdown["破壊 [kW]"]]
             + [f"{result.w_min_kw:.2f}"],
        textposition="outside",
        connector=dict(line=dict(color=COLORS["saturation"])),
        decreasing=dict(marker=dict(color=COLORS["point"])),
        totals=dict(marker=dict(color=COLORS["series"][2])),
        increasing=dict(marker=dict(color=COLORS["cycle"])),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"エクセルギー損失の内訳(η_ex={result.eta_ex:.0%}, "
               f"T0={result.t_ambient}°C, T_L={result.t_source}°C)"),
        yaxis_title="仕事・破壊 [kW]",
        showlegend=False,
    )
    return fig
