"""
hydronics — 水搬送系の分析(低ΔT症候群・搬送効率)
=====================================================

:mod:`hvactools.transport`(空気側=ファン)の水側版です。冷温水配管の
流量・温度差・搬送動力を分析し、中央熱源で最頻出の課題である
**低ΔT症候群(low delta-T syndrome)** を診断します。二方弁化・変流量
(VWV)化による搬送動力の削減効果も試算します。

低ΔT症候群とは(1年後の自分へ)
--------------------------------
設計では往還温度差 ΔT(例 5K)を見込むが、実運用ではコイル・制御・
三方弁バイパス等の影響で ΔT が小さくなり、同じ熱量を運ぶのに設計以上の
流量が要る現象。ポンプ動力は流量の3乗で効くため、ΔT の低下は搬送効率を
大きく損なう(「流量は出ているのに冷えない」の主因)。

搬送効率の指標:
    WTF(水搬送係数) = 搬送熱量 [kW] / ポンプ動力 [kW]
    熱量 Q = ρ·c·流量·ΔT なので、ΔT が小さい=同じ Q に大流量=WTF 悪化。

変流量(VWV)化:
    負荷に応じて流量を絞れれば、ポンプ動力 ∝ 流量³(相似則)で激減する。
    定流量(三方弁)からの置換効果を相似則で試算する。

使い方
------
>>> from hvactools import hydronics as hy
>>> res = hy.delta_t_diagnosis(q_kw=200, flow_lpm=700, t_supply=7, t_return=11)
>>> res  # ΔT・WTF・低ΔT判定
>>> hy.vwv_saving(design_flow_lpm=700, load_profile=[...])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

from .constants import WATER_DENSITY as RHO_W, WATER_CP as CP_W
from .results import ResultBase, Verdict
from .validation import require_positive


def water_heat_kw(flow_lpm: float, delta_t: float) -> float:
    """水流量 [L/min] と温度差 [K] から搬送熱量 [kW] を返す。

    Q = ρ·c·(流量/60000 [m³/s])·ΔT
    """
    m_dot = flow_lpm / 60000.0 * RHO_W    # [kg/s]
    return m_dot * CP_W * delta_t


def required_flow_lpm(q_kw: float, delta_t: float) -> float:
    """熱量 [kW] を温度差 [K] で運ぶのに必要な水流量 [L/min]。"""
    require_positive(delta_t, "温度差 delta_t", "K")
    m_dot = q_kw / (CP_W * delta_t)       # [kg/s]
    return m_dot / RHO_W * 60000.0


@dataclass
class DeltaTResult(ResultBase):
    """delta_t_diagnosis() の結果。判定は ``verdict``(Verdict)に持つ。"""

    delta_t: float
    delta_t_design: float
    flow_lpm: float
    flow_design_lpm: float
    q_kw: float
    pump_kw: float
    wtf: float
    verdict: Verdict

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"項目": "実測往還温度差 ΔT", "値": round(self.delta_t, 2), "単位": "K"},
            {"項目": "設計往還温度差", "値": self.delta_t_design, "単位": "K"},
            {"項目": "ΔT比(実測/設計)", "値": round(self.delta_t / self.delta_t_design, 2), "単位": "-"},
            {"項目": "実流量", "値": round(self.flow_lpm, 0), "単位": "L/min"},
            {"項目": "設計流量(同熱量)", "値": round(self.flow_design_lpm, 0), "単位": "L/min"},
            {"項目": "搬送熱量", "値": round(self.q_kw, 1), "単位": "kW"},
            {"項目": "ポンプ動力", "値": round(self.pump_kw, 2), "単位": "kW"},
            {"項目": "水搬送係数 WTF", "値": round(self.wtf, 1), "単位": "-"},
            *self.verdict_rows(),
        ])


def delta_t_diagnosis(q_kw: float, flow_lpm: float, t_supply: float,
                      t_return: float, delta_t_design: float = 5.0,
                      pump_kw: float | None = None,
                      pump_head_m: float = 25.0, pump_eff: float = 0.65,
                      low_dt_threshold: float = 0.8) -> DeltaTResult:
    """低ΔT症候群を診断する。

    Parameters
    ----------
    q_kw : float
        実際の搬送熱量 [kW](熱量計 or 別途計算値)。
    flow_lpm : float
        実測水流量 [L/min]。
    t_supply, t_return : float
        往き・還り水温 [°C](冷水なら還り>往き)。
    delta_t_design : float
        設計往還温度差 [K]。
    pump_kw : float, optional
        ポンプ実測軸動力 [kW]。省略時は揚程・効率から推定。
    pump_head_m, pump_eff : float
        ポンプ推定用の全揚程 [m] と総合効率 [-]。
    low_dt_threshold : float
        「低ΔT」と判定する ΔT比のしきい値(既定 0.8=設計の8割未満で警告)。

    Returns
    -------
    DeltaTResult
    """
    delta_t = abs(t_return - t_supply)
    flow_design = required_flow_lpm(q_kw, delta_t_design)

    if pump_kw is None:
        # 水動力 [kW] = ρg·Q·H / η,  Q [m³/s] = flow_lpm/60000
        q_m3s = flow_lpm / 60000.0
        pump_kw = RHO_W * 9.81 * q_m3s * pump_head_m / pump_eff / 1000.0

    wtf = q_kw / pump_kw if pump_kw > 0 else float("inf")
    ratio = delta_t / delta_t_design
    # 閾値(既定 0.8=設計比8割)は低ΔT症候群診断の実務慣行値
    basis = (f"実測ΔT/設計ΔT < {low_dt_threshold} を低ΔTとする実務慣行"
             "(低ΔT症候群の診断指標)")
    if ratio < low_dt_threshold:
        verdict = Verdict(
            False, "低ΔT症候群の疑い",
            reasons=(f"ΔT比 {ratio:.2f} < 閾値 {low_dt_threshold}"
                     f"(実測 {delta_t:.1f} K / 設計 {delta_t_design} K)",
                     "過大流量で搬送効率が悪化。三方弁バイパス・コイル選定・"
                     "制御を点検"),
            basis=basis)
    else:
        verdict = Verdict(
            True, "ΔT良好",
            reasons=(f"ΔT比 {ratio:.2f} ≥ 閾値 {low_dt_threshold}"
                     f"(実測 {delta_t:.1f} K / 設計 {delta_t_design} K)",),
            basis=basis)
    return DeltaTResult(
        delta_t=delta_t, delta_t_design=delta_t_design, flow_lpm=flow_lpm,
        flow_design_lpm=flow_design, q_kw=q_kw, pump_kw=pump_kw,
        wtf=wtf, verdict=verdict)


def vwv_saving(design_flow_lpm: float, load_fractions, hours=None,
               design_pump_kw: float = 15.0, min_flow_ratio: float = 0.3,
               constant_min_ratio: float = 1.0) -> pd.DataFrame:
    """定流量(三方弁)→変流量(VWV, 二方弁)化のポンプ動力削減を試算する。

    負荷率ごとに、変流量では流量が負荷に比例(下限あり)しポンプ動力は
    相似則 W∝流量³。定流量では常に設計流量が流れる(動力ほぼ一定)。

    Parameters
    ----------
    design_flow_lpm : float
        設計(全負荷)流量 [L/min]。
    load_fractions : array-like
        代表的な負荷率のリスト [-](例 [1.0, 0.75, 0.5, 0.25])。
    hours : array-like, optional
        各負荷率の年間時間 [h]。与えると年間電力量も集計する。
    design_pump_kw : float
        設計点のポンプ動力 [kW]。
    min_flow_ratio : float
        変流量時の最低流量比 [-](コイル最低流速確保のため)。
    constant_min_ratio : float
        定流量ポンプの動力比(1.0=常に設計動力)。

    Returns
    -------
    pandas.DataFrame
    """
    lf = np.asarray(load_fractions, float)
    rows = []
    for i, x in enumerate(lf):
        flow_ratio_vwv = max(x, min_flow_ratio)
        w_vwv = design_pump_kw * flow_ratio_vwv ** 3
        w_cwv = design_pump_kw * constant_min_ratio
        row = {
            "負荷率 [-]": round(float(x), 2),
            "定流量ポンプ [kW]": round(w_cwv, 2),
            "変流量ポンプ [kW]": round(w_vwv, 2),
            "削減率 [%]": round((1 - w_vwv / w_cwv) * 100, 1),
        }
        if hours is not None:
            h = float(np.asarray(hours, float)[i])
            row["時間 [h]"] = h
            row["定流量 [kWh]"] = round(w_cwv * h, 0)
            row["変流量 [kWh]"] = round(w_vwv * h, 0)
        rows.append(row)
    df = pd.DataFrame(rows)
    if hours is not None:
        total_c = df["定流量 [kWh]"].sum()
        total_v = df["変流量 [kWh]"].sum()
        df.attrs["年間削減"] = {
            "定流量 [kWh/年]": total_c, "変流量 [kWh/年]": total_v,
            "削減率 [%]": round((1 - total_v / total_c) * 100, 1)}
    return df


def plot_vwv_saving(df: pd.DataFrame) -> go.Figure:
    """負荷率ごとの定流量 vs 変流量ポンプ動力を比較する。"""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["負荷率 [-]"], y=df["定流量ポンプ [kW]"],
                         name="定流量(三方弁)", marker_color=COLORS["point"]))
    fig.add_trace(go.Bar(x=df["負荷率 [-]"], y=df["変流量ポンプ [kW]"],
                         name="変流量(VWV・二方弁)", marker_color=COLORS["cycle"]))
    title = "ポンプ動力: 定流量 vs 変流量(相似則 W∝流量³)"
    if "年間削減" in df.attrs:
        title += f" — 年間削減 {df.attrs['年間削減']['削減率 [%]']}%"
    fig.update_layout(
        **PLOTLY_LAYOUT, barmode="group", title=title,
        xaxis_title="負荷率 [-]", yaxis_title="ポンプ動力 [kW]",
        legend=LEGEND_TOP)
    return fig
