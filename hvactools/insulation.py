"""
insulation — 配管・ダクトの保温設計(放熱・防露・経済保温厚)
================================================================

保温(断熱)材の厚さを決めるための3つの計算を提供します。

1. 放熱損失: 保温した円筒(配管)の単位長さあたり熱損失 [W/m]。
2. 防露厚さ: 表面温度を露点以上に保つ最小保温厚(:mod:`hvactools.condensation`
   の表面温度計算を円筒形状に展開)。冷水・冷媒配管の結露防止に必須。
3. 経済保温厚: 保温材コストと放熱損失(熱の金額)の合計を最小化する厚さ。

円筒の熱損失(1年後の自分へ)
------------------------------
半径 r1(管外)→ r2(保温外)の円筒断熱の単位長さ熱貫流:
    Q/L = (t_fluid − t_air) / [ ln(r2/r1)/(2π·λ) + 1/(2π·r2·h_o) ]   [W/m]

    λ: 保温材の熱伝導率 [W/(m·K)], h_o: 外表面熱伝達率 [W/(m²·K)]。
表面温度 t_s は、外表面の対流熱流と保温層の熱流の釣り合いから求まる。
防露は t_s ≥ 露点(冷たい配管では厚くするほど t_s が室温に近づき安全)。

使い方
------
>>> from hvactools import insulation as ins
>>> ins.heat_loss(d_pipe_mm=60, thickness_mm=25, t_fluid=7, t_air=27, lam=0.04)
>>> ins.min_thickness_for_dew(d_pipe_mm=60, t_fluid=7, t_air=27, rh=70)
>>> ins.economic_thickness(...)

制約
----
定常・1次元(半径方向)の概算です。支持金物のヒートブリッジ・継手・
施工の隙間は別途割増してください。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .moist_air import MoistAirState
from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import ResultBase

H_OUT_STILL = 9.0   # 静止空気中の外表面熱伝達率の目安 [W/(m²·K)]


def _resistances(d_pipe_mm, thickness_mm, lam, h_out):
    """管外半径・保温外半径・保温層抵抗・表面抵抗(単位長さ)を返す。"""
    r1 = d_pipe_mm / 2 / 1000       # 管外半径 [m]
    r2 = r1 + thickness_mm / 1000   # 保温外半径 [m]
    r_ins = math.log(r2 / r1) / (2 * math.pi * lam)   # [m·K/W]
    r_surf = 1.0 / (2 * math.pi * r2 * h_out)          # [m·K/W]
    return r1, r2, r_ins, r_surf


def heat_loss(d_pipe_mm: float, thickness_mm: float, t_fluid: float,
              t_air: float, lam: float = 0.04, h_out: float = H_OUT_STILL
              ) -> dict:
    """保温配管の単位長さ放熱損失と表面温度を計算する。

    Returns
    -------
    dict : 熱損失 [W/m]・表面温度 [°C]・保温なし比の削減率。
    """
    r1, r2, r_ins, r_surf = _resistances(d_pipe_mm, thickness_mm, lam, h_out)
    dt = t_fluid - t_air
    q_per_m = dt / (r_ins + r_surf)          # [W/m](符号は流体が高温で正)
    # 表面温度: 表面抵抗にかかる温度差ぶん t_air 側から戻す
    t_surface = t_air + q_per_m * r_surf
    # 保温なし(管表面=流体温度に近い)との比較
    q_bare = dt / (1.0 / (2 * math.pi * r1 * h_out))
    return {
        "熱損失 [W/m]": round(q_per_m, 2),
        "表面温度 [°C]": round(t_surface, 2),
        "保温外径 [mm]": round(r2 * 2000, 1),
        "保温なし熱損失 [W/m]": round(q_bare, 1),
        "削減率 [%]": round((1 - abs(q_per_m) / abs(q_bare)) * 100, 1),
    }


def surface_temperature(d_pipe_mm: float, thickness_mm: float, t_fluid: float,
                        t_air: float, lam: float = 0.04,
                        h_out: float = H_OUT_STILL) -> float:
    """保温外表面の温度 [°C] を返す(防露判定用)。"""
    return heat_loss(d_pipe_mm, thickness_mm, t_fluid, t_air, lam, h_out)["表面温度 [°C]"]


def min_thickness_for_dew(d_pipe_mm: float, t_fluid: float, t_air: float,
                          rh: float, lam: float = 0.04,
                          h_out: float = H_OUT_STILL, margin_k: float = 1.0,
                          max_mm: float = 150.0) -> dict:
    """表面温度を露点+余裕以上に保つ最小保温厚 [mm] を求める(冷配管)。

    Parameters
    ----------
    rh : float
        室内相対湿度 [%](露点の算定に使用)。
    margin_k : float
        露点に対する安全余裕 [K]。
    max_mm : float
        探索する最大厚さ [mm]。

    Returns
    -------
    dict : 露点・最小厚さ・その時の表面温度。
    """
    air = MoistAirState.from_rh(t_air, rh)
    t_dew = air.tdp
    target = t_dew + margin_k
    # 冷たい配管(t_fluid < t_air)で表面温度は厚くするほど t_air に近づく
    for th in np.arange(5, max_mm + 0.1, 1.0):
        t_s = surface_temperature(d_pipe_mm, float(th), t_fluid, t_air, lam, h_out)
        if t_s >= target:
            return {
                "露点 [°C]": round(t_dew, 2),
                "目標表面温度 [°C]": round(target, 2),
                "最小保温厚 [mm]": float(th),
                "その時の表面温度 [°C]": round(t_s, 2),
            }
    return {
        "露点 [°C]": round(t_dew, 2),
        "目標表面温度 [°C]": round(target, 2),
        "最小保温厚 [mm]": None,
        "備考": f"{max_mm}mm でも露点+{margin_k}K に届かず(h_out・λ を再検討)",
    }


@dataclass
class EconomicResult(ResultBase):
    """economic_thickness() の結果。

    経済保温厚は比較候補からの「選択」であり合否ではないため verdict は
    持たない(防露の合否は :mod:`hvactools.condensation` 側で判定する)。
    """

    table: pd.DataFrame
    optimal_mm: float
    params: dict

    def summary(self) -> pd.DataFrame:
        """経済保温厚とその厚さでのコスト内訳(項目/値/単位)。"""
        opt = self.table.loc[self.table["保温厚 [mm]"] == self.optimal_mm].iloc[0]
        years = self.params["years"]
        return pd.DataFrame([
            {"項目": "経済保温厚", "値": self.optimal_mm, "単位": "mm"},
            {"項目": "熱損失(経済厚)", "値": opt["熱損失 [W/m]"], "単位": "W/m"},
            {"項目": f"熱損失コスト({years}年累計)", "値": opt["熱損失コスト [円/m]"], "単位": "円/m"},
            {"項目": "年間熱損失コスト", "値": round(opt["熱損失コスト [円/m]"] / years, 0), "単位": "円/(m·年)"},
            {"項目": "保温材コスト(材工共)", "値": opt["保温材コスト [円/m]"], "単位": "円/m"},
            {"項目": f"合計コスト({years}年累計・最小)", "値": opt["合計コスト [円/m]"], "単位": "円/m"},
            {"項目": "評価年数", "値": years, "単位": "年"},
        ])


def economic_thickness(d_pipe_mm: float, t_fluid: float, t_air: float,
                       lam: float = 0.04, h_out: float = H_OUT_STILL,
                       hours_per_year: float = 8760.0, years: int = 10,
                       energy_price_per_kwh: float = 25.0, cop: float = 1.0,
                       insulation_cost_per_m3: float = 60000.0,
                       thickness_range=(10, 20, 25, 30, 40, 50, 75, 100)
                       ) -> EconomicResult:
    """保温材コストと放熱損失(熱の金額)の合計を最小化する厚さを求める。

    Parameters
    ----------
    cop : float
        年間コスト = 熱損失[kWh] × 単価 ÷ cop で計算する換算係数。冷熱の場合は
        放熱損失を打ち消すのに要する電力の COP を与える。温熱でボイラ効率 η
        なら、その効率 η をそのまま cop に与える(annual_kwh = 熱損失/η =
        必要燃料エネルギー、となるため)。1/η ではないので注意。
    insulation_cost_per_m3 : float
        保温材の材工共 単価 [円/m³]。
    thickness_range : tuple
        比較する保温厚 [mm]。

    Returns
    -------
    EconomicResult
    """
    r1 = d_pipe_mm / 2 / 1000
    rows = []
    for th in thickness_range:
        hl = heat_loss(d_pipe_mm, float(th), t_fluid, t_air, lam, h_out)
        q_wm = abs(hl["熱損失 [W/m]"])
        # 熱損失の年間コスト [円/(m·年)]
        annual_kwh = q_wm / 1000 * hours_per_year / cop
        heat_cost = annual_kwh * energy_price_per_kwh * years
        # 保温材体積 [m³/m] = 円環断面積
        r2 = r1 + th / 1000
        vol = math.pi * (r2 ** 2 - r1 ** 2)
        ins_cost = vol * insulation_cost_per_m3
        rows.append({
            "保温厚 [mm]": th,
            "熱損失 [W/m]": round(q_wm, 2),
            "熱損失コスト [円/m]": round(heat_cost, 0),
            "保温材コスト [円/m]": round(ins_cost, 0),
            "合計コスト [円/m]": round(heat_cost + ins_cost, 0),
        })
    df = pd.DataFrame(rows)
    optimal = df.loc[df["合計コスト [円/m]"].idxmin(), "保温厚 [mm]"]
    return EconomicResult(table=df, optimal_mm=float(optimal),
                          params=dict(years=years, cop=cop))


def plot_economic(result: EconomicResult) -> go.Figure:
    """保温厚に対する 熱損失コスト・保温材コスト・合計 を描く。"""
    df = result.table
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["保温厚 [mm]"], y=df["熱損失コスト [円/m]"],
                             mode="lines+markers", name="熱損失コスト",
                             line=dict(color=COLORS["point"], width=2)))
    fig.add_trace(go.Scatter(x=df["保温厚 [mm]"], y=df["保温材コスト [円/m]"],
                             mode="lines+markers", name="保温材コスト",
                             line=dict(color=COLORS["saturation"], width=2)))
    fig.add_trace(go.Scatter(x=df["保温厚 [mm]"], y=df["合計コスト [円/m]"],
                             mode="lines+markers", name="合計コスト",
                             line=dict(color=COLORS["cycle"], width=3)))
    fig.add_vline(x=result.optimal_mm, line_color=COLORS["series"][2],
                  line_dash="dash",
                  annotation_text=f"経済厚 {result.optimal_mm:.0f}mm")
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"経済保温厚({result.params['years']}年累計コスト最小)",
        xaxis_title="保温厚 [mm]", yaxis_title="コスト [円/m]",
        legend=LEGEND_TOP)
    return fig
