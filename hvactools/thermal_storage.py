"""
thermal_storage — 蓄熱槽のサイジングとピークシフト運転
=========================================================

水蓄熱・氷蓄熱の槽容量を負荷から求め、夜間に蓄熱して昼間ピークを削る
運転をシミュレーションするモジュールです。デマンド(最大電力)削減と、
時間帯別電力単価による経済効果を評価し、:mod:`hvactools.lcc` に接続できます。

蓄熱の考え方(1年後の自分へ)
------------------------------
- 水蓄熱: 顕熱のみ。有効容量 Q = ρ·c·V·ΔT。ΔT=5〜8K が実務目安で、
  取り出せる温度差が小さいと巨大な槽が要る(これが弱点)。
- 氷蓄熱: 潜熱(融解熱 334 kJ/kg)を使うため水蓄熱より遥かに小さい槽で済む。
  IPF(氷充填率)ぶんだけ顕熱も加わる。ただし製氷は蒸発温度が低く COP が
  落ちる(製氷 COP は冷水 COP の 0.6〜0.7 目安)。

ピークシフト:
    昼の冷房負荷の一部を夜間の蓄熱でまかなうと、昼の電力(デマンド)が減る。
    デマンド料金(契約電力×単価)と、夜間の安い従量単価の差で得をする。

使い方
------
>>> from hvactools import thermal_storage as ts
>>> tank = ts.size_tank(storage_kwh=800, mode="ice")
>>> res = ts.peak_shift(hourly_load_kw, storage_kwh=800, ...)
>>> res.summary(); ts.plot_operation(res)

制約
----
槽の熱ロス・成層の崩れ・製氷効率の低下などは簡易に扱います。詳細設計は
メーカーの蓄熱システム資料によります。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

from .constants import (WATER_DENSITY as RHO_W, WATER_CP as CP_W,
                        ICE_LATENT_HEAT as LATENT_ICE)
from .results import ResultBase
from .validation import require_in, require_positive


def size_tank(storage_kwh: float, mode: str = "water", delta_t: float = 7.0,
              ipf: float = 0.3) -> dict:
    """必要蓄熱量から槽容量 [m³] を求める。

    Parameters
    ----------
    storage_kwh : float
        蓄えたい熱量 [kWh]。
    mode : {"water", "ice"}
        水蓄熱か氷蓄熱か。
    delta_t : float
        水蓄熱の利用温度差 [K](水蓄熱のみ)。
    ipf : float
        氷充填率 [-](氷蓄熱のみ。槽水量に対する氷の割合)。

    Returns
    -------
    dict : 槽容量・体積あたり蓄熱密度など。
    """
    q_kj = storage_kwh * 3600.0
    require_in(mode, "mode", ("water", "ice"))
    if mode == "water":
        require_positive(delta_t, "利用温度差 delta_t", "K")
        vol = q_kj / (RHO_W * CP_W * delta_t)
        density = storage_kwh / vol
        note = f"利用温度差 {delta_t}K の顕熱蓄熱"
    else:  # "ice"
        if ipf <= 0 and delta_t <= 0:
            raise ValueError("氷蓄熱は ipf か delta_t の少なくとも一方を正にしてください。")
        # 単位体積あたり: 潜熱(IPF ぶん) + 顕熱(利用温度差ぶん)
        q_per_m3 = RHO_W * (ipf * LATENT_ICE + CP_W * delta_t) / 3600.0  # kWh/m³
        vol = storage_kwh / q_per_m3
        density = q_per_m3
        note = f"IPF {ipf:.0%} の潜熱蓄熱(水蓄熱比 約{density/(RHO_W*CP_W*delta_t/3600):.0f}倍コンパクト)"
    return {
        "方式": "水蓄熱" if mode == "water" else "氷蓄熱",
        "必要蓄熱量 [kWh]": storage_kwh,
        "槽容量 [m³]": round(vol, 1),
        "蓄熱密度 [kWh/m³]": round(density, 2),
        "備考": note,
    }


@dataclass
class PeakShiftResult(ResultBase):
    """peak_shift() の結果。

    ピークシフトは削減効果の試算(効果の大小は投資判断=lcc 側の領域)で
    合否ではないため verdict は持たない。
    """

    schedule: pd.DataFrame   # 時刻別の負荷・蓄熱運転・チラー電力・槽残量
    params: dict

    def summary(self) -> pd.DataFrame:
        s = self.schedule
        base_load_peak = s["負荷 [kW]"].max()
        # ピーク削減は「電力同士」で比較する(熱負荷kWと電力kWの直接比較は
        # COP倍だけ過大になる)。無蓄熱時の電力ピークは load.max()/cop_day。
        base_power_peak = self.params["base_peak_power"]
        shift_peak = s["チラー電力 [kW]"].max()
        return pd.DataFrame([
            {"項目": "蓄熱なしの昼ピーク負荷", "値": round(base_load_peak, 1), "単位": "kW"},
            {"項目": "蓄熱なしの電力ピーク", "値": round(base_power_peak, 1), "単位": "kW"},
            {"項目": "蓄熱運転後の最大電力", "値": round(shift_peak, 1), "単位": "kW"},
            {"項目": "ピーク削減量(電力)", "値": round(base_power_peak - shift_peak, 1), "単位": "kW"},
            {"項目": "1日の電気料金(蓄熱あり)", "値": round(self.params["cost_shift"], 0), "単位": "円/日"},
            {"項目": "1日の電気料金(蓄熱なし)", "値": round(self.params["cost_base"], 0), "単位": "円/日"},
            {"項目": "1日の削減額", "値": round(self.params["cost_base"] - self.params["cost_shift"], 0), "単位": "円/日"},
        ])


def peak_shift(
    hourly_load_kw,
    storage_kwh: float,
    chiller_capacity_kw: float,
    cop_day: float = 4.0, cop_night: float = 3.0,
    night_hours=(22, 23, 0, 1, 2, 3, 4, 5, 6, 7),
    price_day: float = 25.0, price_night: float = 13.0,
    demand_charge: float = 1700.0,
) -> PeakShiftResult:
    """夜間蓄熱によるピークシフト運転をシミュレーションする。

    夜間時間帯は「負荷対応+蓄熱」、昼間は「負荷を蓄熱で補い、残りをチラー」
    という単純な運転ロジックで、時刻別のチラー電力を計算します。

    Parameters
    ----------
    hourly_load_kw : array-like(長さ24)
        時刻別の冷房負荷 [kW](0時〜23時)。
    storage_kwh : float
        蓄熱容量 [kWh](利用可能な熱量)。
    chiller_capacity_kw : float
        チラーの冷凍能力 [kW]。
    cop_day, cop_night : float
        昼・夜(製氷)の COP [-]。氷蓄熱は夜の方が低いのが普通。
    night_hours : tuple
        夜間(蓄熱・安価単価)の時刻。
    price_day, price_night : float
        昼・夜の従量電力単価 [円/kWh]。
    demand_charge : float
        契約電力の基本料金単価 [円/kW/月]。日割り換算(/30)で効果に加算。

    Returns
    -------
    PeakShiftResult
    """
    load = np.asarray(hourly_load_kw, float)
    if len(load) != 24:
        raise ValueError("hourly_load_kw は24要素(時刻別)で渡してください。")

    soc = 0.0  # 槽残量 [kWh]
    rows = []
    for h in range(24):
        is_night = h in night_hours
        cop = cop_night if is_night else cop_day
        q_load = load[h]

        if is_night:
            # 負荷に対応しつつ、余力で蓄熱(槽が満タンになるまで)
            charge = min(chiller_capacity_kw - min(q_load, chiller_capacity_kw),
                         storage_kwh - soc)
            charge = max(0.0, charge)
            q_chiller = min(q_load, chiller_capacity_kw) + charge
            soc += charge
            discharge = 0.0
        else:
            # 昼: まず槽から放熱、足りない分をチラー
            discharge = min(q_load, soc)
            soc -= discharge
            q_chiller = q_load - discharge
            charge = 0.0

        power = q_chiller / cop
        price = price_night if is_night else price_day
        rows.append({
            "時刻": h, "負荷 [kW]": round(q_load, 1),
            "蓄熱 [kW]": round(charge, 1), "放熱 [kW]": round(discharge, 1),
            "チラー熱量 [kW]": round(q_chiller, 1),
            "チラー電力 [kW]": round(power, 2),
            "槽残量 [kWh]": round(soc, 1),
            "電力料金 [円]": round(power * price, 0),
        })
    df = pd.DataFrame(rows)

    # 蓄熱なしケース(全負荷を昼夜の単価・COPでその場処理)
    base_cost = 0.0
    for h in range(24):
        cop = cop_night if h in night_hours else cop_day
        price = price_night if h in night_hours else price_day
        base_cost += load[h] / cop * price
    base_peak_power = load.max() / cop_day

    cost_shift = df["電力料金 [円]"].sum()
    # デマンド(最大電力)の日割り基本料金差も加味
    peak_shift_power = df["チラー電力 [kW]"].max()
    demand_saving = (base_peak_power - peak_shift_power) * demand_charge / 30
    cost_shift_total = cost_shift - demand_saving

    params = dict(cost_base=base_cost, cost_shift=cost_shift_total,
                  demand_saving=demand_saving, storage_kwh=storage_kwh,
                  base_peak_power=base_peak_power, peak_shift_power=peak_shift_power)
    return PeakShiftResult(schedule=df, params=params)


def plot_operation(result: PeakShiftResult) -> go.Figure:
    """時刻別の負荷・チラー電力・槽残量を描く。"""
    from plotly.subplots import make_subplots
    s = result.schedule
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=s["時刻"], y=s["負荷 [kW]"], name="冷房負荷",
                         marker_color=COLORS["isotherm"]), secondary_y=False)
    fig.add_trace(go.Scatter(x=s["時刻"], y=s["チラー熱量 [kW]"], name="チラー処理熱量",
                             mode="lines+markers", line=dict(color=COLORS["cycle"], width=2.5)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=s["時刻"], y=s["槽残量 [kWh]"], name="槽残量",
                             mode="lines", line=dict(color=COLORS["point"], width=2, dash="dot")),
                  secondary_y=True)
    fig.update_layout(
        **PLOTLY_LAYOUT, title="蓄熱ピークシフト運転(棒=負荷, 線=チラー処理・槽残量)",
        legend=LEGEND_TOP)
    fig.update_xaxes(title_text="時刻 [h]", dtick=2)
    fig.update_yaxes(title_text="熱量 [kW]", secondary_y=False)
    fig.update_yaxes(title_text="槽残量 [kWh]", secondary_y=True)
    return fig
