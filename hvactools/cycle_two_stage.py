"""
cycle_two_stage — 二段圧縮(フラッシュタンク・エコノマイザ)サイクル
=====================================================================

中間圧のフラッシュタンク(気液分離器)で発生した飽和蒸気を高段圧縮機の
吸入に注入(ガスインジェクション)する、標準的な二段圧縮一段膨張
サイクルを計算するモジュールです。

適用場面
--------
- 低温冷凍(蒸発 -30〜-40°C)や寒冷地暖房など、圧力比が大きい条件
- R32 などで吐出温度を下げたい場合(中間冷却の効果)
- 単段(cycle.RefrigerationCycle)との比較で採否を判断する

サイクル構成と状態点
--------------------
    1 : 蒸発器出口(過熱蒸気)          → 低段圧縮機へ
    2 : 低段圧縮機出口(中間圧)
    3 : 混合点(2 とフラッシュタンクの飽和蒸気 9 が混合)→ 高段圧縮機へ
    4 : 高段圧縮機出口(凝縮圧)
    5 : 凝縮器出口(過冷却液)
    6 : 第一膨張弁出口(中間圧・二相)  → フラッシュタンクへ
    8 : フラッシュタンクの飽和液(Q=0)  → 第二膨張弁へ
    9 : フラッシュタンクの飽和蒸気(Q=1)→ 混合点へ(インジェクション)
    7 : 第二膨張弁出口(蒸発圧・二相)  → 蒸発器へ

質量収支(蒸発器側流量を 1 とする):
    フラッシュタンク入口の乾き度 x6 に対して
    高段流量 m_high = 1 / (1 − x6)、インジェクション量 = m_high − 1

性能指標:
    冷房COP = (h1 − h7) / [ (h2 − h1) + m_high·(h4 − h3) ]

中間圧の目安は幾何平均 √(Pe·Pc)。厳密な最適値は optimize_p_mid() で
探索できる(COP は中間圧に対してなだらかな山になる)。

使い方
------
>>> from hvactools.cycle_two_stage import TwoStageCycle
>>> ts = TwoStageCycle("R410A", t_evap=-30, t_cond=40)
>>> ts.summary()
>>> ts.compare_with_single_stage()   # 単段との比較表
>>> ts.plot_ph()                     # p-h線図
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

from .cycle import RefrigerationCycle, _T0
from .props import p_sat, quality as _quality, t_sat


@dataclass
class TwoStageCycle:
    """フラッシュタンク式二段圧縮サイクル。

    Parameters
    ----------
    refrigerant : str
        冷媒名(CoolProp 名)。
    t_evap, t_cond : float
        蒸発温度・凝縮温度 [°C](定義は RefrigerationCycle と同じ)。
    p_mid : float, optional
        中間圧力 [Pa]。省略時は幾何平均 √(Pe·Pc)。
    superheat, subcool : float
        過熱度・過冷却度 [K]。
    eta_low, eta_high : float
        低段・高段圧縮機の断熱効率 [-]。
    capacity_kw : float
        冷凍能力 [kW]。
    """

    refrigerant: str
    t_evap: float
    t_cond: float
    p_mid: float | None = None
    superheat: float = 5.0
    subcool: float = 5.0
    eta_low: float = 0.75
    eta_high: float = 0.75
    capacity_kw: float = 10.0

    # 計算結果(post_init で設定)
    states: dict = field(init=False, repr=False)
    m_high: float = field(init=False)  # 高段流量(蒸発器側=1 基準)[-]

    def __post_init__(self) -> None:
        ref = self.refrigerant
        p_e = p_sat(self.t_evap, ref, line="dew")
        p_c = p_sat(self.t_cond, ref, line="bubble")
        if self.p_mid is None:
            self.p_mid = float(np.sqrt(p_e * p_c))
        if not (p_e < self.p_mid < p_c):
            raise ValueError("中間圧は蒸発圧と凝縮圧の間で指定してください。")

        st = {}
        # 1: 蒸発器出口(過熱)
        t_dew_e = t_sat(p_e, ref, line="dew") + _T0
        if self.superheat > 1e-9:
            st[1] = dict(P=p_e, T=t_dew_e + self.superheat)
            st[1]["h"] = PropsSI("H", "P", p_e, "T", st[1]["T"], ref)
            st[1]["s"] = PropsSI("S", "P", p_e, "T", st[1]["T"], ref)
        else:
            st[1] = dict(P=p_e, T=t_dew_e,
                         h=PropsSI("H", "P", p_e, "Q", 1, ref),
                         s=PropsSI("S", "P", p_e, "Q", 1, ref))

        # 2: 低段圧縮(等エントロピー→断熱効率補正)
        h2s = PropsSI("H", "P", self.p_mid, "S", st[1]["s"], ref)
        h2 = st[1]["h"] + (h2s - st[1]["h"]) / self.eta_low
        st[2] = dict(P=self.p_mid, h=h2,
                     T=PropsSI("T", "P", self.p_mid, "H", h2, ref),
                     s=PropsSI("S", "P", self.p_mid, "H", h2, ref))

        # 5: 凝縮器出口(過冷却)
        t_bub_c = t_sat(p_c, ref, line="bubble") + _T0
        if self.subcool > 1e-9:
            st[5] = dict(P=p_c, T=t_bub_c - self.subcool)
            st[5]["h"] = PropsSI("H", "P", p_c, "T", st[5]["T"], ref)
        else:
            st[5] = dict(P=p_c, T=t_bub_c, h=PropsSI("H", "P", p_c, "Q", 0, ref))

        # 6: 第一膨張弁出口(中間圧・二相)→ フラッシュタンク
        h6 = st[5]["h"]
        # 二相域外(状態6が過冷却液等)は props.quality() が番兵値 -1.0 を
        # NaN にして返す。x6 が 0〜1 の外だと質量収支 1/(1-x6) が物理的に
        # 不可能な値になり、誤った COP が黙って計算されてしまうため弾く。
        # 発生条件の例: t_sat(p_mid) > t_cond − subcool(中間圧が高すぎる)。
        x6 = _quality(self.p_mid, h6, ref)
        if not (0.0 <= x6 < 1.0):
            raise ValueError(
                f"中間圧 {self.p_mid / 1e6:.3f} MPa が過冷却度 {self.subcool} K と"
                "整合しません(第一膨張弁出口の状態6が二相域外です)。"
                "中間圧を下げるか過冷却度を小さくしてください。"
            )
        st[6] = dict(P=self.p_mid, h=h6, x=x6,
                     T=PropsSI("T", "P", self.p_mid, "H", h6, ref))
        # 8/9: フラッシュタンクの飽和液・飽和蒸気
        st[8] = dict(P=self.p_mid, h=PropsSI("H", "P", self.p_mid, "Q", 0, ref),
                     T=t_sat(self.p_mid, ref, line="bubble") + _T0)
        st[9] = dict(P=self.p_mid, h=PropsSI("H", "P", self.p_mid, "Q", 1, ref),
                     T=t_sat(self.p_mid, ref, line="dew") + _T0)

        # 質量収支: 蒸発器側 1、高段 m_high = 1/(1-x6)
        self.m_high = 1.0 / (1.0 - x6)
        m_inj = self.m_high - 1.0

        # 3: 混合点(低段吐出 + インジェクション蒸気)
        h3 = (1.0 * st[2]["h"] + m_inj * st[9]["h"]) / self.m_high
        st[3] = dict(P=self.p_mid, h=h3,
                     T=PropsSI("T", "P", self.p_mid, "H", h3, ref),
                     s=PropsSI("S", "P", self.p_mid, "H", h3, ref))

        # 4: 高段圧縮
        h4s = PropsSI("H", "P", p_c, "S", st[3]["s"], ref)
        h4 = h3 + (h4s - h3) / self.eta_high
        st[4] = dict(P=p_c, h=h4, T=PropsSI("T", "P", p_c, "H", h4, ref))

        # 7: 第二膨張弁出口(蒸発圧)
        st[7] = dict(P=p_e, h=st[8]["h"],
                     T=PropsSI("T", "P", p_e, "H", st[8]["h"], ref),
                     x=_quality(p_e, st[8]["h"], ref))
        self.states = st

    # ------------------------------------------------------------------
    @property
    def cop_cooling(self) -> float:
        """冷房COP [-]"""
        st = self.states
        q_e = st[1]["h"] - st[7]["h"]
        w = (st[2]["h"] - st[1]["h"]) + self.m_high * (st[4]["h"] - st[3]["h"])
        return q_e / w

    @property
    def cop_heating(self) -> float:
        """暖房COP [-](凝縮器放熱基準)"""
        st = self.states
        q_c = self.m_high * (st[4]["h"] - st[5]["h"])
        w = (st[2]["h"] - st[1]["h"]) + self.m_high * (st[4]["h"] - st[3]["h"])
        return q_c / w

    @property
    def discharge_temp(self) -> float:
        """高段吐出温度 [°C]"""
        return self.states[4]["T"] - _T0

    @property
    def compressor_power_kw(self) -> float:
        """圧縮動力合計 [kW]"""
        st = self.states
        m_low = self.capacity_kw * 1e3 / (st[1]["h"] - st[7]["h"])  # kg/s
        w = (st[2]["h"] - st[1]["h"]) + self.m_high * (st[4]["h"] - st[3]["h"])
        return m_low * w / 1e3

    def summary(self) -> pd.DataFrame:
        """主要性能値の一覧表。"""
        st = self.states
        rows = [
            ("冷媒", self.refrigerant, ""),
            ("蒸発温度 / 凝縮温度", f"{self.t_evap} / {self.t_cond}", "°C"),
            ("中間圧力", round(self.p_mid / 1e6, 3), "MPa"),
            ("中間飽和温度", round(st[8]["T"] - _T0, 1), "°C"),
            ("インジェクション比(高段/低段流量)", round(self.m_high, 3), "-"),
            ("冷房COP", round(self.cop_cooling, 3), "-"),
            ("暖房COP", round(self.cop_heating, 3), "-"),
            ("圧縮動力(低段+高段)", round(self.compressor_power_kw, 2), "kW"),
            ("高段吐出温度", round(self.discharge_temp, 1), "°C"),
            ("低段吐出温度", round(st[2]["T"] - _T0, 1), "°C"),
        ]
        return pd.DataFrame(rows, columns=["項目", "値", "単位"])

    # ------------------------------------------------------------------
    def compare_with_single_stage(self) -> pd.DataFrame:
        """同条件の単段サイクルと COP・吐出温度を比較する。

        比較行は列ごとに単位・符号規約が異なるため、行を分けて明示する:

        - 「差(二段−単段)」: 各列の単位そのままの差分。
          COP は正が改善、圧縮動力 [kW]・吐出温度 [°C] は負が改善。
        - 「COP改善率 [%]」「動力削減率 [%]」: いずれも正が改善。
          吐出温度は比率に意味がないため差 [K] のみ(上の行を参照)。
        """
        single = RefrigerationCycle(
            self.refrigerant, self.t_evap, self.t_cond,
            superheat=self.superheat, subcool=self.subcool,
            eta_isentropic=self.eta_low, capacity_kw=self.capacity_kw,
        )
        rows = [
            {"方式": "単段", "冷房COP [-]": round(single.cop_cooling, 3),
             "圧縮動力 [kW]": round(single.compressor_power_kw, 2),
             "吐出温度 [°C]": round(single.discharge_temp, 1)},
            {"方式": "二段(エコノマイザ)", "冷房COP [-]": round(self.cop_cooling, 3),
             "圧縮動力 [kW]": round(self.compressor_power_kw, 2),
             "吐出温度 [°C]": round(self.discharge_temp, 1)},
        ]
        df = pd.DataFrame(rows).set_index("方式")
        # 差分行: 列の単位のままの差(COPは正=改善、動力・吐出温度は負=改善)
        df.loc["差(二段−単段)"] = [
            round(self.cop_cooling - single.cop_cooling, 3),
            round(self.compressor_power_kw - single.compressor_power_kw, 2),
            round(self.discharge_temp - single.discharge_temp, 1),
        ]
        # 改善率行: いずれも「正 = 二段が有利」に符号を統一。
        # 吐出温度の比率表示は誤解を招くため "-"(差分行の [K] を見る)。
        df.loc["COP改善率 [%](正=改善)"] = [
            round((self.cop_cooling / single.cop_cooling - 1) * 100, 1), "-", "-",
        ]
        df.loc["動力削減率 [%](正=改善)"] = [
            "-",
            round((1 - self.compressor_power_kw / single.compressor_power_kw) * 100, 1),
            "-",
        ]
        return df

    def plot_ph(self, ax=None, figsize=(9, 6)):
        """二段サイクルの p-h 線図(matplotlib)。"""
        import matplotlib.pyplot as plt
        from .cycle_plot import draw_saturation_dome, format_ph_axes
        from .plot_style import COLORS, ensure_japanese_font

        ensure_japanese_font()
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        h_liq, p_liq, h_vap, p_vap = draw_saturation_dome(ax, self.refrigerant)

        st = self.states
        # 経路: 1→2→3→4→5→6、フラッシュタンク 6→(8→7→1 液側 / 9→3 蒸気側)
        def hp(*keys):
            return ([st[k]["h"] / 1e3 for k in keys],
                    [st[k]["P"] / 1e6 for k in keys])

        h, p = hp(1, 2, 3, 4, 5, 6)
        ax.plot(h, p, color=COLORS["cycle"], lw=2.0, label="二段サイクル(主経路)")
        h, p = hp(8, 7, 1)
        ax.plot(h, p, color=COLORS["cycle"], lw=2.0)
        h, p = hp(6, 9, 3)
        ax.plot(h, p, color=COLORS["series"][2], lw=1.6, linestyle="--",
                label="インジェクション蒸気")
        for k in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            ax.plot(st[k]["h"] / 1e3, st[k]["P"] / 1e6, "o",
                    color=COLORS["point"], ms=6)
            ax.annotate(str(k), (st[k]["h"] / 1e3, st[k]["P"] / 1e6),
                        textcoords="offset points", xytext=(6, 6),
                        fontsize=10, fontweight="bold", color=COLORS["point"])
        format_ph_axes(ax)
        h_max = max(max(h_vap), st[4]["h"] / 1e3)  # 高段吐出点まで必ず入れる
        ax.set_xlim(min(h_liq) - 20, h_max + 40)
        ax.set_ylim(st[1]["P"] / 1e6 / 3, st[4]["P"] / 1e6 * 2)
        ax.set_title(
            f"二段圧縮サイクル: {self.refrigerant}  蒸発{self.t_evap}°C / "
            f"凝縮{self.t_cond}°C  COP={self.cop_cooling:.2f}"
        )
        ax.legend(loc="upper left", frameon=False)
        return ax


def optimize_p_mid(refrigerant: str, t_evap: float, t_cond: float,
                   n: int = 40, **kwargs) -> pd.DataFrame:
    """中間圧を振って COP の変化を計算する(最適中間圧の探索)。

    Returns
    -------
    pandas.DataFrame
        中間圧 [MPa]・中間飽和温度 [°C]・冷房COP。
        幾何平均 √(Pe·Pc) との比較列つき。
    """
    p_e = p_sat(t_evap, refrigerant, line="dew")
    p_c = p_sat(t_cond, refrigerant, line="bubble")
    rows = []
    for pm in np.linspace(p_e * 1.15, p_c * 0.85, n):
        try:
            ts = TwoStageCycle(refrigerant, t_evap, t_cond, p_mid=float(pm), **kwargs)
            rows.append({
                "中間圧 [MPa]": pm / 1e6,
                "中間飽和温度 [°C]": round(ts.states[8]["T"] - _T0, 1),
                "冷房COP [-]": ts.cop_cooling,
            })
        except Exception:
            continue
    if not rows:
        raise ValueError(
            f"{refrigerant} 蒸発{t_evap}°C/凝縮{t_cond}°C では、走査した全ての"
            "中間圧で二段サイクルが成立しませんでした。過冷却度など条件を"
            "見直してください。"
        )
    df = pd.DataFrame(rows)
    df["幾何平均比 Pm/√(PePc)"] = df["中間圧 [MPa]"] / (np.sqrt(p_e * p_c) / 1e6)
    return df
