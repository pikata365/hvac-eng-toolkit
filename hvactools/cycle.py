"""
cycle — 蒸気圧縮式冷凍サイクルの計算
=====================================

CoolProp(冷媒物性ライブラリ)を用いて、単段の蒸気圧縮式冷凍サイクルの
状態点・性能値(COP、圧縮動力など)を計算するモジュールです。

計算モデル(前提条件)
----------------------
以下の 4 状態点からなる標準的な理論サイクル + 実機補正(断熱効率)を扱います。

    状態点 1 : 圧縮機入口(蒸発器出口。過熱度 superheat を考慮)
    状態点 2 : 圧縮機出口(等エントロピー圧縮後、断熱効率 eta_isentropic で補正)
    状態点 3 : 凝縮器出口(過冷却度 subcool を考慮)
    状態点 4 : 膨張弁出口(等エンタルピー膨張、h4 = h3)

    サイクル: 1 →(圧縮)→ 2 →(凝縮)→ 3 →(膨張)→ 4 →(蒸発)→ 1

- 圧力損失・熱損失は無視します(配管・熱交換器内で圧力一定)。
- 蒸発温度 t_evap は「蒸発圧力における露点(飽和蒸気温度)」、
  凝縮温度 t_cond は「凝縮圧力における沸点(飽和液温度)」として扱います。
  R410A のような非共沸混合冷媒(温度すべりあり)でも破綻しない定義です。
- 単位は SI を基本とし、入出力の温度は使いやすさのため摂氏 [°C] とします。

主要な性能指標の定義
--------------------
    冷凍効果          q_e   = h1 - h4                     [J/kg]
    圧縮仕事          w_comp = h2 - h1                    [J/kg]
    冷房COP           COP_c = q_e / w_comp                [-]
    暖房COP           COP_h = (h2 - h3) / w_comp = COP_c + 1 [-]
    冷媒循環量        m_dot = 冷凍能力 / q_e              [kg/s]
    圧縮動力          W     = m_dot * w_comp              [W]
    体積能力          VCC   = q_e / v1                    [J/m3](圧縮機サイズの目安)

改善検討に使える見方(例)
--------------------------
- 蒸発温度を 1 K 上げる(冷水温度を上げる・熱交換器を大きくする)と
  COP はおおむね 2〜4 % 改善します。→ cop_sensitivity() で定量化できます。
- 凝縮温度を 1 K 下げる(外気湿球に近づける・熱交換器の汚れを解消する)
  効果も同様に定量化できます。
- 吐出温度 t2 が高すぎる場合(目安 100〜120 °C 超)は油劣化リスクの示唆になります。

使い方
------
>>> from hvactools import RefrigerationCycle
>>> cyc = RefrigerationCycle("R410A", t_evap=5, t_cond=45,
...                          superheat=5, subcool=5,
...                          eta_isentropic=0.75, capacity_kw=10)
>>> cyc.summary()        # 性能値一覧(DataFrame)
>>> cyc.states_table()   # 状態点一覧(DataFrame)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

from .props import p_sat, quality as _quality, t_sat
from .validation import require_nonnegative, require_positive, require_range

# 摂氏 ⇔ ケルビン変換のオフセット
_T0 = 273.15


@dataclass
class StatePoint:
    """冷凍サイクル上の 1 つの状態点。

    Attributes
    ----------
    name : str
        状態点の名前(例: "1: 圧縮機入口")。
    T : float
        温度 [K]
    P : float
        圧力 [Pa]
    h : float
        比エンタルピー [J/kg]
    s : float
        比エントロピー [J/(kg·K)]
    quality : float
        乾き度 [-]。過熱蒸気・過冷却液など二相域外は NaN。
    """

    name: str
    T: float
    P: float
    h: float
    s: float
    quality: float = float("nan")

    @property
    def T_c(self) -> float:
        """温度 [°C]"""
        return self.T - _T0

    @property
    def P_mpa(self) -> float:
        """圧力 [MPa]"""
        return self.P / 1e6

    @property
    def h_kj(self) -> float:
        """比エンタルピー [kJ/kg]"""
        return self.h / 1e3


@dataclass
class RefrigerationCycle:
    """単段の蒸気圧縮式冷凍サイクル。

    Parameters
    ----------
    refrigerant : str
        冷媒名(CoolProp の流体名)。例: "R410A", "R32", "R134a",
        "R290"(プロパン), "R717"(アンモニア), "R744"(CO2, 亜臨界のみ)。
    t_evap : float
        蒸発温度 [°C](蒸発圧力での飽和蒸気温度=露点)。
    t_cond : float
        凝縮温度 [°C](凝縮圧力での飽和液温度=沸点)。
    superheat : float, default 5.0
        過熱度 [K]。圧縮機入口での過熱蒸気の度合い。
    subcool : float, default 5.0
        過冷却度 [K]。凝縮器出口での過冷却の度合い。
    eta_isentropic : float, default 0.75
        圧縮機の断熱効率(等エントロピー効率)[-]。
        実測がない場合、一般的なスクロール/ロータリでは 0.6〜0.8 程度。
    capacity_kw : float, default 10.0
        冷凍能力(蒸発器で汲み上げる熱量)[kW]。
        冷媒循環量と圧縮動力の絶対値の算出に使う。

    Raises
    ------
    ValueError
        t_evap >= t_cond、または凝縮温度が臨界温度以上の場合。

    Notes
    -----
    生成した瞬間に状態点 1〜4 が計算され、``.pt1``〜``.pt4`` および
    各種プロパティ(``cop_cooling`` など)で参照できます。
    """

    refrigerant: str
    t_evap: float
    t_cond: float
    superheat: float = 5.0
    subcool: float = 5.0
    eta_isentropic: float = 0.75
    capacity_kw: float = 10.0

    # 計算結果(__post_init__ で設定される)
    pt1: StatePoint = field(init=False, repr=False)
    pt2: StatePoint = field(init=False, repr=False)
    pt2s: StatePoint = field(init=False, repr=False)  # 等エントロピー圧縮の仮想点
    pt3: StatePoint = field(init=False, repr=False)
    pt4: StatePoint = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ref = self.refrigerant
        t_crit = PropsSI("Tcrit", ref) - _T0

        # --- 入力チェック(間違った入力で不可解な物性エラーになるのを防ぐ) ---
        if self.t_evap >= self.t_cond:
            raise ValueError(
                f"蒸発温度({self.t_evap}°C)は凝縮温度({self.t_cond}°C)より"
                "低くしてください。"
            )
        if self.t_cond >= t_crit:
            raise ValueError(
                f"凝縮温度({self.t_cond}°C)が {ref} の臨界温度({t_crit:.1f}°C)"
                "以上です。亜臨界サイクルとして計算できません"
                "(CO2 超臨界サイクル等は本モジュールの対象外)。"
            )
        require_positive(self.eta_isentropic, "断熱効率 eta_isentropic",
                         hint="0 < η ≤ 1 で指定してください")
        require_range(self.eta_isentropic, "断熱効率 eta_isentropic", 0.0, 1.0)
        # 負の過熱度・過冷却度は物理的に無意味(黙って0扱いにせず明示的にエラー)
        require_nonnegative(self.superheat, "過熱度 superheat", "K")
        require_nonnegative(self.subcool, "過冷却度 subcool", "K")

        # --- 圧力の決定 ---
        # 蒸発圧力: 蒸発温度を「飽和蒸気(dew, Q=1)の温度」とみなして決める
        # 凝縮圧力: 凝縮温度を「飽和液(bubble, Q=0)の温度」とみなして決める
        # (温度すべりのある混合冷媒でも一意に決まる定義)
        p_evap = p_sat(self.t_evap, ref, line="dew")
        p_cond = p_sat(self.t_cond, ref, line="bubble")

        # --- 状態点 1: 圧縮機入口(蒸発圧力、露点 + 過熱度) ---
        t_dew_e = t_sat(p_evap, ref, line="dew") + _T0  # 蒸発圧力での露点 [K]
        if self.superheat > 1e-9:
            T1 = t_dew_e + self.superheat
            h1 = PropsSI("H", "P", p_evap, "T", T1, ref)
            s1 = PropsSI("S", "P", p_evap, "T", T1, ref)
            x1 = float("nan")
        else:
            # 過熱度ゼロは飽和蒸気として扱う(P,T 指定だと二相域で解けないため)
            T1, x1 = t_dew_e, 1.0
            h1 = PropsSI("H", "P", p_evap, "Q", 1, ref)
            s1 = PropsSI("S", "P", p_evap, "Q", 1, ref)
        self.pt1 = StatePoint("1: 圧縮機入口", T1, p_evap, h1, s1, x1)

        # --- 状態点 2s: 等エントロピー圧縮(理論値) ---
        h2s = PropsSI("H", "P", p_cond, "S", s1, ref)
        T2s = PropsSI("T", "P", p_cond, "S", s1, ref)
        self.pt2s = StatePoint("2s: 等エントロピー圧縮", T2s, p_cond, h2s, s1)

        # --- 状態点 2: 実際の圧縮機出口(断熱効率で補正) ---
        # 断熱効率の定義: eta = (h2s - h1) / (h2 - h1)
        h2 = h1 + (h2s - h1) / self.eta_isentropic
        T2 = PropsSI("T", "P", p_cond, "H", h2, ref)
        s2 = PropsSI("S", "P", p_cond, "H", h2, ref)
        self.pt2 = StatePoint("2: 圧縮機出口", T2, p_cond, h2, s2)

        # --- 状態点 3: 凝縮器出口(凝縮圧力、沸点 − 過冷却度) ---
        t_bub_c = t_sat(p_cond, ref, line="bubble") + _T0  # 凝縮圧力での沸点 [K]
        if self.subcool > 1e-9:
            T3 = t_bub_c - self.subcool
            h3 = PropsSI("H", "P", p_cond, "T", T3, ref)
            s3 = PropsSI("S", "P", p_cond, "T", T3, ref)
            x3 = float("nan")
        else:
            T3, x3 = t_bub_c, 0.0
            h3 = PropsSI("H", "P", p_cond, "Q", 0, ref)
            s3 = PropsSI("S", "P", p_cond, "Q", 0, ref)
        self.pt3 = StatePoint("3: 凝縮器出口", T3, p_cond, h3, s3, x3)

        # --- 状態点 4: 膨張弁出口(等エンタルピー膨張) ---
        h4 = h3
        T4 = PropsSI("T", "P", p_evap, "H", h4, ref)
        s4 = PropsSI("S", "P", p_evap, "H", h4, ref)
        # 二相域外(極端な過冷却で状態4が過冷却液のままの場合など)は
        # props.quality() が番兵値 -1.0 を NaN に変換して返し、
        # states_table() では "-" 表示になる。
        x4 = _quality(p_evap, h4, ref)
        self.pt4 = StatePoint("4: 膨張弁出口", T4, p_evap, h4, s4, x4)

    # ------------------------------------------------------------------
    # 性能指標(プロパティ)
    # ------------------------------------------------------------------
    @property
    def refrigeration_effect(self) -> float:
        """冷凍効果 q_e = h1 - h4 [J/kg]"""
        return self.pt1.h - self.pt4.h

    @property
    def compression_work(self) -> float:
        """比圧縮仕事 w = h2 - h1 [J/kg]"""
        return self.pt2.h - self.pt1.h

    @property
    def cop_cooling(self) -> float:
        """冷房(冷凍)COP = 冷凍効果 / 圧縮仕事 [-]"""
        return self.refrigeration_effect / self.compression_work

    @property
    def cop_heating(self) -> float:
        """暖房COP = 凝縮放熱量 / 圧縮仕事 [-](理論上 冷房COP + 1)"""
        return (self.pt2.h - self.pt3.h) / self.compression_work

    @property
    def cop_carnot(self) -> float:
        """逆カルノーサイクルの冷房COP(理論上限)[-]。

        COP_carnot = T_evap / (T_cond - T_evap)  (絶対温度)
        実サイクルとの比(効率比 = COP / COP_carnot)が小さいほど
        改善余地が大きいと読める。
        """
        te, tc = self.t_evap + _T0, self.t_cond + _T0
        return te / (tc - te)

    @property
    def mass_flow(self) -> float:
        """冷媒循環量 m_dot [kg/s] = 冷凍能力 / 冷凍効果"""
        return self.capacity_kw * 1e3 / self.refrigeration_effect

    @property
    def compressor_power_kw(self) -> float:
        """圧縮動力 [kW] = 冷媒循環量 × 比圧縮仕事"""
        return self.mass_flow * self.compression_work / 1e3

    @property
    def condenser_heat_kw(self) -> float:
        """凝縮器放熱量 [kW](冷却塔・室外機の必要放熱能力の目安)"""
        return self.mass_flow * (self.pt2.h - self.pt3.h) / 1e3

    @property
    def pressure_ratio(self) -> float:
        """圧力比 P_cond / P_evap [-](大きいほど圧縮機に厳しい)"""
        return self.pt2.P / self.pt1.P

    @property
    def discharge_temp(self) -> float:
        """吐出温度 [°C](高すぎると冷凍機油の劣化リスク)"""
        return self.pt2.T_c

    @property
    def volumetric_capacity(self) -> float:
        """体積能力 [kJ/m3] = 冷凍効果 / 圧縮機入口比容積。

        同じ能力を出すのに必要な圧縮機押しのけ量の目安。
        冷媒比較(例: R410A → R32 代替検討)で有用。
        """
        v1 = 1.0 / PropsSI("D", "P", self.pt1.P, "H", self.pt1.h, self.refrigerant)
        return self.refrigeration_effect / v1 / 1e3

    # ------------------------------------------------------------------
    # 表形式の出力
    # ------------------------------------------------------------------
    def states_table(self) -> pd.DataFrame:
        """状態点 1〜4(および 2s)の一覧表を返す。"""
        rows = []
        for pt in (self.pt1, self.pt2s, self.pt2, self.pt3, self.pt4):
            rows.append(
                {
                    "状態点": pt.name,
                    "温度 [°C]": round(pt.T_c, 2),
                    "圧力 [MPa]": round(pt.P_mpa, 4),
                    "比エンタルピー [kJ/kg]": round(pt.h_kj, 2),
                    "比エントロピー [kJ/(kg·K)]": round(pt.s / 1e3, 4),
                    "乾き度 [-]": round(pt.quality, 3) if not np.isnan(pt.quality) else "-",
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        """主要性能値の一覧表を返す。

        「値を見て課題に気づく」ための代表指標をまとめています。
        """
        rows = [
            ("冷媒", self.refrigerant, ""),
            ("蒸発温度", self.t_evap, "°C"),
            ("凝縮温度", self.t_cond, "°C"),
            ("過熱度", self.superheat, "K"),
            ("過冷却度", self.subcool, "K"),
            ("断熱効率", self.eta_isentropic, "-"),
            ("冷凍能力", self.capacity_kw, "kW"),
            ("冷房COP", round(self.cop_cooling, 3), "-"),
            ("暖房COP", round(self.cop_heating, 3), "-"),
            ("カルノーCOP(理論上限)", round(self.cop_carnot, 3), "-"),
            ("効率比(冷房COP/カルノーCOP)", round(self.cop_cooling / self.cop_carnot, 3), "-"),
            ("圧縮動力", round(self.compressor_power_kw, 3), "kW"),
            ("凝縮器放熱量", round(self.condenser_heat_kw, 3), "kW"),
            ("冷媒循環量", round(self.mass_flow * 3600, 1), "kg/h"),
            ("圧力比", round(self.pressure_ratio, 3), "-"),
            ("吐出温度", round(self.discharge_temp, 1), "°C"),
            ("体積能力", round(self.volumetric_capacity, 0), "kJ/m³"),
        ]
        return pd.DataFrame(rows, columns=["項目", "値", "単位"])

    # ------------------------------------------------------------------
    # 描画(実装は cycle_plot.py に委譲)
    # ------------------------------------------------------------------
    def plot_ph(self, **kwargs):
        """p-h線図(モリエル線図)を matplotlib で描画する。

        引数は :func:`hvactools.cycle_plot.plot_ph` を参照。
        """
        from . import cycle_plot

        return cycle_plot.plot_ph(self, **kwargs)

    def plot_ph_plotly(self, **kwargs):
        """p-h線図を plotly でインタラクティブに描画する。

        引数は :func:`hvactools.cycle_plot.plot_ph_plotly` を参照。
        """
        from . import cycle_plot

        return cycle_plot.plot_ph_plotly(self, **kwargs)


# ---------------------------------------------------------------------------
# 感度分析・冷媒比較(改善検討用のユーティリティ)
# ---------------------------------------------------------------------------
def cop_sensitivity(
    refrigerant: str,
    t_evap_range=np.arange(-10, 16, 1.0),
    t_cond_range=np.arange(30, 61, 1.0),
    superheat: float = 5.0,
    subcool: float = 5.0,
    eta_isentropic: float = 0.75,
) -> pd.DataFrame:
    """蒸発温度 × 凝縮温度 を振って冷房COPを計算する(感度分析)。

    「蒸発温度をあと 2 K 上げられたら COP はどれだけ改善するか」
    「凝縮器の汚れで凝縮温度が 3 K 上がると COP はどれだけ悪化するか」
    といった改善・劣化の定量評価に使います。

    Parameters
    ----------
    refrigerant : str
        冷媒名(CoolProp 名)。
    t_evap_range, t_cond_range : array-like
        振りたい蒸発温度・凝縮温度 [°C] の列。
    superheat, subcool, eta_isentropic
        RefrigerationCycle と同じ意味の固定条件。

    Returns
    -------
    pandas.DataFrame
        行 = 蒸発温度、列 = 凝縮温度、値 = 冷房COP のマトリクス。
        計算不能な組合せ(t_evap >= t_cond 等)は NaN。

    Examples
    --------
    >>> df = cop_sensitivity("R32")
    >>> from hvactools.cycle_plot import plot_cop_map
    >>> plot_cop_map(df, refrigerant="R32")   # plotlyヒートマップ
    """
    data = {}
    for tc in t_cond_range:
        col = []
        for te in t_evap_range:
            try:
                cyc = RefrigerationCycle(
                    refrigerant, float(te), float(tc),
                    superheat=superheat, subcool=subcool,
                    eta_isentropic=eta_isentropic,
                )
                col.append(cyc.cop_cooling)
            except Exception:  # 物性計算不能な組合せ(te>=tc等)は NaN
                col.append(np.nan)
        data[round(float(tc), 2)] = col
    df = pd.DataFrame(data, index=[round(float(t), 2) for t in t_evap_range])
    df.index.name = "蒸発温度 [°C]"
    df.columns.name = "凝縮温度 [°C]"
    return df


def compare_refrigerants(
    refrigerants=("R410A", "R32", "R134a", "R290", "R1234yf"),
    t_evap: float = 5.0,
    t_cond: float = 45.0,
    superheat: float = 5.0,
    subcool: float = 5.0,
    eta_isentropic: float = 0.75,
    capacity_kw: float = 10.0,
) -> pd.DataFrame:
    """同一運転条件で複数冷媒の性能を比較する。

    冷媒転換(例: R410A → R32 / R290)の初期検討で、
    COP・圧力・吐出温度・体積能力の傾向を一覧で把握できます。
    ※ GWP 等の環境指標・安全区分は物性計算の範囲外のため含みません。

    Returns
    -------
    pandas.DataFrame
        冷媒を行、主要性能指標を列とした比較表。
        計算できなかった冷媒(臨界温度超過等)は理由を "エラー" 列に記載。
    """
    rows = []
    for ref in refrigerants:
        try:
            c = RefrigerationCycle(
                ref, t_evap, t_cond,
                superheat=superheat, subcool=subcool,
                eta_isentropic=eta_isentropic, capacity_kw=capacity_kw,
            )
            rows.append(
                {
                    "冷媒": ref,
                    "冷房COP [-]": round(c.cop_cooling, 3),
                    "圧縮動力 [kW]": round(c.compressor_power_kw, 3),
                    "蒸発圧力 [MPa]": round(c.pt1.P_mpa, 3),
                    "凝縮圧力 [MPa]": round(c.pt2.P_mpa, 3),
                    "圧力比 [-]": round(c.pressure_ratio, 2),
                    "吐出温度 [°C]": round(c.discharge_temp, 1),
                    "体積能力 [kJ/m³]": round(c.volumetric_capacity, 0),
                    "冷媒循環量 [kg/h]": round(c.mass_flow * 3600, 1),
                    "エラー": "",
                }
            )
        except Exception as e:  # 物性計算に失敗した冷媒は理由付きで記録
            rows.append({"冷媒": ref, "エラー": str(e)})
    return pd.DataFrame(rows).set_index("冷媒")
