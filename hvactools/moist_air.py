"""
moist_air — 湿り空気の状態量とプロセス計算
============================================

PsychroLib(ASHRAE 準拠の湿り空気物性ライブラリ)を用いて、
湿り空気の状態点とプロセス(加熱・冷却・混合・冷却コイル)を
計算するモジュールです。

用語と単位(1年後の自分のためのメモ)
--------------------------------------
    乾球温度   Tdb [°C]    普通の温度計の温度
    湿球温度   Twb [°C]    アスマン通風乾湿計の湿球
    露点温度   Tdp [°C]    冷やして結露が始まる温度
    絶対湿度   W   [kg/kg(DA)]  乾き空気 1 kg あたりの水蒸気質量
    相対湿度   RH  [%]     飽和水蒸気圧に対する割合
    比エンタルピー h [kJ/kg(DA)] 乾き空気基準
    比容積     v   [m³/kg(DA)]

- 計算は SI 単位系。気圧はデフォルト 101325 Pa(標準大気圧)。
  高地の場合は pressure 引数で変更する。
- PsychroLib は湿度を [kg/kg] で扱う。図では慣例に合わせ [g/kg] 表示。

代表的な使い方
--------------
>>> from hvactools import MoistAirState, MoistAirProcess
>>> outdoor = MoistAirState.from_rh(34, 60, name="外気")     # 34°C 60%
>>> ra      = MoistAirState.from_rh(26, 50, name="還気")     # 26°C 50%
>>> mixed   = MoistAirProcess.mix(ra, outdoor, ratio=0.7, name="混合")
>>> off     = MoistAirProcess.cooling_coil(mixed, t_adp=9, bypass_factor=0.15)
>>> load    = MoistAirProcess.coil_load(mixed, off, airflow_m3h=6000)
>>> load    # 全熱・顕熱・潜熱負荷と SHF が入った dict
"""

from __future__ import annotations

from dataclasses import dataclass

import psychrolib

from .constants import CP_DRY_AIR as CP_AIR  # 顕熱計算の慣用値 [kJ/(kg·K)]

# PsychroLib を SI 単位系に設定(このモジュールの import 時に一度だけ)
psychrolib.SetUnitSystem(psychrolib.SI)

#: 標準大気圧 [Pa]
P_ATM = 101325.0


@dataclass
class MoistAirState:
    """湿り空気の状態点。

    直接コンストラクタを呼ぶのではなく、以下のクラスメソッドで生成します。

    - :meth:`from_rh`  — 乾球温度と相対湿度から(最もよく使う)
    - :meth:`from_w`   — 乾球温度と絶対湿度から
    - :meth:`from_twb` — 乾球温度と湿球温度から(実測値からの入力に便利)
    - :meth:`from_h_w` — 比エンタルピーと絶対湿度から

    Attributes
    ----------
    tdb : float
        乾球温度 [°C]
    w : float
        絶対湿度 [kg/kg(DA)]
    pressure : float
        大気圧 [Pa]
    name : str
        図に表示する状態点の名前(例: "外気", "給気")
    """

    tdb: float
    w: float
    pressure: float = P_ATM
    name: str = ""

    # ------------------------------------------------------------------
    # 生成用クラスメソッド
    # ------------------------------------------------------------------
    @classmethod
    def from_rh(cls, tdb: float, rh_percent: float, pressure: float = P_ATM,
                name: str = "") -> "MoistAirState":
        """乾球温度 [°C] と相対湿度 [%] から状態点を作る。"""
        w = psychrolib.GetHumRatioFromRelHum(tdb, rh_percent / 100.0, pressure)
        return cls(tdb, w, pressure, name)

    @classmethod
    def from_w(cls, tdb: float, w: float, pressure: float = P_ATM,
               name: str = "") -> "MoistAirState":
        """乾球温度 [°C] と絶対湿度 [kg/kg(DA)] から状態点を作る。"""
        return cls(tdb, w, pressure, name)

    @classmethod
    def from_twb(cls, tdb: float, twb: float, pressure: float = P_ATM,
                 name: str = "") -> "MoistAirState":
        """乾球温度 [°C] と湿球温度 [°C] から状態点を作る。"""
        w = psychrolib.GetHumRatioFromTWetBulb(tdb, twb, pressure)
        return cls(tdb, w, pressure, name)

    @classmethod
    def from_h_w(cls, h: float, w: float, pressure: float = P_ATM,
                 name: str = "") -> "MoistAirState":
        """比エンタルピー [kJ/kg(DA)] と絶対湿度 [kg/kg(DA)] から状態点を作る。"""
        tdb = psychrolib.GetTDryBulbFromEnthalpyAndHumRatio(h * 1e3, w)
        return cls(tdb, w, pressure, name)

    # ------------------------------------------------------------------
    # 状態量(プロパティ)
    # ------------------------------------------------------------------
    @property
    def rh(self) -> float:
        """相対湿度 [%]"""
        return psychrolib.GetRelHumFromHumRatio(self.tdb, self.w, self.pressure) * 100

    @property
    def twb(self) -> float:
        """湿球温度 [°C]"""
        return psychrolib.GetTWetBulbFromHumRatio(self.tdb, self.w, self.pressure)

    @property
    def tdp(self) -> float:
        """露点温度 [°C]"""
        return psychrolib.GetTDewPointFromHumRatio(self.tdb, self.w, self.pressure)

    @property
    def h(self) -> float:
        """比エンタルピー [kJ/kg(DA)]"""
        return psychrolib.GetMoistAirEnthalpy(self.tdb, self.w) / 1e3

    @property
    def v(self) -> float:
        """比容積 [m³/kg(DA)]"""
        return psychrolib.GetMoistAirVolume(self.tdb, self.w, self.pressure)

    @property
    def density(self) -> float:
        """湿り空気の密度 [kg/m³](乾き空気+水蒸気の合計質量ベース)"""
        return psychrolib.GetMoistAirDensity(self.tdb, self.w, self.pressure)

    @property
    def w_g(self) -> float:
        """絶対湿度 [g/kg(DA)](線図表示用)"""
        return self.w * 1e3

    def to_dict(self) -> dict:
        """主要状態量を dict で返す(表示・表化用)。"""
        return {
            "名前": self.name,
            "乾球温度 [°C]": round(self.tdb, 2),
            "湿球温度 [°C]": round(self.twb, 2),
            "露点温度 [°C]": round(self.tdp, 2),
            "相対湿度 [%]": round(self.rh, 1),
            "絶対湿度 [g/kg]": round(self.w_g, 2),
            "比エンタルピー [kJ/kg]": round(self.h, 2),
            "比容積 [m³/kg]": round(self.v, 4),
        }

    def __repr__(self) -> str:
        label = f"{self.name}: " if self.name else ""
        return (
            f"<MoistAirState {label}{self.tdb:.1f}°C, RH{self.rh:.0f}%, "
            f"{self.w_g:.1f} g/kg, h={self.h:.1f} kJ/kg>"
        )


class MoistAirProcess:
    """湿り空気の代表的なプロセス計算(すべて静的メソッド)。

    各メソッドは入口状態(MoistAirState)を受け取り、
    出口状態(MoistAirState)や負荷(dict)を返します。
    """

    @staticmethod
    def sensible(state: MoistAirState, t_out: float, name: str = "") -> MoistAirState:
        """顕熱加熱・顕熱冷却(絶対湿度一定で乾球温度のみ変化)。

        再熱コイル・顕熱のみの加熱器などに対応。
        ※ 冷却の場合、露点以下には下がらない(結露が始まる)ため、
           t_out が露点未満だと物理的に矛盾した状態になる点に注意。
        """
        if t_out < state.tdp:
            raise ValueError(
                f"出口温度 {t_out}°C が露点 {state.tdp:.1f}°C 未満です。"
                "結露を伴う冷却は cooling_coil() を使ってください。"
            )
        return MoistAirState.from_w(t_out, state.w, state.pressure, name)

    @staticmethod
    def mix(state1: MoistAirState, state2: MoistAirState, ratio: float,
            name: str = "混合") -> MoistAirState:
        """2 つの空気の断熱混合。

        Parameters
        ----------
        state1, state2 : MoistAirState
            混合する空気(例: 還気と外気)。
        ratio : float
            state1 の質量割合 [-](0〜1)。
            例: 還気70% + 外気30% なら mix(還気, 外気, 0.7)。

        Notes
        -----
        絶対湿度とエンタルピーが質量比で線形混合されるという
        標準的な近似(湿り空気線図上で 2 点を結ぶ直線の内分点)。
        """
        if not (0 <= ratio <= 1):
            raise ValueError("ratio は 0〜1 で指定してください。")
        w = state1.w * ratio + state2.w * (1 - ratio)
        h = state1.h * ratio + state2.h * (1 - ratio)
        return MoistAirState.from_h_w(h, w, state1.pressure, name)

    @staticmethod
    def cooling_coil(inlet: MoistAirState, t_adp: float, bypass_factor: float = 0.15,
                     name: str = "コイル出口") -> MoistAirState:
        """冷却コイルの出口状態(装置露点+バイパスファクタ法)。

        コイルを通る空気のうち割合 BF はフィンに触れず素通り(入口状態のまま)、
        残り (1-BF) は装置露点 ADP まで冷却される、という古典的モデル。
        出口状態 = ADP と入口を BF : (1-BF) に内分した点
        (出口 = ADP + BF × (入口 − ADP)。BF → 0 で出口は ADP に漸近)。

        Parameters
        ----------
        inlet : MoistAirState
            コイル入口の空気。
        t_adp : float
            装置露点温度 ADP [°C](コイル表面温度の代表値。飽和線上の点)。
        bypass_factor : float, default 0.15
            バイパスファクタ BF [-]。列数が多い/風速が遅いほど小さい。
            目安: 4〜6列コイルで 0.05〜0.2。

        Notes
        -----
        ADP が入口露点より高い場合は除湿されず顕熱冷却に近い挙動となる
        (このモデルでは ADP=飽和状態として扱うため、その場合は
        sensible() の使用を検討)。
        """
        if not (0 <= bypass_factor < 1):
            raise ValueError("bypass_factor は 0 以上 1 未満で指定してください。")
        adp = MoistAirState.from_rh(t_adp, 100.0, inlet.pressure, name="ADP")
        bf = bypass_factor
        tdb = adp.tdb + bf * (inlet.tdb - adp.tdb)
        w = adp.w + bf * (inlet.w - adp.w)
        return MoistAirState.from_w(tdb, w, inlet.pressure, name)

    @staticmethod
    def humidify_steam(state: MoistAirState, dw_g: float, name: str = "加湿後") -> MoistAirState:
        """蒸気加湿(絶対湿度を dw_g [g/kg] 増やす。乾球温度はほぼ一定)。

        厳密には蒸気のエンタルピー分だけ温度が僅かに上がるが、
        実務上の近似として乾球温度一定で扱う。
        """
        return MoistAirState.from_w(state.tdb, state.w + dw_g / 1e3,
                                    state.pressure, name)

    @staticmethod
    def erv(oa: MoistAirState, ra: MoistAirState,
            eff_sensible: float = 0.70, eff_latent: float = 0.60,
            name: str = "全熱交換後") -> MoistAirState:
        """全熱交換器(ERV)通過後の外気(給気側)の状態を計算する。

        温度交換効率・湿度(エンタルピー)交換効率の定義に基づき、
        外気を還気側条件へ効率分だけ近づける標準的なモデル。

            t_out = t_oa − ηs × (t_oa − t_ra)
            W_out = W_oa − ηl × (W_oa − W_ra)

        Parameters
        ----------
        oa, ra : MoistAirState
            外気と還気(排気側入口)。
        eff_sensible : float, default 0.70
            温度(顕熱)交換効率 [-]。カタログの「温度交換効率」。
        eff_latent : float, default 0.60
            湿度(潜熱)交換効率 [-]。回転型・静止全熱型で 0.5〜0.7 程度。
            顕熱交換器(潜熱回収なし)は 0 を指定。

        Notes
        -----
        給気・排気の風量が等しい前提の簡易式。風量不平衡がある場合、
        効率はカタログの該当風量比の値を使うこと。
        """
        if not (0 <= eff_sensible <= 1) or not (0 <= eff_latent <= 1):
            raise ValueError("交換効率は 0〜1 で指定してください。")
        t = oa.tdb - eff_sensible * (oa.tdb - ra.tdb)
        w = oa.w - eff_latent * (oa.w - ra.w)
        return MoistAirState.from_w(t, w, oa.pressure, name)

    @staticmethod
    def erv_analysis(oa: MoistAirState, ra: MoistAirState, airflow_m3h: float,
                     eff_sensible: float = 0.70, eff_latent: float = 0.60) -> dict:
        """全熱交換器の外気負荷削減効果と、バイパス推奨の判定を返す。

        Parameters
        ----------
        oa, ra : MoistAirState
            外気と還気。
        airflow_m3h : float
            外気(給気)風量 [m³/h]。
        eff_sensible, eff_latent : float
            交換効率(:meth:`erv` と同じ)。

        Returns
        -------
        dict
            交換後の外気状態、外気負荷の削減量 [kW](正=負荷が減る)、
            バイパス推奨(bool)と判定理由。

        Notes
        -----
        判定ロジック(冷房・暖房の両方に対応する簡易判定):
        - 外気エンタルピーが還気より高い(夏)→ 交換で負荷減 = 熱交換推奨
        - 外気エンタルピーが還気より低く、かつ室内で冷房が必要な季節
          (外気 > 目安 15°C)→ 外気をそのまま入れた方が涼しい = バイパス推奨
          (いわゆる外気冷房との併用判断)
        - 外気が十分低温(暖房期)→ 交換で加熱負荷減 = 熱交換推奨
        """
        sup = MoistAirProcess.erv(oa, ra, eff_sensible, eff_latent)
        m_da = airflow_m3h / oa.v / 3600.0
        # 負荷削減量: 「外気をそのまま入れた場合」と「交換後に入れた場合」の
        # エンタルピー差。夏(h_oa > h_ra)は正、冬(h_oa < h_ra)は負になるので
        # 冬は符号を反転して「削減量は常に正」で返す。
        dq = m_da * (oa.h - sup.h)  # kW(夏: 正)
        cooling_season = oa.tdb > 15.0
        if oa.h > ra.h:
            bypass, reason = False, "外気エンタルピー > 還気: 熱交換で外気負荷を削減できます。"
            saving = dq
        elif cooling_season:
            bypass, reason = True, (
                "外気エンタルピー < 還気(中間期など): 熱交換すると涼しい外気を"
                "温めてしまうため、バイパス(外気冷房)が有利です。"
            )
            saving = 0.0
        else:
            bypass, reason = False, "暖房期: 熱交換で外気の加熱負荷を削減できます。"
            saving = -dq  # 冬は dq が負(交換後の方が高エンタルピー)なので反転
        return {
            "交換後の外気": sup,
            "外気負荷削減 [kW]": round(saving, 2),
            "バイパス推奨": bypass,
            "判定理由": reason,
        }

    @staticmethod
    def coil_load(inlet: MoistAirState, outlet: MoistAirState,
                  airflow_m3h: float) -> dict:
        """コイル(または任意のプロセス)の熱負荷を計算する。

        Parameters
        ----------
        inlet, outlet : MoistAirState
            入口・出口の空気状態。
        airflow_m3h : float
            風量 [m³/h](入口状態の体積基準)。

        Returns
        -------
        dict
            全熱負荷 [kW]、顕熱負荷 [kW]、潜熱負荷 [kW]、
            顕熱比 SHF [-]、除湿量 [kg/h]、乾き空気質量流量 [kg/s]。

        Notes
        -----
        - 質量流量は入口比容積で換算: m_da = 風量 / v_in / 3600 [kg(DA)/s]
        - 顕熱は cp·ΔT の慣用近似(cp = 1.006 kJ/kg·K)、
          潜熱は 全熱 − 顕熱 で算出。
        - 冷却なら正の値(取り除く熱量)、加熱なら負になる符号規約。
        """
        m_da = airflow_m3h / inlet.v / 3600.0  # kg(DA)/s
        q_total = m_da * (inlet.h - outlet.h)               # kW
        q_sensible = m_da * CP_AIR * (inlet.tdb - outlet.tdb)  # kW
        q_latent = q_total - q_sensible                     # kW
        dehumid = m_da * (inlet.w - outlet.w) * 3600.0      # kg/h
        shf = q_sensible / q_total if abs(q_total) > 1e-12 else float("nan")
        return {
            "全熱負荷 [kW]": round(q_total, 2),
            "顕熱負荷 [kW]": round(q_sensible, 2),
            "潜熱負荷 [kW]": round(q_latent, 2),
            "顕熱比 SHF [-]": round(shf, 3),
            "除湿量 [kg/h]": round(dehumid, 2),
            "乾き空気流量 [kg/s]": round(m_da, 3),
        }
