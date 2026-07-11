"""
apf — JIS C 9612:2013 附属書B 準拠の期間エネルギー消費効率(CSPF/HSPF/APF)
=============================================================================

ルームエアコンディショナの
    冷房期間エネルギー消費効率 CSPF(式 B.1〜B.26)
    暖房期間エネルギー消費効率 HSPF(式 B.27〜B.75)
    通年エネルギー消費効率 APF(式 B.76)
を、JIS C 9612:2013 附属書B(規定)に従って算出するモジュールです。

実装の根拠は JIS C 9612:2013 附属書B の定義書(作成時は
`def/APF_calc_definition.tex` として提供されたもの。一時フォルダのため
リポジトリに含まれない場合は規格原本を参照)。規格の数表(東京温度分布・
試験省略時の係数)は本モジュール内に埋め込み済みで、定義書なしで動作する。
docstring・コメント中の式番号(B.x)はすべて規格の式番号です。

energy.py(binメソッド)との役割分担
--------------------------------------
- 本モジュール: **JIS準拠値**。規格の東京温度分布・想定負荷線・実測試験値
  を用いる。カタログAPFとの比較・機器間比較・認証向けの計算はこちら。
- energy.bin_method: 実在地点の気象データと理論サイクルによる**実態見積もり**。
  「自分の建物でどうか」はこちら。

計算の全体構造(1年後の自分へ)
--------------------------------
1. **想定空調負荷線**: 外気温度の一次式。
   冷房: L_c(t) = Φc × (t−23)/(35−23)                      …(B.2)
   暖房: L_h(t) = 0.82 × (Φc×1.25) × (17−t)/17 = 1.025Φc(17−t)/17 …(B.28)
   ここに Φc は定格冷房能力(表示値)。**暖房負荷も冷房定格能力から決まる**。
2. **機器の能力・消費電力線**: 2点の試験値(冷房 35/29°C、暖房 7/−7°C 等)を
   結ぶ外気温度の一次式(B.3, B.4, B.29〜B.32 など)。試験を省略した点は
   表B.1/表B.4の係数で補完する(例: Φ(29)=1.077Φ(35)、Φ(−7)=0.64Φ(7))。
3. **温度binごとの積算**: 東京の温度発生時間(表B.3/表B.6)を使い、
   負荷線と能力線の大小関係で運転領域(断続/能力可変/全能力+電熱)を
   判定して電力量を積み上げる。
   断続運転は部分負荷率 PLF = 1 − CD(1−X) で効率低下を考慮(B.8/B.36)。
4. 暖房は着霜域(−7°C < t < 5.5°C)で別の能力線(〜_f)を使い、
   能力不足分は補助電熱(COP=1)が負担する(B.37)。

規格原文の既知の誤植について
------------------------------
式(B.74)の角括弧内第1項は規格原文で 0.064 と印字されているが、
定義書付記の導出により 0.64 の誤植と判断されている。本実装は交点温度を
一次式の連立で直接解いており(B.20/B.61 等と代数的に同値)、
自然に 0.64 相当の正しい値が得られる。

使い方
------
>>> from hvactools import apf
>>> cool = apf.CoolingTestData(capacity_full_35=2800, power_full_35=780,
...                            capacity_half_35=1400, power_half_35=300)
>>> heat = apf.HeatingTestData(capacity_full_7=3600, power_full_7=920,
...                            capacity_half_7=1800, power_half_7=380,
...                            capacity_ext_f2=4200, power_ext_f2=1500)
>>> res = apf.calculate(cool, heat)
>>> res.summary()          # CSPF / HSPF / APF の一覧
>>> apf.plot_seasonal(res.cooling)   # 負荷線と能力線・温度分布の図
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .results import ResultBase

# ---------------------------------------------------------------------------
# 規格の数表
# ---------------------------------------------------------------------------
#: 東京における冷房期間の外気温度発生時間 {外気温度 [°C]: 時間 [h]}〔表B.3、計1569h〕
TOKYO_COOLING_BINS = {
    24: 161, 25: 201, 26: 197, 27: 191, 28: 213, 29: 182, 30: 166,
    31: 123, 32: 86, 33: 39, 34: 10, 35: 0, 36: 0, 37: 0, 38: 0,
}

#: 東京における暖房期間の外気温度発生時間 {外気温度 [°C]: 時間 [h]}〔表B.6、計2707h〕
TOKYO_HEATING_BINS = {
    -14: 0, -13: 0, -12: 0, -11: 0, -10: 0, -9: 0, -8: 0, -7: 0,
    -6: 0, -5: 0, -4: 0, -3: 0, -2: 0, -1: 0,
    0: 2, 1: 5, 2: 25, 3: 75, 4: 121, 5: 176, 6: 207, 7: 257,
    8: 281, 9: 315, 10: 271, 11: 225, 12: 234, 13: 197, 14: 130,
    15: 111, 16: 75,
}

#: 着霜域の温度範囲 (下限, 上限) [°C]。−7 < t < 5.5 で着霜(B.2.6.4.2)
FROST_RANGE = (-7.0, 5.5)


# ---------------------------------------------------------------------------
# 内部ヘルパ: 一次式(2点を通る直線)とその交点
# ---------------------------------------------------------------------------
class _Line:
    """外気温度の一次式 y = slope·t + icpt(能力線・消費電力線・負荷線)。"""

    def __init__(self, t1: float, v1: float, t2: float, v2: float):
        self.slope = (v2 - v1) / (t2 - t1)
        self.icpt = v1 - self.slope * t1

    def __call__(self, t):
        return self.slope * np.asarray(t, float) + self.icpt

    def cross(self, other: "_Line") -> float:
        """他の一次式との交点温度 [°C]。

        負荷線と能力線の交点(B.20, B.22, B.61〜B.71 の解と代数的に同値)。
        """
        if abs(self.slope - other.slope) < 1e-12:
            raise ValueError("2直線が平行のため交点温度を計算できません。")
        return (other.icpt - self.icpt) / (self.slope - other.slope)


def _plf(x: float, cd: float) -> float:
    """部分負荷率 PLF = 1 − CD(1−X)(式 B.8 / B.36)。"""
    return 1.0 - cd * (1.0 - x)


# ---------------------------------------------------------------------------
# 試験データの入力(表B.1 / 表B.4)
# ---------------------------------------------------------------------------
@dataclass
class CoolingTestData:
    """冷房試験データ〔表B.1〕。単位はすべて W。

    Parameters
    ----------
    capacity_full_35, power_full_35 : float
        定格運転能力 Φ_ful(35)・定格運転消費電力 P_ful(35)(必須試験)。
        capacity_full_35 は定格冷房能力(表示値)Φ_ful,t100 として
        負荷線(B.2)にも使われる。
    capacity_half_35, power_half_35 : float, optional
        中間運転能力 Φ_haf(35)・消費電力 P_haf(35)。
        回転数制御形では必須。省略時は定速単圧縮機形として計算する。
    capacity_full_29, power_full_29 : float, optional
        冷房低温能力試験(29°C)の値。省略時は表B.1の係数で補完:
        Φ(29) = 1.077×Φ(35)、P(29) = 0.914×P(35)。
    capacity_half_29, power_half_29 : float, optional
        中間の29°C値。省略時は同係数で補完。
    cd : float, default 0.25
        効率低下係数 C_D(断続試験を行わない場合の規格既定値)。
    """

    capacity_full_35: float
    power_full_35: float
    capacity_half_35: float | None = None
    power_half_35: float | None = None
    capacity_full_29: float | None = None
    power_full_29: float | None = None
    capacity_half_29: float | None = None
    power_half_29: float | None = None
    cd: float = 0.25

    def __post_init__(self) -> None:
        # 表B.1 の係数(試験を行わない場合)
        if self.capacity_full_29 is None:
            self.capacity_full_29 = 1.077 * self.capacity_full_35
        if self.power_full_29 is None:
            self.power_full_29 = 0.914 * self.power_full_35
        if self.capacity_half_35 is not None:
            if self.power_half_35 is None:
                raise ValueError("中間運転能力には消費電力もセットで指定してください。")
            if self.capacity_half_29 is None:
                self.capacity_half_29 = 1.077 * self.capacity_half_35
            if self.power_half_29 is None:
                self.power_half_29 = 0.914 * self.power_half_35

    @property
    def is_inverter(self) -> bool:
        """中間運転データがあれば回転数制御形とみなす。"""
        return self.capacity_half_35 is not None


@dataclass
class HeatingTestData:
    """暖房試験データ〔表B.4〕。単位はすべて W。

    Parameters
    ----------
    capacity_full_7, power_full_7 : float
        暖房標準能力試験(外気7°C)の定格運転能力・消費電力(必須試験)。
    capacity_half_7, power_half_7 : float, optional
        中間運転能力・消費電力(回転数制御形では必須)。
        省略時は定速単圧縮機形として計算する。
    capacity_ext_f2, power_ext_f2 : float, optional
        暖房低温能力試験(外気2°C・着霜)の最大運転能力・消費電力。
        最大モードをもつ回転数制御形では必須。省略時は最大モードなし
        (最大=定格)として計算する。
    capacity_full_m7, power_full_m7 : float, optional
        暖房極低温能力試験(−7°C)の定格値。省略時は表B.4の係数で補完:
        Φ(−7) = 0.64×Φ(7)、P(−7) = 0.82×P(7)。
    capacity_half_m7, power_half_m7 : float, optional
        −7°C の中間値。省略時は同係数で補完。
    capacity_full_f2, power_full_f2 : float, optional
        2°C・着霜の定格値(実測した場合)。省略時は表B.4の注d):
        無着霜の Φ(2) を −7/7°C の線形補間で求め、Φ_f(2) = Φ(2)/1.12、
        P_f(2) = P(2)/1.06 とする。
    capacity_half_f2, power_half_f2 : float, optional
        2°C・着霜の中間値(同上の方法で補完)。
    cd : float, default 0.25
        効率低下係数 C_D(規格既定値)。
    """

    capacity_full_7: float
    power_full_7: float
    capacity_half_7: float | None = None
    power_half_7: float | None = None
    capacity_ext_f2: float | None = None
    power_ext_f2: float | None = None
    capacity_full_m7: float | None = None
    power_full_m7: float | None = None
    capacity_half_m7: float | None = None
    power_half_m7: float | None = None
    capacity_full_f2: float | None = None
    power_full_f2: float | None = None
    capacity_half_f2: float | None = None
    power_half_f2: float | None = None
    cd: float = 0.25

    def __post_init__(self) -> None:
        def fill(m7, v7, k):        # Φ(−7) = k×Φ(7) 〔表B.4 極低温の係数〕
            return m7 if m7 is not None else k * v7

        def frost2(f2, m7, v7):     # 注d): Φ(2)を線形補間 → Φ_f(2)=Φ(2)/1.12
            if f2 is not None:
                return f2, None
            v2 = m7 + (v7 - m7) / (7 - (-7)) * (2 - (-7))
            return None, v2  # (実測値なし, 無着霜の2°C補間値)

        self.capacity_full_m7 = fill(self.capacity_full_m7, self.capacity_full_7, 0.64)
        self.power_full_m7 = fill(self.power_full_m7, self.power_full_7, 0.82)
        if self.capacity_full_f2 is None:
            v2 = self.capacity_full_m7 + (self.capacity_full_7 - self.capacity_full_m7) / 14 * 9
            self.capacity_full_f2 = v2 / 1.12
        if self.power_full_f2 is None:
            p2 = self.power_full_m7 + (self.power_full_7 - self.power_full_m7) / 14 * 9
            self.power_full_f2 = p2 / 1.06

        if self.capacity_half_7 is not None:
            if self.power_half_7 is None:
                raise ValueError("中間運転能力には消費電力もセットで指定してください。")
            self.capacity_half_m7 = fill(self.capacity_half_m7, self.capacity_half_7, 0.64)
            self.power_half_m7 = fill(self.power_half_m7, self.power_half_7, 0.82)
            if self.capacity_half_f2 is None:
                v2 = self.capacity_half_m7 + (self.capacity_half_7 - self.capacity_half_m7) / 14 * 9
                self.capacity_half_f2 = v2 / 1.12
            if self.power_half_f2 is None:
                p2 = self.power_half_m7 + (self.power_half_7 - self.power_half_m7) / 14 * 9
                self.power_half_f2 = p2 / 1.06

        # 最大運転(表B.4): Φ_ext(2)=1.12×Φ_ext,f(2)、Φ_ext(−7)=0.734×Φ_ext(2)
        if self.capacity_ext_f2 is not None:
            if self.power_ext_f2 is None:
                raise ValueError("最大運転能力には消費電力もセットで指定してください。")
            self.capacity_ext_2 = 1.12 * self.capacity_ext_f2
            self.power_ext_2 = 1.06 * self.power_ext_f2
            self.capacity_ext_m7 = 0.734 * self.capacity_ext_2
            self.power_ext_m7 = 0.877 * self.power_ext_2

    @property
    def is_inverter(self) -> bool:
        return self.capacity_half_7 is not None

    @property
    def has_ext(self) -> bool:
        """最大モード(最大運転能力の試験値)をもつか。"""
        return self.capacity_ext_f2 is not None


# ---------------------------------------------------------------------------
# 計算結果
# ---------------------------------------------------------------------------
@dataclass
class SeasonalResult(ResultBase):
    """CSPF / HSPF の計算結果。

    Attributes
    ----------
    mode : str
        "cooling" / "heating"。
    total_load_wh : float
        期間総合空調負荷 CSTL / HSTL [Wh]。
    energy_wh : float
        期間消費電力量 CSEC / HSEC [Wh]。
    table : pandas.DataFrame
        温度binごとの内訳(負荷・能力線・領域・X・PLF・電力量)。
    crossings : dict
        負荷線と能力線の交点温度(t_b, t_c / t_a, t_d, ... )[°C]。
    """

    mode: str
    total_load_wh: float
    energy_wh: float
    table: pd.DataFrame
    crossings: dict = field(default_factory=dict)

    @property
    def factor(self) -> float:
        """CSPF(式 B.1)/ HSPF(式 B.27)= 期間負荷 / 期間電力量。"""
        return self.total_load_wh / self.energy_wh

    def summary(self) -> pd.DataFrame:
        name = "冷房" if self.mode == "cooling" else "暖房"
        rows = [
            (f"{name}期間総合空調負荷 " + ("CSTL" if self.mode == "cooling" else "HSTL"),
             round(self.total_load_wh / 1e3, 1), "kWh"),
            (f"{name}期間消費電力量 " + ("CSEC" if self.mode == "cooling" else "HSEC"),
             round(self.energy_wh / 1e3, 1), "kWh"),
            (("CSPF" if self.mode == "cooling" else "HSPF"),
             round(self.factor, 2), "-"),
        ]
        rows += [(f"交点温度 {k}", round(v, 2), "°C") for k, v in self.crossings.items()]
        return pd.DataFrame(rows, columns=["項目", "値", "単位"])


# ---------------------------------------------------------------------------
# 冷房期間エネルギー消費効率 CSPF(B.1)
# ---------------------------------------------------------------------------
def cspf(data: CoolingTestData, bins: dict | None = None,
         t0: float = 23.0, t100: float = 35.0) -> SeasonalResult:
    """冷房期間エネルギー消費効率 CSPF を算出する(B.1.6)。

    Parameters
    ----------
    data : CoolingTestData
        冷房試験データ。中間運転データの有無で
        回転数制御形(B.1.6.5)/定速単圧縮機形(B.1.6.4)を自動判別する。
    bins : dict, optional
        外気温度発生時間 {温度 [°C]: 時間 [h]}。
        省略時は東京の標準分布(表B.3)。特定地域の場合(B.1.9)に差し替える。
    t0, t100 : float
        負荷 0% / 100% の外気温度 [°C](規格値 23 / 35。特定負荷では変更可)。

    Returns
    -------
    SeasonalResult
    """
    bins = bins if bins is not None else TOKYO_COOLING_BINS
    phi_c = data.capacity_full_35          # 定格冷房能力(表示値)Φ_ful,t100
    load = _Line(t0, 0.0, t100, phi_c)     # 想定冷房空調負荷 L_c(式 B.2/B.16)
    cap_ful = _Line(35, data.capacity_full_35, 29, data.capacity_full_29)   # (B.3)
    pow_ful = _Line(35, data.power_full_35, 29, data.power_full_29)        # (B.4)

    crossings = {"t_b(負荷=定格能力)": load.cross(cap_ful)}                # (B.20)
    if data.is_inverter:
        cap_haf = _Line(35, data.capacity_half_35, 29, data.capacity_half_29)  # (B.9)
        pow_haf = _Line(35, data.power_half_35, 29, data.power_half_29)        # (B.10)
        t_b = crossings["t_b(負荷=定格能力)"]
        t_c = load.cross(cap_haf)                                              # (B.22)
        crossings["t_c(負荷=中間能力)"] = t_c
        # 可変領域の EER 直線(式 B.12〜B.14)
        eer_haf_tc = cap_haf(t_c) / pow_haf(t_c)
        eer_ful_tb = cap_ful(t_b) / pow_ful(t_b)
        if abs(t_b - t_c) < 1e-9:
            eer_hf = lambda t: eer_ful_tb  # 縮退時は定数(t_b=t_c)
        else:
            eer_hf = _Line(t_c, eer_haf_tc, t_b, eer_ful_tb)

    rows = []
    e_sum = q_sum = 0.0  # 合計は丸め前の値で積算(表の丸めは表示用)
    for tj, nj in sorted(bins.items()):
        lc = max(load(tj), 0.0)
        ful_j, pful_j = float(cap_ful(tj)), float(pow_ful(tj))
        row = {"外気温度 [°C]": tj, "発生時間 [h]": nj,
               "想定負荷 [W]": round(lc, 0), "定格能力 [W]": round(ful_j, 0)}

        if not data.is_inverter:
            # --- 定速単圧縮機形(B.1.6.4)---
            if lc <= ful_j:  # 断続運転領域
                x = lc / ful_j
                plf = _plf(x, data.cd)
                p_wh = x * pful_j * nj / plf                       # (B.6)
                q_wh = lc * nj                                     # (B.5 前半)
                row |= {"領域": "断続", "X [-]": round(x, 3), "PLF [-]": round(plf, 3)}
            else:            # 定格運転能力領域(能力不足: 処理熱量は能力まで)
                p_wh, q_wh = pful_j * nj, ful_j * nj               # (B.5 後半)
                row |= {"領域": "定格(能力不足)", "X [-]": 1.0, "PLF [-]": 1.0}
        else:
            # --- 回転数制御形(B.1.6.5)---
            haf_j, phaf_j = float(cap_haf(tj)), float(pow_haf(tj))
            row["中間能力 [W]"] = round(haf_j, 0)
            if lc <= haf_j:      # a) 断続運転領域(中間能力で断続)
                x = lc / haf_j
                plf = _plf(x, data.cd)
                p_wh, q_wh = x * phaf_j * nj / plf, lc * nj        # (B.11 第1項)
                row |= {"領域": "断続(中間)", "X [-]": round(x, 3),
                        "PLF [-]": round(plf, 3)}
            elif lc <= ful_j:    # b) 中間〜定格の連続能力可変領域
                p_hf = lc / float(eer_hf(tj))                      # (B.15)
                p_wh, q_wh = p_hf * nj, lc * nj                    # (B.11 第2項)
                row |= {"領域": "能力可変", "X [-]": 1.0, "PLF [-]": 1.0}
            else:                # c) 定格運転能力領域(能力不足)
                p_wh, q_wh = pful_j * nj, ful_j * nj               # (B.11 第3項)
                row |= {"領域": "定格(能力不足)", "X [-]": 1.0, "PLF [-]": 1.0}

        row |= {"電力量 [Wh]": round(p_wh, 0), "処理熱量 [Wh]": round(q_wh, 0)}
        rows.append(row)
        e_sum += p_wh
        q_sum += q_wh

    table = pd.DataFrame(rows)
    return SeasonalResult(
        mode="cooling",
        total_load_wh=float(q_sum),   # CSTL(B.5)
        energy_wh=float(e_sum),       # CSEC(B.6/B.11)
        table=table, crossings=crossings,
    )


# ---------------------------------------------------------------------------
# 暖房期間エネルギー消費効率 HSPF(B.2)
# ---------------------------------------------------------------------------
def hspf(data: HeatingTestData, rated_cooling_capacity: float,
         bins: dict | None = None, t0: float = 17.0, t100: float = 0.0,
         frost_range: tuple = FROST_RANGE) -> SeasonalResult:
    """暖房期間エネルギー消費効率 HSPF を算出する(B.2.6)。

    Parameters
    ----------
    data : HeatingTestData
        暖房試験データ。中間運転データの有無で回転数制御形/定速を自動判別。
    rated_cooling_capacity : float
        定格冷房能力(表示値)Φ_ful,t100 [W]。
        **想定暖房空調負荷はこの冷房能力から決まる**(式 B.28)。
    bins : dict, optional
        外気温度発生時間。省略時は東京の標準分布(表B.6)。
    t0, t100 : float
        負荷 0% / 100% の外気温度 [°C](規格値 17 / 0)。
    frost_range : tuple
        着霜域 (下限, 上限) [°C](規格値 (−7, 5.5))。

    Returns
    -------
    SeasonalResult
        HSTL には補助電熱装置の熱量を、HSEC にはその電力量を含む(B.2.3)。
    """
    bins = bins if bins is not None else TOKYO_HEATING_BINS
    # 想定暖房空調負荷 L_h = 1.025×Φc×(t0−t)/(t0−t100)(式 B.28/B.53)
    load = _Line(t0, 0.0, t100, 1.025 * rated_cooling_capacity)

    # --- 能力線・消費電力線(無着霜 / 着霜)---
    cap_ful = _Line(-7, data.capacity_full_m7, 7, data.capacity_full_7)       # (B.29)
    pow_ful = _Line(-7, data.power_full_m7, 7, data.power_full_7)             # (B.31)
    cap_ful_f = _Line(-7, data.capacity_full_m7, 2, data.capacity_full_f2)    # (B.30)
    pow_ful_f = _Line(-7, data.power_full_m7, 2, data.power_full_f2)          # (B.32)

    crossings = {
        "t_a(負荷=定格能力・無着霜)": load.cross(cap_ful),                    # (B.61)
        "t_g(負荷=定格能力・着霜)": load.cross(cap_ful_f),                    # (B.63)
    }

    if data.is_inverter:
        cap_haf = _Line(-7, data.capacity_half_m7, 7, data.capacity_half_7)   # (B.39)
        pow_haf = _Line(-7, data.power_half_m7, 7, data.power_half_7)         # (B.43)
        cap_haf_f = _Line(-7, data.capacity_half_m7, 2, data.capacity_half_f2)  # (B.41)
        pow_haf_f = _Line(-7, data.power_half_m7, 2, data.power_half_f2)      # (B.45)
        if data.has_ext:
            cap_ext = _Line(-7, data.capacity_ext_m7, 2, data.capacity_ext_2)   # (B.38)
            pow_ext = _Line(-7, data.power_ext_m7, 2, data.power_ext_2)         # (B.42)
            cap_ext_f = _Line(-7, data.capacity_ext_m7, 2, data.capacity_ext_f2)  # (B.40)
            pow_ext_f = _Line(-7, data.power_ext_m7, 2, data.power_ext_f2)     # (B.44)
        else:
            # 最大モードなし: 最大=定格として扱う(可変領域3が消える)
            cap_ext, pow_ext = cap_ful, pow_ful
            cap_ext_f, pow_ext_f = cap_ful_f, pow_ful_f

        # 交点温度(B.61〜B.71)と各交点での COP(B.47)
        t_a = crossings["t_a(負荷=定格能力・無着霜)"]
        t_g = crossings["t_g(負荷=定格能力・着霜)"]
        t_d = load.cross(cap_haf)
        t_e = load.cross(cap_haf_f)
        t_h = load.cross(cap_ext)
        t_f = load.cross(cap_ext_f)
        crossings |= {"t_d(負荷=中間能力・無着霜)": t_d,
                      "t_e(負荷=中間能力・着霜)": t_e,
                      "t_h(負荷=最大能力・無着霜)": t_h,
                      "t_f(負荷=最大能力・着霜)": t_f}

        def _cop_interp(tx, copx, ty, copy_):
            """2交点の COP を結ぶ一次式(B.49〜B.52)。縮退時は定数。"""
            if abs(tx - ty) < 1e-9:
                return lambda t: copx
            return _Line(tx, copx, ty, copy_)

        cop_hf = _cop_interp(t_a, cap_ful(t_a) / pow_ful(t_a),
                             t_d, cap_haf(t_d) / pow_haf(t_d))                # (B.49)
        cop_hf_f = _cop_interp(t_g, cap_ful_f(t_g) / pow_ful_f(t_g),
                               t_e, cap_haf_f(t_e) / pow_haf_f(t_e))          # (B.51)
        cop_fe = _cop_interp(t_h, cap_ext(t_h) / pow_ext(t_h),
                             t_a, cap_ful(t_a) / pow_ful(t_a))                # (B.50)
        cop_fe_f = _cop_interp(t_f, cap_ext_f(t_f) / pow_ext_f(t_f),
                               t_g, cap_ful_f(t_g) / pow_ful_f(t_g))          # (B.52)

    rows = []
    e_sum = q_sum = 0.0  # 合計は丸め前の値で積算(表の丸めは表示用)
    for tj, nj in sorted(bins.items()):
        lh = max(load(tj), 0.0)
        frost = frost_range[0] < tj < frost_range[1]
        # 使用する能力・消費電力線(着霜域は _f 線)
        c_ful, p_ful = (cap_ful_f, pow_ful_f) if frost else (cap_ful, pow_ful)
        ful_j, pful_j = float(c_ful(tj)), float(p_ful(tj))
        row = {"外気温度 [°C]": tj, "発生時間 [h]": nj, "着霜": frost,
               "想定負荷 [W]": round(lh, 0), "定格能力 [W]": round(ful_j, 0)}
        heater_w = 0.0

        if not data.is_inverter:
            # --- 定速単圧縮機形(B.2.6.4)---
            if lh <= ful_j:   # 断続運転領域
                x = lh / ful_j if ful_j > 0 else 1.0
                plf = _plf(x, data.cd)
                p_wh = x * pful_j * nj / plf                       # (B.34 第1項)
                row |= {"領域": "断続", "X [-]": round(x, 3), "PLF [-]": round(plf, 3)}
            else:             # 定格運転能力領域(不足分は補助電熱: B.37)
                heater_w = lh - ful_j
                p_wh = (pful_j + heater_w) * nj
                row |= {"領域": "定格+電熱", "X [-]": 1.0, "PLF [-]": 1.0}
        else:
            # --- 回転数制御形(B.2.6.5)---
            c_haf, p_haf = (cap_haf_f, pow_haf_f) if frost else (cap_haf, pow_haf)
            c_ext, p_ext = (cap_ext_f, pow_ext_f) if frost else (cap_ext, pow_ext)
            haf_j, ext_j = float(c_haf(tj)), float(c_ext(tj))
            row |= {"中間能力 [W]": round(haf_j, 0), "最大能力 [W]": round(ext_j, 0)}
            if lh <= haf_j:       # 1) 断続運転領域(中間能力で断続)
                x = lh / haf_j if haf_j > 0 else 1.0
                plf = _plf(x, data.cd)
                p_wh = x * float(p_haf(tj)) * nj / plf             # (B.46 第1項)
                row |= {"領域": "断続(中間)", "X [-]": round(x, 3),
                        "PLF [-]": round(plf, 3)}
            elif lh <= ful_j:     # 2) 中間〜定格の連続能力可変領域
                cop = float((cop_hf_f if frost else cop_hf)(tj))   # (B.49/B.51)
                p_wh = lh / cop * nj                               # (B.48)
                row |= {"領域": "能力可変(中間〜定格)", "X [-]": 1.0, "PLF [-]": 1.0}
            elif lh <= ext_j:     # 3) 定格〜最大の連続能力可変領域
                cop = float((cop_fe_f if frost else cop_fe)(tj))   # (B.50/B.52)
                p_wh = lh / cop * nj                               # (B.48)
                row |= {"領域": "能力可変(定格〜最大)", "X [-]": 1.0, "PLF [-]": 1.0}
            else:                 # 4) 最大運転能力領域(不足分は補助電熱)
                heater_w = lh - ext_j
                p_wh = (float(p_ext(tj)) + heater_w) * nj
                row |= {"領域": "最大+電熱", "X [-]": 1.0, "PLF [-]": 1.0}

        row |= {"電熱 [W]": round(heater_w, 0),
                "電力量 [Wh]": round(p_wh, 0),
                "処理熱量 [Wh]": round(lh * nj, 0)}   # HSTL は負荷どおり(B.33)
        rows.append(row)
        e_sum += p_wh
        q_sum += lh * nj

    table = pd.DataFrame(rows)
    return SeasonalResult(
        mode="heating",
        total_load_wh=float(q_sum),   # HSTL(B.33)
        energy_wh=float(e_sum),       # HSEC(B.34/B.46)
        table=table, crossings=crossings,
    )


# ---------------------------------------------------------------------------
# 通年エネルギー消費効率 APF(B.3)
# ---------------------------------------------------------------------------
@dataclass
class APFResult(ResultBase):
    """calculate() の結果(冷房・暖房の SeasonalResult と APF)。"""

    cooling: SeasonalResult
    heating: SeasonalResult

    @property
    def apf(self) -> float:
        """APF = (CSTL + HSTL) / (CSEC + HSEC)(式 B.76)。"""
        return ((self.cooling.total_load_wh + self.heating.total_load_wh)
                / (self.cooling.energy_wh + self.heating.energy_wh))

    @property
    def aec_wh(self) -> float:
        """期間消費電力量 AEC = CSEC + HSEC [Wh](B.3.3)。"""
        return self.cooling.energy_wh + self.heating.energy_wh

    def summary(self) -> pd.DataFrame:
        rows = [
            ("CSPF(冷房期間エネルギー消費効率)", round(self.cooling.factor, 2), "-"),
            ("HSPF(暖房期間エネルギー消費効率)", round(self.heating.factor, 2), "-"),
            ("APF(通年エネルギー消費効率)", round(self.apf, 2), "-"),
            ("冷房期間総合空調負荷 CSTL", round(self.cooling.total_load_wh / 1e3, 1), "kWh"),
            ("冷房期間消費電力量 CSEC", round(self.cooling.energy_wh / 1e3, 1), "kWh"),
            ("暖房期間総合空調負荷 HSTL", round(self.heating.total_load_wh / 1e3, 1), "kWh"),
            ("暖房期間消費電力量 HSEC", round(self.heating.energy_wh / 1e3, 1), "kWh"),
            ("期間消費電力量 AEC", round(self.aec_wh / 1e3, 1), "kWh"),
        ]
        return pd.DataFrame(rows, columns=["項目", "値", "単位"])


def calculate(cooling_data: CoolingTestData, heating_data: HeatingTestData,
              cooling_bins: dict | None = None,
              heating_bins: dict | None = None) -> APFResult:
    """試験データから CSPF・HSPF・APF を一括計算する。

    暖房負荷線に使う定格冷房能力(表示値)は cooling_data の
    capacity_full_35 を自動的に用いる(B.2.6.2)。

    Examples
    --------
    >>> cool = CoolingTestData(2800, 780, capacity_half_35=1400, power_half_35=300)
    >>> heat = HeatingTestData(3600, 920, capacity_half_7=1800, power_half_7=380,
    ...                        capacity_ext_f2=4200, power_ext_f2=1500)
    >>> calculate(cool, heat).summary()
    """
    c = cspf(cooling_data, bins=cooling_bins)
    h = hspf(heating_data, rated_cooling_capacity=cooling_data.capacity_full_35,
             bins=heating_bins)
    return APFResult(cooling=c, heating=h)


# ---------------------------------------------------------------------------
# 可視化
# ---------------------------------------------------------------------------
def plot_seasonal(result: SeasonalResult):
    """負荷線・能力線と温度発生分布を重ねて描く(plotly、2段)。

    上段: 想定空調負荷線と機器の能力線(交差点=運転領域の境界)。
    下段: 外気温度の発生時間。「どの領域で長時間運転するか」が
    CSPF/HSPF を決めることが読み取れる。
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

    t = result.table
    is_cool = result.mode == "cooling"
    name = "冷房" if is_cool else "暖房"
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        vertical_spacing=0.08, row_heights=[0.65, 0.35],
                        subplot_titles=(f"想定{name}負荷と能力線 [W]",
                                        "外気温度の発生時間 [h]〔東京・規格値〕"))
    x = t["外気温度 [°C]"]
    fig.add_trace(go.Scatter(
        x=x, y=t["想定負荷 [W]"], mode="lines", name=f"想定{name}負荷",
        line=dict(color=COLORS["point"], width=2.5),
        hovertemplate="%{x}°C: %{y:,.0f} W<extra>想定負荷</extra>"), row=1, col=1)
    cap_cols = [("定格能力 [W]", "solid"), ("中間能力 [W]", "dash"),
                ("最大能力 [W]", "dot")]
    for i, (col, dash) in enumerate(cap_cols):
        if col in t.columns:
            fig.add_trace(go.Scatter(
                x=x, y=t[col], mode="lines", name=col.replace(" [W]", ""),
                line=dict(color=COLORS["cycle"], width=2, dash=dash),
                hovertemplate="%{x}°C: %{y:,.0f} W<extra>" + col + "</extra>"),
                row=1, col=1)
    fig.add_trace(go.Bar(
        x=x, y=t["発生時間 [h]"], marker_color=COLORS["saturation"],
        name="発生時間", showlegend=False,
        hovertemplate="%{x}°C: %{y} h<extra></extra>"), row=2, col=1)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"JIS C 9612 {name}期間の計算構造  "
               + ("CSPF" if is_cool else "HSPF") + f" = {result.factor:.2f}"),
        height=620,
        legend=LEGEND_TOP,
    )
    fig.update_xaxes(title_text="外気温度 [°C]", row=2, col=1)
    return fig
