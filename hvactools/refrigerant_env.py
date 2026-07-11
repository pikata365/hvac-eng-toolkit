"""
refrigerant_env — 冷媒の環境影響・法規チェック
=================================================

冷媒転換(R410A → R32 / R454B / R290 など)を、性能
(:func:`hvactools.cycle.compare_refrigerants`)だけでなく
**環境影響と法規**の面からも比較するためのモジュールです。

扱う指標
--------
- GWP(地球温暖化係数, AR5 100年値): 冷媒 1kg が CO2 何 kg 相当か
- CO2換算量: 充填量 [kg] × GWP = tCO2-eq(フロン排出抑制法の管理単位)
- フロン排出抑制法の簡易点検頻度目安: 定格出力から点検区分を判定
- TEWI(Total Equivalent Warming Impact): 直接影響(漏洩+廃棄時放出)と
  間接影響(運転電力の CO2)の合計。冷媒 GWP と機器効率の綱引きを可視化。

TEWI(1年後の自分へ)
--------------------
    TEWI = GWP·L·n·m + GWP·m·(1−α_recovery)       … 直接(漏洩・廃棄)
         + E_annual·β·n                            … 間接(運転電力)

    L: 年間漏洩率, n: 運転年数, m: 充填量, α: 回収率,
    E_annual: 年間消費電力量 [kWh], β: 電力の CO2 排出係数 [kgCO2/kWh]

低 GWP 化(直接↓)と高効率化(間接↓)のどちらが効くかは用途次第で、
TEWI はその判断材料になります(間接影響が支配的な機器が多い)。

データの出典と注意
------------------
GWP 値は IPCC AR5(100年)に基づく代表値です。法規・報告の正式な数値は
必ず一次情報(フロン排出抑制法の政令・告示、メーカー SDS)で確認してください。

使い方
------
>>> from hvactools import refrigerant_env as renv
>>> renv.gwp_table(["R410A", "R32", "R454B", "R290", "R717"])
>>> renv.co2_equivalent("R410A", charge_kg=3.0)
>>> renv.inspection_requirement(rated_output_kw=45)
>>> res = renv.tewi(...); res.summary()
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import ResultBase

# GWP(IPCC AR5, 100年)代表値。混合冷媒は成分加重の公称値。
# 正式値は法規・SDS を参照(ここは検討用の目安)。
GWP_AR5 = {
    "R410A": 1924, "R32": 675, "R454B": 466, "R466A": 733,
    "R134a": 1300, "R1234yf": 0.5, "R1234ze": 0.5,
    "R290": 0.02, "R600a": 0.02, "R717": 0.0, "R744": 1.0,
    "R407C": 1624, "R404A": 3943, "R507A": 3985, "R22": 1760,
    "R448A": 1387, "R449A": 1397, "R513A": 573,
}

# 冷媒の ASHRAE 安全クラス(A1:不燃, A2L:微燃, A3:強燃, B2L:微燃・毒性)
SAFETY_CLASS = {
    "R410A": "A1", "R32": "A2L", "R454B": "A2L", "R466A": "A1",
    "R134a": "A1", "R1234yf": "A2L", "R1234ze": "A2L",
    "R290": "A3", "R600a": "A3", "R717": "B2L", "R744": "A1",
    "R407C": "A1", "R404A": "A1", "R507A": "A1", "R22": "A1",
    "R448A": "A1", "R449A": "A1", "R513A": "A1",
}


def gwp(refrigerant: str) -> float:
    """冷媒の GWP(AR5, 100年)を返す。未登録なら KeyError。"""
    try:
        return GWP_AR5[refrigerant]
    except KeyError:
        raise KeyError(
            f"{refrigerant} の GWP が未登録です。登録済み: {sorted(GWP_AR5)}")


def gwp_table(refrigerants: list[str]) -> pd.DataFrame:
    """複数冷媒の GWP・安全クラス一覧(GWP 昇順)。"""
    rows = []
    for r in refrigerants:
        rows.append({
            "冷媒": r,
            "GWP(AR5)": GWP_AR5.get(r, None),
            "安全クラス": SAFETY_CLASS.get(r, "-"),
        })
    df = pd.DataFrame(rows).sort_values("GWP(AR5)", na_position="last")
    return df.reset_index(drop=True)


def co2_equivalent(refrigerant: str, charge_kg: float) -> dict:
    """充填量 [kg] を CO2 換算 [tCO2-eq] にする(= GWP × 充填量 / 1000)。"""
    g = gwp(refrigerant)
    return {
        "冷媒": refrigerant,
        "GWP": g,
        "充填量 [kg]": charge_kg,
        "CO2換算 [tCO2-eq]": round(g * charge_kg / 1000, 3),
    }


def inspection_requirement(rated_output_kw: float) -> dict:
    """フロン排出抑制法の「簡易点検・定期点検」の目安を返す。

    第一種特定製品の定期点検義務のしきい値(圧縮機の定格出力ベース)を
    簡易判定します。エアコンディショナーの区分の代表的な目安:

    - 全機器: 3ヶ月に1回以上の簡易点検(目視)
    - 定格出力 7.5kW 以上 50kW 未満 : 3年に1回以上の定期点検
    - 定格出力 50kW 以上           : 1年に1回以上の定期点検

    ※ 冷凍冷蔵機器は区分が異なります。正式な区分・周期は必ず政令で確認。
    """
    if rated_output_kw >= 50:
        periodic = "1年に1回以上"
    elif rated_output_kw >= 7.5:
        periodic = "3年に1回以上"
    else:
        periodic = "定期点検の義務なし(簡易点検のみ)"
    return {
        "定格出力 [kW]": rated_output_kw,
        "簡易点検": "3ヶ月に1回以上(全機器)",
        "定期点検": periodic,
        "注記": "エアコン区分の目安。冷凍冷蔵機器・正式値は政令を参照。",
    }


@dataclass
class TEWIResult(ResultBase):
    """tewi() の結果。

    TEWI は案比較のための環境影響量(合否基準を持つ規制値ではない)なので
    verdict は持たない(法規のしきい値判定は inspection_requirement 側)。
    """

    direct_leak: float      # 漏洩による直接影響 [tCO2]
    direct_disposal: float  # 廃棄時放出の直接影響 [tCO2]
    indirect: float         # 運転電力の間接影響 [tCO2]
    params: dict

    @property
    def total(self) -> float:
        """TEWI 合計 [tCO2]"""
        return self.direct_leak + self.direct_disposal + self.indirect

    def summary(self) -> pd.DataFrame:
        """内訳の一覧。

        合計が 0 の場合(例: GWP=0 の冷媒 + 電力 0)は割合を "-" 表示にする
        (ゼロ除算の回避)。
        """
        t = self.total
        rows = [
            ("直接(年間漏洩)", self.direct_leak),
            ("直接(廃棄時放出)", self.direct_disposal),
            ("間接(運転電力)", self.indirect),
            ("TEWI 合計", t),
        ]

        def ratio(k: str, v: float):
            if t == 0:
                return "-"  # 合計0では割合が定義できない
            return round(v / t * 100, 1) if k != "TEWI 合計" else 100.0

        return pd.DataFrame([
            {"区分": k, "tCO2": round(v, 2), "割合 [%]": ratio(k, v)}
            for k, v in rows])


def tewi(refrigerant: str, charge_kg: float, annual_energy_kwh: float,
         years: int = 15, leak_rate: float = 0.05, recovery: float = 0.85,
         co2_factor: float = 0.43) -> TEWIResult:
    """TEWI(総等価温暖化影響)を計算する。

    Parameters
    ----------
    refrigerant : str
        冷媒名(GWP を内部で参照)。
    charge_kg : float
        冷媒充填量 [kg]。
    annual_energy_kwh : float
        年間消費電力量 [kWh](energy.bin_method 等の結果を入れる)。
    years : int
        機器の運転年数 [年]。
    leak_rate : float
        年間漏洩率 [-](空調で 0.02〜0.1 程度が目安)。
    recovery : float
        廃棄時の冷媒回収率 [-](回収されない (1−α) が放出)。
    co2_factor : float
        電力の CO2 排出係数 [kgCO2/kWh](日本の系統平均で 0.4〜0.5 程度)。

    Returns
    -------
    TEWIResult
    """
    g = gwp(refrigerant)
    direct_leak = g * leak_rate * years * charge_kg / 1000
    direct_disposal = g * charge_kg * (1 - recovery) / 1000
    indirect = annual_energy_kwh * co2_factor * years / 1000
    return TEWIResult(
        direct_leak=direct_leak, direct_disposal=direct_disposal,
        indirect=indirect,
        params=dict(refrigerant=refrigerant, charge_kg=charge_kg, gwp=g,
                    years=years, leak_rate=leak_rate, recovery=recovery,
                    co2_factor=co2_factor, annual_energy_kwh=annual_energy_kwh))


def compare_tewi(cases: dict, **common) -> pd.DataFrame:
    """複数案の TEWI を横並び比較する。

    >>> compare_tewi({
    ...   "R410A機": dict(refrigerant="R410A", charge_kg=3, annual_energy_kwh=12000),
    ...   "R32機":   dict(refrigerant="R32",   charge_kg=2.4, annual_energy_kwh=11000),
    ... }, years=15)
    """
    rows = []
    for name, kw in cases.items():
        res = tewi(**{**common, **kw})
        rows.append({
            "案": name,
            "冷媒": kw["refrigerant"],
            "GWP": res.params["gwp"],
            "直接 [tCO2]": round(res.direct_leak + res.direct_disposal, 2),
            "間接 [tCO2]": round(res.indirect, 2),
            "TEWI [tCO2]": round(res.total, 2),
        })
    return pd.DataFrame(rows)


def plot_tewi(cases: dict, **common) -> go.Figure:
    """複数案の TEWI を直接/間接の積み上げ棒で比較する。"""
    df = compare_tewi(cases, **common)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["案"], y=df["直接 [tCO2]"], name="直接(冷媒)",
                         marker_color=COLORS["point"]))
    fig.add_trace(go.Bar(x=df["案"], y=df["間接 [tCO2]"], name="間接(電力)",
                         marker_color=COLORS["cycle"]))
    fig.update_layout(
        **PLOTLY_LAYOUT, barmode="stack",
        title="TEWI 比較(直接=冷媒漏洩・廃棄, 間接=運転電力の CO2)",
        yaxis_title="TEWI [tCO2]",
        legend=LEGEND_TOP,
    )
    return fig
