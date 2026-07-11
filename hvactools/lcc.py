"""
lcc — ライフサイクルコスト(LCC)の比較
=========================================

複数の設備案(標準機 vs 高効率機、改修する/しない 等)について、
初期費・エネルギー費・保守費・更新費を**現在価値**で累計し、
「何年目で逆転するか(ペイバック)」を可視化するモジュールです。

07(binメソッド)の年間電力量をエネルギー費の入力にすると、
熱源改善の投資判断まで一気通貫になります。

現在価値(1年後の自分へ)
--------------------------
将来のお金は割引率 r で割り引いて比較する:

    PV(n年目の支出 X) = X / (1+r)^n

- 割引率 r: 民間 3〜5%、公共 0〜2% 程度が慣例。0 にすれば単純累計。
- 電力価格上昇率 e を指定すると、n年目のエネルギー費は (1+e)^n 倍。

使い方
------
>>> from hvactools import lcc
>>> res = lcc.compare({
...     "標準機":   dict(initial=8_000_000, annual_energy_kwh=50_000),
...     "高効率機": dict(initial=11_000_000, annual_energy_kwh=38_000),
... }, years=15, price_kwh=25, discount_rate=0.03)
>>> res.table          # 案別の累計PV(年次)
>>> res.summary()      # 合計と逆転年
>>> lcc.plot_lcc(res)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import ResultBase


@dataclass
class LCCResult(ResultBase):
    """compare() の結果。

    LCC 比較は案の「選択」であり合否ではないため verdict は持たない
    (最安案・逆転年は summary() の叙述で示す)。
    """

    table: pd.DataFrame     # 行=年(0..years)、列=案、値=累計現在価値 [円]
    params: dict            # 入力条件の記録

    def summary(self) -> pd.DataFrame:
        """案別の合計 LCC と、最安案に対する差・逆転年の一覧。"""
        last = self.table.iloc[-1]
        best = last.idxmin()
        rows = []
        for name in self.table.columns:
            crossover = None
            if name != best:
                # best 案より累計が安い最後の年(=それ以降逆転)を探す
                diff = self.table[name] - self.table[best]
                cheaper = diff[diff < 0]
                if len(cheaper) and diff.iloc[-1] > 0:
                    crossover = int(cheaper.index[-1]) + 1
            rows.append({
                "案": name,
                f"LCC合計(現在価値, {len(self.table)-1}年)[円]": round(last[name], 0),
                "最安案との差 [円]": round(last[name] - last[best], 0),
                "最安案に逆転される年": crossover if crossover else "-",
            })
        return pd.DataFrame(rows)


def compare(
    alternatives: dict,
    years: int = 15,
    price_kwh: float = 25.0,
    discount_rate: float = 0.03,
    energy_escalation: float = 0.0,
) -> LCCResult:
    """複数案のライフサイクルコストを現在価値で比較する。

    Parameters
    ----------
    alternatives : dict
        {案名: 条件dict} の辞書。条件dictのキー:

        - ``initial`` : 初期費 [円](必須)
        - ``annual_energy_kwh`` : 年間電力量 [kWh](energy.bin_method の
          結果を入れると熱源検討と接続できる)
        - ``annual_maintenance`` : 年間保守費 [円](省略時 0)
        - ``replacement_cost`` / ``replacement_every`` :
          更新費 [円] と更新周期 [年](省略時 更新なし)
    years : int
        評価期間 [年]。
    price_kwh : float
        電力単価 [円/kWh](初年度)。
    discount_rate : float
        割引率 [-](0 で単純累計)。
    energy_escalation : float
        電力価格の年上昇率 [-]。

    Returns
    -------
    LCCResult
    """
    data = {}
    for name, alt in alternatives.items():
        initial = alt["initial"]
        kwh = alt.get("annual_energy_kwh", 0.0)
        maint = alt.get("annual_maintenance", 0.0)
        rep_cost = alt.get("replacement_cost", 0.0)
        rep_every = alt.get("replacement_every", None)

        cum = [float(initial)]  # 0年目 = 初期費のみ
        for n in range(1, years + 1):
            energy = kwh * price_kwh * (1 + energy_escalation) ** n
            cash = energy + maint
            if rep_every and rep_cost and n % rep_every == 0 and n < years:
                cash += rep_cost
            cum.append(cum[-1] + cash / (1 + discount_rate) ** n)
        data[name] = cum
    table = pd.DataFrame(data, index=range(years + 1))
    table.index.name = "年"
    return LCCResult(table=table, params=dict(
        years=years, price_kwh=price_kwh, discount_rate=discount_rate,
        energy_escalation=energy_escalation))


def plot_lcc(result: LCCResult) -> go.Figure:
    """累計現在価値の推移を描く(交点=投資回収の年)。"""
    fig = go.Figure()
    for i, name in enumerate(result.table.columns):
        fig.add_trace(go.Scatter(
            x=result.table.index, y=result.table[name] / 1e4,
            mode="lines+markers", name=name,
            line=dict(color=COLORS["series"][i % len(COLORS["series"])], width=2),
            marker=dict(size=5),
            hovertemplate=f"{name}<br>%{{x}}年: %{{y:,.0f}} 万円<extra></extra>",
        ))
    p = result.params
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"ライフサイクルコスト比較(割引率 {p['discount_rate']:.0%}, "
               f"電力 {p['price_kwh']}円/kWh"
               + (f", 上昇率 {p['energy_escalation']:.0%}/年" if p["energy_escalation"] else "")
               + ")— 線の交点が投資回収の年"),
        xaxis_title="経過年数 [年]",
        yaxis_title="累計コスト(現在価値)[万円]",
        legend=LEGEND_TOP,
    )
    return fig
