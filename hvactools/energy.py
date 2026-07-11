"""
energy — binメソッドによる年間エネルギー・期間成績係数の見積もり
==================================================================

外気温度の出現時間分布(気象データ)と、負荷線・機器特性の簡易モデルから、
冷房期間/暖房期間の消費電力量・期間成績係数(シーズナルCOP)を見積もる
モジュールです。COPマップ(瞬時値)を「年間の電力・コスト」に翻訳する
役割を持ちます。

binメソッドとは
----------------
年間 8760 時間の外気温度を 1 K 幅の「bin(温度帯)」に集計し、
各温度帯で (負荷 × 出現時間 ÷ その温度でのCOP) を積み上げる古典的な
年間エネルギー計算法。動的シミュレーション(EnergyPlus 等)より粗いが、
機器選定・改善効果の一次評価には十分実用的。

計算モデル(前提)
------------------
1. **負荷線**: 空調負荷は外気温度の一次式と仮定する。
   冷房: 負荷 = 設計負荷 × (t − t_balance)/(t_design − t_balance)(t > t_balance)
   暖房: 負荷 = 設計負荷 × (t_balance − t)/(t_balance − t_design)(t < t_balance)
   t_balance(バランス点温度)は「空調が不要になる外気温度」で、
   内部発熱の大きい建物ほど低い(オフィスで 15〜20°C が目安)。
2. **機器**: RefrigerationCycle で外気温度ごとの全負荷COPを計算する。
   冷房: 凝縮温度 = 外気温度 + アプローチ(空冷の目安 10〜15 K)、蒸発温度は固定。
   暖房: 蒸発温度 = 外気温度 − アプローチ(目安 5〜10 K)、凝縮温度は固定。
   暖房では外気 5°C 以下でデフロスト(除霜)ペナルティを掛ける。
3. **部分負荷特性**: 全負荷COPに部分負荷倍率を掛ける。
   ``partload_onoff``(定速機: 発停ロス)/ ``partload_inverter``
   (インバータ機: 中間負荷で効率向上)の簡易曲線を用意。
   **実測やメーカーの部分負荷データがあれば必ずそちらを使うこと**
   (partload_curve 引数に任意の関数を渡せる)。

JIS C 9612(APF)との関係 ★重要★
----------------------------------
本モジュールの「期間成績係数」「APF風通年指標」は、JIS C 9612:2013 の
APF(通年エネルギー消費効率)と**同じ考え方**(温度出現分布 × 負荷線 ×
部分負荷特性)だが、**JIS 準拠値ではない**。JIS の APF は、規格が定める
東京の温度発生時間表・特定の負荷線・評価点(定格/中間)・試験条件を
使って算出するもので、それらの数表は規格文書でしか確認できない。
規格文書(JIS C 9612)を入手したら、その温度発生時間表を weather_df の
代わりに、規格の負荷線パラメータを t_design/t_balance に与えれば、
本モジュールの枠組みでほぼ再現できる(bin_method の docstring 参照)。
カタログAPFとの比較・機器間の相対比較には、条件を揃えることが最優先。

使い方
------
>>> from hvactools import weather, energy
>>> wx = weather.synthetic_year()
>>> cool = energy.bin_method(wx, mode="cooling", design_load_kw=100,
...                          capacity_kw=110, refrigerant="R410A")
>>> cool.totals            # 期間電力量・期間成績係数など
>>> energy.plot_bin_result(cool)   # bin別の内訳(plotly)
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .cycle import RefrigerationCycle
from .plot_style import COLORS, PLOTLY_LAYOUT
from .results import ResultBase


# ---------------------------------------------------------------------------
# 部分負荷特性の簡易モデル(差し替え可能)
# ---------------------------------------------------------------------------
def partload_onoff(plr: float, cd: float = 0.25) -> float:
    """定速機(発停制御)の部分負荷COP倍率。

    PLF = 1 − Cd·(1 − PLR)。発停の立ち上がりロスを劣化係数 Cd で表す
    定番の一次式(AHRI/JIS の劣化係数と同じ考え方)。
    """
    return 1.0 - cd * (1.0 - plr)


def partload_inverter(plr: float) -> float:
    """インバータ機の部分負荷COP倍率(典型形状の簡易モデル)。

    中間負荷(PLR≈0.5)で効率が最大 +15% 程度向上し、
    極低負荷(PLR<0.2)では制御・固定損失で効率が落ちる、という
    実機カタログによく見られる形を単純化したもの。

    ※ あくまで典型形状。機種によるばらつきが大きいので、
       実データがあれば bin_method(partload_curve=...) で差し替えること。
    """
    mult = 1.0 + 0.6 * plr * (1.0 - plr)      # PLR=0.5 で 1.15
    if plr < 0.2:
        mult *= 0.6 + 2.0 * plr               # PLR→0 で 0.6 倍まで低下
    return mult


# ---------------------------------------------------------------------------
# binメソッド本体
# ---------------------------------------------------------------------------
@dataclass
class BinResult(ResultBase):
    """bin_method() の計算結果。

    Attributes
    ----------
    table : pandas.DataFrame
        温度bin別の内訳(出現時間・負荷・COP・消費電力量)。
    totals : dict
        期間合計(負荷・電力量・期間成績係数・コスト等)。
    mode : str
        "cooling" または "heating"。
    """

    table: pd.DataFrame
    totals: dict
    mode: str

    def summary(self) -> pd.DataFrame:
        """期間合計を縦持ちの表で返す(ノートブック表示用)。"""
        return pd.DataFrame(
            [(k, v) for k, v in self.totals.items()], columns=["項目", "値"]
        )


def bin_method(
    weather_df: pd.DataFrame,
    mode: str = "cooling",
    design_load_kw: float = 100.0,
    t_design: float | None = None,
    t_balance: float | None = None,
    capacity_kw: float | None = None,
    refrigerant: str = "R410A",
    t_evap: float = 5.0,
    t_cond_heating: float = 45.0,
    approach: float | None = None,
    superheat: float = 5.0,
    subcool: float = 5.0,
    eta_isentropic: float = 0.75,
    partload_curve=partload_inverter,
    defrost_penalty: float = 0.10,
    occupied_hours: tuple[int, int] = (8, 18),
    price_kwh: float | None = None,
    co2_kg_kwh: float | None = None,
) -> BinResult:
    """binメソッドで冷房期間/暖房期間の消費電力量を見積もる。

    Parameters
    ----------
    weather_df : pandas.DataFrame
        weather モジュールの標準形式(tdb, hour 列を使用)。
        JIS の温度発生時間表を使いたい場合は、その時間数どおりに
        tdb を並べた DataFrame を作って渡せばよい。
    mode : {"cooling", "heating"}
        冷房期間か暖房期間か。
    design_load_kw : float
        設計(最大)負荷 [kW]。
    t_design : float, optional
        設計外気温度 [°C]。省略時 冷房 35 / 暖房 0。
    t_balance : float, optional
        バランス点温度 [°C](負荷ゼロになる外気温度)。
        省略時 冷房 20 / 暖房 15。
    capacity_kw : float, optional
        機器の定格能力 [kW]。省略時は設計負荷と同じ。
        負荷が能力を超える bin は「能力不足時間」として集計する。
    refrigerant, t_evap, t_cond_heating, approach, superheat, subcool,
    eta_isentropic
        機器(冷凍サイクル)のモデル。冷房: 蒸発温度 t_evap 固定・
        凝縮温度 = 外気 + approach(省略時 12 K)。暖房: 凝縮温度
        t_cond_heating 固定・蒸発温度 = 外気 − approach(省略時 7 K)。
    partload_curve : callable
        PLR(0〜1)→ COP倍率 の関数。既定はインバータ機の簡易曲線。
    defrost_penalty : float
        暖房時、外気 5°C 以下の bin に掛ける COP 低下率 [-](0.10 = 10%減)。
    occupied_hours : tuple(int, int)
        空調運転時間帯(weather.potential_summary と同じ)。
    price_kwh, co2_kg_kwh : float, optional
        電力単価 [円/kWh]・CO2排出係数 [kg-CO2/kWh]。
        指定すると年間コスト・CO2 も totals に含める。

    Returns
    -------
    BinResult
    """
    if mode not in ("cooling", "heating"):
        raise ValueError("mode は 'cooling' か 'heating' を指定してください。")
    is_cool = mode == "cooling"
    t_design = t_design if t_design is not None else (35.0 if is_cool else 0.0)
    t_balance = t_balance if t_balance is not None else (20.0 if is_cool else 15.0)
    approach = approach if approach is not None else (12.0 if is_cool else 7.0)
    capacity_kw = capacity_kw or design_load_kw

    # 運転時間帯の外気温度を 1K 幅の bin に集計
    d = weather_df[(weather_df["hour"] >= occupied_hours[0])
                   & (weather_df["hour"] < occupied_hours[1])]
    bins = d["tdb"].round().astype(int).value_counts().sort_index()

    rows = []
    unmet_hours = 0
    for t, hours in bins.items():
        # --- 負荷線 ---
        if is_cool:
            frac = (t - t_balance) / (t_design - t_balance)
        else:
            frac = (t_balance - t) / (t_balance - t_design)
        load = design_load_kw * frac
        if load <= 0:
            continue

        # --- その外気温度での全負荷COP ---
        try:
            if is_cool:
                cyc = RefrigerationCycle(
                    refrigerant, t_evap, max(t + approach, t_evap + 8.0),
                    superheat=superheat, subcool=subcool,
                    eta_isentropic=eta_isentropic,
                )
                cop_fl = cyc.cop_cooling
            else:
                cyc = RefrigerationCycle(
                    refrigerant, min(t - approach, t_cond_heating - 8.0),
                    t_cond_heating,
                    superheat=superheat, subcool=subcool,
                    eta_isentropic=eta_isentropic,
                )
                cop_fl = cyc.cop_heating
                if t <= 5.0:
                    cop_fl *= 1.0 - defrost_penalty  # デフロスト補正
        except ValueError:
            continue  # 物性計算不能な極端条件はスキップ

        # --- 部分負荷補正 ---
        if load > capacity_kw:
            unmet_hours += hours
            load_served = capacity_kw
        else:
            load_served = load
        plr = load_served / capacity_kw
        cop = cop_fl * partload_curve(plr)
        energy_kwh = load_served * hours / cop

        rows.append({
            "外気温度 [°C]": t,
            "出現時間 [h]": hours,
            "負荷 [kW]": round(load_served, 1),
            "負荷率 PLR [-]": round(plr, 2),
            "COP [-]": round(cop, 2),
            "熱量 [kWh]": round(load_served * hours, 0),
            "電力量 [kWh]": round(energy_kwh, 0),
        })

    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(
            "負荷が発生する温度帯がありません。t_balance / t_design と"
            "気象データの温度範囲を確認してください。"
        )

    heat_total = table["熱量 [kWh]"].sum()
    elec_total = table["電力量 [kWh]"].sum()
    totals = {
        "モード": "冷房期間" if is_cool else "暖房期間",
        "期間熱負荷 [kWh]": round(heat_total, 0),
        "期間消費電力量 [kWh]": round(elec_total, 0),
        "期間成績係数(負荷/電力)[-]": round(heat_total / elec_total, 2),
        "運転時間 [h]": int(table["出現時間 [h]"].sum()),
        "能力不足時間 [h]": int(unmet_hours),
    }
    if price_kwh is not None:
        totals["電力コスト [円]"] = round(elec_total * price_kwh, 0)
    if co2_kg_kwh is not None:
        totals["CO2排出量 [kg-CO2]"] = round(elec_total * co2_kg_kwh, 0)
    return BinResult(table=table, totals=totals, mode=mode)


def apf_style_summary(cooling: BinResult, heating: BinResult) -> pd.DataFrame:
    """冷房・暖房の bin_method 結果から「APF風」の通年指標をまとめる。

    APF風指標 = (冷房期間熱負荷 + 暖房期間熱負荷) / (通年消費電力量)

    ★ JIS C 9612 の APF と同じ**考え方**だが、規格の温度発生時間表・
    負荷線・評価条件を使っていないため **JIS 準拠値ではない**。
    機器カタログの APF と直接比較しないこと。
    **JIS 準拠の CSPF/HSPF/APF が必要な場合は hvactools.apf モジュール
    (JIS C 9612:2013 附属書B 準拠)を使うこと。**
    こちらは実在気象・実在建物での改善前後比較に使う。
    """
    load = cooling.totals["期間熱負荷 [kWh]"] + heating.totals["期間熱負荷 [kWh]"]
    elec = (cooling.totals["期間消費電力量 [kWh]"]
            + heating.totals["期間消費電力量 [kWh]"])
    rows = [
        ("冷房期間熱負荷 [kWh]", cooling.totals["期間熱負荷 [kWh]"]),
        ("冷房期間電力量 [kWh]", cooling.totals["期間消費電力量 [kWh]"]),
        ("冷房期間成績係数 [-]", cooling.totals["期間成績係数(負荷/電力)[-]"]),
        ("暖房期間熱負荷 [kWh]", heating.totals["期間熱負荷 [kWh]"]),
        ("暖房期間電力量 [kWh]", heating.totals["期間消費電力量 [kWh]"]),
        ("暖房期間成績係数 [-]", heating.totals["期間成績係数(負荷/電力)[-]"]),
        ("通年指標(APF風・非JIS)[-]", round(load / elec, 2)),
    ]
    return pd.DataFrame(rows, columns=["項目", "値"])


# ---------------------------------------------------------------------------
# 可視化
# ---------------------------------------------------------------------------
def plot_bin_result(result: BinResult) -> go.Figure:
    """bin_method() の結果を温度bin別に可視化する(plotly、3段サブプロット)。

    上段: 外気温度の出現時間、中段: 消費電力量、下段: COP。
    「どの温度帯が電力を食っているか(=対策の狙いどころ)」を読む図。
    """
    t = result.table
    label = "冷房" if result.mode == "cooling" else "暖房"
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("外気温度の出現時間 [h]", "消費電力量 [kWh]", "COP [-]"),
    )
    fig.add_trace(go.Bar(
        x=t["外気温度 [°C]"], y=t["出現時間 [h]"],
        marker_color=COLORS["saturation"], name="出現時間",
        hovertemplate="%{x}°C: %{y} h<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=t["外気温度 [°C]"], y=t["電力量 [kWh]"],
        marker_color=COLORS["cycle"], name="電力量",
        hovertemplate="%{x}°C: %{y:,.0f} kWh<extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=t["外気温度 [°C]"], y=t["COP [-]"], mode="lines+markers",
        line=dict(color=COLORS["point"], width=2), marker=dict(size=6),
        name="COP",
        hovertemplate="%{x}°C: COP %{y:.2f}<extra></extra>",
    ), row=3, col=1)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"binメソッド {label}期間の内訳  "
               f"期間電力 {result.totals['期間消費電力量 [kWh]']:,.0f} kWh / "
               f"期間成績係数 {result.totals['期間成績係数(負荷/電力)[-]']}"),
        showlegend=False, height=650,
    )
    fig.update_xaxes(title_text="外気温度 [°C]", row=3, col=1)
    return fig
