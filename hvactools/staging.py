"""
staging — 熱源群の台数制御・負荷配分・IPLV
=============================================

複数台のチラー(熱源)を、ある負荷に対して何台・どの割合で運転すると
最も効率が良いかを、部分負荷特性(:mod:`hvactools.performance_map` の
考え方)に基づいて決めるモジュールです。台数切替点の算出と、IPLV
(統合部分負荷値)による年間効率の指標化を扱います。

部分負荷効率(1年後の自分へ)
------------------------------
チラーの COP は負荷率(PLR)で変わり、多くの機種は PLR 40〜70% 付近が
最高効率で、低負荷では補機動力の比率が増えて悪化する。したがって

    「1台を低負荷で回す」より「切替点で台数を増減し、各台を良い PLR に保つ」

方が省エネになることが多い。均等配分と最適配分を比較すると効果が見える。

IPLV(AHRI 550/590):
    IPLV = 0.01·A + 0.42·B + 0.45·C + 0.12·D
    A,B,C,D は PLR 100/75/50/25% での COP(効率)。実運用の重み付き平均効率の
    指標(1点の定格 COP より実力に近い)。

使い方
------
>>> from hvactools import staging
>>> cop = lambda plr: -1.2*plr**2 + 1.6*plr + 4.0     # PLR→COP 曲線
>>> staging.optimal_dispatch(load_kw=600, n_units=3, unit_capacity_kw=300, cop_curve=cop)
>>> staging.iplv(cop_curve=cop)
>>> staging.staging_table(cop_curve=cop, unit_capacity_kw=300, n_units=3)

制約
----
同一機の等分割・単純な PLR→COP 曲線を前提とした概算です。異機種混在・
冷却水温の影響・起動停止ロスの厳密化はメーカーデータで補ってください。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP


def _power(load_kw, cop):
    return load_kw / cop if cop > 0 else float("inf")


def optimal_dispatch(load_kw: float, n_units: int, unit_capacity_kw: float,
                     cop_curve) -> dict:
    """ある負荷に対する最適な運転台数と1台あたり負荷を求める。

    運転台数 k(1..n)ごとに「均等配分で各台 PLR=load/(k·cap)」としたときの
    総消費電力を計算し、最小のものを選ぶ。

    Parameters
    ----------
    load_kw : float
        総冷房負荷 [kW]。
    n_units : int
        設置台数。
    unit_capacity_kw : float
        1台の定格能力 [kW]。
    cop_curve : callable
        PLR(0〜1)→ COP を返す関数。

    Returns
    -------
    dict : 最適台数・各台PLR・総電力・全台運転比の削減。
    """
    # 負荷0(以下)は全台停止が正常な結果(消費電力0)
    if load_kw <= 0:
        return {"運転台数": 0, "各台PLR": 0.0, "COP": 0.0, "総電力 [kW]": 0.0,
                "全台運転比の削減 [%]": 0.0}
    best = None
    best_power = float("inf")
    for k in range(1, n_units + 1):
        cap = k * unit_capacity_kw
        if load_kw > cap:
            continue          # k台では容量不足
        plr = load_kw / cap
        cop = cop_curve(plr)
        power = _power(load_kw, cop)
        if power < best_power:   # 生の値で比較(丸め前)
            best_power = power
            best = {"運転台数": k, "各台PLR": round(plr, 3), "COP": round(cop, 3),
                    "総電力 [kW]": round(power, 2)}
    if best is None:
        max_cap = n_units * unit_capacity_kw
        if load_kw > max_cap:
            raise ValueError("全台運転しても容量不足です。")
        # 容量は足りているのに評価不能 = COP曲線が全域で非正(電力を算定不能)
        raise ValueError("COP曲線が全域で非正のため消費電力を評価できません(cop_curveを確認)。")
    # 全台運転(n台均等)との比較(power_all が有限・正のときのみ)
    plr_all = load_kw / (n_units * unit_capacity_kw)
    power_all = _power(load_kw, cop_curve(plr_all))
    if power_all and np.isfinite(power_all):
        best["全台運転比の削減 [%]"] = round((1 - best["総電力 [kW]"] / power_all) * 100, 1)
    else:
        best["全台運転比の削減 [%]"] = None
    return best


def staging_table(cop_curve, unit_capacity_kw: float, n_units: int,
                  load_points=None) -> pd.DataFrame:
    """負荷を振って最適台数・COP・電力を一覧する(台数切替点が見える)。"""
    if load_points is None:
        max_load = n_units * unit_capacity_kw
        load_points = np.linspace(0.05 * max_load, max_load, 20)
    rows = []
    for load in load_points:
        d = optimal_dispatch(float(load), n_units, unit_capacity_kw, cop_curve)
        rows.append({
            "負荷 [kW]": round(float(load), 1),
            "総負荷率 [%]": round(load / (n_units * unit_capacity_kw) * 100, 0),
            "最適運転台数": d["運転台数"],
            "各台PLR": d["各台PLR"],
            "システムCOP": d["COP"],
            "総電力 [kW]": d["総電力 [kW]"],
        })
    return pd.DataFrame(rows)


def switch_points(cop_curve, unit_capacity_kw: float, n_units: int) -> list:
    """台数を1台増やすべき負荷(切替点)[kW] のリストを返す。"""
    tbl = staging_table(cop_curve, unit_capacity_kw, n_units,
                        load_points=np.linspace(1, n_units * unit_capacity_kw, 400))
    points = []
    prev = int(tbl["最適運転台数"].iloc[0])
    for _, row in tbl.iterrows():
        cur = int(row["最適運転台数"])
        if cur != prev:
            points.append({"切替負荷 [kW]": round(float(row["負荷 [kW]"]), 0),
                           "台数": f"{prev}→{cur}"})
            prev = cur
    return points


def iplv(cop_curve) -> dict:
    """IPLV(統合部分負荷値, AHRI 550/590 の重み)を計算する。

    IPLV = 0.01·COP(100%) + 0.42·COP(75%) + 0.45·COP(50%) + 0.12·COP(25%)
    """
    a, b, c, d = (cop_curve(1.0), cop_curve(0.75), cop_curve(0.5), cop_curve(0.25))
    value = 0.01 * a + 0.42 * b + 0.45 * c + 0.12 * d
    return {
        "COP(100%)": round(a, 3), "COP(75%)": round(b, 3),
        "COP(50%)": round(c, 3), "COP(25%)": round(d, 3),
        "IPLV": round(value, 3),
    }


def plot_staging(cop_curve, unit_capacity_kw: float, n_units: int) -> go.Figure:
    """負荷に対するシステム COP と運転台数を描く(台数切替が段で見える)。"""
    from plotly.subplots import make_subplots
    tbl = staging_table(cop_curve, unit_capacity_kw, n_units,
                        load_points=np.linspace(1, n_units * unit_capacity_kw, 120))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=tbl["負荷 [kW]"], y=tbl["システムCOP"],
                             mode="lines", name="システムCOP",
                             line=dict(color=COLORS["cycle"], width=2.5)),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=tbl["負荷 [kW]"], y=tbl["最適運転台数"],
                             mode="lines", name="運転台数",
                             line=dict(color=COLORS["point"], width=2, shape="hv")),
                  secondary_y=True)
    fig.update_layout(
        **PLOTLY_LAYOUT, title="熱源台数制御(最適台数とシステムCOP)",
        legend=LEGEND_TOP)
    fig.update_xaxes(title_text="総冷房負荷 [kW]")
    fig.update_yaxes(title_text="システムCOP", secondary_y=False)
    fig.update_yaxes(title_text="運転台数", secondary_y=True, dtick=1)
    return fig
