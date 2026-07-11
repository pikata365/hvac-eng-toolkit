"""
comfort — 温熱快適性(PMV/PPD)と暑さ指数(WBGT)
==================================================

空調の最終目的である「人の温熱環境」を評価するモジュールです。

1. **PMV / PPD**(ISO 7730)
   PMV(予測平均温冷感申告): −3(寒い)〜+3(暑い)の温冷感指標。
   PPD(予測不満足者率): その環境に不満足な人の割合 [%]。
   快適の目安は |PMV| ≤ 0.5(PPD ≤ 10%)。
2. **快適域の可視化**: 湿り空気線図上に |PMV| ≤ 0.5 の領域を描く。
   「設定温度を上げても気流や着衣で快適域に入るか」の検討に使う。
3. **WBGT(暑さ指数)**: 熱中症リスクの指標 [°C]。
   環境省の5段階基準で判定し、気象データから年間リスク時間も集計できる。

PMVの入力6要素(1年後の自分へ)
--------------------------------
    tdb : 乾球温度 [°C]        tr  : 平均放射温度 [°C](不明なら tdb と同じ)
    vel : 気流速度 [m/s]        rh  : 相対湿度 [%]
    met : 代謝量 [met]          clo : 着衣量 [clo]

    met の目安: 座位安静1.0 / 事務作業1.1〜1.2 / 立ち作業1.6 / 歩行2.0
    clo の目安: 夏の軽装0.5 / 長袖シャツ0.7 / スーツ1.0 / 冬の重ね着1.5

制約
----
- PMV は定常・一様環境のモデル。局所不快(ドラフト・上下温度差・
  放射の非対称)は ISO 7730 の別評価が必要。
- WBGT は黒球温度の実測がない場合の簡易推定(屋内: 放射なし想定)。
  直射日光下・放射熱源近傍では黒球温度を実測して渡すこと。

使い方
------
>>> from hvactools import comfort
>>> comfort.pmv_ppd(tdb=26, vel=0.15, rh=50, met=1.1, clo=0.5)
>>> comfort.plot_comfort_zone(met=1.1, clo=0.5, vel=0.2)   # 線図に快適域
>>> comfort.wbgt(tdb=32, rh=65)                            # 暑さ指数
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import psychrolib

from .moist_air import P_ATM
from .results import Verdict

psychrolib.SetUnitSystem(psychrolib.SI)


# ---------------------------------------------------------------------------
# 1. PMV / PPD(ISO 7730 の算出アルゴリズム)
# ---------------------------------------------------------------------------
def pmv_ppd(tdb: float, tr: float | None = None, vel: float = 0.1,
            rh: float = 50.0, met: float = 1.2, clo: float = 0.5,
            wme: float = 0.0) -> dict:
    """PMV・PPD を計算する(ISO 7730 附属書のアルゴリズムを移植)。

    Parameters
    ----------
    tdb : float
        乾球温度 [°C]。
    tr : float, optional
        平均放射温度 [°C]。省略時は乾球温度と同じとみなす
        (窓際・放射パネルがない一般室の近似)。
    vel : float
        気流速度 [m/s](居住域の平均。0.1 が静穏)。
    rh : float
        相対湿度 [%]。
    met : float
        代謝量 [met](1 met = 58.15 W/m²)。
    clo : float
        着衣量 [clo](1 clo = 0.155 m²K/W)。
    wme : float
        外部仕事 [met](通常 0)。

    Returns
    -------
    dict
        {"PMV": float, "PPD [%]": float, "判定": str}
        判定は |PMV|≤0.5 で「快適」、≤1.0 で「許容」、それ以外は
        「暑い側/寒い側で不快」。
    """
    tr = tdb if tr is None else tr
    # 水蒸気分圧 [Pa](ISO 7730 の式)
    pa = rh * 10.0 * np.exp(16.6536 - 4030.183 / (tdb + 235.0))

    icl = 0.155 * clo                 # 着衣熱抵抗 [m²K/W]
    m = met * 58.15                   # 代謝量 [W/m²]
    w = wme * 58.15
    mw = m - w
    fcl = 1.0 + 1.29 * icl if icl <= 0.078 else 1.05 + 0.645 * icl
    hcf = 12.1 * np.sqrt(vel)         # 強制対流の熱伝達率

    taa, tra = tdb + 273.0, tr + 273.0
    # 着衣表面温度 t_cl の反復解(ISO 7730 の逐次代入)
    tcla = taa + (35.5 - tdb) / (3.5 * icl + 0.1)
    p1 = icl * fcl
    p2 = p1 * 3.96
    p3 = p1 * 100.0
    p4 = p1 * taa
    p5 = 308.7 - 0.028 * mw + p2 * (tra / 100.0) ** 4
    xn = tcla / 100.0
    xf = tcla / 50.0
    hc = hcf
    for _ in range(150):
        xf = (xf + xn) / 2.0
        hcn = 2.38 * abs(100.0 * xf - taa) ** 0.25   # 自然対流
        hc = max(hcf, hcn)
        xn = (p5 + p4 * hc - p2 * xf ** 4) / (100.0 + p3 * hc)
        if abs(xn - xf) <= 1e-5:
            break
    else:
        raise RuntimeError("PMVの着衣表面温度が収束しませんでした。入力値を確認してください。")
    tcl = 100.0 * xn - 273.0

    # 人体の熱損失各項 [W/m²]
    hl1 = 3.05e-3 * (5733.0 - 6.99 * mw - pa)          # 皮膚拡散
    hl2 = 0.42 * (mw - 58.15) if mw > 58.15 else 0.0   # 発汗
    hl3 = 1.7e-5 * m * (5867.0 - pa)                   # 呼吸(潜熱)
    hl4 = 0.0014 * m * (34.0 - tdb)                    # 呼吸(顕熱)
    hl5 = 3.96 * fcl * (xn ** 4 - (tra / 100.0) ** 4)  # 放射
    hl6 = fcl * hc * (tcl - tdb)                       # 対流

    ts = 0.303 * np.exp(-0.036 * m) + 0.028
    pmv = float(ts * (mw - hl1 - hl2 - hl3 - hl4 - hl5 - hl6))
    ppd = float(100.0 - 95.0 * np.exp(-0.03353 * pmv ** 4 - 0.2179 * pmv ** 2))

    if abs(pmv) <= 0.5:
        judge = "快適(|PMV|≤0.5)"
    elif abs(pmv) <= 1.0:
        judge = "許容範囲(|PMV|≤1.0)"
    else:
        judge = "不快(暑い側)" if pmv > 0 else "不快(寒い側)"
    return {"PMV": round(pmv, 2), "PPD [%]": round(ppd, 1), "判定": judge}


#: ISO 7730 の環境カテゴリ別 PMV 許容範囲(附属書A 表A.1)
#: A: |PMV| ≤ 0.2 / B: ≤ 0.5 / C: ≤ 0.7(一般事務所の設計目標は B が通例)
PMV_CATEGORY = {"A": 0.2, "B": 0.5, "C": 0.7}


def judge_comfort(pmv: float, category: str = "B") -> Verdict:
    """PMV を ISO 7730 の環境カテゴリ基準で合否判定する(判定層)。

    Parameters
    ----------
    pmv : float
        評価する PMV 値(:func:`pmv_ppd` の結果)。
    category : {"A", "B", "C"}
        ISO 7730 のカテゴリ(:data:`PMV_CATEGORY`)。既定は B(|PMV|≤0.5)。

    Returns
    -------
    Verdict
        合否・実測 PMV と閾値の理由・根拠(ISO 7730)。
    """
    if category not in PMV_CATEGORY:
        raise ValueError(f"category は {list(PMV_CATEGORY)} のいずれかを指定してください。")
    limit = PMV_CATEGORY[category]
    basis = f"ISO 7730 カテゴリ{category}(|PMV| ≤ {limit})"
    if abs(pmv) <= limit:
        return Verdict(True, f"合格(カテゴリ{category})",
                       reasons=(f"PMV {pmv:+.2f}(|PMV| ≤ 閾値 {limit})",),
                       basis=basis)
    side = "暑い側" if pmv > 0 else "寒い側"
    return Verdict(False, f"不合格({side})",
                   reasons=(f"PMV {pmv:+.2f}(|PMV| > 閾値 {limit})",),
                   basis=basis)


def comfort_table(cases: dict, **common) -> pd.DataFrame:
    """複数条件の PMV/PPD を一括計算して表にする。

    Parameters
    ----------
    cases : dict
        {ケース名: pmv_ppd のキーワード引数 dict}。
    **common
        全ケース共通の引数(met, clo など)。
    """
    rows = []
    for name, kw in cases.items():
        res = pmv_ppd(**{**common, **kw})
        rows.append({"ケース": name, **kw, **res})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1b. 局所不快(ISO 7730)— 全身 PMV では見えない部位ごとの不快
# ---------------------------------------------------------------------------
# PMV は全身・一様環境のモデルで、「足元が寒い」「首すじに風が当たる」「冷たい
# 窓に片側が向く」といった局所不快は捉えない。ISO 7730 は各要因の不満率(PD)・
# ドラフトリスク(DR)を式で与える。ここは指標(式)を実装する。指標を駆動する
# 入力(局所気流・上下温度差・表面温度)は別途(仮定 or 成層モデル)与える。
def draught_rate(air_temp: float, air_velocity: float,
                 turbulence_pct: float = 40.0) -> float:
    """ドラフトリスク DR [%](ISO 7730)。気流による局所不快。

    DR = (34 − t)·(v − 0.05)^0.62·(0.37·v·Tu + 3.14)

    t: 局所空気温 [°C], v: 局所平均風速 [m/s](0.05未満は0扱い),
    Tu: 乱れ強さ [%](混合換気 ~40)。低温・高風速・高乱れで大きい。
    """
    v = float(air_velocity)
    if v < 0.05:
        return 0.0
    dr = (34.0 - air_temp) * (v - 0.05) ** 0.62 * (0.37 * v * turbulence_pct + 3.14)
    return float(min(max(dr, 0.0), 100.0))


def vertical_diff_pd(dt_head_foot: float) -> float:
    """上下温度差(頭1.1m − 足0.1m)による不満率 PD [%](ISO 7730)。

    PD = 100 / (1 + exp(5.76 − 0.856·Δt))、Δt<8℃ が適用範囲。
    """
    return float(100.0 / (1.0 + np.exp(5.76 - 0.856 * abs(dt_head_foot))))


def floor_temp_pd(floor_temp: float) -> float:
    """床表面温度による不満率 PD [%](ISO 7730)。約25℃で最小(~6%)。

    PD = 100 − 94·exp(−1.387 + 0.118·t_f − 0.0025·t_f²)
    """
    pd_val = 100.0 - 94.0 * np.exp(-1.387 + 0.118 * floor_temp
                                   - 0.0025 * floor_temp ** 2)
    return float(max(pd_val, 0.0))


_ASYM_COEFFS = {
    "warm_ceiling": (2.84, 0.174, 5.5),   # 暖かい天井
    "cool_wall": (6.61, 0.345, 0.0),      # 冷たい壁(窓)
    "cool_ceiling": (9.93, 0.50, 0.0),    # 冷たい天井
    "warm_wall": (3.72, 0.052, 0.0),      # 暖かい壁
}


def radiant_asymmetry_pd(dt_pr: float, kind: str = "cool_wall") -> float:
    """放射非対称による不満率 PD [%](ISO 7730)。冷たい窓・暖かい天井等。

    種類 kind: "warm_ceiling" / "cool_wall"(窓) / "cool_ceiling" / "warm_wall"。
    Δt_pr: 放射温度非対称 [℃]。
    """
    if kind not in _ASYM_COEFFS:
        raise ValueError(f"kind は {list(_ASYM_COEFFS)} のいずれか")
    a, b, offset = _ASYM_COEFFS[kind]
    pd_val = 100.0 / (1.0 + np.exp(a - b * abs(dt_pr))) - offset
    return float(max(pd_val, 0.0))


def local_discomfort(air_temp: float, air_velocity: float,
                     turbulence_pct: float = 40.0, dt_head_foot: float = 0.0,
                     floor_temp: float | None = None, radiant_asym: float = 0.0,
                     asym_type: str = "cool_wall") -> dict:
    """ISO 7730 の局所不快指標をまとめて返す(スポット/パーソナル空調の評価)。

    Returns
    -------
    dict : ドラフトリスク DR・上下温度差 PD・放射非対称 PD(・床温度 PD)。
    """
    out = {
        "ドラフトリスク DR [%]": round(draught_rate(air_temp, air_velocity,
                                              turbulence_pct), 1),
        "上下温度差 PD [%]": round(vertical_diff_pd(dt_head_foot), 1),
        "放射非対称 PD [%]": round(radiant_asymmetry_pd(radiant_asym, asym_type), 1),
    }
    if floor_temp is not None:
        out["床温度 PD [%]"] = round(floor_temp_pd(floor_temp), 1)
    return out


# ---------------------------------------------------------------------------
# 2. 湿り空気線図への快適域の重ね描き
# ---------------------------------------------------------------------------
def plot_comfort_zone(met: float = 1.1, clo: float = 0.5, vel: float = 0.15,
                      tr_offset: float = 0.0, states=None, cloud=None,
                      t_min: float = 16, t_max: float = 34,
                      w_max_g: float = 20, pressure: float = P_ATM):
    """|PMV| ≤ 0.5 の快適域を湿り空気線図に重ねて描く(plotly)。

    Parameters
    ----------
    met, clo, vel : float
        評価する活動量・着衣量・気流速度(この条件での快適域を描く)。
    tr_offset : float
        平均放射温度と乾球温度の差 [K](窓際の日射なら +2〜3 等)。
    states, cloud
        psychro_chart.plot_chart_plotly と同じ(状態点・BEMS点群の重ね描き)。
    t_min, t_max, w_max_g, pressure
        線図の範囲。

    Returns
    -------
    plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go

    from . import psychro_chart
    from .plot_style import COLORS

    fig = psychro_chart.plot_chart_plotly(
        states=states, cloud=cloud, t_min=t_min, t_max=t_max,
        w_max_g=w_max_g, pressure=pressure)

    # PMV を (乾球, 絶対湿度) の格子上で評価
    ts = np.arange(t_min, t_max + 0.25, 0.25)
    ws = np.arange(0.0, w_max_g + 0.25, 0.25)
    z = np.full((len(ws), len(ts)), np.nan)
    for i, wg in enumerate(ws):
        for j, t in enumerate(ts):
            w_sat = psychrolib.GetHumRatioFromRelHum(t, 1.0, pressure) * 1e3
            if wg > w_sat:      # 飽和線の上は物理的に存在しない
                continue
            rh = psychrolib.GetRelHumFromHumRatio(t, wg / 1e3, pressure) * 100
            z[i, j] = pmv_ppd(t, tr=t + tr_offset, vel=vel,
                              rh=max(rh, 0.5), met=met, clo=clo)["PMV"]

    # 快適域(|PMV|≤0.5)の塗り + 境界線
    mask = np.where(np.abs(z) <= 0.5, 1.0, 0.0)
    fig.add_trace(go.Contour(
        x=ts, y=ws, z=mask, showscale=False,
        contours=dict(start=0.5, end=0.5, size=1, coloring="fill"),
        colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(45,164,78,0.25)"]],
        line=dict(width=0), hoverinfo="skip",
        name="快適域", showlegend=True,
    ))
    fig.add_trace(go.Contour(
        x=ts, y=ws, z=z, showscale=False,
        contours=dict(start=-0.5, end=0.5, size=0.5, coloring="lines",
                      showlabels=True, labelfont=dict(size=10)),
        line=dict(color="#2da44e", width=1.5),
        name="PMV等値線(−0.5/0/+0.5)", showlegend=True,
        hovertemplate="乾球 %{x:.1f}°C / %{y:.1f} g/kg<br>PMV %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(title=(
        f"快適域(|PMV|≤0.5): met={met}, clo={clo}, 気流={vel} m/s"
        + (f", 放射+{tr_offset}K" if tr_offset else "")))
    _ = COLORS  # 配色は psychro_chart 側で適用済み
    return fig


# ---------------------------------------------------------------------------
# 3. WBGT(暑さ指数)
# ---------------------------------------------------------------------------
#: WBGT の危険度区分(環境省 熱中症予防情報の5段階)[°C]
WBGT_LEVELS = [
    (31.0, "危険(運動は原則中止)"),
    (28.0, "厳重警戒(激しい運動は中止)"),
    (25.0, "警戒(積極的に休憩)"),
    (21.0, "注意(積極的に水分補給)"),
    (-99.0, "ほぼ安全"),
]


def wbgt(tdb: float, rh: float, t_globe: float | None = None,
         outdoor: bool = False, pressure: float = P_ATM) -> float:
    """WBGT(暑さ指数)[°C] を計算する。

    屋内(放射なし): WBGT = 0.7·Twb + 0.3·Tg
    屋外(日射あり): WBGT = 0.7·Twb + 0.2·Tg + 0.1·Tdb

    Parameters
    ----------
    tdb, rh : float
        乾球温度 [°C]・相対湿度 [%]。
    t_globe : float, optional
        黒球温度 [°C]。省略時は Tg = Tdb とみなす
        (**放射熱源・直射日光がない場合の近似**。炉前・屋外日向では
        必ず実測値を渡すこと)。
    outdoor : bool
        屋外(日射あり)の式を使うか。

    Notes
    -----
    Twb には自然湿球温度の代わりに通風湿球温度(psychrolib)を用いる
    簡易法。自然湿球は通風湿球よりやや高いため、放射のある環境では
    本関数は WBGT をやや小さめに見積もる(安全側ではない)点に注意。
    """
    twb = psychrolib.GetTWetBulbFromRelHum(tdb, rh / 100.0, pressure)
    tg = tdb if t_globe is None else t_globe
    if outdoor:
        return round(0.7 * twb + 0.2 * tg + 0.1 * tdb, 1)
    return round(0.7 * twb + 0.3 * tg, 1)


def wbgt_risk(wbgt_c: float) -> str:
    """WBGT 値から危険度区分(環境省5段階)を返す。"""
    for limit, label in WBGT_LEVELS:
        if wbgt_c >= limit:
            return label
    return WBGT_LEVELS[-1][1]


def annual_wbgt_hours(weather_df: pd.DataFrame, outdoor: bool = True,
                      occupied_hours: tuple = (8, 18)) -> pd.DataFrame:
    """気象データから WBGT 危険度区分別の年間時間数を集計する。

    作業環境の熱中症対策(作業制限・休憩計画・空調整備の要否)の
    一次評価に使う。weather モジュールの標準形式 DataFrame を受け取る。
    """
    d = weather_df[(weather_df["hour"] >= occupied_hours[0])
                   & (weather_df["hour"] < occupied_hours[1])]
    vals = [wbgt(t, r, outdoor=outdoor) for t, r in zip(d["tdb"], d["rh"])]
    risks = [wbgt_risk(v) for v in vals]
    order = [label for _, label in WBGT_LEVELS]
    counts = pd.Series(risks).value_counts().reindex(order).fillna(0).astype(int)
    return pd.DataFrame({"区分": counts.index, "時間数 [h]": counts.values})
