"""
cooling_tower — 冷却塔の性能計算(ε-NTU 蒸発冷却モデル)
==========================================================

開放式冷却塔の出口水温・冷却能力を、外気湿球温度と NTU(塔の大きさの
無次元量)から計算するモジュールです。チラー(cycle.py)と組み合わせると
「外気湿球 → 冷却水温度 → 凝縮温度 → チラーCOP」が一気通貫でつながります。

計算モデル: 有効度-NTU法(Braun のエンタルピーポテンシャル法)
----------------------------------------------------------------
蒸発冷却の駆動力を「水温での飽和空気エンタルピー − 空気エンタルピー」と
みなし、飽和空気エンタルピーを水温に対して線形化(傾き Cs)して
熱交換器の ε-NTU 法(向流)を適用する標準的な簡易法。

    Q = ε · m_a · [h_sat(t_w,in) − h_a,in]
    ε = f(NTU, m*),  m* = (m_a·Cs) / (m_w·cp_w)
    t_w,out = t_w,in − Q / (m_w·cp_w)

Cs は水温範囲の平均で評価し、収束するまで反復する。

用語(1年後の自分へ)
----------------------
    レンジ    : 冷却水の入口−出口温度差 [K]
    アプローチ: 出口水温 − 外気湿球温度 [K](塔が大きいほど小さい。
                どれだけ頑張っても湿球温度までしか冷えない)
    NTU       : 塔の伝達性能の無次元量(充填材の量・性能に相当)。
                定格点の実測/カタログ値から required_ntu() で逆算して使う。

制約
----
- 合否判定(Verdict)は持たない: 出口水温・アプローチは性能量であり、
  その適否は接続先(チラーの凝縮条件・設計値)側で決まるため。
- 蒸発による循環水量の減少は水温計算では無視(数%の影響)。
- NTU は運転条件(水量・風量比)で変わる実態があるが、本モジュールでは
  一定として扱う(風量を大きく変える検討では NTU も補正すること)。

使い方
------
>>> from hvactools import cooling_tower as ct
>>> ntu = ct.required_ntu(t_water_in=37, t_water_out=32, twb=27,
...                       water_lpm=780, air_m3h=40000)   # 定格点からNTU逆算
>>> ct.tower_performance(37, water_lpm=780, twb=24, air_m3h=40000, ntu=ntu)
>>> ct.plot_vs_wetbulb(water_lpm=780, air_m3h=40000, ntu=ntu, t_water_in=37)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import psychrolib

from .heat_exchanger import effectiveness
from .moist_air import P_ATM

psychrolib.SetUnitSystem(psychrolib.SI)

from .constants import WATER_CP as _CP_W, AIR_DENSITY as _RHO_AIR  # noqa: E402


def _h_sat(t: float, pressure: float = P_ATM) -> float:
    """温度 t の飽和空気の比エンタルピー [kJ/kg(DA)]。"""
    return psychrolib.GetSatAirEnthalpy(t, pressure) / 1e3


def tower_performance(t_water_in: float, water_lpm: float, twb: float,
                      air_m3h: float, ntu: float,
                      pressure: float = P_ATM) -> dict:
    """冷却塔の出口水温と性能を計算する(順問題)。

    Parameters
    ----------
    t_water_in : float
        冷却水入口温度 [°C](凝縮器出口=塔入口)。
    water_lpm : float
        循環水量 [L/min]。
    twb : float
        外気湿球温度 [°C]。
    air_m3h : float
        送風量 [m³/h]。
    ntu : float
        塔の NTU [-](required_ntu() で定格点から求める)。

    Returns
    -------
    dict
        出口水温・レンジ・アプローチ・冷却能力・蒸発量など。
    """
    if t_water_in <= twb:
        raise ValueError("入口水温が湿球温度以下です(冷却塔では冷えません)。")
    m_w = water_lpm / 60.0                      # [kg/s]
    m_a = air_m3h / 3600.0 * _RHO_AIR           # [kg/s](乾き空気近似)
    h_air_in = _h_sat(twb, pressure)            # 入口空気エンタルピー(湿球で決まる)

    # Cs(飽和エンタルピーの傾き)を水温範囲の平均で評価して反復
    t_out = twb + 0.7 * (t_water_in - twb)      # 初期推定
    for _ in range(50):
        t_mean_lo, t_mean_hi = t_out, t_water_in
        cs = ((_h_sat(t_mean_hi, pressure) - _h_sat(t_mean_lo, pressure))
              / max(t_mean_hi - t_mean_lo, 1e-6))
        m_star = (m_a * cs) / (m_w * _CP_W)     # 熱容量流量比に相当
        # 有効度(向流)。m*>1 の場合は逆数系で評価する標準の取り扱い
        if m_star <= 1.0:
            eps = effectiveness(ntu, m_star, "counter")
            q = eps * m_a * (_h_sat(t_water_in, pressure) - h_air_in)
        else:
            eps = effectiveness(ntu * m_star, 1.0 / m_star, "counter")
            q = eps * (m_w * _CP_W / cs) * (_h_sat(t_water_in, pressure) - h_air_in)
        t_new = t_water_in - q / (m_w * _CP_W)
        if abs(t_new - t_out) < 1e-4:
            t_out = t_new
            break
        t_out = t_new

    evap_kg_h = q / 2450.0 * 3600.0             # 蒸発潜熱 ≈ 2450 kJ/kg
    return {
        "出口水温 [°C]": round(t_out, 2),
        "レンジ [K]": round(t_water_in - t_out, 2),
        "アプローチ [K]": round(t_out - twb, 2),
        "冷却能力 [kW]": round(q, 1),
        "蒸発量 [kg/h]": round(evap_kg_h, 1),
        "NTU [-]": round(ntu, 3),
    }


def required_ntu(t_water_in: float, t_water_out: float, twb: float,
                 water_lpm: float, air_m3h: float,
                 pressure: float = P_ATM) -> float:
    """定格点(カタログ・実測)の水温条件を満たす NTU を逆算する(二分法)。

    例: JIS 標準条件(入口37/出口32°C・湿球27°C)の定格点から求めた NTU を
    tower_performance() に渡せば、任意の湿球温度・水量での出口水温を
    予測できる。
    """
    if not (twb < t_water_out < t_water_in):
        raise ValueError("湿球 < 出口水温 < 入口水温 の関係で指定してください。")
    lo, hi = 0.01, 20.0
    # 実現可能性の検証: NTU 上限でも指定出口水温に届かない条件(水量過多・
    # 風量不足など)では、二分法が上限に張り付いて誤った NTU を返してしまう。
    # 先に上限 NTU での到達可能な最低出口水温を評価しておく。
    t_out_min = tower_performance(t_water_in, water_lpm, twb, air_m3h, hi,
                                  pressure)["出口水温 [°C]"]
    if t_out_min > t_water_out + 1e-3:
        raise ValueError(
            f"その条件では到達不能です(NTU上限{hi:.0f}でも出口 {t_out_min:.1f}°C "
            f">目標 {t_water_out}°C)。水量を減らす・風量を増やす・出口水温の"
            "指定を緩めるかしてください。")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        t_out = tower_performance(t_water_in, water_lpm, twb, air_m3h, mid,
                                  pressure)["出口水温 [°C]"]
        if t_out > t_water_out:   # まだ冷え足りない → NTU を増やす
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def performance_vs_wetbulb(water_lpm: float, air_m3h: float, ntu: float,
                           t_water_in: float,
                           twb_range=np.arange(10, 29, 1.0)) -> pd.DataFrame:
    """外気湿球温度を振ったときの出口水温・アプローチの表を返す。

    中間期・冬期に冷却水温度がどこまで下がるか(フリークーリングの
    ポテンシャル、チラーCOP改善の余地)を見る。
    """
    rows = []
    for twb in twb_range:
        if t_water_in <= twb + 0.5:
            continue
        r = tower_performance(t_water_in, water_lpm, float(twb), air_m3h, ntu)
        rows.append({"外気湿球 [°C]": float(twb), **r})
    return pd.DataFrame(rows)


def water_loss(q_kw: float, circulation_lpm: float,
               cycles_of_concentration: float = 5.0) -> dict:
    """冷却塔の水損失(蒸発・ブロー・飛散)を見積もる。

    Parameters
    ----------
    q_kw : float
        放熱量 [kW]。
    circulation_lpm : float
        循環水量 [L/min](飛散損失の算定に使用)。
    cycles_of_concentration : float
        濃縮倍数 N。ブロー量 = 蒸発量/(N−1)。
        水質管理(スケール・腐食)とのトレードオフで通常 3〜7。
    """
    if cycles_of_concentration <= 1:
        raise ValueError("濃縮倍数は 1 より大きい値を指定してください。")
    evap = q_kw / 2450.0 * 3600.0                     # [kg/h] ≒ [L/h]
    blow = evap / (cycles_of_concentration - 1.0)
    drift = circulation_lpm * 60.0 * 0.0001           # 飛散 ≈ 循環量の0.01%
    total = evap + blow + drift
    return {
        "蒸発損失 [L/h]": round(evap, 1),
        "ブロー量 [L/h]": round(blow, 1),
        "飛散損失 [L/h]": round(drift, 2),
        "補給水量 [L/h]": round(total, 1),
        "年間補給水量 [m³](3000h運転)": round(total * 3000 / 1000, 0),
    }


def plot_vs_wetbulb(water_lpm: float, air_m3h: float, ntu: float,
                    t_water_in: float, twb_range=np.arange(10, 29, 1.0)):
    """湿球温度に対する出口水温・アプローチの曲線を描く(plotly)。"""
    import plotly.graph_objects as go

    from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

    df = performance_vs_wetbulb(water_lpm, air_m3h, ntu, t_water_in, twb_range)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["外気湿球 [°C]"], y=df["出口水温 [°C]"], mode="lines+markers",
        name="出口水温", line=dict(color=COLORS["cycle"], width=2.5),
        hovertemplate="湿球 %{x}°C → 出口 %{y:.1f}°C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=df["外気湿球 [°C]"], y=df["外気湿球 [°C]"], mode="lines",
        name="理論限界(湿球温度)",
        line=dict(color=COLORS["saturation"], width=1.5, dash="dash"),
        hoverinfo="skip"))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"冷却塔性能曲線(入口{t_water_in}°C, NTU={ntu:.2f})"
              " — 出口水温は湿球温度までしか下がらない",
        xaxis_title="外気湿球温度 [°C]", yaxis_title="冷却水出口温度 [°C]",
        legend=LEGEND_TOP,
    )
    return fig
