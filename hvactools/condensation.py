"""
condensation — 結露リスクの判定と可視化
=========================================

「表面温度が室内空気の露点温度を下回ると結露する」という基本原理に
基づいて、窓・壁・ダクトなどの結露リスクを判定するモジュールです。

対象とする結露(1年後の自分へ)
--------------------------------
- **冬型結露**: 暖房中の室内の湿った空気が、断熱の弱い部位
  (窓ガラス・熱橋・押入れの外壁側)の低温表面に触れて結露する。
  → 表面温度は室内外温度差と熱貫流率から推定できる(surface_temp)。
- **夏型(設備系)結露**: 冷水配管・冷風ダクト・吹出口などの低温表面に、
  周囲の湿った空気(天井裏・機械室)が触れて結露する。
  → 表面温度 ≒ 冷水温度・給気温度で直接評価できる。

判定はいずれも
    余裕 = 表面温度 − 空気の露点温度
で行い、余裕が小さい(目安 +2 K 未満)なら注意、負なら結露発生とする。

制約
----
- 定常・一次元の簡易計算。熱橋の二次元効果、放射の影響、室内側の
  気流条件(家具裏など h_in が小さい場所)は安全側に見積もること。
- 内部結露(壁体内の水蒸気移動)は対象外(グレーザー法などが必要)。

使い方
------
>>> from hvactools import condensation as cond
>>> from hvactools import MoistAirState
>>> room = MoistAirState.from_rh(22, 50, name="室内(冬)")
>>> ts = cond.surface_temp(t_in=22, t_out=0, u_value=4.7)   # 単板ガラス
>>> cond.condensation_risk(room, ts)                         # 判定 dict
>>> cond.risk_table(room, {"単板ガラス": 4.7, "ペアガラス": 2.9}, t_out=0)
"""

from __future__ import annotations

import pandas as pd
import psychrolib

from .moist_air import MoistAirState
from .results import Verdict

psychrolib.SetUnitSystem(psychrolib.SI)

#: 室内側表面熱伝達率のデフォルト [W/(m²·K)](壁・窓の一般値)
H_IN_DEFAULT = 9.0


def surface_temp(t_in: float, t_out: float, u_value: float,
                 h_in: float = H_IN_DEFAULT) -> float:
    """熱貫流率から部材の室内側表面温度 [°C] を推定する(定常一次元)。

        t_s = t_in − U·(t_in − t_out)/h_in

    Parameters
    ----------
    t_in, t_out : float
        室内温度・室外温度 [°C]。
    u_value : float
        部材の熱貫流率 U [W/(m²·K)]。
        目安: 単板ガラス 4.7〜6 / ペアガラス 2.9 / Low-Eペア 1.7 /
        無断熱壁 3〜4 / 断熱壁 0.3〜0.6。
    h_in : float, default 9.0
        室内側表面熱伝達率 [W/(m²·K)]。カーテン裏・家具裏など
        気流のよどむ場所は 4〜6 程度に下げて(=表面温度が下がる)
        安全側に評価する。
    """
    return t_in - u_value * (t_in - t_out) / h_in


def condensation_risk(air: MoistAirState, t_surface: float,
                      margin_warn: float = 2.0) -> dict:
    """表面温度と空気状態から結露リスクを判定する。

    Parameters
    ----------
    air : MoistAirState
        表面に触れる空気(室内空気、天井裏の空気など)。
    t_surface : float
        評価する表面の温度 [°C]。
    margin_warn : float, default 2.0
        「注意」とする余裕のしきい値 [K]。

    Returns
    -------
    dict
        露点温度・余裕 [K]・判定(``"判定"`` は記号+ラベルの表示文字列、
        ``"verdict"`` は :class:`~hvactools.results.Verdict`)・
        結露しないための空気側の上限絶対湿度と上限相対湿度。
        verdict.ok は「余裕が margin_warn 以上で安全」の場合のみ True
        (「注意」はリスク側なので False)。
    """
    tdp = air.tdp
    margin = t_surface - tdp
    basis = "表面温度 < 露点で結露(飽和判定)"
    if margin < 0:
        verdict = Verdict(
            False, "結露",
            reasons=(f"表面 {t_surface:.1f}°C < 露点 {tdp:.1f}°C"
                     f"(余裕 {margin:.1f} K)",),
            basis=basis)
    elif margin < margin_warn:
        verdict = Verdict(
            False, "注意(余裕小)",
            reasons=(f"余裕 {margin:.1f} K < しきい値 {margin_warn} K"
                     f"(表面 {t_surface:.1f}°C / 露点 {tdp:.1f}°C)",),
            basis=basis)
    else:
        verdict = Verdict(
            True, "安全",
            reasons=(f"余裕 {margin:.1f} K ≥ しきい値 {margin_warn} K"
                     f"(表面 {t_surface:.1f}°C / 露点 {tdp:.1f}°C)",),
            basis=basis)
    # この表面温度で結露しない空気側の上限: W_max = W_sat(t_surface)
    w_max = psychrolib.GetHumRatioFromRelHum(t_surface, 1.0, air.pressure)
    rh_max = psychrolib.GetRelHumFromHumRatio(air.tdb, w_max, air.pressure) * 100
    return {
        "空気": f"{air.tdb:.1f}°C / {air.rh:.0f}%",
        "露点温度 [°C]": round(tdp, 1),
        "表面温度 [°C]": round(t_surface, 1),
        "余裕 [K]": round(margin, 1),
        "判定": f"{verdict.mark} {verdict.label}",
        "verdict": verdict,
        "許容絶対湿度 [g/kg]": round(w_max * 1e3, 2),
        "許容相対湿度 [%]": round(min(rh_max, 100.0), 1),
    }


def risk_table(air: MoistAirState, surfaces: dict, t_out: float | None = None,
               h_in: float = H_IN_DEFAULT, margin_warn: float = 2.0) -> pd.DataFrame:
    """複数部位の結露リスクを一括判定して表にする。

    Parameters
    ----------
    air : MoistAirState
        室内空気。
    surfaces : dict
        {部位名: U値} または {部位名: 表面温度} の辞書。
        ``t_out`` を与えた場合は **U値** [W/(m²·K)] とみなして
        表面温度を計算する。与えない場合は **表面温度** [°C] とみなす
        (冷水配管・ダクトなど直接温度が分かる場合)。
    t_out : float, optional
        室外温度 [°C](U値から表面温度を出す場合に必要)。
    h_in : float
        室内側表面熱伝達率 [W/(m²·K)]。
    margin_warn : float
        「注意」の余裕しきい値 [K]。

    Returns
    -------
    pandas.DataFrame
        部位ごとの表面温度・余裕・判定・許容湿度の一覧。

    Examples
    --------
    >>> room = MoistAirState.from_rh(22, 50)
    >>> risk_table(room, {"単板ガラス": 4.7, "ペアガラス": 2.9,
    ...                   "Low-Eペア": 1.7}, t_out=0)
    >>> # 夏の天井裏: 表面温度を直接指定
    >>> attic = MoistAirState.from_rh(32, 70)
    >>> risk_table(attic, {"冷水往管(断熱不良)": 8.0, "ダクト表面": 16.0})
    """
    rows = []
    for name, val in surfaces.items():
        ts = surface_temp(air.tdb, t_out, val, h_in) if t_out is not None else val
        r = condensation_risk(air, ts, margin_warn)
        # 表(叙述層)では「判定」列(記号+ラベル)で示す。Verdict オブジェクト
        # そのものを列に入れると dataclass の repr が表示されて読めないため外す。
        r.pop("verdict")
        r = {"部位": name, **({"U値 [W/m²K]": val} if t_out is not None else {}), **r}
        rows.append(r)
    return pd.DataFrame(rows)


def plot_risk_chart(air: MoistAirState, surfaces: dict, t_out: float | None = None,
                    h_in: float = H_IN_DEFAULT, **chart_kwargs):
    """結露リスクを湿り空気線図上に可視化する(matplotlib)。

    室内空気の状態点から左(等絶対湿度)へ伸ばした線が飽和線と交わる点が
    露点。各部位の表面温度を飽和線上の点として描くので、
    **露点より左(低温側)にある部位は結露**、と図から直読できる。

    Parameters
    ----------
    air, surfaces, t_out, h_in
        :func:`risk_table` と同じ。
    **chart_kwargs
        psychro_chart.plot_chart に渡す追加引数(t_min, t_max など)。

    Returns
    -------
    matplotlib.axes.Axes
    """
    from . import psychro_chart
    from .plot_style import COLORS

    # 露点(状態点から等絶対湿度で左に行き飽和線に当たる点)
    dew = MoistAirState.from_rh(air.tdp, 100.0, air.pressure, name="露点")
    ax = psychro_chart.plot_chart(states=[air, dew], processes=[(air, dew)],
                                  **chart_kwargs)

    # 各部位の表面温度を飽和線上にプロット(結露する側を赤系で強調)
    for name, val in surfaces.items():
        ts = surface_temp(air.tdb, t_out, val, h_in) if t_out is not None else val
        w_sat_g = psychrolib.GetHumRatioFromRelHum(ts, 1.0, air.pressure) * 1e3
        risky = ts < air.tdp
        color = COLORS["point"] if risky else "#2da44e"
        ax.plot(ts, w_sat_g, "s", color=color, ms=8, zorder=5)
        ax.annotate(f"{name}\n{ts:.1f}°C {'【結露】' if risky else ''}",
                    (ts, w_sat_g), textcoords="offset points", xytext=(-10, 10),
                    fontsize=9, color=color, ha="right")
    ax.set_title("結露リスク図: 露点より左(低温)の表面は結露する")
    return ax
