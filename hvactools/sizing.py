"""
sizing — ダクト・冷媒配管のサイジング(管径選定)
====================================================

設計実務の定番である「風量/能力から管径を選ぶ」計算を行うモジュールです。
選定表の代わりに、候補サイズの一覧表(速度・圧損・判定つき)を返します。

1. **丸ダクト**: Darcy-Weisbach 式 + Swamee-Jain の摩擦係数
   (亜鉛めっき鋼板の粗さ 0.15 mm)。等摩擦法(目標 Pa/m)で選定。
2. **冷媒配管**: RefrigerationCycle から冷媒流量・物性(密度・粘度)を
   取得し、JIS 銅管の候補サイズごとに 流速・圧損・**飽和温度換算損失
   ΔTsat** を計算。ガス管は油戻り最低流速もチェックする。

判定基準の目安(1年後の自分へ)
--------------------------------
- ダクト: 低速ダクト 目標 0.8〜1.5 Pa/m、風速 主ダクト ≤ 8〜10 m/s
  (騒音・漏気の観点。居室系の枝は ≤ 5 m/s 程度)
- 冷媒ガス管(吸入・吐出): ΔTsat ≤ 1 K 相当が慣用目標。
  油戻りのため最低流速 横引き ≥ 4 m/s・立上り ≥ 6 m/s(目安)
- 冷媒液管: 流速 ≤ 1.5 m/s(液ハンマ・浸食防止)。圧損による過冷却度の
  食いつぶし(ΔTsat < 過冷却度)でフラッシュガスを防ぐ

制約
----
- 圧損は直管ベース。継手・弁類は「相当長」に含めて渡すこと
  (実配管長の 1.3〜2 倍が初期の目安)。
- 二相流の立上り管(オイルトラップ設計)や長配管の冷媒量追加などの
  詳細はメーカー技術資料によること。本モジュールは一次選定用。

使い方
------
>>> from hvactools import sizing
>>> sizing.duct_table(airflow_m3h=3000)                 # ダクト候補一覧
>>> sizing.size_round_duct(3000, target_pa_per_m=1.0)   # 推奨サイズ
>>> from hvactools import RefrigerationCycle
>>> cyc = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
>>> sizing.refrigerant_line_table(cyc, line="suction", length_m=20)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

from .cycle import RefrigerationCycle
from .props import dp_dt_sat
from .validation import require_in

# ---------------------------------------------------------------------------
# 物性・寸法の定数
# ---------------------------------------------------------------------------
#: 亜鉛めっき鋼板ダクトの絶対粗さ [m]
DUCT_ROUGHNESS = 0.15e-3
#: 空気の密度 [kg/m³]・粘度 [Pa·s](20°C 近傍の代表値)
AIR_RHO, AIR_MU = 1.2, 1.82e-5
#: 標準的な丸ダクト径の系列 [mm]
DUCT_SIZES_MM = (100, 125, 150, 175, 200, 250, 300, 350, 400,
                 450, 500, 600, 700, 800, 900, 1000)
#: 冷媒用銅管(JIS りん脱酸銅)の (外径 [mm], 肉厚 [mm])
COPPER_TUBES = (
    (6.35, 0.80), (9.52, 0.80), (12.70, 0.80), (15.88, 1.00),
    (19.05, 1.00), (22.22, 1.00), (25.40, 1.00), (28.58, 1.00),
    (31.75, 1.10), (34.92, 1.10), (38.10, 1.35), (41.28, 1.35),
)
#: 銅管の絶対粗さ [m]
COPPER_ROUGHNESS = 1.5e-6


def _friction_factor(re: float, rel_rough: float) -> float:
    """Swamee-Jain 式による Darcy 摩擦係数(乱流)。層流は 64/Re。"""
    if re < 2300:
        return 64.0 / max(re, 1.0)
    return 0.25 / (np.log10(rel_rough / 3.7 + 5.74 / re**0.9)) ** 2


def _dp_per_m(m_dot: float, d_i: float, rho: float, mu: float,
              rough: float) -> tuple:
    """円管の圧損 [Pa/m] と流速 [m/s] を返す。"""
    area = np.pi * d_i**2 / 4.0
    v = m_dot / rho / area
    re = rho * v * d_i / mu
    f = _friction_factor(re, rough / d_i)
    return f / d_i * rho * v**2 / 2.0, v


# ---------------------------------------------------------------------------
# 1. 丸ダクト
# ---------------------------------------------------------------------------
def duct_table(airflow_m3h: float, sizes_mm=DUCT_SIZES_MM) -> pd.DataFrame:
    """候補径ごとの風速・単位圧損の一覧表を返す。"""
    m_dot = airflow_m3h / 3600.0 * AIR_RHO
    rows = []
    for d_mm in sizes_mm:
        dp, v = _dp_per_m(m_dot, d_mm / 1e3, AIR_RHO, AIR_MU, DUCT_ROUGHNESS)
        rows.append({"呼び径 [mm]": d_mm, "風速 [m/s]": round(v, 2),
                     "単位圧損 [Pa/m]": round(dp, 3)})
    return pd.DataFrame(rows)


def size_round_duct(airflow_m3h: float, target_pa_per_m: float = 1.0,
                    v_max: float = 8.0, sizes_mm=DUCT_SIZES_MM) -> dict:
    """等摩擦法で丸ダクト径を選定する。

    目標単位圧損以下・最大風速以下を満たす最小径を返す。

    Parameters
    ----------
    airflow_m3h : float
        風量 [m³/h]。
    target_pa_per_m : float
        目標単位圧損 [Pa/m](低速ダクトの慣用値 0.8〜1.5)。
    v_max : float
        許容最大風速 [m/s](騒音・漏気の観点)。
    """
    df = duct_table(airflow_m3h, sizes_mm)
    ok = df[(df["単位圧損 [Pa/m]"] <= target_pa_per_m)
            & (df["風速 [m/s]"] <= v_max)]
    if ok.empty:
        raise ValueError("候補系列内に条件を満たす径がありません。"
                         "系列の追加か角ダクトの検討を。")
    row = ok.iloc[0]
    return {"呼び径 [mm]": int(row["呼び径 [mm]"]),
            "風速 [m/s]": row["風速 [m/s]"],
            "単位圧損 [Pa/m]": row["単位圧損 [Pa/m]"]}


def rect_equivalent_diameter(a_mm: float, b_mm: float) -> float:
    """角ダクト a×b の円形相当径 [mm](等圧損: Huebscher の式)。"""
    a, b = a_mm, b_mm
    return 1.30 * (a * b) ** 0.625 / (a + b) ** 0.25


# ---------------------------------------------------------------------------
# 2. 冷媒配管
# ---------------------------------------------------------------------------
def refrigerant_line_table(cycle: RefrigerationCycle, line: str = "suction",
                           length_m: float = 20.0, riser: bool = False,
                           tubes=COPPER_TUBES) -> pd.DataFrame:
    """冷媒配管の候補サイズ一覧(流速・圧損・ΔTsat・判定)を返す。

    Parameters
    ----------
    cycle : RefrigerationCycle
        運転条件(冷媒流量・配管内の物性の取得元)。
    line : {"suction", "discharge", "liquid"}
        吸入ガス管 / 吐出ガス管 / 液管。
    length_m : float
        相当長 [m](継手・弁を含めた等価長さ。実長の1.3〜2倍が目安)。
    riser : bool
        立上り管か(ガス管の油戻り最低流速の判定に使用)。

    Returns
    -------
    pandas.DataFrame
        銅管サイズ別の内径・流速・圧損・飽和温度換算損失 ΔTsat と判定。

    Notes
    -----
    ΔTsat は「圧損を飽和温度の低下に換算した値」。吸入管の ΔTsat は
    実質的な蒸発温度低下(能力・COPのロス)、液管の ΔTsat は過冷却度の
    食いつぶし(フラッシュガス発生リスク)を意味する。
    """
    ref = cycle.refrigerant
    m_dot = cycle.mass_flow  # [kg/s]
    require_in(line, "line", ("suction", "discharge", "liquid"))
    if line == "suction":
        p, h = cycle.pt1.P, cycle.pt1.h
        t_sat_ref = cycle.pt1.P          # ΔTsat は蒸発圧力基準
        v_min = 6.0 if riser else 4.0    # 油戻り最低流速の目安
        dtsat_max, v_max = 1.0, 20.0
    elif line == "discharge":
        p, h = cycle.pt2.P, cycle.pt2.h
        t_sat_ref = cycle.pt2.P
        v_min = 6.0 if riser else 4.0
        dtsat_max, v_max = 1.0, 25.0
    else:  # line == "liquid"(有効値は上の require_in で検証済み)
        p, h = cycle.pt3.P, cycle.pt3.h
        t_sat_ref = cycle.pt3.P
        v_min, dtsat_max, v_max = 0.0, cycle.subcool * 0.5, 1.5

    rho = PropsSI("D", "P", p, "H", h, ref)
    mu = PropsSI("V", "P", p, "H", h, ref)
    # 飽和温度の圧力感度 dP/dTsat(ΔTsat 換算用)。
    # 液ラインは沸点(bubble)、ガスライン(吸入・吐出)は露点(dew)と、
    # 飽和温度・その感度を同じ飽和線で統一して評価する(温度すべりのある
    # 非共沸冷媒 R407C 等で bubble と dew を混在させると液ラインが歪むため)。
    sat_line = "bubble" if line == "liquid" else "dew"
    dp_dt = dp_dt_sat(ref, p_pa=t_sat_ref, line=sat_line)

    rows = []
    for od, wall in tubes:
        d_i = (od - 2 * wall) / 1e3
        dp_m, v = _dp_per_m(m_dot, d_i, rho, mu, COPPER_ROUGHNESS)
        dtsat = dp_m * length_m / dp_dt
        checks = []
        if dtsat > dtsat_max:
            checks.append(f"ΔTsat>{dtsat_max:.1f}K")
        if v > v_max:
            checks.append("流速過大")
        if line != "liquid" and v < v_min:
            checks.append("油戻り流速不足")
        rows.append({
            "銅管 OD [mm]": od, "内径 [mm]": round(od - 2 * wall, 2),
            "流速 [m/s]": round(v, 2),
            "圧損 [kPa]": round(dp_m * length_m / 1e3, 2),
            "ΔTsat [K]": round(dtsat, 3),
            "判定": "OK" if not checks else " / ".join(checks),
        })
    df = pd.DataFrame(rows)
    df.attrs["条件"] = (f"{ref} {line} 相当長{length_m}m "
                        f"流量{m_dot*3600:.0f}kg/h" + (" 立上り" if riser else ""))
    return df


def recommend_refrigerant_line(cycle: RefrigerationCycle, line: str = "suction",
                               length_m: float = 20.0,
                               riser: bool = False) -> dict:
    """判定 OK の最小サイズ(=最も経済的な管径)を返す。"""
    df = refrigerant_line_table(cycle, line, length_m, riser)
    ok = df[df["判定"] == "OK"]
    if ok.empty:
        raise ValueError(
            "候補系列内に条件を満たすサイズがありません。相当長の短縮、"
            "サイズ系列の追加、または二重立上り管などの検討を。")
    return ok.iloc[0].to_dict()
