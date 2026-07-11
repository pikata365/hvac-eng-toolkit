"""
props — CoolProp の薄いラッパー(危険パターンの一元化)
========================================================

CoolProp を「そのまま」使うと事故になりやすいパターンを 1 箇所に
閉じ込めるための基盤層モジュールです。単純な物性取得(密度・エンタルピー
等)は各モジュールが直接 ``PropsSI`` を呼んで構いません。ここに置くのは
**間違えると黙って誤答になる**次の 3 パターンだけです。

なぜこの層があるか(1年後の自分へ)
------------------------------------
1. **乾き度の番兵値**: ``PropsSI("Q", ...)`` は二相域の外(過冷却液・
   過熱蒸気)で例外を投げず **番兵値 -1.0** を返す。これを気づかず
   質量収支 1/(1−x) などに使うと、物理的に不可能な値が黙って計算される
   (実際に開発中、cycle_two_stage の最適中間圧探索で起きた事故)。
   → :func:`quality` が 0 ≤ Q ≤ 1 の範囲チェックを一手に引き受ける。
2. **飽和線の bubble/dew の使い分け**: R407C のような非共沸混合冷媒は
   同じ圧力でも飽和液(bubble, Q=0)と飽和蒸気(dew, Q=1)の温度が
   約 5 K ずれる(温度すべり)。Q=0/Q=1 のマジックナンバーを散在させる
   と「どちらの飽和線か」の意図が読めなくなる。
   → :func:`t_sat` / :func:`p_sat` / :func:`dp_dt_sat` は
   ``line="dew"`` / ``"bubble"`` を明示させる。
3. **ゲージ圧と絶対圧**: 現場の圧力計は MPaG(ゲージ圧)、CoolProp は
   絶対圧 [Pa]。+0.101325 MPa の変換を各所に直書きすると単位事故のもと。
   → :func:`gauge_to_abs_mpa` / :func:`abs_to_gauge_mpa` に一元化。

単位の約束
----------
CoolProp 本体に合わせて圧力は Pa(ゲージ圧変換関数のみ MPa)、
温度の入出力はパッケージの慣例に合わせて °C とする
(:func:`t_sat` の戻り値・:func:`p_sat` / :func:`dp_dt_sat` の ``t_c``)。

使い方
------
>>> from hvactools import props
>>> props.quality(1.0e6, 250e3, "R410A")          # 二相域外なら NaN
>>> props.t_sat(1.0e6, "R407C", line="dew")        # 露点 [°C]
>>> props.t_sat(1.0e6, "R407C", line="bubble")     # 沸点 [°C](約5K低い)
>>> props.gauge_to_abs_mpa(0.75)                   # 0.851325 MPa(abs)
"""

from __future__ import annotations

import math

from CoolProp.CoolProp import PropsSI

#: 摂氏 ⇔ ケルビン変換のオフセット
_T0 = 273.15

#: 標準大気圧 [MPa](ゲージ圧 ⇔ 絶対圧の変換に使用)
P_ATM_MPA = 0.101325

#: 飽和線の指定 → CoolProp の乾き度 Q への対応
_LINE_Q = {"dew": 1.0, "bubble": 0.0}


def _line_to_q(line: str) -> float:
    """飽和線の指定文字列を CoolProp の乾き度 Q に変換する。"""
    try:
        return _LINE_Q[line]
    except KeyError:
        raise ValueError(
            f"line は 'dew'(Q=1, 飽和蒸気=ガス側)か 'bubble'(Q=0, 飽和液=液側)"
            f"を指定してください(受け取った値: {line!r})。非共沸冷媒では両者の"
            "温度が数 K ずれるため、どちらの飽和線かを明示する必要があります。"
        ) from None


# ---------------------------------------------------------------------------
# 1. 乾き度(番兵値 -1.0 の検出)
# ---------------------------------------------------------------------------
def quality(p_pa: float, h_j_kg: float, refrigerant: str,
            strict: bool = False) -> float:
    """圧力・比エンタルピーから乾き度 Q [-] を求める。

    CoolProp は二相域の外(過冷却液・過熱蒸気)で例外ではなく
    **番兵値 -1.0** を返すため、0 ≤ Q ≤ 1 の範囲外は無効値として扱う。

    Parameters
    ----------
    p_pa : float
        圧力 [Pa](絶対圧)。
    h_j_kg : float
        比エンタルピー [J/kg]。
    refrigerant : str
        冷媒名(CoolProp 名)。
    strict : bool, default False
        False: 二相域外なら NaN を返す(表示で "-" にする用途など)。
        True : 二相域外なら ValueError(乾き度を後段の計算に使う場合は
        こちらを使い、黙った誤答を防ぐ)。

    Returns
    -------
    float
        乾き度 Q(0〜1)。二相域外は NaN(strict=False 時)。
    """
    x = PropsSI("Q", "P", p_pa, "H", h_j_kg, refrigerant)
    if not (0.0 <= x <= 1.0):
        if strict:
            raise ValueError(
                f"{refrigerant} の P={p_pa / 1e6:.4f} MPa, h={h_j_kg / 1e3:.1f} kJ/kg "
                f"は二相域外です(CoolProp の返値 Q={x:.3g}。過冷却液または"
                "過熱蒸気の状態で、乾き度は定義できません)。"
            )
        return float("nan")
    return float(x)


# ---------------------------------------------------------------------------
# 2. 飽和温度・飽和圧力・飽和線の勾配(bubble/dew を明示)
# ---------------------------------------------------------------------------
def t_sat(p_pa: float, refrigerant: str, line: str = "dew") -> float:
    """圧力に対する飽和温度 [°C] を返す。

    Parameters
    ----------
    p_pa : float
        圧力 [Pa](絶対圧)。
    refrigerant : str
        冷媒名(CoolProp 名)。
    line : {"dew", "bubble"}
        "dew" = 露点(Q=1, 飽和蒸気側。吸入・吐出ガスの評価はこちら)、
        "bubble" = 沸点(Q=0, 飽和液側。凝縮器出口・液管の評価はこちら)。
        非共沸冷媒(R407C 等)は両者が数 K ずれるため必ず意図した側を選ぶ。

    Returns
    -------
    float : 飽和温度 [°C]
    """
    return PropsSI("T", "P", p_pa, "Q", _line_to_q(line), refrigerant) - _T0


def p_sat(t_c: float, refrigerant: str, line: str = "dew") -> float:
    """温度に対する飽和圧力 [Pa] を返す。

    Parameters
    ----------
    t_c : float
        温度 [°C]。
    refrigerant : str
        冷媒名(CoolProp 名)。
    line : {"dew", "bubble"}
        :func:`t_sat` と同じ。「蒸発温度=露点」「凝縮温度=沸点」の定義
        (cycle.py 参照)なら、蒸発圧力は "dew"、凝縮圧力は "bubble"。

    Returns
    -------
    float : 飽和圧力 [Pa](絶対圧)
    """
    return PropsSI("P", "T", t_c + _T0, "Q", _line_to_q(line), refrigerant)


def dp_dt_sat(refrigerant: str, t_c: float | None = None,
              p_pa: float | None = None, line: str = "dew") -> float:
    """飽和線の勾配 dP/dT [Pa/K] を返す(中心差分 ±0.5 K)。

    配管圧損を飽和温度の低下に換算する(ΔTsat = ΔP / (dP/dT))用途
    (sizing.py)のための関数。評価点は温度 ``t_c`` [°C] か
    圧力 ``p_pa`` [Pa] の**どちらか一方**で指定する。

    Parameters
    ----------
    refrigerant : str
        冷媒名(CoolProp 名)。
    t_c : float, optional
        評価温度 [°C]。
    p_pa : float, optional
        評価圧力 [Pa]。指定した場合は ``line`` の飽和温度に換算して評価する。
    line : {"dew", "bubble"}
        どちらの飽和線の勾配か。ΔTsat 換算では「飽和温度とその感度を
        同じ飽和線で統一して評価する」こと(液管= bubble、
        ガス管= dew。混在させると非共沸冷媒で歪む)。

    Returns
    -------
    float : dP/dT [Pa/K]
    """
    q = _line_to_q(line)
    if (t_c is None) == (p_pa is None):
        raise ValueError(
            "評価点は t_c(温度 [°C])か p_pa(圧力 [Pa])のどちらか一方を"
            f"指定してください(受け取った値: t_c={t_c}, p_pa={p_pa})。"
        )
    if p_pa is not None:
        t_k = PropsSI("T", "P", p_pa, "Q", q, refrigerant)   # [K]
    else:
        t_k = t_c + _T0
    # 中心差分(±0.5 K → 差の分母は 1 K なので差分そのままが dP/dT)
    return (PropsSI("P", "T", t_k + 0.5, "Q", q, refrigerant)
            - PropsSI("P", "T", t_k - 0.5, "Q", q, refrigerant))


# ---------------------------------------------------------------------------
# 3. ゲージ圧 ⇔ 絶対圧
# ---------------------------------------------------------------------------
def gauge_to_abs_mpa(p_gauge_mpa: float) -> float:
    """ゲージ圧 [MPaG] → 絶対圧 [MPa(abs)](+0.101325 MPa)。

    現場の圧力計・サービスポートの読み(MPaG)を CoolProp に渡す前の変換。
    """
    return p_gauge_mpa + P_ATM_MPA


def abs_to_gauge_mpa(p_abs_mpa: float) -> float:
    """絶対圧 [MPa(abs)] → ゲージ圧 [MPaG](−0.101325 MPa)。"""
    return p_abs_mpa - P_ATM_MPA


def is_two_phase(p_pa: float, h_j_kg: float, refrigerant: str) -> bool:
    """状態 (P, h) が二相域内かどうかを返す(:func:`quality` の判定版)。"""
    return not math.isnan(quality(p_pa, h_j_kg, refrigerant))
