"""
units — 空調実務の単位換算
============================

海外仕様書・メーカー資料・古い図面で頻出する単位の相互換算を行う
小さなユーティリティです。換算係数を暗記・検索する手間をなくします。

対応する単位系(次元グループ)
--------------------------------
    power     : kW, W, kcal/h, USRt(米冷凍トン), JRt(日本冷凍トン), BTU/h
    airflow   : m3/h, m3/min, L/s, CFM
    waterflow : L/min, m3/h, GPM(US)
    pressure  : Pa, kPa, MPa, bar, mmAq, kgf/cm2, psi, mmHg, atm
    energy    : kWh, MJ, kcal, BTU

温度は係数換算でないため専用関数(c_to_f / f_to_c)を使う。

使い方
------
>>> from hvactools import units
>>> units.convert(10, "USRt", "kW")     # 35.17 kW
>>> units.convert(2000, "CFM", "m3/h")  # 3398 m³/h
>>> units.table("pressure")             # 圧力単位の換算表
"""

from __future__ import annotations

import pandas as pd

# 各次元グループ: {単位名: SI基準値への係数}(値 × 係数 = 基準単位の値)
_DIMENSIONS = {
    "power": {  # 基準: kW
        "kW": 1.0, "W": 1e-3, "kcal/h": 1 / 859.845,
        "USRt": 3.51685,          # 米冷凍トン(2000lb氷/24h)
        "JRt": 3.86,              # 日本冷凍トン(1000kg氷/24h ≒ 3320kcal/h)
        "BTU/h": 1 / 3412.142,
    },
    "airflow": {  # 基準: m3/h
        "m3/h": 1.0, "m3/min": 60.0, "L/s": 3.6, "CFM": 1.699011,
    },
    "waterflow": {  # 基準: L/min
        "L/min": 1.0, "m3/h": 1000 / 60, "GPM": 3.785412,
    },
    "pressure": {  # 基準: Pa
        "Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "bar": 1e5,
        "mmAq": 9.80665, "kgf/cm2": 98066.5, "psi": 6894.757,
        "mmHg": 133.322, "atm": 101325.0,
    },
    "energy": {  # 基準: kWh
        "kWh": 1.0, "MJ": 1 / 3.6, "kcal": 1 / 859.845, "BTU": 1 / 3412.142,
    },
}

# 単位名 → 次元グループ の逆引き(m3/h のように複数グループに属す単位は
# 曖昧なので dimension 指定が必要)
_UNIT_INDEX: dict[str, list] = {}
for dim, table_ in _DIMENSIONS.items():
    for u in table_:
        _UNIT_INDEX.setdefault(u, []).append(dim)


def convert(value: float, from_unit: str, to_unit: str,
            dimension: str | None = None) -> float:
    """単位を換算する。

    Parameters
    ----------
    value : float
        換算する値。
    from_unit, to_unit : str
        単位名(モジュール docstring の一覧を参照。大文字小文字は区別)。
    dimension : str, optional
        次元グループ名。"m3/h" のように複数グループに属す単位で
        曖昧になる場合に指定する("airflow" / "waterflow" など)。

    Examples
    --------
    >>> convert(10, "USRt", "kW")
    35.1685
    >>> convert(100, "m3/h", "L/min", dimension="waterflow")
    """
    dims_from = _UNIT_INDEX.get(from_unit)
    dims_to = _UNIT_INDEX.get(to_unit)
    if not dims_from or not dims_to:
        unknown = from_unit if not dims_from else to_unit
        raise ValueError(
            f"未対応の単位です: {unknown}(対応単位は units.table() で確認)")
    # 同一単位への恒等変換は、複数次元に属す単位(m3/h など)でも曖昧さと
    # 無関係に値をそのまま返す(換算係数は1)。
    if from_unit == to_unit:
        return value
    common = [d for d in dims_from if d in dims_to]
    if dimension is not None:
        if dimension not in common:
            raise ValueError(f"{from_unit} → {to_unit} は次元 '{dimension}' では換算できません。")
        dim = dimension
    elif len(common) == 1:
        dim = common[0]
    elif len(common) == 0:
        raise ValueError(f"{from_unit} と {to_unit} は次元が異なり換算できません。")
    else:
        raise ValueError(
            f"{from_unit} → {to_unit} は複数の次元({common})で解釈できます。"
            "dimension 引数で指定してください。")
    t = _DIMENSIONS[dim]
    return value * t[from_unit] / t[to_unit]


# 一次エネルギー換算係数 [MJ/単位] と CO2 排出係数 [kgCO2/単位]。
# 省エネ法・温対法の報告で頻用する代表値(告示の改定で変わるため、正式値は
# 最新の一次情報を参照。ここは検討・概算用の目安)。
PRIMARY_ENERGY_MJ = {
    "電力 [kWh]": 9.76,        # 全日平均(換算係数。買電)
    "都市ガス [m3]": 45.0,      # 13A(高位発熱量ベースの目安)
    "LPG [kg]": 50.8,
    "灯油 [L]": 36.7,
    "A重油 [L]": 39.1,
    "蒸気 [MJ]": 1.36,          # 購入蒸気
}
CO2_FACTOR_KG = {
    "電力 [kWh]": 0.43,         # 系統平均の代表値(電力会社・年度で変動)
    "都市ガス [m3]": 2.29,      # 13A
    "LPG [kg]": 3.00,
    "灯油 [L]": 2.49,
    "A重油 [L]": 2.71,
}


def to_primary_energy(amount: float, source: str = "電力 [kWh]") -> float:
    """エネルギー消費量を一次エネルギー [MJ] に換算する。

    >>> to_primary_energy(10000, "電力 [kWh]")   # 97600 MJ
    """
    if source not in PRIMARY_ENERGY_MJ:
        raise ValueError(f"未対応のエネルギー源: {source}(対応: {list(PRIMARY_ENERGY_MJ)})")
    return amount * PRIMARY_ENERGY_MJ[source]


def to_co2(amount: float, source: str = "電力 [kWh]") -> float:
    """エネルギー消費量を CO2 排出量 [kgCO2] に換算する。

    >>> to_co2(10000, "電力 [kWh]")   # 4300 kgCO2 = 4.3 tCO2
    """
    if source not in CO2_FACTOR_KG:
        raise ValueError(f"未対応のエネルギー源: {source}(対応: {list(CO2_FACTOR_KG)})")
    return amount * CO2_FACTOR_KG[source]


def energy_report(consumption: dict) -> pd.DataFrame:
    """エネルギー源別の消費量から一次エネルギー・CO2 の内訳表を作る。

    Parameters
    ----------
    consumption : dict
        {エネルギー源: 消費量} の dict。キーは PRIMARY_ENERGY_MJ のもの。
        例: {"電力 [kWh]": 120000, "都市ガス [m3]": 8000}

    >>> energy_report({"電力 [kWh]": 120000, "都市ガス [m3]": 8000})
    """
    rows = []
    for src, amt in consumption.items():
        pe = to_primary_energy(amt, src)
        co2 = to_co2(amt, src) if src in CO2_FACTOR_KG else float("nan")
        rows.append({
            "エネルギー源": src, "消費量": amt,
            "一次エネルギー [GJ]": round(pe / 1000, 2),
            "CO2 [tCO2]": round(co2 / 1000, 3),
        })
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {
        "エネルギー源": "合計", "消費量": None,
        "一次エネルギー [GJ]": round(df["一次エネルギー [GJ]"].sum(), 2),
        "CO2 [tCO2]": round(df["CO2 [tCO2]"].sum(), 3)}
    return df


def c_to_f(t_c: float) -> float:
    """摂氏 → 華氏。温度差の換算は ΔT[°F] = ΔT[°C] × 1.8(この関数は使わない)。"""
    return t_c * 9 / 5 + 32


def f_to_c(t_f: float) -> float:
    """華氏 → 摂氏。"""
    return (t_f - 32) * 5 / 9


def table(dimension: str) -> pd.DataFrame:
    """指定した次元グループの換算表(基準単位1あたり)を返す。

    >>> table("power")   # 1 kW = 860 kcal/h = 0.284 USRt = ...
    """
    if dimension not in _DIMENSIONS:
        raise ValueError(f"次元グループは {list(_DIMENSIONS)} から指定してください。")
    t = _DIMENSIONS[dimension]
    base = next(iter(t))  # 係数1.0の基準単位(定義順の先頭)
    rows = [{"単位": u, f"1 {base} あたり": round(1.0 / f, 6)}
            for u, f in t.items()]
    return pd.DataFrame(rows)
