"""
weather — 気象・BEMS時系列データの読み込みと外気活用分析
==========================================================

年間の外気状態(または BEMS の運転実測)を湿り空気線図上で分析し、
**外気冷房・全熱交換器のポテンシャル(削減可能な熱量と時間数)** を
定量化するモジュールです。

データの標準形式
----------------
このモジュールの関数はすべて、以下の列を持つ pandas.DataFrame を
入出力の共通形式とします(``normalize()`` が作る)。

    datetime : 日時(pandas Timestamp)
    month    : 月(1〜12)
    hour     : 時(0〜23)
    tdb      : 乾球温度 [°C]
    rh       : 相対湿度 [%]
    w        : 絶対湿度 [kg/kg(DA)]
    w_g      : 絶対湿度 [g/kg(DA)](線図プロット用)
    h        : 比エンタルピー [kJ/kg(DA)]

データの入手方法(1年後の自分へ)
----------------------------------
- **EPW ファイル**(EnergyPlus Weather): https://energyplus.net/weather で
  日本の主要都市(気象庁データ由来)を無料入手できる → :func:`load_epw`
- **気象庁の過去データ CSV** や **BEMS の CSV** は列名を指定して
  :func:`load_csv` で読み込む(乾球温度と相対湿度の 2 列があればよい)。
- 手元にデータが無い場合のデモ・練習用に :func:`synthetic_year`
  (東京近郊を模した合成データ)を用意している。**実務の判断には
  必ず実データを使うこと。**

使い方の最短例
--------------
>>> from hvactools import weather, psychro_chart
>>> df = weather.synthetic_year()                    # または load_epw("Tokyo.epw")
>>> df = weather.classify_air_modes(df)              # 各時刻を運転モードに分類
>>> psychro_chart.plot_chart_plotly(cloud=df, cloud_color="モード")
>>> weather.potential_summary(df, airflow_m3h=6000)  # 削減ポテンシャル集計
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import psychrolib

from .moist_air import MoistAirState, P_ATM

psychrolib.SetUnitSystem(psychrolib.SI)

# 乾き空気のガス定数 [J/(kg·K)](比容積の近似計算に使用)
_R_DA = 287.055


# ---------------------------------------------------------------------------
# 補助: 湿り空気状態量の近似式(8760時間分を高速に計算するためベクトル化)
# ---------------------------------------------------------------------------
def _enthalpy_kj(tdb, w):
    """比エンタルピー [kJ/kg(DA)] の慣用近似式(ベクトル演算可)。

    h = 1.006·t + W·(2501 + 1.86·t)
    psychro_chart の等エンタルピー線と同じ式(整合のため共通化はせず同式を記載)。
    """
    return 1.006 * tdb + w * (2501.0 + 1.86 * tdb)


def _spec_volume(tdb, w, pressure=P_ATM):
    """湿り空気の比容積 [m³/kg(DA)] の理想気体近似(ベクトル演算可)。"""
    return _R_DA * (tdb + 273.15) * (1 + 1.6078 * w) / pressure


# ---------------------------------------------------------------------------
# 1. データの読み込み・整形
# ---------------------------------------------------------------------------
def normalize(df: pd.DataFrame, tdb_col: str, rh_col: str,
              datetime_col: str | None = None,
              pressure: float = P_ATM) -> pd.DataFrame:
    """任意の DataFrame をこのモジュールの標準形式に変換する。

    Parameters
    ----------
    df : pandas.DataFrame
        乾球温度と相対湿度の列を含む任意のデータ(BEMS・気象庁CSVなど)。
    tdb_col, rh_col : str
        乾球温度 [°C]・相対湿度 [%] の列名。
    datetime_col : str, optional
        日時列の列名。省略時は連番から 1 時間刻みを仮定する。
    pressure : float
        大気圧 [Pa]。

    Returns
    -------
    pandas.DataFrame
        標準形式(モジュール docstring 参照)。欠損行は除外される。
    """
    out = pd.DataFrame()
    if datetime_col is not None:
        out["datetime"] = pd.to_datetime(df[datetime_col])
    else:
        out["datetime"] = pd.date_range("2025-01-01", periods=len(df), freq="h")
    out["tdb"] = pd.to_numeric(df[tdb_col], errors="coerce")
    out["rh"] = pd.to_numeric(df[rh_col], errors="coerce").clip(0.5, 100)
    out = out.dropna().reset_index(drop=True)
    out["month"] = out["datetime"].dt.month
    out["hour"] = out["datetime"].dt.hour
    # 絶対湿度は psychrolib(スカラー関数)で行ループ。8760行なら一瞬で終わる
    out["w"] = [
        psychrolib.GetHumRatioFromRelHum(t, r / 100.0, pressure)
        for t, r in zip(out["tdb"], out["rh"])
    ]
    out["w_g"] = out["w"] * 1e3
    out["h"] = _enthalpy_kj(out["tdb"].values, out["w"].values)
    return out


def load_csv(path: str, tdb_col: str, rh_col: str,
             datetime_col: str | None = None, encoding: str = "utf-8",
             pressure: float = P_ATM, **read_csv_kwargs) -> pd.DataFrame:
    """CSV(気象庁ダウンロード・BEMS出力など)を標準形式で読み込む。

    気象庁 CSV は先頭に説明行があるため ``skiprows=...``、
    Excel 由来なら ``encoding="cp932"`` を指定するとよい。
    その他の引数は pandas.read_csv にそのまま渡される。
    """
    raw = pd.read_csv(path, encoding=encoding, **read_csv_kwargs)
    return normalize(raw, tdb_col, rh_col, datetime_col, pressure)


def load_epw(path: str) -> pd.DataFrame:
    """EPW(EnergyPlus Weather)ファイルを標準形式で読み込む。

    EPW は先頭 8 行がヘッダ、9 行目以降がカンマ区切りの時別データ。
    列位置は仕様で固定(0:年 1:月 2:日 3:時 6:乾球温度 8:相対湿度)。

    Parameters
    ----------
    path : str
        .epw ファイルのパス(https://energyplus.net/weather で入手可)。
    """
    raw = pd.read_csv(path, skiprows=8, header=None)
    df = pd.DataFrame(
        {
            "year": raw[0], "month": raw[1], "day": raw[2],
            "hour": raw[3] - 1,  # EPW の時刻は 1〜24 なので 0〜23 に直す
            "tdb": raw[6], "rh": raw[8],
        }
    )
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return normalize(df, "tdb", "rh", "datetime")


def synthetic_year(seed: int = 42) -> pd.DataFrame:
    """東京近郊を模した 8760 時間の合成気象データを生成する(デモ用)。

    季節変動(1月最低・8月最高)+ 日変動(14時ピーク)+ 乱数で構成した
    もっともらしいダミーデータ。**実務の判断には実データ(EPW 等)を
    使うこと。** 乱数シード固定のため常に同じデータを返す(再現性)。

    Returns
    -------
    pandas.DataFrame
        標準形式の 8760 行。
    """
    rng = np.random.default_rng(seed)
    dt = pd.date_range("2025-01-01", periods=8760, freq="h")
    doy = dt.dayofyear.values
    hour = dt.hour.values

    # 乾球温度: 年間平均16°C・季節振幅11K(8月ピーク)・日振幅4K(14時ピーク)
    season = np.cos(2 * np.pi * (doy - 207) / 365)          # 7/26頃に+1
    diurnal = np.cos(2 * np.pi * (hour - 14) / 24)          # 14時に+1
    day_noise = np.repeat(rng.normal(0, 2.0, 366), 24)[: len(dt)]  # 日単位のばらつき
    tdb = 16.0 + 11.0 * season + 4.0 * diurnal + day_noise + rng.normal(0, 1.0, len(dt))

    # 相対湿度: 夏に高く(75%)冬に低い(45%)+ 昼に低く夜に高い
    rh = 60.0 + 15.0 * season - 12.0 * diurnal + rng.normal(0, 6.0, len(dt))
    rh = np.clip(rh, 20, 98)

    return normalize(pd.DataFrame({"datetime": dt, "tdb": tdb, "rh": rh}),
                     "tdb", "rh", "datetime")


def synthetic_bems(n_days: int = 30, seed: int = 7) -> pd.DataFrame:
    """空調機コイル出口の BEMS 実測を模した合成データ(デモ用)。

    設計給気条件(14°C / 90%付近)で運転しているが、**後半 1/3 の期間に
    コイル能力低下(出口温度のドリフト上昇)が起きた**という筋書きの
    ダミーデータ。線図上の点群から異常クラスタを見つける練習に使う。
    実務では load_csv() で実データを読み込むこと。

    Returns
    -------
    pandas.DataFrame
        標準形式(10 分間隔 × n_days 日)+ 期間ラベル列「期間」。
    """
    rng = np.random.default_rng(seed)
    dt = pd.date_range("2025-07-01 08:00", periods=n_days * 60, freq="10min")
    n = len(dt)
    tdb = 14.0 + rng.normal(0, 0.5, n)
    drift_start = int(n * 2 / 3)
    # 後半: 出口温度が +2.5K ドリフト(コイル能力低下・バルブ不良を模擬)
    tdb[drift_start:] += np.linspace(0, 2.5, n - drift_start) + rng.normal(0, 0.3, n - drift_start)
    rh = np.clip(90 - (tdb - 14.0) * 6 + rng.normal(0, 2, n), 40, 98)
    df = normalize(pd.DataFrame({"datetime": dt, "tdb": tdb, "rh": rh}),
                   "tdb", "rh", "datetime")
    df["期間"] = np.where(np.arange(len(df)) < drift_start, "正常期間", "ドリフト発生後")
    return df


# ---------------------------------------------------------------------------
# 2. 外気活用モードの分類と省エネポテンシャル集計
# ---------------------------------------------------------------------------
def classify_air_modes(
    df: pd.DataFrame,
    room_cooling: MoistAirState | None = None,
    t_heating_limit: float = 15.0,
) -> pd.DataFrame:
    """各時刻の外気を「どう活用すべきか」で分類し、「モード」列を追加する。

    分類ルール(エンタルピー基準の簡易判定):

    - 外気乾球 ≤ t_heating_limit
        → **暖房期(全熱交換が有効)** … 外気の加熱加湿負荷を熱回収で削減
    - 外気エンタルピー ≥ 室内(冷房設定)のエンタルピー
        → **冷房期・高負荷(全熱交換が有効)** … 外気の冷却除湿負荷を熱回収で削減
    - それ以外(外気が室内より低エンタルピーで、暖房するほど寒くない)
        → **中間期(外気冷房が有効)** … 外気を多く入れるほど冷房負荷が減る

    Parameters
    ----------
    df : pandas.DataFrame
        標準形式の気象データ。
    room_cooling : MoistAirState, optional
        冷房時の室内設定。省略時 26°C / 50%。
    t_heating_limit : float
        これ以下の外気温度を暖房期とみなすしきい値 [°C]。

    Returns
    -------
    pandas.DataFrame
        入力のコピーに「モード」列を追加したもの。
    """
    rc = room_cooling or MoistAirState.from_rh(26, 50, name="室内(冷房)")
    out = df.copy()
    mode = np.where(
        out["tdb"] <= t_heating_limit,
        "暖房期(全熱交換が有効)",
        np.where(
            out["h"] >= rc.h,
            "冷房期・高負荷(全熱交換が有効)",
            "中間期(外気冷房が有効)",
        ),
    )
    out["モード"] = mode
    return out


def potential_summary(
    df: pd.DataFrame,
    airflow_m3h: float = 6000.0,
    eff_sensible: float = 0.70,
    eff_latent: float = 0.60,
    room_cooling: MoistAirState | None = None,
    room_heating: MoistAirState | None = None,
    t_heating_limit: float = 15.0,
    occupied_hours: tuple[int, int] = (8, 18),
) -> pd.DataFrame:
    """モード別の時間数と省エネポテンシャル [kWh] を集計する。

    集計する熱量(いずれも外気風量 airflow_m3h に対する値):

    - 暖房期: 全熱交換器による外気加熱負荷の削減量
      Σ m·(h_交換後 − h_外気)
    - 冷房期・高負荷: 全熱交換器による外気冷却負荷の削減量
      Σ m·(h_外気 − h_交換後)
    - 中間期: 外気冷房ポテンシャル(外気で汲み出せる熱量)
      Σ m·(h_室内 − h_外気)

    Parameters
    ----------
    df : pandas.DataFrame
        標準形式の気象データ(「モード」列が無ければ内部で分類する)。
    airflow_m3h : float
        外気(給気)風量 [m³/h]。
    eff_sensible, eff_latent : float
        全熱交換器の温度・湿度交換効率 [-]。
    room_cooling, room_heating : MoistAirState, optional
        冷房・暖房時の室内設定。省略時 26°C/50%、22°C/40%。
    t_heating_limit : float
        暖房期のしきい値 [°C](classify_air_modes と同じ)。
    occupied_hours : tuple(int, int)
        空調運転時間帯(開始時, 終了時)。この範囲の時刻だけ集計する。
        例: (8, 18) は 8:00〜17:59。24時間運転なら (0, 24)。

    Returns
    -------
    pandas.DataFrame
        モード別の 時間数 [h]・削減/活用ポテンシャル [kWh]・説明。

    Notes
    -----
    ポテンシャルは「理論上の上限」であり、実際の削減量は機器の風量
    バランス・制御ロジック・最小外気量の制約で小さくなる。
    比較検討(導入する/しない、どの効率グレードにするか)の
    一次評価として使うこと。
    """
    rc = room_cooling or MoistAirState.from_rh(26, 50, name="室内(冷房)")
    rh_ = room_heating or MoistAirState.from_rh(22, 40, name="室内(暖房)")
    if "モード" not in df.columns:
        df = classify_air_modes(df, rc, t_heating_limit)
    d = df[(df["hour"] >= occupied_hours[0]) & (df["hour"] < occupied_hours[1])].copy()

    tdb, w = d["tdb"].values, d["w"].values
    m_da = airflow_m3h / _spec_volume(tdb, w) / 3600.0  # kg(DA)/s(時刻ごと)

    # 全熱交換後の外気状態(還気=モードに応じた室内設定)をベクトル計算
    def erv_h(t_ra, w_ra):
        t2 = tdb - eff_sensible * (tdb - t_ra)
        w2 = w - eff_latent * (w - w_ra)
        return _enthalpy_kj(t2, w2)

    h_oa = d["h"].values
    dq = np.zeros(len(d))  # 各時刻のポテンシャル [kW]
    is_heat = (d["モード"] == "暖房期(全熱交換が有効)").values
    is_cool = (d["モード"] == "冷房期・高負荷(全熱交換が有効)").values
    is_free = (d["モード"] == "中間期(外気冷房が有効)").values
    dq[is_heat] = (m_da * (erv_h(rh_.tdb, rh_.w) - h_oa))[is_heat]
    dq[is_cool] = (m_da * (h_oa - erv_h(rc.tdb, rc.w)))[is_cool]
    dq[is_free] = (m_da * (rc.h - h_oa))[is_free]
    d["_dq"] = np.maximum(dq, 0.0)

    rows = []
    desc = {
        "暖房期(全熱交換が有効)": "全熱交換器による外気加熱負荷の削減量",
        "冷房期・高負荷(全熱交換が有効)": "全熱交換器による外気冷却負荷の削減量",
        "中間期(外気冷房が有効)": "外気冷房で汲み出せる熱量(理論上限)",
    }
    for mode, g in d.groupby("モード"):
        rows.append({
            "モード": mode,
            "時間数 [h]": len(g),
            "ポテンシャル [kWh]": round(g["_dq"].sum(), 0),  # 1h刻み前提: kW×h
            "内容": desc.get(mode, ""),
        })
    return pd.DataFrame(rows).sort_values("時間数 [h]", ascending=False).reset_index(drop=True)
