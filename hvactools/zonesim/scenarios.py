"""シナリオファクトリ(*_scenario)・通年シナリオ組み立て・シナリオカタログ。

:func:`~hvactools.zonesim.core.simulate` 等に渡す Scenario を用途別に組み立てる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import (DesiccantUnit, EvaporativeUnit, IndoorUnit, RadiantUnit,
                   Scenario)
from .submodels import TwoZoneScenario

def mpc_pricing_scenario(dt_min: float = 15.0, duration_h: float = 12.0) -> Scenario:
    """MPC 向けのデモ: 乾き気味・十分な能力・蓄冷できる熱容量+**午後だけ高料金**。

    MPC は午後の高料金帯が来る前に安いうちへ予冷し(躯体に蓄冷)、ピーク帯の
    電力を落とす。反応型・手書きロードシフトとの差が出る条件。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * (dt_min / 60.0) + 8.0
    price = np.where((hours >= 13) & (hours < 17), 70.0, 12.0)   # 午後だけ高料金
    t_out = 28 + 6 * np.sin((hours - 8) / 12 * np.pi)            # 昼にピーク
    u = IndoorUnit(name="A", rated_capacity_kw=12.0, airflow_m3h=1800)
    return Scenario(units=[u], t_out=t_out, w_out_g=9.0, ua_kw_k=0.35,
                    c_kj_k=60000, q_internal_sensible_kw=3.0, moisture_gen_kg_h=0.6,
                    t_init=25.0, rh_init=45.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5, price_kwh=price)


def realistic_unit(rated_capacity_kw: float = 5.0, min_freq_ratio: float = 0.4,
                   deadband_k: float = 0.5, min_on_min: float = 3.0,
                   min_off_min: float = 3.0, startup_tau_min: float = 1.5,
                   name: str = "A", **kwargs) -> IndoorUnit:
    """実機リアリズム(拡張D)を有効にした室内機を作る簡便関数。"""
    return IndoorUnit(name=name, rated_capacity_kw=rated_capacity_kw,
                      min_freq_ratio=min_freq_ratio, deadband_k=deadband_k,
                      min_on_min=min_on_min, min_off_min=min_off_min,
                      startup_tau_min=startup_tau_min, design_adp=12.0, **kwargs)


def lowmass_scenario(rated_capacity_kw: float = 5.0, dt_min: float = 0.5,
                     duration_h: float = 4.0) -> Scenario:
    """短サイクルを観察できる**軽負荷・低熱容量**の室(拡張Dのデモ用)。

    高熱容量の室は物理的に短サイクルしない(フライホイール効果)ため、
    発停現象を見るには応答の速い低熱容量・軽負荷の室が要る。
    """
    u = realistic_unit(rated_capacity_kw=rated_capacity_kw)
    return Scenario(units=[u], t_out=28.0, w_out_g=10.0, ua_kw_k=0.30,
                    c_kj_k=600.0, q_internal_sensible_kw=1.5, moisture_gen_kg_h=0.4,
                    t_init=27.0, rh_init=50.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5)


def radiant_cooling_scenario(dt_min: float = 5.0, duration_h: float = 10.0) -> Scenario:
    """放射冷房(パネル)+除湿用の通常機。MRT を下げて高めの空気温でも快適に。"""
    panel = RadiantUnit(name="R", area_m2=45.0, mrt_area_frac=0.45)
    dehum = IndoorUnit(name="A", rated_capacity_kw=3.0, airflow_m3h=500.0)
    return Scenario(units=[panel, dehum], t_out=31.0, w_out_g=14.0, ua_kw_k=0.30,
                    q_internal_sensible_kw=2.5, moisture_gen_kg_h=1.0,
                    t_init=27.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5, air_velocity=0.10, mrt_enabled=True, envelope_frac=0.15,
                    envelope_u_wm2k=2.0)


def cold_window_scenario(dt_min: float = 10.0, duration_h: float = 8.0) -> Scenario:
    """冬の大開口(冷たい窓)。空気温が同じでも MRT が下がり体感が悪化する。"""
    u = IndoorUnit(name="A", rated_capacity_kw=6.0)
    return Scenario(units=[u], t_out=0.0, w_out_g=3.0, ua_kw_k=0.30,
                    q_internal_sensible_kw=2.0, moisture_gen_kg_h=0.8,
                    t_init=22.0, rh_init=40.0, duration_h=duration_h, dt_min=dt_min,
                    clo=1.0, mrt_enabled=True, envelope_frac=0.35, envelope_u_wm2k=4.0)


def desiccant_scenario(dt_min: float = 5.0, duration_h: float = 10.0) -> Scenario:
    """**高潜熱・低顕熱**の空間(外気処理・プール的)。冷却除湿だと室温26℃を保つ
    限り除湿しきれない条件で、デシカント(潜顕分離)の効き方を比較できる。"""
    cooler = IndoorUnit(name="A", rated_capacity_kw=8.0)
    desi = DesiccantUnit(name="D", process_air_m3h=800.0, dehum_efficiency=0.35)
    return Scenario(units=[cooler, desi], t_out=29.0, w_out_g=16.0,
                    q_internal_sensible_kw=1.5, moisture_gen_kg_h=5.0,
                    t_init=27.0, rh_init=65.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5)


def arid_evap_scenario(dt_min: float = 10.0, duration_h: float = 12.0,
                       mode: str = "direct") -> Scenario:
    """乾燥地(高温・低湿=湿球が低い)。気化冷却が圧縮機なしでよく効く条件。"""
    evap = EvaporativeUnit(name="E", process_air_m3h=4000.0, mode=mode)
    return Scenario(units=[evap], t_out=38.0, w_out_g=6.0, ua_kw_k=0.30,
                    q_internal_sensible_kw=2.0, moisture_gen_kg_h=0.5,
                    t_init=32.0, rh_init=25.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5)


def humid_evap_scenario(dt_min: float = 10.0, duration_h: float = 12.0) -> Scenario:
    """湿潤地(高温・高湿=湿球が高い)。気化冷却がほとんど効かない条件。"""
    evap = EvaporativeUnit(name="E", process_air_m3h=4000.0, mode="direct")
    return Scenario(units=[evap], t_out=33.0, w_out_g=20.0, ua_kw_k=0.30,
                    q_internal_sensible_kw=2.0, moisture_gen_kg_h=0.5,
                    t_init=31.0, rh_init=70.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5)


# ---------------------------------------------------------------------------
# 拡張I: 全熱交換(ERV)のデモ
# ---------------------------------------------------------------------------
def doas_erv_scenario(dt_min: float = 5.0, duration_h: float = 10.0,
                      erv_sensible_eff: float = 0.7,
                      erv_latent_eff: float = 0.6) -> Scenario:
    """**高換気**の空間(病院・厨房・多人数室)。外気負荷が支配的で、全熱交換
    (ERV)の有無が快適・省エネを分ける。既定は全熱型。eff=0 で ERV なしと比較。"""
    u = IndoorUnit(name="A", rated_capacity_kw=14.0)
    return Scenario(units=[u], t_out=33.0, w_out_g=18.0, ventilation_m3h=1500.0,
                    ua_kw_k=0.55, q_internal_sensible_kw=2.5, moisture_gen_kg_h=1.2,
                    t_init=28.0, rh_init=60.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5, erv_sensible_eff=erv_sensible_eff,
                    erv_latent_eff=erv_latent_eff, erv_fan_power_kw=0.15)


# ---------------------------------------------------------------------------
# 拡張A: 通年運転(実気象年)
# ===========================================================================
# 代表1日でなく標準年8760時間で戦略・機器を評価する。既存 simulate を
# 8760長のScenario(dt=60分)で1回呼ぶだけ(状態は連続=ウォームスタート)。
# 外気は weather.synthetic_year / load_epw、内部発熱・着衣は年間スケジュール。
# 「選んだ日で勝つ」を「1年で勝つ」に。energy/apf と地続き。
# ---------------------------------------------------------------------------
def annual_internal_schedule(weather_df: pd.DataFrame, occupied_hours=(8, 19),
                             weekday_only: bool = True, base_q: float = 1.0,
                             occupied_q: float = 5.0, base_moist: float = 0.2,
                             occupied_moist: float = 2.0):
    """年間の内部発熱・発生水分スケジュール(在室時/非在室時)を配列で返す。"""
    dt = pd.to_datetime(weather_df["datetime"])
    hour = dt.dt.hour.to_numpy()
    occ = (hour >= occupied_hours[0]) & (hour < occupied_hours[1])
    if weekday_only:
        occ = occ & (dt.dt.dayofweek.to_numpy() < 5)
    q = np.where(occ, occupied_q, base_q)
    moist = np.where(occ, occupied_moist, base_moist)
    return q, moist


def seasonal_clo(weather_df: pd.DataFrame, summer: float = 0.5, winter: float = 1.0,
                 mid: float = 0.7):
    """季節で着衣量 clo を変える配列(夏薄着・冬厚着)。快適評価の妥当性のため。"""
    month = pd.to_datetime(weather_df["datetime"]).dt.month.to_numpy()
    clo = np.full(len(month), mid)
    clo[np.isin(month, [6, 7, 8, 9])] = summer
    clo[np.isin(month, [12, 1, 2])] = winter
    return clo


def build_annual_scenario(weather_df: pd.DataFrame, q_internal, moisture_gen,
                          units=None, ua_kw_k: float = 0.35, c_kj_k: float = 22000,
                          floor_area: float = 120, ceiling_height: float = 2.7,
                          ventilation_m3h: float = 400, t_init: float = 22.0,
                          rh_init: float = 50.0, met=1.1, clo=None,
                          price_kwh=25.0) -> Scenario:
    """8760時間の年間 Scenario を組み立てる(dt=60分)。"""
    n = len(weather_df)
    if units is None:
        units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
                 IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    if clo is None:
        clo = seasonal_clo(weather_df)
    return Scenario(
        units=units, t_out=weather_df["tdb"].to_numpy(),
        w_out_g=weather_df["w_g"].to_numpy(),
        floor_area=floor_area, ceiling_height=ceiling_height, ua_kw_k=ua_kw_k,
        c_kj_k=c_kj_k, ventilation_m3h=ventilation_m3h,
        q_internal_sensible_kw=q_internal, moisture_gen_kg_h=moisture_gen,
        t_init=t_init, rh_init=rh_init, met=met, clo=clo, price_kwh=price_kwh,
        duration_h=float(n), dt_min=60.0)


# ---------------------------------------------------------------------------
# デモ用シナリオ
# ---------------------------------------------------------------------------
def summer_office_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                           ) -> Scenario:
    """夏期オフィス(2室内機)のデモシナリオ。

    朝の立ち上げ→在室ピーク→夕方まで。外気は日中に向けて上昇し、
    高湿度(蒸し暑い日)を想定。室内機は A・B の2台。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0        # 8時始まり
    # 外気: 8時28℃ → 14時35℃ → 夕方下降
    t_out = 31 + 4 * np.sin((hours - 8) / 12 * np.pi)
    # 外気湿度: 高め(蒸し暑い梅雨〜盛夏)。露点25℃前後
    w_out_g = np.full(n, 20.5)
    units = [
        IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
        IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0),
    ]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.35, c_kj_k=22000,
        ventilation_m3h=400, q_internal_sensible_kw=4.0, moisture_gen_kg_h=3.0,
        t_init=30.0, rh_init=65.0, duration_h=duration_h, dt_min=dt_min)


def dry_office_scenario(dt_min: float = 5.0, duration_h: float = 10.0) -> Scenario:
    """乾いた日のオフィス(潜熱負荷が低い)。蒸し暑い日との対比用。

    外気が乾いており(11 g/kg)内部発生水分も小さい。除湿の必要性が薄く、
    役割分担が不利・「28℃+気流」が有利になりやすい条件。
    """
    scn = summer_office_scenario(dt_min, duration_h)
    scn.w_out_g = np.full(len(np.atleast_1d(scn.t_out)), 11.0)
    scn.moisture_gen_kg_h = 0.8
    scn.rh_init = 45.0
    return scn


def server_room_scenario(dt_min: float = 5.0, duration_h: float = 8.0) -> Scenario:
    """サーバー室(高顕熱・極低潜熱)。

    IT機器の発熱が支配的で、湿度負荷はほぼ無い。除湿は不要なので、役割分担
    (1台を除湿に固定)は顕熱処理が手薄になり不利。高ADP=高COPで顕熱を
    数多く処理する運用が向く、という仮説を試す。
    ※ 無人室のため PMV(快適性)は本来の評価軸ではなく、指標は消費電力量と
      室温の保持能力で見る。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 33.0)               # 空調機の放熱先(屋外)
    w_out_g = np.full(n, 9.0)              # 乾いた外気
    units = [
        IndoorUnit("A", airflow_m3h=2200, rated_capacity_kw=10.0),
        IndoorUnit("B", airflow_m3h=2200, rated_capacity_kw=10.0),
    ]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=60, ceiling_height=2.7, ua_kw_k=0.25, c_kj_k=14000,
        ventilation_m3h=150, q_internal_sensible_kw=14.0, moisture_gen_kg_h=0.2,
        t_init=28.0, rh_init=40.0, duration_h=duration_h, dt_min=dt_min)


def kitchen_scenario(dt_min: float = 5.0, duration_h: float = 8.0) -> Scenario:
    """厨房・満室(超高潜熱)。

    調理・多人数で発生水分が非常に大きい潜熱支配の条件。1台を除湿に専念
    させる役割分担が明確に有利になるはず、という仮説を試す(蒸し暑い
    オフィスより差が開く想定)。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 10.0
    t_out = 32 + 3 * np.sin((hours - 10) / 12 * np.pi)
    w_out_g = np.full(n, 20.0)
    units = [
        IndoorUnit("A", airflow_m3h=2200, rated_capacity_kw=12.0),
        IndoorUnit("B", airflow_m3h=2200, rated_capacity_kw=12.0),
    ]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=80, ceiling_height=3.0, ua_kw_k=0.40, c_kj_k=16000,
        ventilation_m3h=700, q_internal_sensible_kw=6.0, moisture_gen_kg_h=4.5,
        t_init=29.0, rh_init=66.0, duration_h=duration_h, dt_min=dt_min)


def heatwave_undersized_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                                 ) -> Scenario:
    """猛暑日・能力不足(undersized)。

    外気38℃・断熱が甘く、室内機の能力が定格に対して不足しているため26℃を
    保てない。26℃に固執する制御は電力を浪費して失敗し、設定緩和+気流の方が
    "傷を最小化"できるか(グレースフルな悪化)を見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    t_out = 34 + 4 * np.sin((hours - 8) / 12 * np.pi)   # 昼に38℃
    w_out_g = np.full(n, 18.0)
    units = [
        IndoorUnit("A", airflow_m3h=1200, rated_capacity_kw=5.0),   # 能力不足
        IndoorUnit("B", airflow_m3h=1200, rated_capacity_kw=5.0),
    ]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.55, c_kj_k=20000,
        ventilation_m3h=450, q_internal_sensible_kw=5.0, moisture_gen_kg_h=2.5,
        t_init=31.0, rh_init=60.0, duration_h=duration_h, dt_min=dt_min)


def precool_startup_scenario(dt_min: float = 2.0, duration_h: float = 3.0
                             ) -> Scenario:
    """朝の急速立ち上げ(プレクール)。

    32℃の空室を始業までに冷やす。定常効率より"設定到達の速さ"が主役で、
    全力運転(低ADP)が支配的になり、気流・除湿の工夫は効きにくい、という
    仮説を試す。刻みを細かく(2分)して立ち上がりを解像する。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 30.0)
    w_out_g = np.full(n, 15.0)
    units = [
        IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
        IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0),
    ]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.35, c_kj_k=22000,
        ventilation_m3h=200, q_internal_sensible_kw=1.0, moisture_gen_kg_h=0.3,
        t_init=32.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


def meeting_room_scenario(dt_min: float = 5.0, duration_h: float = 4.0
                          ) -> Scenario:
    """会議室の間欠使用(在室スケジュール)。

    人の出入りで内部発熱・発生水分が急変する(空室→12人在室→空室)。
    内部発熱を**時系列**で与え、負荷追従の良し悪しを見る。負荷追従型
    (PMV基準)が有利で、固定ロジックは遅れる、という仮説を試す。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0
    # 在室スケジュール: 0〜0.5h 空室 → 0.5〜3h 会議(12人)→ 以降 空室
    occupied = (hours >= 0.5) & (hours < 3.0)
    # 顕熱: 照明ベース1.0kW + 在室時 12人×0.09kW(人体+PC)≈ 1.1kW上乗せ
    q_int = np.where(occupied, 1.0 + 12 * 0.09, 1.0)
    # 発生水分: 在室時 12人×0.06kg/h ≈ 0.72 kg/h
    moist = np.where(occupied, 12 * 0.06, 0.1)
    t_out = np.full(n, 31.0)
    w_out_g = np.full(n, 16.0)
    units = [
        IndoorUnit("A", airflow_m3h=900, rated_capacity_kw=4.0),
        IndoorUnit("B", airflow_m3h=900, rated_capacity_kw=4.0),
    ]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=40, ceiling_height=2.7, ua_kw_k=0.18, c_kj_k=8000,
        ventilation_m3h=250, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=26.0, rh_init=52.0, duration_h=duration_h, dt_min=dt_min)


# --- A. 現行APIのまま作れるシナリオ ---
def perimeter_solar_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                             ) -> Scenario:
    """西面ペリメータ(午後の日射スパイク)。

    西向きガラスに午後の日射が集中する。`solar` で傾斜面日射を生成し、
    `q_solar_kw` の時系列として与える。日射急増を先読みして予冷すべきかを試す。
    """
    from .. import solar
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    window_area, shgc = 15.0, 0.5     # 西面ガラス15m²・日射熱取得率0.5
    q_solar = np.array([
        window_area * shgc
        * solar.surface_irradiance(solar.sun_position(35.7, 201, float(hh)),
                                   surface_azimuth=90, tilt=90)["合計"] / 1000.0
        for hh in hours])
    t_out = 30 + 3 * np.sin((hours - 8) / 12 * np.pi)
    w_out_g = np.full(n, 15.0)
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g, q_solar_kw=q_solar,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.40, c_kj_k=22000,
        ventilation_m3h=350, q_internal_sensible_kw=3.5, moisture_gen_kg_h=1.2,
        t_init=27.0, rh_init=50.0, duration_h=duration_h, dt_min=dt_min)


def retail_bimodal_scenario(dt_min: float = 5.0, duration_h: float = 13.0
                            ) -> Scenario:
    """商業施設の2山(昼食・夕食ピーク)。

    在室が二峰性(11-14時と17-20時)に急変する。負荷追従性の差を見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 9.0
    lunch = (hours >= 11) & (hours < 14)
    dinner = (hours >= 17) & (hours < 20)
    busy = lunch | dinner
    q_int = np.where(busy, 8.0, np.where((hours >= 10) & (hours < 21), 3.0, 1.0))
    moist = np.where(busy, 3.0, np.where((hours >= 10) & (hours < 21), 1.0, 0.2))
    t_out = 31 + 3 * np.sin((hours - 9) / 13 * np.pi)
    w_out_g = np.full(n, 17.0)
    units = [IndoorUnit("A", airflow_m3h=1800, rated_capacity_kw=9.0),
             IndoorUnit("B", airflow_m3h=1800, rated_capacity_kw=9.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=150, ceiling_height=3.0, ua_kw_k=0.45, c_kj_k=20000,
        ventilation_m3h=600, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=28.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


def night_setback_scenario(dt_min: float = 10.0, duration_h: float = 24.0
                           ) -> Scenario:
    """夜間セットバック→朝の復帰(24時間)。

    無人の夜間は内部発熱が小さく、日中(8-19時)在室。躯体蓄熱を含む1日運転で、
    早めの起動(予冷)が要るかを試す。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0       # 0時始まり
    occupied = (hours >= 8) & (hours < 19)
    q_int = np.where(occupied, 5.0, 0.8)
    moist = np.where(occupied, 2.0, 0.2)
    # 外気: 早朝最低26℃・昼35℃
    t_out = 30.5 + 4.5 * np.sin((hours - 9) / 24 * 2 * np.pi)
    w_out_g = np.full(n, 18.0)
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.35, c_kj_k=30000,
        ventilation_m3h=400, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=28.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


# --- B. 小改修で扱えるシナリオ(時間帯別料金・DCV・フォールト)---
def tou_pricing_scenario(dt_min: float = 10.0, duration_h: float = 24.0
                         ) -> Scenario:
    """時間帯別料金(ロードシフト検討)。

    夜間13円・日中25円・昼ピーク(13-16時)40円/kWh の料金を時系列で与える。
    `strat_load_shift` と組み合わせて予冷の効果を見る。
    """
    scn = night_setback_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0
    price = np.where((hours >= 13) & (hours < 16), 40.0,
                     np.where((hours >= 8) & (hours < 22), 25.0, 13.0))
    scn.price_kwh = price
    return scn


def dcv_scenario(dt_min: float = 10.0, duration_h: float = 24.0) -> Scenario:
    """需要制御換気(DCV)。

    外気導入が大きい施設(基準換気800 m³/h)。無人帯に換気を絞る `strat_dcv`
    で外気負荷を削れるかを見る。
    """
    scn = night_setback_scenario(dt_min, duration_h)
    scn.ventilation_m3h = 800.0
    return scn


def fault_degradation_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                               ) -> Scenario:
    """機器劣化・フォールト(能力の漸減)。

    コイル汚れ等で室内機の能力が定格1.0→0.55へ時間とともに低下する
    (`capacity_factor` の時系列)。劣化しても破綻しにくい戦略はどれかを見る。
    """
    scn = summer_office_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    scn.capacity_factor = np.linspace(1.0, 0.55, n)
    return scn


# --- C. コア拡張が要るシナリオ(暖房・外気冷房・湿度厳格)---
def winter_office_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                           ) -> Scenario:
    """冬期オフィス(暖房+加湿)。

    外気2℃・乾燥(露点−3℃前後)。ヒートポンプ暖房で22℃、過乾燥なら加湿。
    `strat_winter_heat` と組み合わせる。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    t_out = 2 + 4 * np.sin((hours - 8) / 12 * np.pi)     # 昼に6℃
    w_out_g = np.full(n, 2.5)                            # 乾いた冬の外気
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=9.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=9.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.40, c_kj_k=22000,
        ventilation_m3h=400, q_internal_sensible_kw=3.0, moisture_gen_kg_h=1.2,
        t_init=16.0, rh_init=35.0, duration_h=duration_h, dt_min=dt_min)


def midseason_economizer_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                                  ) -> Scenario:
    """中間期・外気冷房(フリークーリング)。

    外気は涼しく乾いている(19℃前後・低湿)が、内部発熱で冷房負荷がある。
    `strat_economizer` で外気導入を活かせるかを見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    t_out = 18 + 3 * np.sin((hours - 8) / 12 * np.pi)   # 18〜21℃
    w_out_g = np.full(n, 7.0)                           # 乾いた中間期
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.35, c_kj_k=22000,
        ventilation_m3h=400, q_internal_sensible_kw=6.0, moisture_gen_kg_h=1.0,
        t_init=25.0, rh_init=45.0, duration_h=duration_h, dt_min=dt_min)


def museum_scenario(dt_min: float = 10.0, duration_h: float = 12.0) -> Scenario:
    """湿度厳格空間(美術館・書庫)。

    温度22℃・相対湿度50%(±5%)を保つ用途。目標RHバンドを設定し、遵守率
    (SimResult.rh_band_fraction)で評価する。`strat_museum_rh_band` と併用。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    t_out = 28 + 4 * np.sin((hours - 8) / 12 * np.pi)
    w_out_g = np.full(n, 16.0)
    units = [IndoorUnit("A", airflow_m3h=1000, rated_capacity_kw=5.0),
             IndoorUnit("B", airflow_m3h=1000, rated_capacity_kw=5.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=80, ceiling_height=3.5, ua_kw_k=0.20, c_kj_k=25000,
        ventilation_m3h=120, q_internal_sensible_kw=1.5, moisture_gen_kg_h=0.5,
        t_init=22.0, rh_init=52.0, duration_h=duration_h, dt_min=dt_min,
        rh_target_low=45.0, rh_target_high=55.0)


# --- 追加(新規性の高いもの)---
def swing_day_scenario(dt_min: float = 5.0, duration_h: float = 12.0) -> Scenario:
    """中間期スイングデー(朝は暖房・午後は冷房)。

    朝10℃→午後26℃と外気が大きく振れ、1日の中で暖房と冷房が切り替わる。
    `strat_auto_changeover` で切替の無駄を見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 7.0
    t_out = 17 + 9 * np.sin((hours - 10) / 12 * np.pi)   # 朝〜午後で 8→26℃
    w_out_g = np.full(n, 8.0)
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.40, c_kj_k=22000,
        ventilation_m3h=400, q_internal_sensible_kw=3.5, moisture_gen_kg_h=1.2,
        t_init=19.0, rh_init=45.0, duration_h=duration_h, dt_min=dt_min)


def demand_response_scenario(dt_min: float = 10.0, duration_h: float = 12.0
                             ) -> Scenario:
    """デマンドレスポンス(電力上限イベント)。

    昼ピーク(13-16時)に系統からの要請で電力上限4kWが課される(それ以外は
    上限なし=大きい値)。`strat_demand_limit` でピークカットを試す。
    """
    scn = summer_office_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    scn.power_cap_kw = np.where((hours >= 13) & (hours < 16), 4.0, 999.0)
    return scn


def winter_undersized_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                               ) -> Scenario:
    """冬期の能力不足(寒波)。猛暑・能力不足の冬版。

    外気−3℃・暖房能力が不足し、22℃に届かない。低温時のヒートポンプ暖房の
    COP低下と能力不足の両方が効く。
    """
    scn = winter_office_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    scn.t_out = -3 + 3 * np.sin((hours - 8) / 12 * np.pi)   # 昼に0℃
    scn.units = [IndoorUnit("A", airflow_m3h=1200, rated_capacity_kw=4.0),
                 IndoorUnit("B", airflow_m3h=1200, rated_capacity_kw=4.0)]
    scn.t_init = 12.0
    return scn


# --- 追加(既存の派生。制御の適用範囲を広げる)---
def gym_scenario(dt_min: float = 5.0, duration_h: float = 8.0) -> Scenario:
    """ジム・運動施設(高代謝・高発汗)。厨房の派生(高潜熱)+高met評価。

    在室者の活動量が大きく(met 1.8)、発汗で潜熱負荷が高い。快適評価の代謝量も
    運動を想定した高めの値を使う。
    """
    scn = kitchen_scenario(dt_min, duration_h)
    scn.q_internal_sensible_kw = 7.0     # 運動発熱
    scn.moisture_gen_kg_h = 5.0          # 発汗
    scn.met = 1.8                        # 運動時の代謝量
    scn.ventilation_m3h = 900.0
    scn.rh_init = 60.0
    return scn


def hospital_or_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                         ) -> Scenario:
    """手術室(高換気・温湿度厳格)。美術館の派生(RHバンド)+大量外気。

    大量の外気導入(全外気に近い)で温度22℃・湿度45〜60%を保つ厳格用途。
    RHバンド遵守率で評価する。
    """
    scn = museum_scenario(dt_min, duration_h)
    scn.ventilation_m3h = 1500.0         # 全外気に近い高換気
    scn.q_internal_sensible_kw = 4.0     # 照明・機器・術者
    scn.moisture_gen_kg_h = 1.0
    scn.units = [IndoorUnit("A", airflow_m3h=2000, rated_capacity_kw=10.0),
                 IndoorUnit("B", airflow_m3h=2000, rated_capacity_kw=10.0)]
    scn.rh_target_low, scn.rh_target_high = 45.0, 60.0
    return scn


def residential_defrost_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                                 ) -> Scenario:
    """住宅ヒートポンプ暖房(霜取りサイクル)。冬期暖房の派生(能力の周期変動)。

    低温高湿の外気で屋外機に着霜し、約40分ごとに数分の霜取りで暖房能力が一時
    低下する(`capacity_factor` を周期的に落とす)。断続的な能力低下の影響を見る。
    """
    scn = winter_office_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    steps_per_cycle = int(45 / dt_min)          # 45分周期
    defrost_len = max(1, int(6 / dt_min))       # 6分の霜取り
    cap = np.ones(n)
    for start in range(steps_per_cycle, n, steps_per_cycle):
        cap[start:start + defrost_len] = 0.2    # 霜取り中は能力2割
    scn.capacity_factor = cap
    scn.w_out_g = np.full(n, 4.0)               # 着霜しやすい湿った外気
    return scn


def warehouse_highmass_scenario(dt_min: float = 15.0, duration_h: float = 24.0
                                ) -> Scenario:
    """倉庫・大熱容量(応答が遅い)。夜間セットバックの派生(超大C)。

    躯体・在庫の熱容量が非常に大きく応答が緩慢。予冷・セットバックの効き方が
    軽量建物と大きく異なる。
    """
    scn = night_setback_scenario(dt_min, duration_h)
    scn.c_kj_k = 120000.0                        # 超大熱容量
    scn.floor_area = 400.0
    scn.ua_kw_k = 0.8
    scn.units = [IndoorUnit("A", airflow_m3h=4000, rated_capacity_kw=20.0),
                 IndoorUnit("B", airflow_m3h=4000, rated_capacity_kw=20.0)]
    scn.q_internal_sensible_kw = np.where(
        (np.arange(int(duration_h * 60 / dt_min)) * dt_min / 60.0 >= 8) &
        (np.arange(int(duration_h * 60 / dt_min)) * dt_min / 60.0 < 19), 8.0, 2.0)
    return scn


# --- 追加(用途×季節の空白を埋める派生。§3のレシピ)---
def rainy_office_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                          ) -> Scenario:
    """梅雨のオフィス(中温・高湿・低SHF)。温度は楽だが湿度が主役。

    外気27℃・高湿(RH~75%)。冷房負荷は小さいが潜熱が支配的で、除湿制御や
    再熱の要否検討に向く。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 27.0)
    w_out_g = np.full(n, 17.5)
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.35, c_kj_k=22000,
        ventilation_m3h=400, q_internal_sensible_kw=3.5, moisture_gen_kg_h=2.2,
        t_init=27.0, rh_init=70.0, duration_h=duration_h, dt_min=dt_min)


def residential_living_scenario(dt_min: float = 10.0, duration_h: float = 8.0
                                ) -> Scenario:
    """住宅・居室(夏の夕方〜夜)。軽量・高断熱・小規模・在室間欠。

    高断熱の木造(低UA・小熱容量)で応答が速い。1台の小型エアコン。夕方から
    夜にかけての在室で、間欠運転・小負荷の挙動を見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 16.0        # 16時〜
    t_out = 31 - 4 * (hours - 16) / duration_h          # 夕方31→夜27
    w_out_g = np.full(n, 16.0)
    occupied = hours >= 18                              # 帰宅後
    q_int = np.where(occupied, 1.6, 0.4)               # 在室+家電
    moist = np.where(occupied, 0.6, 0.1)
    units = [IndoorUnit("A", airflow_m3h=700, rated_capacity_kw=2.8)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=40, ceiling_height=2.5, ua_kw_k=0.18, c_kj_k=6000,
        ventilation_m3h=120, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=28.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


def bedroom_scenario(dt_min: float = 10.0, duration_h: float = 8.0) -> Scenario:
    """住宅・寝室(就寝時)。快適目標が昼と異なる(低代謝・厚い寝具)。

    在室1名・就寝(met 0.8・clo 2.0=布団)。夏の夜。昼のオフィスと同じ室温でも
    快適の評価が変わることを見る。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 27.0)                            # 熱帯夜
    w_out_g = np.full(n, 17.0)
    units = [IndoorUnit("A", airflow_m3h=500, rated_capacity_kw=2.2)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=15, ceiling_height=2.4, ua_kw_k=0.12, c_kj_k=4000,
        ventilation_m3h=40, q_internal_sensible_kw=0.15, moisture_gen_kg_h=0.05,
        t_init=28.0, rh_init=62.0, duration_h=duration_h, dt_min=dt_min,
        met=0.8, clo=1.2, air_velocity=0.1)


def theater_scenario(dt_min: float = 5.0, duration_h: float = 5.0) -> Scenario:
    """劇場・ホール(超高密度・短時間)。開演前予冷 vs 開演中フルの綱引き。

    大空間・高天井。開演2時間だけ観客で巨大な顕熱・潜熱が発生する。事前予冷の
    要否を見る(1h予冷→2h公演→終演後)。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0                # 0時始まり(相対)
    show = (hours >= 1.0) & (hours < 3.0)
    q_int = np.where(show, 26.0, 3.0)                  # 満席で約26kW顕熱
    moist = np.where(show, 16.0, 1.0)                  # 観客の発湿
    t_out = np.full(n, 32.0)
    w_out_g = np.full(n, 18.0)
    units = [IndoorUnit("A", airflow_m3h=6000, rated_capacity_kw=25.0),
             IndoorUnit("B", airflow_m3h=6000, rated_capacity_kw=25.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=300, ceiling_height=8.0, ua_kw_k=0.8, c_kj_k=40000,
        ventilation_m3h=2500, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=27.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


def pool_scenario(dt_min: float = 10.0, duration_h: float = 10.0) -> Scenario:
    """屋内プール・温浴(超高潜熱・高室温維持)。除湿と省エネが真っ向対立。

    水面からの蒸発で潜熱負荷が極大。室温は高め(30℃)に保ちたいので、冷却除湿
    すると暖め直しが要る(`strat_pool_dehumid`)。RHバンドで評価。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 30.0)
    w_out_g = np.full(n, 18.0)
    units = [IndoorUnit("A", airflow_m3h=2500, rated_capacity_kw=14.0),
             IndoorUnit("B", airflow_m3h=2500, rated_capacity_kw=14.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=200, ceiling_height=5.0, ua_kw_k=0.5, c_kj_k=30000,
        ventilation_m3h=1200, q_internal_sensible_kw=4.0, moisture_gen_kg_h=8.0,
        t_init=30.0, rh_init=64.0, duration_h=duration_h, dt_min=dt_min,
        rh_target_low=50.0, rh_target_high=65.0)


def cold_storage_scenario(dt_min: float = 15.0, duration_h: float = 12.0
                          ) -> Scenario:
    """冷蔵倉庫(低温維持・約4℃)。低蒸発温度でCOPが低い運転。

    超大熱容量(在庫)・良断熱。ユニットは低いADPを許容(min_adp=−8)。低温維持の
    ため `strat_cold_storage` を使う。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 30.0)                           # 屋外(放熱先)
    w_out_g = np.full(n, 12.0)
    units = [IndoorUnit("A", airflow_m3h=3000, rated_capacity_kw=15.0, min_adp=-8.0),
             IndoorUnit("B", airflow_m3h=3000, rated_capacity_kw=15.0, min_adp=-8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=200, ceiling_height=5.0, ua_kw_k=0.30, c_kj_k=60000,
        ventilation_m3h=50, q_internal_sensible_kw=6.0, moisture_gen_kg_h=0.5,
        t_init=14.0, rh_init=60.0, duration_h=duration_h, dt_min=dt_min)


def oversized_scenario(dt_min: float = 5.0, duration_h: float = 10.0) -> Scenario:
    """過大能力(負荷の約2倍)。急速冷却と余裕保持の一方、発停の懸念。

    蒸し暑いオフィスに定格2倍の機器。立ち上がりは速いが、理想ADP制御では
    短サイクルは現れない(サーモ発停の再現には制御リアリズム拡張が必要)。
    """
    scn = summer_office_scenario(dt_min, duration_h)
    scn.units = [IndoorUnit("A", airflow_m3h=2600, rated_capacity_kw=16.0),
                 IndoorUnit("B", airflow_m3h=2600, rated_capacity_kw=16.0)]
    return scn


def tropical_scenario(dt_min: float = 10.0, duration_h: float = 12.0) -> Scenario:
    """熱帯・年間高温高湿。外気冷房が効かない気候。

    外気30℃・高湿(RH~75%)が一日中続く。中間期のようなフリークーリングの
    余地がない条件での戦略を見る。
    """
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 30.5)
    w_out_g = np.full(n, 21.5)
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.40, c_kj_k=22000,
        ventilation_m3h=400, q_internal_sensible_kw=4.0, moisture_gen_kg_h=2.5,
        t_init=30.0, rh_init=70.0, duration_h=duration_h, dt_min=dt_min)


def arid_scenario(dt_min: float = 10.0, duration_h: float = 24.0) -> Scenario:
    """乾燥地・昼夜差大(砂漠気候)。ナイトパージが最も効く条件。

    日中38℃・夜16℃と外気が大きく振れ、湿度は低い。夜間の外気で躯体を予冷する
    戦略の実証に最適(`strat_night_purge`)。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0
    t_out = 27 + 11 * np.sin((hours - 9) / 24 * 2 * np.pi)   # 昼38・夜16
    w_out_g = np.full(n, 6.0)                                # 乾燥
    units = [IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=120, ceiling_height=2.7, ua_kw_k=0.40, c_kj_k=35000,
        ventilation_m3h=400, q_internal_sensible_kw=4.0, moisture_gen_kg_h=1.0,
        t_init=28.0, rh_init=40.0, duration_h=duration_h, dt_min=dt_min)


def school_classroom_scenario(dt_min: float = 5.0, duration_h: float = 8.0
                              ) -> Scenario:
    """学校教室(高密度・時間割)。授業/休憩で負荷が激しく変動。

    40名の生徒で授業中は顕熱・潜熱が大きい。50分授業+10分休憩を繰り返し、
    昼休みは無人。間欠追従の激しい条件。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.5         # 8:30始業
    # 50分授業+10分休憩、12-13時は昼休み(無人)
    in_class = np.array([
        (8.5 <= h < 12.0 or 13.0 <= h < 15.5) and ((h * 60) % 60 < 50)
        for h in hours])
    q_int = np.where(in_class, 4.0, 1.0)               # 40名の発熱
    moist = np.where(in_class, 2.5, 0.3)
    t_out = 31 + 3 * np.sin((hours - 8.5) / 8 * np.pi)
    w_out_g = np.full(n, 16.0)
    units = [IndoorUnit("A", airflow_m3h=1200, rated_capacity_kw=6.0),
             IndoorUnit("B", airflow_m3h=1200, rated_capacity_kw=6.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=70, ceiling_height=3.0, ua_kw_k=0.35, c_kj_k=13000,
        ventilation_m3h=800, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=28.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


# --- 追加(残る空白: 非オフィス用途の冬 + 新用途)---
def winter_residential_scenario(dt_min: float = 10.0, duration_h: float = 8.0
                                ) -> Scenario:
    """住宅・居室(冬・暖房)。夏の居室シナリオの冬版。

    外気4℃・乾燥。`strat_winter_heat` で暖房+加湿。軽量高断熱の速い立ち上がり。
    """
    scn = residential_living_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    scn.t_out = np.full(n, 4.0)
    scn.w_out_g = np.full(n, 3.0)
    scn.t_init = 14.0
    scn.rh_init = 40.0
    scn.clo = 1.0                       # 冬の着衣
    scn.units = [IndoorUnit("A", airflow_m3h=800, rated_capacity_kw=4.0)]
    return scn


def winter_school_scenario(dt_min: float = 5.0, duration_h: float = 8.0
                           ) -> Scenario:
    """学校教室(冬)。朝は暖房、授業中は40名の発熱で暖房需要が減る。

    `strat_auto_changeover` で、空室=暖房・満室=発熱により暖房弱め〜冷房の
    切り替わりを見る。
    """
    scn = school_classroom_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    scn.t_out = np.full(n, 3.0)
    scn.w_out_g = np.full(n, 3.0)
    scn.t_init = 12.0
    scn.rh_init = 40.0
    scn.clo = 1.0                       # 冬の着衣
    return scn


def winter_retail_scenario(dt_min: float = 10.0, duration_h: float = 13.0
                           ) -> Scenario:
    """商業施設(冬)。照明・客の発熱で、混雑時は暖房需要が消える。

    無人=暖房、混雑=内部発熱で暖房不要(不感帯)という切替を
    `strat_auto_changeover` で扱う(内部発熱主導の建物の冬の特徴)。
    """
    scn = retail_bimodal_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    scn.t_out = np.full(n, 6.0)
    scn.w_out_g = np.full(n, 3.5)
    scn.t_init = 15.0
    scn.rh_init = 40.0
    scn.clo = 1.0                       # 冬の着衣
    return scn


def winter_theater_scenario(dt_min: float = 5.0, duration_h: float = 5.0
                            ) -> Scenario:
    """劇場・ホール(冬)。開演前は暖房、満席では観客の発熱で暖房需要が下がる。

    超高密度だが大空間は蓄熱が大きく、2時間の公演では急には昇温しない。
    暖房→(発熱で)暖房弱め、という応答を `strat_auto_changeover` で見る
    (大空間の緩慢な熱応答の例)。
    """
    scn = theater_scenario(dt_min, duration_h)
    n = int(duration_h * 60 / dt_min)
    scn.t_out = np.full(n, 3.0)
    scn.w_out_g = np.full(n, 3.0)
    scn.t_init = 14.0
    scn.rh_init = 40.0
    scn.clo = 1.0                       # 冬の着衣(観客)
    return scn


def hotel_room_scenario(dt_min: float = 15.0, duration_h: float = 24.0
                        ) -> Scenario:
    """ホテル客室(夏・24時間・在室不定)。滞在/外出でセットバック。

    宿泊客が夕方〜午前に在室、日中は外出。24h運転で在室不定への追従・無人時の
    セットバックを見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0
    present = (hours >= 18) | (hours < 10)      # 夕方〜翌午前に在室
    q_int = np.where(present, 1.2, 0.2)         # 1〜2名+TV・機器
    moist = np.where(present, 0.6, 0.1)         # 呼吸・浴室
    t_out = 30 - 3 * np.cos((hours - 15) / 24 * 2 * np.pi)   # 昼33・夜27
    w_out_g = np.full(n, 17.0)
    units = [IndoorUnit("A", airflow_m3h=800, rated_capacity_kw=3.6)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=25, ceiling_height=2.5, ua_kw_k=0.20, c_kj_k=9000,
        ventilation_m3h=60, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=28.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min)


def hospital_ward_scenario(dt_min: float = 10.0, duration_h: float = 24.0
                           ) -> Scenario:
    """一般病室(夏・24時間・高換気)。安静患者+日中の面会。

    患者は安静(低代謝)、面会時間帯に負荷が増える。感染対策で換気は多め。24h
    運転で、快適(met低め)と換気負荷の両立を見る。
    """
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0
    visitors = (hours >= 13) & (hours < 20)
    q_int = 3.0 + np.where(visitors, 2.0, 0.0)      # 患者・機器+面会
    moist = 1.2 + np.where(visitors, 0.6, 0.0)
    t_out = 30.5 + 4.5 * np.sin((hours - 9) / 24 * 2 * np.pi)
    w_out_g = np.full(n, 18.0)
    units = [IndoorUnit("A", airflow_m3h=1200, rated_capacity_kw=5.0),
             IndoorUnit("B", airflow_m3h=1200, rated_capacity_kw=5.0)]
    return Scenario(
        units=units, t_out=t_out, w_out_g=w_out_g,
        floor_area=100, ceiling_height=2.8, ua_kw_k=0.35, c_kj_k=20000,
        ventilation_m3h=500, q_internal_sensible_kw=q_int, moisture_gen_kg_h=moist,
        t_init=28.0, rh_init=58.0, duration_h=duration_h, dt_min=dt_min,
        met=0.9, clo=0.6)


def all_scenarios() -> dict:
    """冷房系の内蔵シナリオ {名前: 生成関数}(library の冷房戦略で一括比較可)。"""
    return {
        "蒸し暑いオフィス": summer_office_scenario,
        "乾いたオフィス": dry_office_scenario,
        "サーバー室(高顕熱)": server_room_scenario,
        "厨房・満室(高潜熱)": kitchen_scenario,
        "猛暑・能力不足": heatwave_undersized_scenario,
        "朝の立ち上げ": precool_startup_scenario,
        "会議室(間欠)": meeting_room_scenario,
        "西面ペリメータ(日射)": perimeter_solar_scenario,
        "商業施設(2山)": retail_bimodal_scenario,
        "夜間セットバック": night_setback_scenario,
    }


def two_zone_scenario(dt_min: float = 5.0, duration_h: float = 10.0
                      ) -> TwoZoneScenario:
    """デモ用の2ゾーン(西面ペリメータ + インテリア)。

    ゾーンA=西面ペリメータ(午後の日射で高負荷)、ゾーンB=インテリア(低負荷)。
    ゾーン間の熱・空気交換で、A の負荷が B にどう波及するかを見る。
    """
    from .. import solar
    n = int(duration_h * 60 / dt_min)
    hours = np.arange(n) * dt_min / 60.0 + 8.0
    q_solar_a = np.array([
        15.0 * 0.5 * solar.surface_irradiance(
            solar.sun_position(35.7, 201, float(hh)), 90, 90)["合計"] / 1000.0
        for hh in hours])
    t_out = 30 + 3 * np.sin((hours - 8) / 12 * np.pi)
    w_out_g = np.full(n, 16.0)
    zone_a = Scenario(
        units=[IndoorUnit("A", airflow_m3h=1400, rated_capacity_kw=7.0)],
        t_out=t_out, w_out_g=w_out_g, q_solar_kw=q_solar_a,
        floor_area=50, ceiling_height=2.7, ua_kw_k=0.30, c_kj_k=9000,
        ventilation_m3h=180, q_internal_sensible_kw=2.5, moisture_gen_kg_h=1.0,
        t_init=28.0, rh_init=55.0)
    zone_b = Scenario(
        units=[IndoorUnit("B", airflow_m3h=1400, rated_capacity_kw=7.0)],
        t_out=t_out, w_out_g=w_out_g, q_solar_kw=0.0,
        floor_area=70, ceiling_height=2.7, ua_kw_k=0.15, c_kj_k=12000,
        ventilation_m3h=220, q_internal_sensible_kw=4.0, moisture_gen_kg_h=1.4,
        t_init=27.0, rh_init=55.0)
    return TwoZoneScenario(zone_a=zone_a, zone_b=zone_b, inter_ua_kw_k=0.6,
                           inter_mix_m3h=250.0, duration_h=duration_h, dt_min=dt_min)


def vrf_hr_scenario(dt_min: float = 5.0, duration_h: float = 10.0,
                    heat_recovery: bool = True) -> TwoZoneScenario:
    """冬の**同時冷暖房**(日射で暑い南面A + 寒い北側インテリアB)。片方を冷房・
    片方を暖房するため VRF熱回収で合計電力を減らせる。"""
    n = int(duration_h * 60 / dt_min)
    t_out = np.full(n, 5.0)                       # 冬の外気
    w_out_g = np.full(n, 3.0)
    zone_a = Scenario(                            # 南面: 日射+高内部発熱で暑い
        units=[IndoorUnit("A", rated_capacity_kw=7.0)],
        t_out=t_out, w_out_g=w_out_g, q_solar_kw=6.0,
        floor_area=50, ceiling_height=2.7, ua_kw_k=0.30, c_kj_k=8000,
        ventilation_m3h=180, q_internal_sensible_kw=5.0, moisture_gen_kg_h=1.0,
        t_init=26.0, rh_init=40.0, clo=1.0)
    zone_b = Scenario(                            # 北側: 低発熱・熱損失大で寒い
        units=[IndoorUnit("B", rated_capacity_kw=7.0)],
        t_out=t_out, w_out_g=w_out_g, q_solar_kw=0.0,
        floor_area=70, ceiling_height=2.7, ua_kw_k=0.45, c_kj_k=12000,
        ventilation_m3h=220, q_internal_sensible_kw=1.0, moisture_gen_kg_h=1.0,
        t_init=20.0, rh_init=40.0, clo=1.0)
    return TwoZoneScenario(zone_a=zone_a, zone_b=zone_b, inter_ua_kw_k=0.3,
                           inter_mix_m3h=100.0, duration_h=duration_h, dt_min=dt_min,
                           vrf_heat_recovery=heat_recovery)


def iaq_office_scenario(dt_min: float = 10.0, duration_h: float = 9.0,
                        purifier_cadr_m3h: float = 0.0) -> Scenario:
    """在室者の多いオフィス(CO2・感染・PM を評価)。既定は換気やや不足ぎみで、
    DCV や空気清浄機の効果を見られる。感染者1名・外気 PM やや高め。"""
    u = IndoorUnit(name="A", rated_capacity_kw=8.0)
    return Scenario(units=[u], t_out=30.0, w_out_g=14.0, floor_area=80,
                    ceiling_height=2.7, ventilation_m3h=300.0, ua_kw_k=0.45,
                    q_internal_sensible_kw=3.0, moisture_gen_kg_h=1.5,
                    t_init=27.0, rh_init=55.0, duration_h=duration_h, dt_min=dt_min,
                    clo=0.5, iaq_enabled=True, occupants=20, pm_outdoor_ugm3=35.0,
                    pm_gen_mg_h=2.0, filter_efficiency=0.5, purifier_cadr_m3h=purifier_cadr_m3h,
                    infectors=1, quanta_per_h=25.0, breathing_m3h=0.6)


# ---------------------------------------------------------------------------
# カタログ(シナリオ・戦略の整理)
# ===========================================================================
# 「新機能」= このツールが新しく扱えるようになった軸、「派生」= 既存の
# パラメータ違いで制御の適用範囲を広げるもの、「基本」= 出発点。
# 「モデル」列は 1ゾーン / 2ゾーン の別。
# ---------------------------------------------------------------------------
# scenario 定義: (名前, 生成関数, 分類, 種別, モデル, 適用範囲の検討)
_SCENARIO_CATALOG = [
    ("蒸し暑いオフィス", summer_office_scenario, "基本オフィス", "基本", "1ゾーン", "夏の冷房(中〜高潜熱)の出発点"),
    ("乾いたオフィス", dry_office_scenario, "基本オフィス", "派生", "1ゾーン", "低潜熱=除湿不要な条件"),
    ("サーバー室", server_room_scenario, "負荷条件", "派生", "1ゾーン", "高顕熱・極低潜熱"),
    ("厨房・満室", kitchen_scenario, "負荷条件", "派生", "1ゾーン", "高潜熱(湿度支配)"),
    ("ジム・運動施設", gym_scenario, "負荷条件", "派生", "1ゾーン", "高潜熱+高代謝(発汗・met1.8)"),
    ("猛暑・能力不足", heatwave_undersized_scenario, "能力・過酷", "派生", "1ゾーン", "冷房能力が不足する猛暑日"),
    ("寒波・暖房能力不足", winter_undersized_scenario, "能力・過酷", "派生", "1ゾーン", "暖房能力が不足する寒波"),
    ("機器劣化・フォールト", fault_degradation_scenario, "能力・過酷", "新機能", "1ゾーン", "能力の漸減(コイル汚れ等)への頑健性"),
    ("朝の立ち上げ", precool_startup_scenario, "時間変動", "派生", "1ゾーン", "復帰速度が主役のプレクール"),
    ("会議室(間欠)", meeting_room_scenario, "時間変動", "新機能", "1ゾーン", "在室スケジュール(時系列内部発熱)への追従"),
    ("商業施設(2山)", retail_bimodal_scenario, "時間変動", "派生", "1ゾーン", "昼食・夕食の在室急変"),
    ("夜間セットバック", night_setback_scenario, "時間変動", "派生", "1ゾーン", "24時間・無人帯の緩和と復帰"),
    ("倉庫・大熱容量", warehouse_highmass_scenario, "時間変動", "派生", "1ゾーン", "超大熱容量の緩慢応答"),
    ("西面ペリメータ", perimeter_solar_scenario, "日射", "新機能", "1ゾーン", "午後の日射スパイクの先読み"),
    ("中間期スイングデー", swing_day_scenario, "通年・季節", "新機能", "1ゾーン", "1日で暖房↔冷房が切り替わる"),
    ("中間期・外気冷房", midseason_economizer_scenario, "通年・季節", "新機能", "1ゾーン", "涼しい外気のフリークーリング"),
    ("冬期オフィス", winter_office_scenario, "通年・季節", "新機能", "1ゾーン", "ヒートポンプ暖房+加湿"),
    ("住宅HP・霜取り", residential_defrost_scenario, "通年・季節", "派生", "1ゾーン", "暖房能力の周期低下(霜取り)"),
    ("時間帯別料金", tou_pricing_scenario, "電力・料金", "新機能", "1ゾーン", "ロードシフトによる電気代削減"),
    ("デマンドレスポンス", demand_response_scenario, "電力・料金", "新機能", "1ゾーン", "電力上限イベントのピークカット"),
    ("需要制御換気(DCV)", dcv_scenario, "換気", "新機能", "1ゾーン", "無人帯の外気導入削減"),
    ("美術館・書庫", museum_scenario, "特殊用途", "新機能", "1ゾーン", "湿度厳格(RHバンド遵守率)"),
    ("手術室", hospital_or_scenario, "特殊用途", "派生", "1ゾーン", "大量外気+温湿度厳格"),
    # 用途×季節の空白を埋める派生(§3のレシピ)
    ("梅雨のオフィス", rainy_office_scenario, "基本オフィス", "派生", "1ゾーン", "中温高湿・低SHF(湿度が主役)"),
    ("住宅・居室", residential_living_scenario, "住宅", "派生", "1ゾーン", "軽量高断熱・小規模・間欠運転"),
    ("住宅・寝室(就寝)", bedroom_scenario, "住宅", "派生", "1ゾーン", "低代謝・厚い寝具(快適目標が異なる)"),
    ("劇場・ホール", theater_scenario, "大空間高密度", "派生", "1ゾーン", "超高密度・開演前予冷の要否"),
    ("屋内プール・温浴", pool_scenario, "特殊用途", "派生", "1ゾーン", "超高潜熱・高室温維持(除湿+再熱)"),
    ("冷蔵倉庫", cold_storage_scenario, "特殊用途", "派生", "1ゾーン", "低温維持(4℃)・低蒸発温度"),
    ("過大能力", oversized_scenario, "能力・過酷", "派生", "1ゾーン", "定格2倍・急速冷却と発停懸念"),
    ("熱帯", tropical_scenario, "気候", "派生", "1ゾーン", "年間高温高湿(外気冷房不可)"),
    ("乾燥地・昼夜差大", arid_scenario, "気候", "派生", "1ゾーン", "砂漠気候(ナイトパージ最適)"),
    ("学校教室", school_classroom_scenario, "時間変動", "派生", "1ゾーン", "40名・時間割の激しい負荷急変"),
    # 残る空白(非オフィス用途の冬 + 新用途)
    ("住宅・居室(冬)", winter_residential_scenario, "住宅", "派生", "1ゾーン", "冬の暖房+加湿(軽量高断熱)"),
    ("学校教室(冬)", winter_school_scenario, "時間変動", "派生", "1ゾーン", "冬・在室発熱で暖房需要が変動"),
    ("商業施設(冬)", winter_retail_scenario, "時間変動", "派生", "1ゾーン", "冬でも混雑時は暖房不要(発熱で賄う)"),
    ("劇場・ホール(冬)", winter_theater_scenario, "大空間高密度", "派生", "1ゾーン", "開演前暖房・満席で暖房需要減(大空間は緩慢)"),
    ("ホテル客室", hotel_room_scenario, "住宅", "派生", "1ゾーン", "24h・在室不定のセットバック"),
    ("一般病室", hospital_ward_scenario, "特殊用途", "派生", "1ゾーン", "24h・安静患者+面会・高換気"),
    ("2ゾーン(ペリメータ+インテリア)", two_zone_scenario, "マルチゾーン", "新機能", "2ゾーン", "吹き分けによる温湿度ムラ"),
    ("軽負荷・低熱容量(実機)", lowmass_scenario, "実機リアリズム", "新機能", "1ゾーン", "過大能力の短サイクル(発停・実効COP低下)"),
    ("放射冷房+除湿", radiant_cooling_scenario, "放射・MRT", "新機能", "1ゾーン", "低MRTで高め空気温でも快適・ドラフトレス"),
    ("冬の冷たい窓", cold_window_scenario, "放射・MRT", "新機能", "1ゾーン", "同一空気温でもMRT低下で体感悪化"),
    ("高潜熱・デシカント", desiccant_scenario, "潜顕分離", "新機能", "1ゾーン", "冷却除湿では乾かせない高潜熱(潜顕分離)"),
    ("乾燥地・気化冷却", arid_evap_scenario, "非圧縮式冷房", "新機能", "1ゾーン", "圧縮機なしで冷却(乾燥地で有効・水消費)"),
    ("湿潤地・気化冷却", humid_evap_scenario, "非圧縮式冷房", "新機能", "1ゾーン", "湿球が高く気化冷却が効かない反例"),
    ("高換気・全熱交換", doas_erv_scenario, "熱回収", "新機能", "1ゾーン", "ERVで外気負荷を回収(高換気空間の快適・省エネ)"),
    ("同時冷暖房・VRF熱回収", vrf_hr_scenario, "熱回収", "新機能", "2ゾーン", "片冷房片暖房で排熱を融通し合計電力削減"),
    ("多人数・空質(IAQ)", iaq_office_scenario, "空質IAQ", "新機能", "1ゾーン", "CO2・PM・感染リスクと換気・清浄の両立"),
    ("午後高料金・MPC", mpc_pricing_scenario, "最適制御", "新機能", "1ゾーン", "予測制御で高料金帯前に予冷しピークシフト"),
]


def scenario_catalog() -> pd.DataFrame:
    """内蔵シナリオを分類・種別つきで一覧する(制御の適用範囲の整理)。

    「種別」= 新機能(このツールが新しく扱う軸)/ 派生(既存のパラメータ違いで
    適用範囲を広げる)/ 基本(出発点)。
    """
    return pd.DataFrame(
        [{"シナリオ": n, "分類": c, "種別": k, "モデル": m, "適用範囲の検討": e}
         for (n, _f, c, k, m, e) in _SCENARIO_CATALOG])


def get_scenario(name: str):
    """カタログ名からシナリオ生成関数を取り出す。"""
    for n, f, *_ in _SCENARIO_CATALOG:
        if n == name:
            return f
    raise KeyError(f"未登録のシナリオ: {name}(scenario_catalog() を参照)")
