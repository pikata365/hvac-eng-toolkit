"""派生サブモデル: BEMS 実測ログからの逆算(estimate_* ほか)・2ゾーン連成
(:func:`simulate_two_zone`)・鉛直成層(:func:`simulate_stratified`)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..moist_air import MoistAirState
from ..comfort import pmv_ppd
from ..constants import CP_DRY_AIR as CP_DA
from ..results import ResultBase
from .core import Scenario, _apply_unit, _series

# ---------------------------------------------------------------------------
# 実測(BEMS)データからシナリオを起こす(雛形)
# ===========================================================================
# BEMS が直接測るのは「外気温・外気湿度・室温・室内湿度」と(機器データから
# 算出できる)「空調の顕熱処理・除湿量」。一方 Scenario が必要とする
# **内部発熱・内部発生水分は BEMS では直接測れない**ため、熱収支・水分収支の
# 逆算で推定する。建物パラメータ(UA・C)は設計値か、無人時の自由応答
# (冷め方)からの較正で与える。
#
# 逆算の考え方(forward モデルを解き直す):
#   顕熱: t_end = t_eq + (t_start − t_eq)·e,  t_eq = t_out + (q_int − q_hvac)/UA
#         → q_int = UA·(t_eq − t_out) + q_hvac − q_solar,
#           t_eq = (t_end − t_start·e)/(1−e),  e = exp(−Δt/τ), τ=C/UA
#   水分: 同型(w について)。g_moist = src·m_air − m_vent·w_out + m_dehum
# ---------------------------------------------------------------------------

#: 室内空気の密度(simulate と同じ値。逆算を forward と整合させるため固定)
_RHO_AIR = 1.2

#: BEMS の標準的な列名の対応(実データに合わせて上書きして使う)
DEFAULT_BEMS_COLUMNS = {
    "outdoor_temp": "外気温[℃]",
    "outdoor_rh": "外気湿度[%]",
    "room_temp": "室温[℃]",
    "room_rh": "室内湿度[%]",
    "hvac_sensible_kw": "空調顕熱[kW]",
    "hvac_dehum_kg_h": "空調除湿量[kg/h]",
}


def estimate_time_constant(room_temp, dt_min: float,
                           window: tuple | None = None) -> float:
    """空調停止時の自由応答(室温の推移)から室の時定数 τ [s] を推定する。

    一次遅れの自由応答は、ある平衡温度 T_inf に向かって指数的に近づく:
    T(t)=T_inf+(T0−T_inf)·exp(−t/τ)。ここで**逐次差分法**を使う:

        ΔT_i = T_{i+1}−T_i = (1−e)·(T_inf − T_i),  e=exp(−Δt/τ)

    なので ΔT を T について線形回帰すると 傾き=−(1−e) が得られ、
    e=1+傾き、τ=−Δt/ln(e)。**平衡温度 T_inf を知らなくても**(=残留する
    内部発熱があっても、外気温を使わなくても)τ が求まるのが利点。
    UA が別途分かれば C = UA·τ で熱容量も出る。

    Parameters
    ----------
    room_temp : array-like
        室温の時系列 [°C]。
    dt_min : float
        サンプリング間隔 [分]。
    window : (start, end), optional
        自由応答(空調停止)の区間インデックス。省略時は全区間。

    Notes
    -----
    区間内で平衡温度(外気・残留内部発熱)がほぼ一定であること、空調が
    止まっていることが前提。ノイズに敏感なので、実データでは事前に
    平滑化(移動平均)してから使うとよい。
    """
    T = np.asarray(room_temp, float)
    if window is not None:
        s, e = window
        T = T[s:e]
    if len(T) < 4:
        raise ValueError("自由応答の有効点が不足しています(window を確認)。")
    dT = T[1:] - T[:-1]
    slope = np.polyfit(T[:-1], dT, 1)[0]     # ΔT ≈ slope·T + c, slope=−(1−e)
    e = 1.0 + slope
    if not (0.0 < e < 1.0):
        raise ValueError(
            "指定区間から一次遅れの自由応答が読めません(空調停止区間か確認)。")
    return -dt_min * 60.0 / np.log(e)


def internal_gain_from_log(room_temp, t_out, hvac_sensible_kw, ua_kw_k: float,
                           c_kj_k: float, dt_min: float, t_init: float,
                           q_solar_kw=0.0):
    """室温・外気温・空調顕熱処理のログから内部発熱(顕熱)[kW] を逆算する。

    q_int = UA·(t_eq − t_out) + q_hvac − q_solar(導出はモジュール冒頭のコメント)。

    Parameters
    ----------
    room_temp, t_out : array-like
        室温・外気温の時系列 [°C]。
    hvac_sensible_kw : array-like
        空調が室から抜いた顕熱 [kW](機器の給気温度×風量、または電力×COP×SHF)。
    ua_kw_k, c_kj_k : float
        建物の熱損失係数 [kW/K] と実効熱容量 [kJ/K]。
    dt_min : float
        サンプリング間隔 [分]。
    t_init : float
        最初のサンプルの直前の室温 [°C](ステップ0の始点)。
    q_solar_kw : float or array-like
        日射取得 [kW](分かる場合。不明なら0で内部発熱に含まれる)。
    """
    T = np.asarray(room_temp, float)
    tout = np.asarray(t_out, float)
    qh = np.asarray(hvac_sensible_kw, float)
    n = len(T)
    qsolar = np.broadcast_to(np.asarray(q_solar_kw, float), (n,))
    tau = c_kj_k / ua_kw_k
    e = np.exp(-dt_min * 60.0 / tau)
    q = np.empty(n)
    prev = t_init
    for i in range(n):
        t_eq = (T[i] - prev * e) / (1 - e)
        q[i] = ua_kw_k * (t_eq - tout[i]) + qh[i] - qsolar[i]
        prev = T[i]
    return q


def moisture_gen_from_log(room_w, w_out, hvac_dehum_kg_h, ventilation_m3h: float,
                          floor_area: float, ceiling_height: float,
                          dt_min: float, w_init: float):
    """室内・外気の絶対湿度と空調除湿量のログから内部発生水分 [kg/h] を逆算する。

    Parameters
    ----------
    room_w, w_out : array-like
        室内・外気の絶対湿度の時系列 [kg/kg(DA)]。
    hvac_dehum_kg_h : array-like
        空調が室から抜いた水分 [kg/h](simulate の「除湿量 [kg/h]」相当)。
    ventilation_m3h, floor_area, ceiling_height : float
        換気量・床面積・天井高(水分収支の係数)。
    w_init : float
        最初のサンプルの直前の室内絶対湿度 [kg/kg]。
    """
    w = np.asarray(room_w, float)
    wo = np.asarray(w_out, float)
    mdehum = np.asarray(hvac_dehum_kg_h, float) / 3600.0     # kg/s
    m_air = _RHO_AIR * floor_area * ceiling_height
    m_vent = ventilation_m3h * _RHO_AIR / 3600.0
    a = m_vent / m_air
    dt_s = dt_min * 60.0
    e = np.exp(-a * dt_s) if a > 1e-12 else 1.0
    n = len(w)
    g = np.empty(n)
    prev = w_init
    for i in range(n):
        if a > 1e-12:
            w_eq = (w[i] - prev * e) / (1 - e)
            src = a * w_eq
        else:
            src = (w[i] - prev) / dt_s
        g[i] = src * m_air - m_vent * wo[i] + mdehum[i]      # kg/s
        prev = w[i]
    return g * 3600.0                                        # kg/h


def scenario_from_bems(df: pd.DataFrame, units: list, ua_kw_k: float,
                       floor_area: float, ceiling_height: float,
                       ventilation_m3h: float, dt_min: float,
                       c_kj_k: float | None = None,
                       cooldown_window: tuple | None = None,
                       columns: dict | None = None,
                       q_solar_kw=0.0) -> tuple:
    """実測 BEMS データから専用の :class:`Scenario` を起こす(雛形)。

    外気は直接マッピングし、**内部発熱・内部発生水分は熱/水分収支の逆算で推定**
    する。建物の熱容量 C は直接指定するか、無人時の自由応答(cooldown_window)
    から時定数を較正して求める。

    Parameters
    ----------
    df : pandas.DataFrame
        BEMS の時系列。列名は ``columns``(既定 :data:`DEFAULT_BEMS_COLUMNS`)で対応。
    units : list of IndoorUnit
        室内機の仕様(機器銘板から)。
    ua_kw_k : float
        建物の熱損失係数 [kW/K](設計値。外皮+換気)。
    floor_area, ceiling_height, ventilation_m3h, dt_min : float
        室・換気の諸元とサンプリング間隔 [分]。
    c_kj_k : float, optional
        実効熱容量 [kJ/K]。省略時は cooldown_window から C = UA·τ で推定。
    cooldown_window : (start, end), optional
        無人・空調停止の自由応答区間(C 推定に使用)。
    columns : dict, optional
        列名の対応(既定は日本語の標準名)。
    q_solar_kw : float or array-like
        日射取得 [kW](分かれば分離。不明なら内部発熱に含まれる)。

    Returns
    -------
    (Scenario, dict)
        起こしたシナリオと、診断情報(推定した内部発熱・発生水分・C・
        再現誤差など)の dict。
    """
    col = {**DEFAULT_BEMS_COLUMNS, **(columns or {})}
    t_out = df[col["outdoor_temp"]].to_numpy(float)
    out_rh = df[col["outdoor_rh"]].to_numpy(float)
    room_t = df[col["room_temp"]].to_numpy(float)
    room_rh = df[col["room_rh"]].to_numpy(float)
    q_hvac = df[col["hvac_sensible_kw"]].to_numpy(float)
    m_dehum = df[col["hvac_dehum_kg_h"]].to_numpy(float)
    n = len(df)

    # 外気・室内の絶対湿度に換算
    w_out = np.array([MoistAirState.from_rh(t_out[i], out_rh[i]).w for i in range(n)])
    w_room = np.array([MoistAirState.from_rh(room_t[i], room_rh[i]).w for i in range(n)])

    # 熱容量 C の決定(直接指定 or 自由応答から較正)
    tau = None
    if c_kj_k is None:
        if cooldown_window is None:
            raise ValueError("c_kj_k か cooldown_window のどちらかを指定してください。")
        tau = estimate_time_constant(room_t, dt_min, cooldown_window)
        c_kj_k = ua_kw_k * tau

    # 逆算(始点は最初のサンプルをそのまま初期値とみなす)
    t_init, w_init = float(room_t[0]), float(w_room[0])
    q_int = internal_gain_from_log(room_t, t_out, q_hvac, ua_kw_k, c_kj_k,
                                   dt_min, t_init, q_solar_kw)
    g_moist = moisture_gen_from_log(w_room, w_out, m_dehum, ventilation_m3h,
                                    floor_area, ceiling_height, dt_min, w_init)
    g_moist = np.clip(g_moist, 0.0, None)     # 発生水分は非負

    duration_h = n * dt_min / 60.0
    scn = Scenario(
        units=units, t_out=t_out, w_out_g=w_out * 1000.0,
        floor_area=floor_area, ceiling_height=ceiling_height,
        ua_kw_k=ua_kw_k, c_kj_k=c_kj_k, ventilation_m3h=ventilation_m3h,
        q_internal_sensible_kw=q_int, moisture_gen_kg_h=g_moist,
        q_solar_kw=q_solar_kw, t_init=t_init, rh_init=float(room_rh[0]),
        duration_h=duration_h, dt_min=dt_min)

    info = {
        "推定 内部発熱 [kW]": q_int,
        "推定 発生水分 [kg/h]": g_moist,
        "使用した C [kJ/K]": c_kj_k,
        "較正した時定数 τ [s]": tau,
    }
    return scn, info


# ---------------------------------------------------------------------------
# マルチゾーン(2ゾーン)モデル
# ===========================================================================
# A/B の吹き分けによる室内の温湿度ムラを扱うため、室を2ゾーンの集中定数で表す。
# 各ゾーンは自前の T・w・室内機を持ち、ゾーン間は顕熱コンダクタンス k_ab と
# 空気交換 m_mix で結合する。1ゾーン(完全混合)では見えない「あるゾーンの
# 除湿が隣のゾーンにどこまで効くか」といった空間的な効果を検討できる。
#
# 各ステップは陽的オイラー(dt が時定数に対して十分小さい前提)で結合系を解く。
# ---------------------------------------------------------------------------
@dataclass
class TwoZoneScenario:
    """2ゾーンのシナリオ。各ゾーンは :class:`Scenario` で諸元を持つ。

    ゾーン間結合: ``inter_ua_kw_k``(顕熱コンダクタンス [kW/K])と
    ``inter_mix_m3h``(空気交換 [m³/h]。湿度と温度の相互流入)。
    外気(t_out/w_out_g)は zone_a の値を共通に使う。
    """

    zone_a: Scenario
    zone_b: Scenario
    inter_ua_kw_k: float = 0.6
    inter_mix_m3h: float = 250.0
    duration_h: float = 10.0
    dt_min: float = 5.0
    # VRF熱回収(拡張I): 片ゾーン冷房・片ゾーン暖房時に排熱を融通し合計電力を削減
    vrf_heat_recovery: bool = False


@dataclass
class TwoZoneResult(ResultBase):
    """simulate_two_zone() の結果。"""

    history: pd.DataFrame
    scenario: TwoZoneScenario
    strategy_name: str = ""

    def zone_comfort(self, zone: str) -> float:
        return float((self.history[f"{zone}_PMV"].abs() <= 0.5).mean())

    @property
    def energy_kwh(self) -> float:
        dt_h = self.scenario.dt_min / 60.0
        return float((self.history["A_電力 [kW]"] + self.history["B_電力 [kW]"]).sum() * dt_h)

    def summary(self) -> pd.DataFrame:
        h = self.history
        return pd.DataFrame([
            {"指標": "総消費電力量", "値": round(self.energy_kwh, 2), "単位": "kWh"},
            {"指標": "A 平均室温", "値": round(h["A_室温 [°C]"].mean(), 1), "単位": "°C"},
            {"指標": "B 平均室温", "値": round(h["B_室温 [°C]"].mean(), 1), "単位": "°C"},
            {"指標": "ゾーン間 温度差(平均|A−B|)",
             "値": round((h["A_室温 [°C]"] - h["B_室温 [°C]"]).abs().mean(), 2), "単位": "K"},
            {"指標": "A 平均RH", "値": round(h["A_RH [%]"].mean(), 1), "単位": "%"},
            {"指標": "B 平均RH", "値": round(h["B_RH [%]"].mean(), 1), "単位": "%"},
            {"指標": "A 快適時間率", "値": round(self.zone_comfort("A") * 100, 1), "単位": "%"},
            {"指標": "B 快適時間率", "値": round(self.zone_comfort("B") * 100, 1), "単位": "%"},
        ])


def _aggregate_zone(room, units, setting, t_out, cap_fac):
    """1ゾーンの全室内機の処理を合算する。

    ``cool_power``/``heat_power`` は VRF熱回収(拡張I)用の電力内訳
    (暖房している機器の電力=回収で肩代わりできる分)。
    """
    setting = setting or {}
    agg = {"cool": 0.0, "lat": 0.0, "dehum": 0.0, "heat": 0.0, "humid": 0.0,
           "power": 0.0, "cool_power": 0.0, "heat_power": 0.0}
    for unit in units:
        r = _apply_unit(room, unit, setting.get(unit.name), t_out, cap_fac)
        agg["cool"] += r["sensible_kw"]
        agg["lat"] += r["latent_kw"]
        agg["dehum"] += r["moisture_kg_s"]
        agg["heat"] += r["heat_kw"]
        agg["humid"] += r["humidify_kg_s"]
        agg["power"] += r["power_kw"]
        # 暖房している機器の電力(熱回収で肩代わりし得る)/ それ以外(冷房等)
        if r["heat_kw"] > 0:
            agg["heat_power"] += r["power_kw"]
        else:
            agg["cool_power"] += r["power_kw"]
    return agg


def simulate_two_zone(scn2: TwoZoneScenario, strategy,
                      strategy_name: str = "") -> TwoZoneResult:
    """2ゾーンの結合系をシミュレーションする。

    Parameters
    ----------
    scn2 : TwoZoneScenario
    strategy : callable
        ``strategy(states: dict, zones: dict) -> dict`` の関数。
        states = {"A": stateA, "B": stateB}、zones = {"A": unitsA, "B": unitsB}。
        返り値は {"A": {機器名: 設定, "_air_velocity":..,"_ventilation_ratio":..},
        "B": {...}}。設定 dict のキーは単ゾーン版と同じ(t_adp/heat_kw/…)。

    Returns
    -------
    TwoZoneResult
    """
    n = int(scn2.duration_h * 60 / scn2.dt_min)
    dt_s = scn2.dt_min * 60.0
    za, zb = scn2.zone_a, scn2.zone_b
    tout = _series(za.t_out, n)
    wout = _series(za.w_out_g, n) / 1000.0

    def zser(z):
        return {"qint": _series(z.q_internal_sensible_kw, n),
                "gmoist": _series(z.moisture_gen_kg_h, n) / 3600.0,
                "qsolar": _series(z.q_solar_kw, n),
                "cap": _series(z.capacity_factor, n)}
    pa, pb = zser(za), zser(zb)
    m_air_a = 1.2 * za.floor_area * za.ceiling_height
    m_air_b = 1.2 * zb.floor_area * zb.ceiling_height
    m_vent_a = za.ventilation_m3h * 1.2 / 3600.0
    m_vent_b = zb.ventilation_m3h * 1.2 / 3600.0
    m_mix = scn2.inter_mix_m3h * 1.2 / 3600.0
    k_ab = scn2.inter_ua_kw_k

    ra0 = MoistAirState.from_rh(za.t_init, za.rh_init)
    rb0 = MoistAirState.from_rh(zb.t_init, zb.rh_init)
    ta, wa, tb, wb = ra0.tdb, ra0.w, rb0.tdb, rb0.w
    vel_a, vel_b = za.air_velocity, zb.air_velocity

    rows = []
    for i in range(n):
        room_a = MoistAirState.from_w(ta, wa)
        room_b = MoistAirState.from_w(tb, wb)
        comf_a = pmv_ppd(tdb=ta, rh=room_a.rh, vel=vel_a, met=za.met, clo=za.clo)
        comf_b = pmv_ppd(tdb=tb, rh=room_b.rh, vel=vel_b, met=zb.met, clo=zb.clo)
        hour = i * scn2.dt_min / 60.0
        states = {
            "A": {"t_room": ta, "rh_room": room_a.rh, "w_room_g": room_a.w_g,
                  "pmv": comf_a["PMV"], "t_out": tout[i], "hour": hour, "step": i},
            "B": {"t_room": tb, "rh_room": room_b.rh, "w_room_g": room_b.w_g,
                  "pmv": comf_b["PMV"], "t_out": tout[i], "hour": hour, "step": i},
        }
        setts = strategy(states, {"A": za.units, "B": zb.units}) or {}
        sa, sb = setts.get("A", {}), setts.get("B", {})

        vel_a = float(sa.get("_air_velocity", za.air_velocity))
        vel_b = float(sb.get("_air_velocity", zb.air_velocity))
        comf_a = pmv_ppd(tdb=ta, rh=room_a.rh, vel=vel_a, met=za.met, clo=za.clo)
        comf_b = pmv_ppd(tdb=tb, rh=room_b.rh, vel=vel_b, met=zb.met, clo=zb.clo)

        agg_a = _aggregate_zone(room_a, za.units, sa, tout[i], pa["cap"][i])
        agg_b = _aggregate_zone(room_b, zb.units, sb, tout[i], pb["cap"][i])

        # --- VRF熱回収(拡張I): 冷房ゾーンの排熱を暖房ゾーンへ融通 ---
        # 同時に冷房と暖房があるとき、暖房のうち回収で賄える分の電力が浮く
        # (冷房側の凝縮熱を暖房に使う=その暖房の圧縮機動力が不要になる)。
        recovered = 0.0
        if scn2.vrf_heat_recovery:
            q_cool = agg_a["cool"] + agg_a["lat"] + agg_b["cool"] + agg_b["lat"]
            q_heat = agg_a["heat"] + agg_b["heat"]
            recovered = min(q_cool, q_heat)
            if q_heat > 1e-9:
                frac = recovered / q_heat          # 暖房需要のうち回収で賄える割合
                agg_a["power"] -= agg_a["heat_power"] * frac
                agg_b["power"] -= agg_b["heat_power"] * frac

        def econo(setting, m_vent, t):
            ratio = float(setting.get("_ventilation_ratio", 1.0))
            extra = (ratio - 1.0) * m_vent
            return extra * CP_DA * (t - tout[i]), m_vent * ratio
        q_eco_a, mv_a = econo(sa, m_vent_a, ta)
        q_eco_b, mv_b = econo(sb, m_vent_b, tb)

        # 顕熱は陽的オイラー(旧値で微分を評価してから同時更新)。温度の結合は
        # dt が時定数に対して十分小さく安定。
        net_a = pa["qint"][i] + pa["qsolar"][i] + agg_a["heat"] - agg_a["cool"] - q_eco_a
        net_b = pb["qint"][i] + pb["qsolar"][i] + agg_b["heat"] - agg_b["cool"] - q_eco_b
        dTa = dt_s / za.c_kj_k * (net_a + za.ua_kw_k * (tout[i] - ta) + k_ab * (tb - ta))
        dTb = dt_s / zb.c_kj_k * (net_b + zb.ua_kw_k * (tout[i] - tb) + k_ab * (ta - tb))
        # 水分は単ゾーン版と同じく解析解で更新して無条件安定にする(陽的オイラーは
        # dt=15分等で振動発散した)。換気(mv)とゾーン間空気交換(m_mix)を減衰係数側
        # に入れ、隣室湿度・発生・除湿・加湿は定数ソースとみなす。m_mix を対角(減衰)
        # に含むため隣室湿度を陽的に扱っても対角優位で安定。
        a_a = (mv_a + m_mix) / m_air_a
        src_a = (pa["gmoist"][i] + mv_a * wout[i] + m_mix * wb
                 - agg_a["dehum"] + agg_a["humid"]) / m_air_a
        a_b = (mv_b + m_mix) / m_air_b
        src_b = (pb["gmoist"][i] + mv_b * wout[i] + m_mix * wa
                 - agg_b["dehum"] + agg_b["humid"]) / m_air_b
        if a_a > 1e-12:
            wa_eq = src_a / a_a
            wa_new = wa_eq + (wa - wa_eq) * np.exp(-a_a * dt_s)
        else:
            wa_new = wa + src_a * dt_s
        if a_b > 1e-12:
            wb_eq = src_b / a_b
            wb_new = wb_eq + (wb - wb_eq) * np.exp(-a_b * dt_s)
        else:
            wb_new = wb + src_b * dt_s
        ta, tb = ta + dTa, tb + dTb
        wa, wb = max(wa_new, 1e-4), max(wb_new, 1e-4)

        row = {
            "時刻 [h]": round((i + 1) * scn2.dt_min / 60.0, 3),
            "A_室温 [°C]": round(ta, 3), "B_室温 [°C]": round(tb, 3),
            "A_RH [%]": round(MoistAirState.from_w(ta, wa).rh, 1),
            "B_RH [%]": round(MoistAirState.from_w(tb, wb).rh, 1),
            "A_PMV": round(comf_a["PMV"], 3), "B_PMV": round(comf_b["PMV"], 3),
            "外気温 [°C]": round(tout[i], 1),
            "A_電力 [kW]": round(agg_a["power"], 3), "B_電力 [kW]": round(agg_b["power"], 3),
        }
        if scn2.vrf_heat_recovery:
            row["熱回収 [kW]"] = round(recovered, 3)
        rows.append(row)
    return TwoZoneResult(history=pd.DataFrame(rows), scenario=scn2,
                         strategy_name=strategy_name)


# ---------------------------------------------------------------------------
# 拡張P: 鉛直1次元成層モデル(上下温度分布)
# ===========================================================================
# 室を高さ方向に K 層へ分割し、各層温度を層間混合・鉛直移流(給気の上昇)・
# 外皮貫流・内部発熱で結合する nodal ODE(陽的オイラー)で解く。置換換気の
# 「下涼・上暖」、混合換気の均一化を近似する。真の3次元気流は CFD(範囲外)。
# ---------------------------------------------------------------------------
@dataclass
class StratifiedScenario:
    """鉛直成層のシナリオ(拡張P)。室を n_layers 層に分ける。

    Attributes
    ----------
    n_layers : int
        鉛直の層数(下=0、上=n_layers−1)。
    floor_area, height : float
        床面積 [m²]・室高 [m]。
    t_out, w_out_g : float
        外気温 [°C]・外気絶対湿度 [g/kg]。
    supply_m3h : float
        給気量 [m³/h]。
    supply_temp : float
        給気温度 [°C](空調で調整済み)。
    supply_layer : int
        給気を入れる層(0=床付近=置換換気、None/-1=全層に均等=混合換気)。
    mixing_cond_w_k : float
        層間の混合コンダクタンス [W/K](小=成層、大=均一)。
    q_internal_w : float
        内部発熱の合計 [W]。
    plume_layer : int
        発熱を主に置く層(人体・機器のプルームで上層へ届く。既定=上半分)。
    ua_kw_k : float
        外皮の熱損失係数 [kW/K](全層に均等配分)。
    t_init : float
        初期室温 [°C]。
    """

    n_layers: int = 6
    floor_area: float = 50.0
    height: float = 3.0
    t_out: float = 30.0
    w_out_g: float = 12.0
    supply_m3h: float = 600.0
    supply_temp: float = 18.0
    supply_layer: int | None = 0
    mixing_cond_w_k: float = 30.0
    q_internal_w: float = 1500.0
    plume_layer: int | None = None
    ua_kw_k: float = 0.30
    t_init: float = 26.0
    duration_h: float = 4.0
    dt_min: float = 1.0


@dataclass
class StratifiedResult(ResultBase):
    """simulate_stratified() の結果。history は各層温度の時系列。"""

    history: pd.DataFrame       # 列: 時刻 [h], 層0_温度…層K_温度, 床[°C], 天井[°C]
    heights: np.ndarray         # 各層の中心高さ [m]
    scenario: StratifiedScenario

    def summary(self) -> pd.DataFrame:
        """定常付近(末尾時刻)の成層指標を「項目/値/単位」形式で返す。"""
        last = self.history.iloc[-1]
        return pd.DataFrame([
            {"項目": "層数", "値": self.scenario.n_layers, "単位": "層"},
            {"項目": "床温度(末尾)", "値": round(float(last["床 [°C]"]), 2), "単位": "°C"},
            {"項目": "天井温度(末尾)", "値": round(float(last["天井 [°C]"]), 2), "単位": "°C"},
            {"項目": "上下温度差(天井−床)", "値": round(self.gradient_k, 2), "単位": "K"},
            {"項目": "頭−足温度差(1.1m−0.1m)", "値": round(self.head_foot_dt(), 2), "単位": "K"},
        ])

    @property
    def gradient_k(self) -> float:
        """定常付近(末尾)の上下温度差 [K](天井−床)。"""
        last = self.history.iloc[-1]
        return float(last["天井 [°C]"] - last["床 [°C]"])

    def head_foot_dt(self, head_m: float = 1.1, foot_m: float = 0.1) -> float:
        """頭(1.1m)−足(0.1m)の温度差 [K](ISO 7730 の上下温度差 PD 用)。"""
        last = self.history.iloc[-1]
        cols = [c for c in self.history.columns if c.startswith("層")]
        temps = np.array([last[c] for c in cols])
        t_head = float(np.interp(head_m, self.heights, temps))
        t_foot = float(np.interp(foot_m, self.heights, temps))
        return t_head - t_foot

    def profile(self) -> pd.DataFrame:
        """末尾時刻の鉛直温度プロファイル(高さ×温度)。"""
        last = self.history.iloc[-1]
        cols = [c for c in self.history.columns if c.startswith("層")]
        return pd.DataFrame({"高さ [m]": self.heights,
                             "温度 [°C]": [round(last[c], 2) for c in cols]})


def simulate_stratified(scn: StratifiedScenario) -> StratifiedResult:
    """鉛直1次元成層モデルを解く(拡張P)。各層の nodal ODE を陽的オイラーで更新。"""
    k = scn.n_layers
    n = int(scn.duration_h * 60 / scn.dt_min)
    dt_s = scn.dt_min * 60.0
    dz = scn.height / k
    heights = (np.arange(k) + 0.5) * dz               # 各層の中心高さ [m]
    # 各層の空気熱容量 [J/K]
    c_layer = 1.2 * scn.floor_area * dz * 1006.0
    ua_layer = scn.ua_kw_k * 1000.0 / k               # 外皮損失 [W/K]/層
    m_s = scn.supply_m3h * 1.2 / 3600.0               # 給気の質量流量 [kg/s]
    cp = 1006.0
    # 内部発熱の配置(プルームで主に上半分へ)
    q_layer = np.zeros(k)
    if scn.plume_layer is not None:
        q_layer[int(np.clip(scn.plume_layer, 0, k - 1))] = scn.q_internal_w
    else:
        upper = np.arange(k // 2, k)                  # 上半分に均等
        q_layer[upper] = scn.q_internal_w / len(upper)
    mixed = scn.supply_layer is None or scn.supply_layer < 0

    # 陽的オイラーの安定化: 最大コンダクタンスからサブステップ数を決める
    # (強混合でも発散しないよう dt を内部で分割)。
    max_coupling = ua_layer + 2.0 * scn.mixing_cond_w_k + m_s * cp
    stable_dt = 0.5 * c_layer / max(max_coupling, 1e-9)
    n_sub = max(1, int(np.ceil(dt_s / stable_dt)))
    sub_dt = dt_s / n_sub

    def step(t):
        dT = q_layer + ua_layer * (scn.t_out - t)
        dT[1:] += scn.mixing_cond_w_k * (t[:-1] - t[1:])       # 下隣との混合
        dT[:-1] += scn.mixing_cond_w_k * (t[1:] - t[:-1])      # 上隣との混合
        if mixed:
            dT += (m_s / k) * cp * (scn.supply_temp - t)
        else:
            s = int(np.clip(scn.supply_layer, 0, k - 1))
            t_in = scn.supply_temp
            for j in range(s, k):                             # 給気が下から上へ上昇
                dT[j] += m_s * cp * (t_in - t[j])
                t_in = t[j]
        return t + dT * sub_dt / c_layer

    t = np.full(k, scn.t_init, float)
    rows = []
    for i in range(n):
        for _ in range(n_sub):
            t = step(t)
        row = {"時刻 [h]": round((i + 1) * scn.dt_min / 60.0, 3)}
        for j in range(k):
            row[f"層{j}_温度 [°C]"] = round(float(t[j]), 3)
        row["床 [°C]"] = round(float(t[0]), 3)
        row["天井 [°C]"] = round(float(t[-1]), 3)
        rows.append(row)
    return StratifiedResult(history=pd.DataFrame(rows), heights=heights, scenario=scn)


def displacement_scenario(**kwargs) -> StratifiedScenario:
    """置換換気(床から冷たい給気→下涼・上暖の成層)。"""
    base = dict(supply_layer=0, mixing_cond_w_k=15.0)
    base.update(kwargs)
    return StratifiedScenario(**base)


def mixing_scenario(**kwargs) -> StratifiedScenario:
    """混合換気(給気を全層へ・強混合→ほぼ均一)。"""
    base = dict(supply_layer=None, mixing_cond_w_k=400.0, plume_layer=None)
    base.update(kwargs)
    return StratifiedScenario(**base)
