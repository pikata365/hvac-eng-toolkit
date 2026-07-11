"""zonesim のテスト(制御戦略サンドボックス)。"""

import os

import pytest

from hvactools import zonesim as zs


def test_simulate_runs_and_records():
    scn = zs.summer_office_scenario(duration_h=6)
    res = zs.simulate(scn, zs.strat_uniform_26, "基準")
    n = int(scn.duration_h * 60 / scn.dt_min)
    assert len(res.history) == n
    assert res.energy_kwh > 0
    # 冷房しているので室温は初期値より下がる
    assert res.history["室温 [°C]"].iloc[-1] < scn.t_init


def test_off_strategy_no_power():
    scn = zs.summer_office_scenario(duration_h=3)
    res = zs.simulate(scn, lambda s, u: {x.name: {"off": True} for x in u}, "停止")
    assert res.energy_kwh == 0
    # 空調停止なら室温は下がらない(むしろ負荷で上がる方向)
    assert res.history["室温 [°C]"].iloc[-1] >= scn.t_init - 0.5


def test_off_converges_to_analytic_steady_state():
    """空調オフ・外気一定・内部発熱一定なら、室温は解析定常解
    t_out + Q/UA に収束する(熱収支 UA·(t−t_out) = Q の定常点)。

    十分長い時間(時定数 τ=C/UA の十数倍)まわして誤差 < 0.2 K を確認する。
    ここでは C=2000 kJ/K, UA=0.4 kW/K → τ≈1.4 h。24h 運転で十分収束する。
    Q=0.8 kW, UA=0.4 kW/K, t_out=30°C → 定常室温 = 30 + 0.8/0.4 = 32.0°C。
    """
    u = zs.IndoorUnit(name="A", rated_capacity_kw=8.0)
    scn = zs.Scenario(units=[u], t_out=30.0, w_out_g=10.0, ua_kw_k=0.4,
                      c_kj_k=2000.0, q_internal_sensible_kw=0.8,
                      moisture_gen_kg_h=0.0, q_solar_kw=0.0,
                      t_init=26.0, rh_init=50.0, duration_h=24.0, dt_min=10.0)
    res = zs.simulate(scn, lambda s, us: {x.name: {"off": True} for x in us})
    t_final = res.history["室温 [°C]"].iloc[-1]
    t_analytic = 30.0 + 0.8 / 0.4                 # = 32.0°C
    assert abs(t_final - t_analytic) < 0.2
    assert res.energy_kwh == 0                    # オフなので電力ゼロ


def test_lower_adp_dehumidifies_more():
    """深い除湿(低ADP)の方が最終の絶対湿度が低い。"""
    scn = zs.summer_office_scenario(duration_h=8)
    dry = zs.simulate(scn, lambda s, u: {x.name: {"t_adp": 8} for x in u})
    shallow = zs.simulate(scn, lambda s, u: {x.name: {"t_adp": 14} for x in u})
    assert dry.history["絶対湿度 [g/kg]"].iloc[-1] < shallow.history["絶対湿度 [g/kg]"].iloc[-1]


def test_higher_adp_higher_cop():
    """高ADP(高蒸発温度)の方がCOPが高い(物理の要)。"""
    u = zs.IndoorUnit("A")
    assert u.cop(14, 33) > u.cop(8, 33)


def test_airflow_improves_comfort():
    """同じ温湿度でも気流を上げると PMV が下がり快適時間率が上がる。"""
    scn = zs.summer_office_scenario(duration_h=8)
    base = zs.simulate(scn, zs.strat_setpoint_28)
    fan = zs.simulate(scn, zs.strat_28_airflow)
    # このシナリオでは基準(気流なし)は快適時間率0、気流ありは正になり
    # 実際に差が出る。同値パスを許さず厳密不等号で気流の効果を確認する。
    assert fan.comfort_fraction > base.comfort_fraction


def test_role_split_controls_humidity():
    """役割分担(A除湿)は湿度過多時間率を無冷房緩和より下げる。"""
    scn = zs.summer_office_scenario(duration_h=8)
    split = zs.simulate(scn, zs.strat_role_split)
    relaxed = zs.simulate(scn, zs.strat_setpoint_28)
    # このシナリオでは役割分担(A除湿)は湿度過多率0、設定緩和は正になり
    # 実際に差が出る。同値パスを許さず厳密不等号で除湿役割の効果を確認する。
    assert split.humid_fraction < relaxed.humid_fraction


def test_evaluate_strategies_table():
    scn = zs.summer_office_scenario(duration_h=6)
    df = zs.evaluate_strategies(scn, zs.library())
    assert len(df) == len(zs.library())
    for col in ("電力量 [kWh]", "快適時間率 [%]", "湿度過多率(RH>60%)[%]"):
        assert col in df.columns


def test_plots(out_dir):
    scn = zs.summer_office_scenario(duration_h=8)
    res = zs.simulate(scn, zs.strat_role_split_airflow, "役割分担+気流")
    zs.plot_timeseries(res).write_html(os.path.join(out_dir, "zonesim_timeseries.html"))
    df = zs.evaluate_strategies(scn, zs.library())
    zs.plot_pareto(df).write_html(os.path.join(out_dir, "zonesim_pareto.html"))
    results = {name: zs.simulate(scn, fn, name)
               for name, fn in list(zs.library().items())[:3]}
    zs.plot_psychro_trajectory(results).write_html(
        os.path.join(out_dir, "zonesim_psychro.html"))


# ---------------------------------------------------------------------------
# シナリオ・ライブラリ(内蔵シナリオ群)
# ---------------------------------------------------------------------------
def test_all_scenarios_build_and_run():
    """内蔵シナリオ(現在10種)がすべて生成でき、シミュレーションが通る。"""
    scenarios = zs.all_scenarios()
    # 登録漏れ検出のため下限を課す。カタログ追加で壊れないよう固定値==でなく
    # 下限(>=10)で守る(コメントの「7」は旧版の記載ミスを実態10に訂正)。
    assert len(scenarios) >= 10
    for name, factory in scenarios.items():
        scn = factory()
        res = zs.simulate(scn, zs.strat_uniform_26, name)
        n = int(scn.duration_h * 60 / scn.dt_min)
        assert len(res.history) == n
        assert res.energy_kwh >= 0


def test_time_varying_internal_gains():
    """会議室シナリオは内部発熱を時系列(配列)で与えられる。"""
    import numpy as np
    scn = zs.meeting_room_scenario()
    # 内部発熱・発生水分が配列(在室スケジュール)になっている
    assert np.asarray(scn.q_internal_sensible_kw).ndim == 1
    assert np.asarray(scn.moisture_gen_kg_h).ndim == 1
    # 在室(発熱大)の区間と空室で発熱が異なる
    q = np.asarray(scn.q_internal_sensible_kw)
    assert q.max() > q.min()
    res = zs.simulate(scn, zs.strat_pmv_neutral)
    assert len(res.history) == len(q)


def test_server_room_role_split_starves_sensible():
    """高顕熱・低潜熱のサーバー室では、役割分担(1台を除湿固定)は顕熱処理が
    手薄になり、全機運用より室温を保てない(仮説の確認)。"""
    scn = zs.server_room_scenario()
    uniform = zs.simulate(scn, zs.strat_uniform_26)
    role = zs.simulate(scn, zs.strat_role_split)
    assert role.history["室温 [°C]"].mean() > uniform.history["室温 [°C]"].mean() + 2


def test_kitchen_role_split_controls_humidity():
    """高潜熱の厨房では、役割分担(A除湿専任)が設定緩和より湿度過多率を下げる。"""
    scn = zs.kitchen_scenario()
    role = zs.simulate(scn, zs.strat_role_split)
    relaxed = zs.simulate(scn, zs.strat_setpoint_28)
    assert role.humid_fraction < relaxed.humid_fraction


def test_precool_full_power_cools_fastest():
    """プレクールでは全力運転(全機一律)が役割分担より速く冷える
    (最終室温が低い)。"""
    scn = zs.precool_startup_scenario()
    uniform = zs.simulate(scn, zs.strat_uniform_26)
    role = zs.simulate(scn, zs.strat_role_split)
    assert uniform.history["室温 [°C]"].iloc[-1] < role.history["室温 [°C]"].iloc[-1]


def test_heatwave_undersized_cannot_hold_setpoint():
    """能力不足の猛暑日は、26℃狙いでも設定に到達できない(室温が高止まり)。"""
    scn = zs.heatwave_undersized_scenario()
    res = zs.simulate(scn, zs.strat_uniform_26)
    assert res.history["室温 [°C]"].mean() > 30


# ---------------------------------------------------------------------------
# 実測(BEMS)データからのシナリオ生成(雛形)
# ---------------------------------------------------------------------------
def test_synthetic_bems_log_shape():
    df = zs.synthetic_bems_log()
    for c in ("外気温[℃]", "外気湿度[%]", "室温[℃]", "室内湿度[%]",
              "空調顕熱[kW]", "空調除湿量[kg/h]"):
        assert c in df.columns
    assert "truth" in df.attrs


def _recover():
    df = zs.synthetic_bems_log()
    truth = df.attrs["truth"]
    units = [zs.IndoorUnit("A", airflow_m3h=1600, rated_capacity_kw=8.0),
             zs.IndoorUnit("B", airflow_m3h=1600, rated_capacity_kw=8.0)]
    scn, info = zs.scenario_from_bems(
        df, units=units, ua_kw_k=truth["ua_kw_k"], c_kj_k=truth["c_kj_k"],
        floor_area=truth["floor_area"], ceiling_height=truth["ceiling_height"],
        ventilation_m3h=truth["ventilation_m3h"], dt_min=truth["dt_min"])
    return df, truth, scn, info


def test_internal_gain_recovery():
    """内部発熱(顕熱)を室温+空調顕熱処理のログから逆算で復元できる。"""
    import numpy as np
    _, truth, _, info = _recover()
    q_rec = info["推定 内部発熱 [kW]"]
    q_true = truth["q_internal_sensible_kw"]
    # 先頭は前サンプルが無く warm-up のため [1:] で評価
    assert np.abs(q_rec[1:] - q_true[1:]).max() < 0.2


def test_moisture_gen_recovery():
    """内部発生水分(潜熱)を室内湿度+除湿量のログから逆算で復元できる。"""
    import numpy as np
    _, truth, _, info = _recover()
    g_rec = info["推定 発生水分 [kg/h]"]
    g_true = truth["moisture_gen_kg_h"]
    assert np.abs(g_rec[1:] - g_true[1:]).max() < 0.3


def test_scenario_reconstruction():
    """起こしたシナリオを再運転すると、実測室温をよく再現する(検算)。"""
    import numpy as np
    df, _, scn, _ = _recover()
    res = zs.simulate(scn, zs.strat_uniform_26)
    err = np.abs(res.history["室温 [°C]"].to_numpy() - df["室温[℃]"].to_numpy())
    assert err.mean() < 0.1


def test_estimate_time_constant_clean_decay():
    """クリーンな一次遅れ減衰から時定数を数%以内で復元する(逐次差分法)。"""
    import numpy as np
    tau_true = 10800.0
    dt_min = 5.0
    n = int(4 * 60 / dt_min)
    t = np.arange(n) * dt_min * 60.0
    T = 42 + (26 - 42) * np.exp(-t / tau_true)
    tau_est = zs.estimate_time_constant(T, dt_min)
    assert abs(tau_est - tau_true) / tau_true < 0.05


def test_cooldown_calibration():
    """外気一定の自由応答から熱容量 C を較正できる(誤差15%以内)。"""
    scn = zs.precool_startup_scenario(dt_min=5.0, duration_h=8.0)
    n = int(scn.duration_h * 60 / scn.dt_min)

    def strat(state, u):
        return {x.name: ({"t_adp": 10} if state["hour"] < 2 else {"off": True})
                for x in u}
    df = zs.synthetic_bems_log(scenario=scn, strategy=strat)
    units = [zs.IndoorUnit("A"), zs.IndoorUnit("B")]
    _, info = zs.scenario_from_bems(
        df, units=units, ua_kw_k=scn.ua_kw_k, floor_area=scn.floor_area,
        ceiling_height=scn.ceiling_height, ventilation_m3h=scn.ventilation_m3h,
        dt_min=scn.dt_min, cooldown_window=(int(n * 0.3), n))
    assert abs(info["使用した C [kJ/K]"] - scn.c_kj_k) / scn.c_kj_k < 0.15


# ---------------------------------------------------------------------------
# 拡張: 暖房・加湿・外気冷房・料金・能力劣化・湿度厳格・マルチゾーン
# ---------------------------------------------------------------------------
def test_backward_compatible_cooling():
    """冷房のみの既存シナリオでは、加熱・加湿の列がゼロ(後方互換)。"""
    scn = zs.summer_office_scenario(duration_h=4)
    res = zs.simulate(scn, zs.strat_uniform_26)
    assert res.history["加熱 [kW]"].sum() == 0
    assert res.history["加湿量 [kg/h]"].sum() == 0
    assert (res.history["換気率"] == 1.0).all()


def test_heating_pump_cop_drops_when_cold():
    """暖房COPは外気が低いほど下がる(ヒートポンプの物理)。"""
    u = zs.IndoorUnit("A")
    assert u.cop_heating(10) > u.cop_heating(-5)


def test_winter_heating_warms_and_humidifies():
    """冬期シナリオで暖房により室温が上がり、加湿が働く。"""
    scn = zs.winter_office_scenario(duration_h=8)
    res = zs.simulate(scn, zs.strat_winter_heat)
    assert res.history["室温 [°C]"].iloc[-1] > scn.t_init + 3
    assert res.history["加熱 [kW]"].sum() > 0
    assert res.history["加湿量 [kg/h]"].sum() > 0


def test_economizer_saves_energy_in_midseason():
    """中間期の涼しい外気では、外気冷房が機械冷房より省エネ。"""
    scn = zs.midseason_economizer_scenario(duration_h=8)
    eco = zs.simulate(scn, zs.strat_economizer)
    mech = zs.simulate(scn, zs.strat_uniform_26)
    assert eco.energy_kwh < mech.energy_kwh
    assert eco.history["換気率"].mean() > 1.0


def test_museum_rh_band_compliance():
    """美術館シナリオで RHバンド(45-55%)の遵守率が高い。"""
    scn = zs.museum_scenario()
    res = zs.simulate(scn, zs.strat_museum_rh_band)
    assert res.rh_band_fraction() > 0.7


def test_time_of_use_cost():
    """時間帯別料金では cost_jpy が各ステップ料金の積算になる。"""
    scn = zs.tou_pricing_scenario()
    ls = zs.simulate(scn, zs.strat_load_shift)
    base = zs.simulate(scn, zs.strat_uniform_26)
    # cost_jpy は energy×一定単価では計算できない(時系列料金)
    assert ls.cost_jpy != ls.energy_kwh * 25.0
    # ロードシフトは基準より電気代を下げる
    assert ls.cost_jpy < base.cost_jpy


def test_capacity_derate_reduces_cooling():
    """能力係数の低下で、同一戦略でも室温を保てなくなる。"""
    scn_ok = zs.summer_office_scenario(duration_h=10)
    scn_fault = zs.fault_degradation_scenario(duration_h=10)
    ok = zs.simulate(scn_ok, zs.strat_uniform_26)
    fault = zs.simulate(scn_fault, zs.strat_uniform_26)
    assert fault.history["室温 [°C]"].iloc[-1] > ok.history["室温 [°C]"].iloc[-1]


def test_two_zone_spatial_gradient():
    """2ゾーンで、高負荷ゾーンA(西面日射)が低負荷ゾーンBより暑くなる。"""
    scn2 = zs.two_zone_scenario(duration_h=10)
    res = zs.simulate_two_zone(scn2, zs.strat_two_zone_independent)
    assert res.history["A_室温 [°C]"].mean() > res.history["B_室温 [°C]"].mean()
    # ゾーン間に有意な温度差(ムラ)が生じる
    diff = (res.history["A_室温 [°C]"] - res.history["B_室温 [°C]"]).abs().mean()
    assert diff > 0.3


def test_extension_plots(out_dir):
    scn2 = zs.two_zone_scenario(duration_h=8)
    res = zs.simulate_two_zone(scn2, zs.strat_two_zone_independent, "独立制御")
    zs.plot_two_zone(res).write_html(os.path.join(out_dir, "zonesim_two_zone.html"))


# ---------------------------------------------------------------------------
# カタログと追加シナリオ・戦略(制御適用範囲の整理)
# ---------------------------------------------------------------------------
def test_catalogs_populated_and_tagged():
    sc = zs.scenario_catalog()
    st = zs.strategy_catalog()
    assert len(sc) == 50 and len(st) == 27
    # 種別は 新機能/派生/基本 のいずれか
    assert set(sc["種別"]).issubset({"新機能", "派生", "基本"})
    assert set(st["種別"]).issubset({"新機能", "派生", "基本"})
    # 新機能・派生の両方が存在する(適用範囲の整理になっている)
    assert {"新機能", "派生"}.issubset(set(sc["種別"]))


def test_get_scenario_and_strategy():
    f = zs.get_scenario("冬期オフィス")
    s = zs.get_strategy("冬期暖房+加湿")
    res = zs.simulate(f(duration_h=4), s)
    assert len(res.history) > 0
    import pytest
    with pytest.raises(KeyError):
        zs.get_scenario("存在しない")


def test_all_catalog_scenarios_run():
    """カタログの全シナリオが生成・実行できる(1ゾーン/2ゾーンを自動判別)。"""
    for name, factory, _c, _k, model, _e in zs._SCENARIO_CATALOG:
        scn = factory()
        if model == "2ゾーン":
            res = zs.simulate_two_zone(scn, zs.strat_two_zone_independent)
        else:
            res = zs.simulate(scn, zs.strat_uniform_26)
        assert len(res.history) > 0


def test_demand_response_sheds_during_event():
    """デマンドレスポンスでイベント時間帯の電力が基準より大きく下がる。"""
    import numpy as np
    dr = zs.demand_response_scenario()
    n = int(dr.duration_h * 60 / dr.dt_min)
    hours = np.arange(n) * dr.dt_min / 60.0 + 8.0
    ev = (hours >= 13) & (hours < 16)
    limited = zs.simulate(dr, zs.strat_demand_limit).history["総電力 [kW]"].to_numpy()
    base = zs.simulate(dr, zs.strat_uniform_26).history["総電力 [kW]"].to_numpy()
    # DR の要点はイベント時間帯の電力量を大きく削ること(ピークは末端で一瞬戻り得る)
    assert limited[ev].sum() < base[ev].sum() * 0.5


def test_auto_changeover_heats_and_cools():
    """スイングデーで自動切替は暖房と冷房の両方を使う。"""
    res = zs.simulate(zs.swing_day_scenario(), zs.strat_auto_changeover)
    assert res.history["加熱 [kW]"].sum() > 0
    assert res.history["顕熱処理 [kW]"].sum() > 0


def test_adaptive_comfort_runs_warmer_and_saves():
    """適応快適は外気追従で高め設定になり、基準26℃より省エネ。"""
    scn = zs.summer_office_scenario()
    adapt = zs.simulate(scn, zs.strat_adaptive_comfort)
    base = zs.simulate(scn, zs.strat_uniform_26)
    assert adapt.history["室温 [°C]"].mean() > base.history["室温 [°C]"].mean()
    assert adapt.energy_kwh < base.energy_kwh


def test_night_purge_activates_on_cool_night():
    """ナイトパージは夜間の外気導入(換気率>1)を使う。"""
    res = zs.simulate(zs.night_setback_scenario(), zs.strat_night_purge)
    assert res.history["換気率"].max() > 1.0


def test_predictive_uses_forecast():
    """予測制御は先読みで日射スパイク前に予冷し、快適性を確保する。"""
    scn = zs.perimeter_solar_scenario()
    pred = zs.simulate(scn, zs.strat_predictive)
    assert pred.comfort_fraction > 0.5


# ---------------------------------------------------------------------------
# 用途×季節の空白を埋める派生シナリオ(§3のレシピ)
# ---------------------------------------------------------------------------
def test_bedroom_comfort_uses_sleep_params():
    """寝室は met/clo が就寝用(0.8 / 1.2)で評価される。"""
    scn = zs.bedroom_scenario()
    assert scn.met == 0.8 and scn.clo == 1.2


def test_cold_storage_pulls_down_low():
    """冷蔵倉庫は低温維持戦略で開始温度より大きく冷える(低温側へ)。"""
    scn = zs.cold_storage_scenario()
    res = zs.simulate(scn, zs.strat_cold_storage)
    assert res.history["室温 [°C]"].iloc[-1] < scn.t_init - 3
    assert res.history["室温 [°C]"].iloc[-1] < 10   # 低温域に入る


def test_pool_holds_warm_and_dehumidifies():
    """プールは高室温(約29-30℃)を保ちつつ RHバンド遵守率が高い。"""
    scn = zs.pool_scenario()
    res = zs.simulate(scn, zs.strat_pool_dehumid)
    assert res.history["室温 [°C]"].mean() > 28
    assert res.rh_band_fraction() > 0.7


def test_arid_night_purge_beats_baseline():
    """乾燥地・昼夜差大では、ナイトパージが基準26℃より省エネ。"""
    scn = zs.arid_scenario()
    purge = zs.simulate(scn, zs.strat_night_purge)
    base = zs.simulate(scn, zs.strat_uniform_26)
    assert purge.energy_kwh < base.energy_kwh


def test_rainy_low_shf_humidity_dominant():
    """梅雨は温度が楽で湿度が主役(顕熱より潜熱処理が大きい)。"""
    scn = zs.rainy_office_scenario()
    res = zs.simulate(scn, zs.strat_role_split)
    assert res.history["潜熱処理 [kW]"].sum() > 0
    # 除湿でRHが初期より下がる
    assert res.history["相対湿度 [%]"].iloc[-1] < scn.rh_init


def test_winter_nonoffice_scenarios_heat():
    """非オフィス用途の冬シナリオは暖房で室温が初期より上がる(冬の着衣で評価)。"""
    for factory in (zs.winter_residential_scenario, zs.winter_school_scenario,
                    zs.winter_retail_scenario, zs.winter_theater_scenario):
        scn = factory()
        assert scn.clo == 1.0                      # 冬の着衣で快適評価
        res = zs.simulate(scn, zs.strat_auto_changeover)
        assert res.history["加熱 [kW]"].sum() > 0   # 暖房が働く
        assert res.history["室温 [°C]"].mean() > scn.t_init


def test_hotel_room_setback():
    """ホテル客室は在室不定(24h)。冷房が働き快適が確保される。"""
    res = zs.simulate(zs.hotel_room_scenario(), zs.strat_uniform_26)
    assert res.history["顕熱処理 [kW]"].sum() > 0
    assert res.comfort_fraction > 0.5


def test_hospital_ward_runs():
    """一般病室(24h・高換気・低met)が快適に運転できる。"""
    scn = zs.hospital_ward_scenario()
    assert scn.met == 0.9
    res = zs.simulate(scn, zs.strat_pmv_neutral)
    assert res.comfort_fraction > 0.5


# ---------------------------------------------------------------------------
# 拡張B: ロバスト性評価(モンテカルロ)
# ---------------------------------------------------------------------------
def test_robustness_runs_and_summarizes():
    rr = zs.robustness(zs.summer_office_scenario, zs.strat_uniform_26, n=20, seed=1)
    assert len(rr.runs) == 20
    s = rr.summary()
    assert "最悪10%平均(CVaR)" in s.columns
    assert set(s["指標"]) == {"快適時間率 [%]", "電力量 [kWh]", "湿度過多率 [%]"}


def test_robustness_deterministic_collapses():
    """摂動ゼロなら全日が同一→分布が潰れる(中央値=p10=p90)。"""
    zero = {k: 0.0 for k in zs.DEFAULT_PERTURB}
    rr = zs.robustness(zs.summer_office_scenario, zs.strat_uniform_26,
                       n=10, seed=2, perturb=zero)
    row = rr.summary().iloc[0]
    assert row["p10"] == row["p90"] == row["中央値"]


def test_robustness_reproducible():
    a = zs.robustness(zs.summer_office_scenario, zs.strat_uniform_26, n=15, seed=7)
    b = zs.robustness(zs.summer_office_scenario, zs.strat_uniform_26, n=15, seed=7)
    assert a.worst_comfort == b.worst_comfort


def test_robust_strategy_beats_fragile_on_tail():
    """外れ日に強い戦略(PMV基準)は、脆い戦略(28℃緩和)より最悪日の快適が高い。"""
    robust = zs.robustness(zs.summer_office_scenario, zs.strat_pmv_neutral, n=30, seed=3)
    fragile = zs.robustness(zs.summer_office_scenario, zs.strat_setpoint_28, n=30, seed=3)
    assert robust.worst_comfort > fragile.worst_comfort


def test_compare_robustness_table():
    strategies = {"基準26℃": zs.strat_uniform_26, "緩和28℃": zs.strat_setpoint_28}
    df = zs.compare_robustness(zs.summer_office_scenario, strategies, n=20, seed=1)
    assert len(df) == 2
    for col in ("快適 最悪10% [%]", "電力 p90 [kWh]"):
        assert col in df.columns


def test_robustness_plot(out_dir):
    rr = zs.robustness(zs.summer_office_scenario, zs.strat_uniform_26,
                       n=20, seed=1, strategy_name="基準26℃")
    zs.plot_robustness(rr).write_html(os.path.join(out_dir, "zonesim_robustness.html"))


# ---------------------------------------------------------------------------
# 拡張A: 通年運転(実気象年)
# ---------------------------------------------------------------------------
def test_seasonal_clo_scalar_backward_compat():
    """met/clo をスカラで与えた既存挙動は不変(時系列対応の後方互換)。"""
    scn = zs.summer_office_scenario(duration_h=4)
    assert scn.clo == 0.5
    res = zs.simulate(scn, zs.strat_uniform_26)
    assert len(res.history) > 0


def test_annual_run_8760_and_summary():
    """通年運転が8760時間回り、年間指標を返す。"""
    from hvactools.weather import synthetic_year
    wdf = synthetic_year()
    res = zs.office_year(wdf)
    assert len(res.history) == 8760
    assert res.annual_energy_kwh > 0
    m = res.monthly()
    assert len(m) == 12
    # 夏(8月)は冬(1月)より平均室温が高い
    aug = m[m["月"] == 8]["平均室温 [°C]"].iloc[0]
    jan = m[m["月"] == 1]["平均室温 [°C]"].iloc[0]
    assert aug > jan


def test_seasonal_clo_array():
    """seasonal_clo は夏に薄着・冬に厚着(夏 < 冬)。"""
    from hvactools.weather import synthetic_year
    clo = zs.seasonal_clo(synthetic_year())
    assert len(clo) == 8760
    assert clo.min() < clo.max()


def test_annual_heating_improves_winter_comfort():
    """冷暖(通年快適)は冷房のみより年間快適が高い(冬の暖房ぶん)。"""
    from hvactools.weather import synthetic_year
    wdf = synthetic_year()
    both = zs.office_year(wdf, zs.strat_year_round)
    cool_only = zs.office_year(wdf, zs.strat_uniform_26)
    assert both.comfort_fraction > cool_only.comfort_fraction


def test_annual_plot(out_dir):
    from hvactools.weather import synthetic_year
    res = zs.office_year(synthetic_year())
    zs.plot_annual_monthly(res).write_html(os.path.join(out_dir, "zonesim_annual.html"))


# ---------------------------------------------------------------------------
# 拡張C: 自動チューニング(最適化)
# ---------------------------------------------------------------------------
def test_parametric_strategy_runs():
    theta = {"t_cool": 27.0, "adp_min": 10.0, "gain": 2.0, "air_vel": 0.3}
    strat = zs.parametric_cooling_strategy(theta)
    res = zs.simulate(zs.summer_office_scenario(duration_h=6), strat)
    assert len(res.history) > 0


def test_tune_finds_efficient_point():
    """最適化は快適を確保しつつ、基準26℃(強冷房)より省エネな点を見つける。"""
    tr = zs.tune(zs.summer_office_scenario, budget=60, seed=1, comfort_target=65.0)
    base = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    assert tr.best_metrics["快適時間率 [%]"] >= 60
    assert tr.best_metrics["電力量 [kWh]"] < base.energy_kwh
    # best_theta は探索範囲のパラメータを持つ
    assert set(tr.best_theta) == set(zs.COOLING_PARAM_SPACE)


def test_tune_reproducible():
    a = zs.tune(zs.summer_office_scenario, budget=30, seed=5).best_metrics
    b = zs.tune(zs.summer_office_scenario, budget=30, seed=5).best_metrics
    assert a == b


def test_tune_history_and_pareto():
    tr = zs.tune(zs.summer_office_scenario, budget=40, seed=2)
    assert len(tr.history) >= 40
    pf = tr.pareto()
    assert len(pf) >= 1
    # パレート front は電力昇順で快適が単調増加
    assert list(pf["快適時間率 [%]"]) == sorted(pf["快適時間率 [%]"])


def test_tune_robust_mode():
    """robust_n>1 でロバスト評価(最悪10%)を目的にチューニングできる。"""
    tr = zs.tune(zs.summer_office_scenario, budget=20, seed=1,
                 comfort_target=45.0, robust_n=15)
    assert "快適時間率 [%]" in tr.best_metrics
    assert set(tr.best_theta) == set(zs.COOLING_PARAM_SPACE)


def test_tune_plot(out_dir):
    tr = zs.tune(zs.summer_office_scenario, budget=40, seed=1)
    zs.plot_tune(tr).write_html(os.path.join(out_dir, "zonesim_tune.html"))


# ---------------------------------------------------------------------------
# 拡張N: 感度分析(OAT / Morris / Sobol)
# ---------------------------------------------------------------------------
_SENS_PARAMS = {
    "unit.eta_sys": (0.35, 0.55),          # 圧縮機効率(電力の支配因子)
    "ua_kw_k": (0.25, 0.50),
    "q_internal_sensible_kw": (2.0, 8.0),
    "air_velocity": (0.10, 0.50),          # 気流(快適に効くが電力には無関係)
}


def test_apply_param_scenario_and_unit():
    scn = zs.summer_office_scenario()
    zs._apply_param(scn, "ua_kw_k", 0.9)
    zs._apply_param(scn, "unit.eta_sys", 0.5)
    assert scn.ua_kw_k == 0.9
    assert all(u.eta_sys == 0.5 for u in scn.units)


def test_apply_param_unknown_field():
    scn = zs.summer_office_scenario()
    with pytest.raises(AttributeError):
        zs._apply_param(scn, "no_such_field", 1.0)


def test_sensitivity_oat_energy_ranks_efficiency():
    """電力に対しては圧縮機効率が上位、気流は無関係(振れ幅≈0)。"""
    r = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS,
                       zs.strat_uniform_26, method="oat", output="energy")
    assert r.baseline is not None
    row = {d["パラメータ"]: d["振れ幅"] for d in r.table.to_dict("records")}
    # 気流は電力に効かない
    assert row["air_velocity"] < 0.1
    # 効率・内部発熱は明確に効く
    assert row["unit.eta_sys"] > 1.0
    assert row["q_internal_sensible_kw"] > 1.0
    # 効率は気流よりずっと効く
    assert row["unit.eta_sys"] > row["air_velocity"]


def test_sensitivity_oat_comfort_ranks_airflow():
    """快適に対しては気流が効き、圧縮機効率は無関係(設定温度を保つため)。"""
    r = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS,
                       zs.strat_uniform_26, method="oat", output="comfort")
    row = {d["パラメータ"]: d["振れ幅"] for d in r.table.to_dict("records")}
    assert row["unit.eta_sys"] < 0.1        # COPは室内状態を変えない
    assert row["air_velocity"] > row["unit.eta_sys"]


def test_sensitivity_morris_screening():
    r = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS,
                       zs.strat_uniform_26, method="morris", output="energy",
                       r=8, seed=0)
    assert set(r.table.columns) >= {"パラメータ", "μ*(効き)", "σ(非線形/交互作用)"}
    row = {d["パラメータ"]: d["μ*(効き)"] for d in r.table.to_dict("records")}
    assert row["air_velocity"] < 0.1              # 電力に無関係
    assert r.top in ("unit.eta_sys", "q_internal_sensible_kw")


def test_sensitivity_sobol_indices():
    r = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS,
                       zs.strat_uniform_26, method="sobol", output="energy",
                       n=32, seed=0)
    assert set(r.table.columns) >= {"パラメータ", "Si(1次)", "ST(全次)"}
    # 感度指数は[0,1](ST≥Si は漸近的性質で小サンプルでは保証しない)
    for d in r.table.to_dict("records"):
        assert 0.0 <= d["Si(1次)"] <= 1.0
        assert 0.0 <= d["ST(全次)"] <= 1.0
    # 無関係パラメータ(気流)は全次感度も小さく、効率が上位
    row = {d["パラメータ"]: d["ST(全次)"] for d in r.table.to_dict("records")}
    assert row["air_velocity"] < 0.1
    assert r.top in ("unit.eta_sys", "q_internal_sensible_kw")


def test_sensitivity_reproducible():
    a = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS, zs.strat_uniform_26,
                       method="sobol", output="energy", n=24, seed=3).table
    b = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS, zs.strat_uniform_26,
                       method="sobol", output="energy", n=24, seed=3).table
    assert a.equals(b)


def test_sensitivity_bad_method_and_output():
    with pytest.raises(ValueError):
        zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS,
                       zs.strat_uniform_26, method="nope")
    with pytest.raises(ValueError):
        zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS,
                       zs.strat_uniform_26, output="nope")


def test_sensitivity_custom_output_callable():
    r = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS, zs.strat_uniform_26,
                       method="oat", output=lambda res: res.mean_cop)
    assert len(r.table) == len(_SENS_PARAMS)


@pytest.mark.parametrize("method,n_traces", [("oat", 2), ("morris", 1), ("sobol", 2)])
def test_sensitivity_plot(out_dir, method, n_traces):
    kw = {"r": 6} if method == "morris" else ({"n": 16} if method == "sobol" else {})
    r = zs.sensitivity(zs.summer_office_scenario, _SENS_PARAMS, zs.strat_uniform_26,
                       method=method, output="energy", **kw)
    fig = zs.plot_sensitivity(r)
    assert len(fig.data) == n_traces
    fig.write_html(os.path.join(out_dir, f"zonesim_sensitivity_{method}.html"))


# ---------------------------------------------------------------------------
# 拡張D: 実機リアリズム(発停・短サイクル・後方互換)
# ---------------------------------------------------------------------------
def test_realistic_unit_reaches_target():
    """適正容量の実機ユニットは目標室温付近に収まり快適を保つ。"""
    res = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=5.0), zs.strat_target_26)
    assert "A_運転" in res.history.columns          # target モードで運転列が出る
    assert res.comfort_fraction > 0.8
    assert abs(res.history["室温 [°C]"].mean() - 26.0) < 1.5


def test_oversized_short_cycles_more():
    """過大能力ほど発停が増える(短サイクルの再現)。"""
    small = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=5.0), zs.strat_target_26)
    big = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=18.0), zs.strat_target_26)
    assert big.cycle_count("A") > small.cycle_count("A")
    assert big.cycle_count("A") >= 5                # はっきり発停する


def test_cycling_lowers_cop_and_raises_energy():
    """発停損失で過大能力機は平均COPが下がり電力量が増える(同一負荷)。"""
    right = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=5.0), zs.strat_target_26)
    over = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=18.0), zs.strat_target_26)
    assert over.mean_cop < right.mean_cop
    assert over.energy_kwh > right.energy_kwh


def test_hunting_index_detects_oversized_oscillation():
    """過大能力の発停は室温の振動を大きくする(hunting 振幅で検出)。"""
    from hvactools import control
    right = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=5.0), zs.strat_target_26)
    over = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=18.0), zs.strat_target_26)
    a_right = control.hunting_index(right.history["室温 [°C]"].to_numpy(), dt_s=30)
    a_over = control.hunting_index(over.history["室温 [°C]"].to_numpy(), dt_s=30)
    assert a_over["振幅(片振幅)"] > a_right["振幅(片振幅)"]


def test_ideal_inverter_does_not_cycle():
    """下限周波数0(理想インバータ)は発停せず連続変調する。"""
    u = zs.IndoorUnit(name="A", rated_capacity_kw=18.0, design_adp=12.0)  # 既定=理想
    scn = zs.Scenario(units=[u], t_out=28.0, w_out_g=10.0, ua_kw_k=0.30,
                      c_kj_k=600.0, q_internal_sensible_kw=1.5, moisture_gen_kg_h=0.4,
                      t_init=27.0, rh_init=50.0, duration_h=4.0, dt_min=0.5, clo=0.5)
    res = zs.simulate(scn, zs.strat_target_26)
    assert res.cycle_count("A") == 0
    assert res.comfort_fraction > 0.8


def test_adp_direct_mode_backward_compatible():
    """ADP直接指定(従来戦略)は運転列を作らず cycle_count=0(後方互換)。"""
    res = zs.simulate(zs.lowmass_scenario(rated_capacity_kw=6.0), zs.strat_uniform_26)
    assert "A_運転" not in res.history.columns
    assert res.cycle_count("A") == 0


def test_sizing_sweep_monotonic_cycles():
    """容量掃引: 定格能力↑で発停が単調に増える傾向、DataFrame の形。"""
    df = zs.sizing_sweep([3.0, 6.0, 12.0, 18.0])
    assert list(df["定格能力 [kW]"]) == [3.0, 6.0, 12.0, 18.0]
    assert df["発停回数"].iloc[-1] > df["発停回数"].iloc[0]
    assert {"平均COP", "運転時間率 [%]", "快適時間率 [%]"}.issubset(df.columns)


def test_sizing_sweep_plot(out_dir):
    df = zs.sizing_sweep([3.0, 6.0, 12.0, 18.0])
    zs.plot_sizing_sweep(df).write_html(os.path.join(out_dir, "zonesim_sizing_sweep.html"))


# ---------------------------------------------------------------------------
# 拡張E: 放射・MRT(冷たい窓・放射冷房・後方互換)
# ---------------------------------------------------------------------------
def test_envelope_surface_temp_direction():
    """外皮内表面は、暑い外気で室温より高く、寒い外気で室温より低い。"""
    warm = zs._envelope_surface_temp(t_room=26.0, t_out=35.0, u_wm2k=3.0)
    cold = zs._envelope_surface_temp(t_room=22.0, t_out=0.0, u_wm2k=4.0)
    assert warm > 26.0        # 夏の日射で温まった窓
    assert cold < 22.0        # 冬の冷えた窓


def test_cold_window_worsens_pmv():
    """同一空気温でも、冷たい窓でMRTが下がりPMV(体感)が悪化する。"""
    scn = zs.cold_window_scenario()
    with_mrt = zs.simulate(scn, zs.strat_uniform_26)
    scn2 = zs.cold_window_scenario()
    scn2.mrt_enabled = False
    air_only = zs.simulate(scn2, zs.strat_uniform_26)
    assert "MRT [°C]" in with_mrt.history.columns
    assert with_mrt.mean_mrt < with_mrt.history["室温 [°C]"].mean()   # MRT<空気温
    # 寒い側なので MRT を入れると PMV がより負(寒く感じる)
    assert with_mrt.history["PMV"].mean() < air_only.history["PMV"].mean()


def test_radiant_cooling_comfortable_and_draftless():
    """放射冷房は低MRTで、高めの空気温でも作用温度が快適域・気流ゼロ級。"""
    res = zs.simulate(zs.radiant_cooling_scenario(), zs.strat_radiant_cool)
    assert res.mean_mrt < res.history["室温 [°C]"].mean()   # 放射面で MRT が低い
    assert res.comfort_fraction > 0.8                       # 作用温度が快適
    assert res.history["気流 [m/s]"].max() <= 0.15          # ドラフトレス
    assert "R_表面温度 [°C]" in res.history.columns


def test_radiant_avoids_condensation():
    """放射戦略は表面温度を露点+1℃までに抑え、結露を回避する。"""
    res = zs.simulate(zs.radiant_cooling_scenario(), zs.strat_radiant_cool)
    assert res.condensation_fraction == 0.0


def test_radiant_condensation_flag_triggers():
    """表面温度を露点未満に強制すると結露リスクが立つ(判定の妥当性)。"""
    panel = zs.RadiantUnit(name="R", area_m2=30.0)
    scn = zs.Scenario(units=[panel], t_out=30.0, w_out_g=18.0,
                      q_internal_sensible_kw=2.0, moisture_gen_kg_h=1.5,
                      t_init=27.0, rh_init=65.0, duration_h=3.0, dt_min=10.0,
                      mrt_enabled=True)

    def force_cold(state, units):
        return {"R": {"surface_temp": 8.0}}   # 露点を確実に下回る低表面温度

    res = zs.simulate(scn, force_cold)
    assert res.condensation_fraction > 0.0


def test_mrt_backward_compatible():
    """mrt_enabled=False の既存シナリオは MRT 列を作らず従来と同一。"""
    res = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    assert "MRT [°C]" not in res.history.columns
    assert res.condensation_fraction == 0.0
    # mean_mrt は列が無ければ室温平均にフォールバック
    assert abs(res.mean_mrt - res.history["室温 [°C]"].mean()) < 1e-6


def test_radiant_unit_cop_positive():
    u = zs.RadiantUnit(name="R")
    assert u.cop_cooling(surface_temp=18.0, t_out=32.0) > 0
    assert u.cop_heating(surface_temp=30.0, t_out=2.0) > 0


# ---------------------------------------------------------------------------
# 拡張F: デシカント除湿(潜顕分離・再生エネルギー・後方互換)
# ---------------------------------------------------------------------------
def test_desiccant_removes_moisture_and_adds_heat():
    """デシカントは潜熱を除去し(除湿)、吸着熱で顕熱を付加する=潜顕分離。"""
    room = zs.MoistAirState.from_rh(27.0, 65.0)
    u = zs.DesiccantUnit(name="D")
    r = zs._apply_desiccant_unit(room, u, {"desiccant_on": True})
    assert r["moisture_kg_s"] > 0            # 除湿している
    assert r["desiccant_sensible_kw"] > 0    # 室を温める(冷やさない)
    assert r["power_kw"] > 0                  # 再生エネルギーがかかる
    # off なら何もしない
    off = zs._apply_desiccant_unit(room, u, {"off": True})
    assert off["moisture_kg_s"] == 0 and off["power_kw"] == 0


def test_desiccant_dries_more_than_cooling_at_same_temp():
    """高潜熱では、同じ室温でもデシカント分離の方が RH を下げられる。"""
    split = zs.simulate(zs.desiccant_scenario(), zs.strat_desiccant_split)
    cool = zs.simulate(zs.desiccant_scenario(), zs.strat_cooling_dehum)
    # 室温は同程度(どちらも26℃前後)
    assert abs(split.history["室温 [°C]"].mean() - cool.history["室温 [°C]"].mean()) < 1.5
    # デシカントの方が湿度が低い
    assert split.history["相対湿度 [%]"].mean() < cool.history["相対湿度 [%]"].mean() - 5
    assert "デシカント発熱 [kW]" in split.history.columns


def test_desiccant_regen_costs_energy():
    """再生エネルギーの分、デシカント分離は冷却除湿より電力量が増える。"""
    split = zs.simulate(zs.desiccant_scenario(), zs.strat_desiccant_split)
    cool = zs.simulate(zs.desiccant_scenario(), zs.strat_cooling_dehum)
    assert split.energy_kwh > cool.energy_kwh


def test_desiccant_does_not_overcool():
    """デシカント除湿は室温を下げない(冷却除湿と分離)。"""
    room = zs.MoistAirState.from_rh(26.0, 60.0)
    u = zs.DesiccantUnit(name="D")
    r = zs._apply_desiccant_unit(room, u, {"desiccant_on": True})
    # 顕熱は付加側(正=室を温める)。冷房の sensible_kw は使わない。
    assert r["sensible_kw"] == 0
    assert r["desiccant_sensible_kw"] > 0


def test_desiccant_backward_compatible():
    """strat_uniform_26 ではデシカント off・発熱列なし(後方互換)。"""
    res = zs.simulate(zs.desiccant_scenario(), zs.strat_uniform_26)
    assert "デシカント発熱 [kW]" not in res.history.columns
    assert len(res.history) > 0


# ---------------------------------------------------------------------------
# 拡張G: 気化冷却(乾燥地で有効・湿潤地で無効・水消費・後方互換)
# ---------------------------------------------------------------------------
def test_evaporative_cools_arid_cheaply():
    """乾燥地で気化冷却は圧縮機なしに冷却し、DX冷房より圧倒的に省エネ。"""
    evap = zs.simulate(zs.arid_evap_scenario(), zs.strat_evaporative)
    scn_dx = zs.arid_evap_scenario()
    scn_dx.units = [zs.IndoorUnit(name="E", rated_capacity_kw=6.0)]
    dx = zs.simulate(scn_dx, zs.strat_uniform_26)
    # 気化冷却は室温を下げ(初期32℃より低い)、電力はDXよりずっと小さい
    assert evap.history["室温 [°C]"].mean() < 30.0
    assert evap.energy_kwh < dx.energy_kwh * 0.3
    assert evap.water_liters > 0                     # 水を消費する


def test_evaporative_ineffective_when_humid():
    """湿潤地(湿球が高い)では気化冷却の冷却量が小さい。"""
    arid = zs.simulate(zs.arid_evap_scenario(), zs.strat_evaporative)
    humid = zs.simulate(zs.humid_evap_scenario(), zs.strat_evaporative)
    # 乾燥地は初期室温から大きく下がるが、湿潤地はほとんど下がらない
    arid_drop = arid.history["室温 [°C]"].iloc[0] - arid.history["室温 [°C]"].mean()
    humid_drop = humid.history["室温 [°C]"].iloc[0] - humid.history["室温 [°C]"].mean()
    assert arid_drop > humid_drop + 2.0


def test_evaporative_direct_humidifies_indirect_not():
    """直接式は室を加湿し、間接式は加湿しない(顕熱のみ冷却)。"""
    direct = zs.simulate(zs.arid_evap_scenario(mode="direct"), zs.strat_evaporative)
    indirect = zs.simulate(zs.arid_evap_scenario(mode="indirect"), zs.strat_evaporative)
    assert direct.history["相対湿度 [%]"].mean() > indirect.history["相対湿度 [%]"].mean() + 10


def test_evaporative_unit_low_power():
    """気化冷却の消費電力はファン+ポンプのみ(圧縮機なし=小さい)。"""
    room = zs.MoistAirState.from_rh(30.0, 30.0)
    oa = zs.MoistAirState.from_rh(38.0, 12.0)
    u = zs.EvaporativeUnit(name="E")
    r = zs._apply_evaporative_unit(room, oa, u, {"evap_on": True})
    assert r["sensible_kw"] > 0                       # 冷却している
    assert r["power_kw"] <= u.fan_power_kw + u.pump_power_kw + 1e-9
    assert r["water_kg_s"] > 0


def test_evaporative_backward_compatible():
    res = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    assert "水消費 [L/h]" not in res.history.columns
    assert res.water_liters == 0.0


# ---------------------------------------------------------------------------
# 拡張I: 全熱交換 ERV / VRF熱回収(後方互換)
# ---------------------------------------------------------------------------
def test_erv_reduces_energy_and_improves_comfort():
    """高換気の空間で ERV は外気負荷を回収し、快適向上かつ省エネ。"""
    with_erv = zs.simulate(zs.doas_erv_scenario(), zs.strat_uniform_26)
    no_erv = zs.simulate(zs.doas_erv_scenario(erv_sensible_eff=0.0, erv_latent_eff=0.0),
                         zs.strat_uniform_26)
    assert with_erv.energy_kwh < no_erv.energy_kwh
    assert with_erv.comfort_fraction > no_erv.comfort_fraction


def test_erv_latent_recovery_lowers_humidity():
    """全熱型(潜熱回収あり)は顕熱型より室内湿度を下げる。"""
    enthalpy = zs.simulate(zs.doas_erv_scenario(erv_sensible_eff=0.7, erv_latent_eff=0.6),
                           zs.strat_uniform_26)
    sensible = zs.simulate(zs.doas_erv_scenario(erv_sensible_eff=0.7, erv_latent_eff=0.0),
                           zs.strat_uniform_26)
    assert enthalpy.history["相対湿度 [%]"].mean() < sensible.history["相対湿度 [%]"].mean()


def test_erv_backward_compatible():
    """erv_eff=0(既定の多くのシナリオ)は ERV 項ゼロ=従来と同一。"""
    a = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    b = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    assert a.history["総電力 [kW]"].equals(b.history["総電力 [kW]"])
    # summer_office は erv_eff=0 なので ERV は効かない
    assert zs.summer_office_scenario().erv_sensible_eff == 0.0


def test_vrf_heat_recovery_saves_energy_same_temps():
    """同時冷暖房で VRF熱回収は合計電力を減らすが、室温は変えない。"""
    import numpy as np
    hr = zs.simulate_two_zone(zs.vrf_hr_scenario(heat_recovery=True),
                              zs.strat_two_zone_changeover)
    no = zs.simulate_two_zone(zs.vrf_hr_scenario(heat_recovery=False),
                              zs.strat_two_zone_changeover)
    assert hr.energy_kwh < no.energy_kwh                 # 電力削減
    # 室温は熱回収の有無で不変(回収は電力だけ減らす)
    assert np.allclose(hr.history["A_室温 [°C]"], no.history["A_室温 [°C]"])
    assert np.allclose(hr.history["B_室温 [°C]"], no.history["B_室温 [°C]"])
    assert "熱回収 [kW]" in hr.history.columns
    assert hr.history["熱回収 [kW]"].max() > 0


def test_vrf_heat_recovery_backward_compatible():
    """既定(heat_recovery なし)の2ゾーンは熱回収列を作らない。"""
    res = zs.simulate_two_zone(zs.two_zone_scenario(), zs.strat_two_zone_independent)
    assert "熱回収 [kW]" not in res.history.columns


# ---------------------------------------------------------------------------
# 拡張K: 一次エネルギー・CO2・エクセルギー
# ---------------------------------------------------------------------------
def test_primary_energy_and_co2_conversion():
    """電力量[kWh] → 一次エネルギー[MJ]・CO2[kg] の換算係数を固定値で検証。

    係数の出典(コードとは独立にここへ直書き):
      - 一次エネルギー係数 9.76 MJ/kWh(建築物省エネ法の電力の一次換算)
      - CO2 排出係数 0.43 kg-CO2/kWh(環境省・電力の全国平均係数の代表値)
    energy_kwh はシミュレーション結果だが、係数掛けを別モジュールに任せず
    ここで直書きの期待値と照合することで係数の取り違えを検出する。
    """
    res = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    assert abs(res.primary_energy_mj - res.energy_kwh * 9.76) < 1e-6
    assert abs(res.primary_energy_gj - res.primary_energy_mj / 1000.0) < 1e-9
    assert abs(res.co2_kg - res.energy_kwh * 0.43) < 1e-6


def test_exergy_efficiency_in_range():
    """エクセルギー効率は物理的境界 0〜1 に入る(境界チェック)。"""
    res = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    ex = res.exergy()
    # 効率は 0≤η≤1 の物理的境界内(ここは実装が破綻しないことの実質的検証)
    assert 0.0 <= ex["エクセルギー効率"] <= 1.0
    # 供給 = 最小 + 破壊 は定義上の恒等式(供給を最小と破壊に分解しただけ)。
    # したがってこの assert はトートロジーであり、破壊量の内部整合の固定化に
    # とどまる(独立検証ではない旨を明記)。
    assert abs(ex["供給エクセルギー [kWh]"]
               - (ex["最小エクセルギー [kWh]"] + ex["エクセルギー破壊 [kWh]"])) < 1e-2
    assert res.exergy_efficiency == ex["エクセルギー効率"]


def test_exergy_destruction_higher_at_colder_outdoor():
    """低外気温の暖房ほどエクセルギー破壊(絶対量)が増える。"""
    def heat_run(t_out):
        u = zs.IndoorUnit(name="A", rated_capacity_kw=8.0)
        scn = zs.Scenario(units=[u], t_out=t_out, w_out_g=3.0, ua_kw_k=0.4,
                          q_internal_sensible_kw=1.0, moisture_gen_kg_h=0.5,
                          t_init=18.0, rh_init=40.0, duration_h=8.0, dt_min=10.0, clo=1.0)
        return zs.simulate(scn, zs.strat_winter_heat).exergy()["エクセルギー破壊 [kWh]"]
    assert heat_run(0.0) > heat_run(10.0)


def test_sustainability_report_and_plot(out_dir):
    rep = zs.sustainability_report(zs.summer_office_scenario(), zs.library())
    assert {"一次エネ [MJ]", "CO2 [kg]", "エクセルギー効率"}.issubset(rep.columns)
    # CO2 昇順にソートされている
    assert list(rep["CO2 [kg]"]) == sorted(rep["CO2 [kg]"])
    zs.plot_sustainability(rep).write_html(os.path.join(out_dir, "zonesim_sustainability.html"))


# ---------------------------------------------------------------------------
# 拡張J: 空質 IAQ(CO2・PM・感染・トレードオフ・後方互換)
# ---------------------------------------------------------------------------
def test_iaq_records_co2_pm_infection():
    """iaq_enabled で CO2・PM・感染確率が記録され、指標が取れる。"""
    res = zs.simulate(zs.iaq_office_scenario(), zs.strat_fixed_ventilation)
    for col in ("CO2 [ppm]", "PM2.5 [µg/m³]", "感染確率 [%]"):
        assert col in res.history.columns
    assert res.mean_co2 > res.scenario.outdoor_co2_ppm     # 在室で CO2 上昇
    assert 0.0 <= res.infection_risk <= 100.0
    assert res.co2_exceed_fraction >= 0.0


def test_less_ventilation_worsens_air_quality():
    """換気を絞ると省エネだが CO2・感染が悪化する(トレードオフ)。"""
    low = zs.iaq_office_scenario()
    low.ventilation_m3h = 150.0
    high = zs.iaq_office_scenario()
    high.ventilation_m3h = 600.0
    r_low = zs.simulate(low, zs.strat_fixed_ventilation)
    r_high = zs.simulate(high, zs.strat_fixed_ventilation)
    assert r_low.mean_co2 > r_high.mean_co2                 # 換気少→CO2高
    assert r_low.infection_risk > r_high.infection_risk     # 換気少→感染高
    assert r_low.energy_kwh < r_high.energy_kwh             # 換気少→省エネ


def test_purifier_cuts_infection_and_pm_not_co2():
    """空気清浄機は換気を増やさず感染・PM を下げるが、CO2 は下げない。"""
    no_p = zs.simulate(zs.iaq_office_scenario(purifier_cadr_m3h=0.0),
                       zs.strat_fixed_ventilation)
    with_p = zs.simulate(zs.iaq_office_scenario(purifier_cadr_m3h=600.0),
                         zs.strat_fixed_ventilation)
    assert with_p.infection_risk < no_p.infection_risk
    assert with_p.mean_pm < no_p.mean_pm
    # CO2 は清浄機で下がらない(外気換気だけが除去)
    assert abs(with_p.mean_co2 - no_p.mean_co2) < 1.0


def test_co2_dcv_lowers_co2_vs_fixed():
    """CO2需要制御換気は換気一定より平均 CO2 を下げる。"""
    dcv = zs.simulate(zs.iaq_office_scenario(), zs.strat_co2_dcv)
    fixed = zs.simulate(zs.iaq_office_scenario(), zs.strat_fixed_ventilation)
    assert dcv.mean_co2 < fixed.mean_co2


def test_iaq_backward_compatible():
    """iaq_enabled=False(既定)は IAQ 列を作らず指標は0/nan。"""
    res = zs.simulate(zs.summer_office_scenario(), zs.strat_uniform_26)
    assert "CO2 [ppm]" not in res.history.columns
    assert res.infection_risk == 0.0
    assert res.co2_exceed_fraction == 0.0


# ---------------------------------------------------------------------------
# 拡張L: LCC・投資回収
# ---------------------------------------------------------------------------
_LCC_OPTIONS = {
    "標準機": {"initial": 1_500_000, "annual_energy_kwh": 22000, "annual_maintenance": 40000},
    "高効率機": {"initial": 2_400_000, "annual_energy_kwh": 15000, "annual_maintenance": 55000},
}


def test_lifecycle_returns_lcc_and_crossover():
    """lifecycle は年間電力量から LCC を作り、投資回収(逆転)年を出す。"""
    res = zs.lifecycle(_LCC_OPTIONS, years=15, price_kwh=25.0)
    s = res.summary()
    assert "標準機" in list(s["案"]) and "高効率機" in list(s["案"])
    # 15年後は電力の少ない高効率機が最安になる(初期費差を回収)
    last = res.table.iloc[-1]
    assert last["高効率機"] < last["標準機"]


def test_simple_payback_years():
    """単純回収年 = 初期費差 ÷ 年間電気代削減。削減なしは inf。"""
    base, eff = _LCC_OPTIONS["標準機"], _LCC_OPTIONS["高効率機"]
    py = zs.simple_payback_years(base, eff, price_kwh=25.0)
    # (2.4M−1.5M)/((22000−15000)×25) = 900000/175000 ≈ 5.14 年
    assert abs(py - 900000 / 175000) < 1e-6
    # 省エネにならない案は回収不能
    worse = {"initial": 3_000_000, "annual_energy_kwh": 25000}
    assert zs.simple_payback_years(base, worse) == float("inf")


def test_lifecycle_from_annual_simulation():
    """annual_energy_kwh を直接持たない案は通年シミュレーションで電力を求める。"""
    from hvactools.weather import synthetic_year
    wdf = synthetic_year()
    opts = {
        "自動切替": {"initial": 1_800_000, "scenario": zs.winter_office_scenario,
                  "strategy": zs.strat_auto_changeover},
        "狭帯": {"initial": 1_900_000, "scenario": zs.winter_office_scenario,
                "strategy": zs.strat_year_round},
    }
    res = zs.lifecycle(opts, years=10, weather_df=wdf)
    assert res.table.shape[1] == 2
    assert (res.table.iloc[-1] > 0).all()


# ---------------------------------------------------------------------------
# 拡張M: 真のMPC(モデル予測制御・DP)
# ---------------------------------------------------------------------------
def _mpc(scn):
    return zs.make_mpc_strategy(scn, horizon_h=6.0, comfort_lo=23.0,
                                comfort_hi=26.0, comfort_weight=300.0)


def test_mpc_runs_and_keeps_comfort():
    scn = zs.mpc_pricing_scenario()
    res = zs.simulate(scn, _mpc(scn))
    assert len(res.history) > 0
    assert res.comfort_fraction > 0.8            # 快適帯を概ね保つ


def test_mpc_cheaper_than_reactive_at_similar_comfort():
    """MPC は時間帯別料金で反応型より電気代が安く、快適も保つ。"""
    scn = zs.mpc_pricing_scenario()
    mpc = zs.simulate(scn, _mpc(scn))
    react = zs.simulate(zs.mpc_pricing_scenario(), zs.strat_uniform_26)
    assert mpc.cost_jpy < react.cost_jpy         # 料金スパイクに先回りして安い
    assert mpc.comfort_fraction >= react.comfort_fraction - 0.1


def test_mpc_shifts_load_out_of_peak():
    """MPC は高料金帯(午後13-17時)の電力を反応型より減らす(ピークシフト)。"""
    scn = zs.mpc_pricing_scenario()
    mpc = zs.simulate(scn, _mpc(scn)).history
    react = zs.simulate(zs.mpc_pricing_scenario(), zs.strat_uniform_26).history
    peak = (mpc["時刻 [h]"] > 5) & (mpc["時刻 [h]"] <= 9)   # 8時起点→13-17時
    assert mpc.loc[peak, "総電力 [kW]"].sum() < react.loc[peak, "総電力 [kW]"].sum()


def test_mpc_longer_horizon_not_worse_than_myopic():
    """予測ホライズンを延ばすと1手先読み(近視眼)より電気代が下がる。"""
    scn = zs.mpc_pricing_scenario()
    short = zs.simulate(scn, zs.make_mpc_strategy(scn, horizon_h=1.0, comfort_lo=23.0,
                                                  comfort_hi=26.0, comfort_weight=300.0))
    long = zs.simulate(scn, _mpc(scn))
    assert long.cost_jpy <= short.cost_jpy + 1e-6


# ---------------------------------------------------------------------------
# 拡張O: 局所不快(ドラフト・放射非対称)の連成
# ---------------------------------------------------------------------------
def test_airflow_trick_increases_draught():
    """気流で全身PMVを補う戦略は、局所ドラフト(DR)を増やす裏コストがある。"""
    scn = zs.summer_office_scenario()
    calm = zs.simulate(scn, zs.strat_uniform_26).draught_risk()
    windy = zs.simulate(scn, zs.strat_28_airflow).draught_risk()
    assert windy["平均DR [%]"] > calm["平均DR [%]"]
    assert windy["DR>15%の時間率 [%]"] >= calm["DR>15%の時間率 [%]"]


def test_local_discomfort_uses_mrt_for_asymmetry():
    """MRT がある(拡張E)と放射非対称が室温との差から算定される。"""
    res = zs.simulate(zs.cold_window_scenario(), zs.strat_uniform_26)
    ld = res.local_discomfort(dt_head_foot=2.0, floor_temp=19.0)
    assert {"ドラフトリスク DR [%]", "放射非対称 PD [%]", "床温度 PD [%]"}.issubset(ld)
    # 冷たい窓で MRT<室温 → 放射非対称の入力が生じる(PD>=0)
    assert ld["放射非対称 PD [%]"] >= 0.0
    assert ld["床温度 PD [%]"] > 6.0        # 19℃の冷たい床は不満増


# ---------------------------------------------------------------------------
# 拡張P: 鉛直1次元成層モデル(上下温度分布)
# ---------------------------------------------------------------------------
def test_displacement_stratifies_cool_below_warm_above():
    """置換換気は下が涼しく上が暖かい成層を作る。"""
    r = zs.simulate_stratified(zs.displacement_scenario())
    assert r.gradient_k > 3.0                          # 明確な上下差
    assert r.history["床 [°C]"].iloc[-1] < r.history["天井 [°C]"].iloc[-1]
    # プロファイルは高さとともに単調増加(下涼・上暖)
    prof = r.profile()
    assert list(prof["温度 [°C]"]) == sorted(prof["温度 [°C]"])


def test_mixing_more_uniform_than_displacement():
    """混合換気は置換換気よりずっと均一(上下差が小さい)。"""
    disp = zs.simulate_stratified(zs.displacement_scenario())
    mix = zs.simulate_stratified(zs.mixing_scenario())
    assert mix.gradient_k < disp.gradient_k
    assert mix.gradient_k < 4.0                         # ほぼ均一


def test_supply_position_changes_stratification():
    """給気位置を上げると成層(上下差)が小さくなる。"""
    low = zs.simulate_stratified(zs.displacement_scenario(supply_layer=0))
    high = zs.simulate_stratified(zs.displacement_scenario(supply_layer=3))
    assert low.gradient_k > high.gradient_k


def test_stratified_feeds_vertical_pd():
    """成層の頭足差を拡張O(上下温度差PD)へ供給できる。"""
    from hvactools import comfort
    r = zs.simulate_stratified(zs.displacement_scenario())
    dt = r.head_foot_dt()
    assert dt > 0                                       # 頭>足
    pd_v = comfort.vertical_diff_pd(dt)
    assert 0.0 <= pd_v <= 100.0


def test_stratified_stable_under_strong_mixing():
    """強混合(大コンダクタンス)でもサブステップで発散しない。"""
    import numpy as np
    r = zs.simulate_stratified(zs.mixing_scenario(mixing_cond_w_k=2000.0))
    assert np.isfinite(r.history["天井 [°C]"].iloc[-1])
    assert r.gradient_k < 3.0                           # 強混合で均一


def test_stratified_plot(out_dir):
    r = zs.simulate_stratified(zs.displacement_scenario())
    zs.plot_stratified(r).write_html(os.path.join(out_dir, "zonesim_stratified.html"))


def test_stratified_summary_metrics():
    """StratifiedResult.summary() は成層指標を「項目/値/単位」形式で返す。"""
    r = zs.simulate_stratified(zs.displacement_scenario())
    df = r.summary()
    assert set(df.columns) == {"項目", "値", "単位"}
    d = df.set_index("項目")["値"]
    assert abs(float(d["上下温度差(天井−床)"]) - round(r.gradient_k, 2)) < 1e-9
    assert abs(float(d["頭−足温度差(1.1m−0.1m)"]) - round(r.head_foot_dt(), 2)) < 1e-9


# ---------------------------------------------------------------------------
# 3層規約(results.ResultBase)への適合
# ---------------------------------------------------------------------------
def test_all_results_inherit_resultbase():
    """zonesim の全 Result が ResultBase を継承し、str() で読める(3層規約)。

    判定(Verdict)は持たない: 受入基準は利用者の目標であって物理結果では
    ないため、判定は opportunity(AcceptanceCriteria.judge)の責務。
    """
    from hvactools.results import ResultBase

    sim = zs.simulate(zs.summer_office_scenario(duration_h=4), zs.strat_uniform_26)
    two = zs.simulate_two_zone(zs.two_zone_scenario(duration_h=4),
                               zs.strat_two_zone_independent)
    strat = zs.simulate_stratified(zs.displacement_scenario())
    rob = zs.robustness(zs.summer_office_scenario, zs.strat_uniform_26, n=5, seed=1)
    tune = zs.tune(zs.summer_office_scenario, budget=5, seed=1, refine=False)
    sens = zs.sensitivity(zs.summer_office_scenario, {"ua_kw_k": (0.25, 0.50)},
                          zs.strat_uniform_26, method="oat", output="energy")
    from hvactools.weather import synthetic_year
    annual = zs.office_year(synthetic_year())

    for res in (sim, two, strat, rob, tune, sens, annual):
        assert isinstance(res, ResultBase), type(res).__name__
        assert len(str(res)) > 0                       # __str__ = summary()
        assert not hasattr(res, "verdict")             # 判定は opportunity の責務


# ---------------------------------------------------------------------------
# 敵対的レビュー由来の欠陥修正の回帰テスト
# ---------------------------------------------------------------------------
def test_evaporative_moisture_converges_no_oscillation():
    """【高1】気化冷却の水分収支を解析解(給気湿度への一次緩和)にしたので、
    大風量でも絶対湿度が単調収束し鋸歯振動しない。RHは物理域(0-100%)に収まる。

    旧実装は once-through 大風量の加湿項を定数ソース扱いし、減衰係数に換気しか
    入れなかったため、絶対湿度が 0.10 ↔ 27.8 g/kg・RH 0.4% ↔ 126% で発散した。
    """
    import numpy as np
    res = zs.simulate(zs.arid_evap_scenario(), zs.strat_evaporative)
    w = res.history["絶対湿度 [g/kg]"].to_numpy()
    rh = res.history["相対湿度 [%]"].to_numpy()
    # RH は物理域内(旧実装は 126% まで振れた)
    assert rh.min() >= 0.0 and rh.max() <= 100.0
    # 後半は定常付近で滑らか(隣接ステップ差が小さい=振動なし)
    tail = w[len(w) // 2:]
    assert np.abs(np.diff(tail)).max() < 0.5
    # 直接式は蒸発で加湿されるので初期(外気6g/kg近辺)より湿る方向へ収束
    assert w[-1] > w[0]


def test_two_zone_moisture_stable_at_coarse_dt():
    """【高2】2ゾーンの水分更新を解析解に置換したので dt=15分でも発散しない。

    旧実装は陽的オイラーで、A_RH が 27% ↔ 64% の永続振動を起こした。
    """
    import numpy as np
    res = zs.simulate_two_zone(zs.two_zone_scenario(dt_min=15.0),
                               zs.strat_two_zone_independent)
    arh = res.history["A_RH [%]"].to_numpy()
    assert np.isfinite(arh).all()
    # 後半は振動せず滑らか(隣接差が小さい)
    tail = arh[len(arh) // 2:]
    assert np.abs(np.diff(tail)).max() < 3.0
    # 細かい dt(振動しない基準)と定常付近の A_RH が概ね一致(物理的整合)
    fine = zs.simulate_two_zone(zs.two_zone_scenario(dt_min=2.5),
                                zs.strat_two_zone_independent)
    assert abs(arh[-1] - fine.history["A_RH [%]"].to_numpy()[-1]) < 3.0


def test_comfort_indices_use_updated_state():
    """【中3】記録される PMV は同じ行の室温・相対湿度・気流と整合する(快適指標の
    1ステップ遅れの解消)。旧実装は更新前(t,w)でPMVを計算し記録していた。"""
    from hvactools.comfort import pmv_ppd
    scn = zs.summer_office_scenario(duration_h=6)
    res = zs.simulate(scn, zs.strat_uniform_26)
    h = res.history
    for idx in (0, len(h) // 2, len(h) - 1):
        row = h.iloc[idx]
        exp = pmv_ppd(tdb=row["室温 [°C]"], rh=row["相対湿度 [%]"],
                      vel=row["気流 [m/s]"], met=scn.met, clo=scn.clo)
        # 丸め誤差ぶんの許容(記録値は t 3桁・RH 1桁に丸め)
        assert abs(exp["PMV"] - row["PMV"]) < 0.03


def test_apply_param_unit_unknown_field_raises():
    """【中4】unit.<field> のタイポは黙殺せず ValueError(無検証 setattr の防止)。"""
    scn = zs.summer_office_scenario()
    with pytest.raises(ValueError):
        zs._apply_param(scn, "unit.no_such_field", 0.5)
    # 正しい属性は従来どおり設定できる
    zs._apply_param(scn, "unit.eta_sys", 0.5)
    assert all(u.eta_sys == 0.5 for u in scn.units)


def test_mean_cop_includes_heating():
    """【中5】平均COPの分子は冷房+暖房の供給熱量合計。暖房のみの運転でも
    正のCOPが出る(旧実装は分子=総冷房のみで暖房戦略では0=無意味だった)。"""
    scn = zs.winter_office_scenario(duration_h=6)
    res = zs.simulate(scn, zs.strat_winter_heat)
    assert res.history["加熱 [kW]"].sum() > 0
    assert res.history["総冷房 [kW]"].sum() == 0        # 暖房のみ(冷房ゼロ)
    assert res.mean_cop > 1.0                           # 供給熱量/電力の実効COP
    # 定義: 分子=(総冷房+総暖房)、分母=総電力に一致
    supply = (res.history["総冷房 [kW]"].sum() + res.history["加熱 [kW]"].sum())
    power = res.history["総電力 [kW]"].sum()
    assert abs(res.mean_cop - supply / power) < 1e-9


def test_thermostat_factory_removed():
    """【低6】参照ゼロの死コード _thermostat_factory は削除済み。"""
    assert not hasattr(zs, "_thermostat_factory")


def test_demand_limit_uses_cap_value_and_recent_power():
    """【低7】DR判定は power_cap の実値と直近総電力で行う(マジックナンバー廃止)。

    上限が全力冷房の概算電力を下回る、または直近電力が上限に達していれば発動。
    """
    units = [zs.IndoorUnit("A", rated_capacity_kw=8.0),
             zs.IndoorUnit("B", rated_capacity_kw=8.0)]
    hot = {"t_room": 28.0}
    # 上限=実質無制限・直近電力小 → 平常運転(冷房指令が出る)
    norm = zs.strat_demand_limit({**hot, "power_cap": 999.0, "power_total_prev": 5.0}, units)
    assert all("t_adp" in v for v in norm.values())
    # 上限=4kW(全力概算 16/3≈5.3 未満)→ 発動しシェッド(off)
    dr = zs.strat_demand_limit({**hot, "power_cap": 4.0, "power_total_prev": 5.0}, units)
    assert all(v.get("off") for v in dr.values())


def test_infection_accumulates_without_ventilation():
    """【低8】換気ゼロ(最悪条件)でも感染被曝が積算される(旧実装は積算停止で
    リスク過小評価)。ゼロ除算は沈着を最小Qに加えて回避。"""
    scn = zs.iaq_office_scenario()
    scn.ventilation_m3h = 0.0
    scn.purifier_cadr_m3h = 0.0
    res = zs.simulate(scn, zs.strat_fixed_ventilation)
    assert res.infection_risk > 0.0                       # 換気ゼロでも被曝が進む
    # 換気ありよりリスクは高い(過小評価しない)
    vent = zs.simulate(zs.iaq_office_scenario(), zs.strat_fixed_ventilation)
    assert res.infection_risk > vent.infection_risk


def test_target_and_adp_mix_records_operation():
    """【低9】target と ADP 直接指定が混在する run で、ADP側の機器も熱供給時は
    運転=1 と記録される(旧実装は常に0)。行に NaN も残らない。"""
    u_t = zs.IndoorUnit("A", rated_capacity_kw=6.0, min_freq_ratio=0.3)
    u_a = zs.IndoorUnit("B", rated_capacity_kw=6.0)
    scn = zs.Scenario(units=[u_t, u_a], t_out=33.0, w_out_g=14.0, ua_kw_k=0.35,
                      c_kj_k=8000.0, q_internal_sensible_kw=4.0, moisture_gen_kg_h=1.5,
                      t_init=30.0, rh_init=60.0, duration_h=4.0, dt_min=5.0, clo=0.5)

    def strat(state, units):
        out = {"A": {"t_target": 26.0}}                   # A: 実機層(target)
        out["B"] = {"t_adp": 10.0} if state["t_room"] > 26.0 else {"off": True}
        return out

    res = zs.simulate(scn, strat)
    assert "B_運転" in res.history.columns
    assert res.history["B_運転"].max() == 1               # ADP冷房でも運転が立つ
    assert res.history["B_運転"].notna().all()

    # realism が途中から有効化される run でも前半行に NaN を残さない(0で埋め)
    def strat_mid(state, units):
        if state["step"] < 5:
            return {u.name: {"t_adp": 10.0} for u in units}
        return {u.name: {"t_target": 26.0} for u in units}

    res2 = zs.simulate(scn, strat_mid)
    assert res2.history["A_運転"].notna().all()
    assert (res2.history["A_運転"].iloc[:5] == 0).all()


def test_air_velocity_costs_power():
    """【低10】気流(サーキュレータ)を上げる戦略には小電力が計上され、送風は
    無料でない。冷房制御が同一の28℃戦略で、気流ありは電力量が増える。"""
    scn = zs.summer_office_scenario(duration_h=6)
    calm = zs.simulate(scn, zs.strat_setpoint_28)
    windy = zs.simulate(scn, zs.strat_28_airflow)
    assert windy.energy_kwh > calm.energy_kwh
    # 全機停止(基準気流のまま)なら送風電力は計上されない(後方互換)
    off = zs.simulate(scn, lambda s, u: {x.name: {"off": True} for x in u})
    assert off.energy_kwh == 0


def test_office_year_default_label_matches_strategy():
    """【低12】office_year の既定ラベルは実態(通年快適=strat_year_round)に一致。"""
    from hvactools.weather import synthetic_year
    res = zs.office_year(synthetic_year())
    assert res.strategy_name == "通年快適"


def test_hour_of_day_distinct_from_elapsed():
    """【低13】state に時刻(hour_of_day)が経過時間(hour)と別に渡され、start_hour
    でずれる。既定0時始まりでは hour_of_day = hour % 24(挙動不変)。"""
    scn = zs.summer_office_scenario(duration_h=6)
    scn.start_hour = 20.0
    seen = {}

    def probe(state, units):
        seen.setdefault("first_hod", state["hour_of_day"])
        seen.setdefault("first_hour", state["hour"])
        return {u.name: {"off": True} for u in units}

    zs.simulate(scn, probe)
    assert abs(seen["first_hod"] - 20.0) < 1e-9           # 20時始まり
    assert abs(seen["first_hour"] - 0.0) < 1e-9           # 経過時間は0のまま

    # 既定(0時始まり)は hour_of_day == hour % 24
    scn0 = zs.summer_office_scenario(duration_h=6)
    seen0 = {}

    def probe0(state, units):
        seen0[state["step"]] = (state["hour"], state["hour_of_day"])
        return {u.name: {"off": True} for u in units}

    zs.simulate(scn0, probe0)
    for hour, hod in seen0.values():
        assert abs(hod - hour % 24) < 1e-9
