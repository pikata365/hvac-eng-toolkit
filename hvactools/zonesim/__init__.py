"""
zonesim — 空調制御戦略のサンドボックス(温湿度連成・複数室内機)
====================================================================

「室内機Aは除湿に注力し、室内機Bは室温制御に注力する」といった**制御の
工夫**を、同じ土俵(温湿度が連成した室モデル+機器の物理)の上で試して
比較するための実験台です。制御則そのものは**ユーザーが関数として渡す**ため、
アイデアが未確定でも「安く試す」ことができます。

何が固定で、何が可変か(1年後の自分へ)
----------------------------------------
- 固定(物理): 室の顕熱収支(1R1C)+ 水分収支(絶対湿度の物質収支)。
- 固定(機器): 蒸発温度(装置露点 ADP)を下げると SHF が下がり除湿は増える
  が COP は落ちる、という関係。コイルはバイパスファクタ法、COP は
  カルノー×システム効率の解析モデル(高速・依存を増やさないため)。
- 可変(戦略): 各室内機の ADP・風量を毎ステップ決める関数 `strategy`。

評価軸:
- 快適性: PMV(:mod:`hvactools.comfort`)。|PMV|≤0.5 の時間率など。
- 省エネ性: 消費電力量の積算・平均 COP。
- 除湿性能: 室内相対湿度・その分布。

この綱引き(除湿を1台に寄せると、もう1台は ADP を上げて高 COP 化できる
反面、除湿担当の COP は落ちる)を、戦略ごとに定量比較できます。

物理モデル(簡易・集中定数)
----------------------------
顕熱: C·dT/dt = Q_internal + UA·(T_out − T) + Q_solar − Q_cool_sensible
      各ステップは解析解 T = T_eq + (T−T_eq)·exp(−Δt/τ), τ=C/UA。
水分: m_air·dw/dt = G_moist + m_vent·(w_out − w) − m_dehum
      (m_air = 室内乾き空気質量。換気項について解析解で更新)
コイル: 出口 = 入口と ADP を BF:(1−BF) に内分(bypass factor 法)。
COP: η_sys · T_evap/(T_cond − T_evap)。T_evap≈ADP, T_cond≈外気+凝縮器アプローチ。

使い方
------
>>> from hvactools import zonesim as zs
>>> scn = zs.summer_office_scenario()
>>> def strat(state, units):
...     return {"A": {"t_adp": 8}, "B": {"t_adp": 14}}   # A:除湿, B:顕熱
>>> res = zs.simulate(scn, strat)
>>> res.summary(); zs.plot_timeseries(res)
>>> cmp = zs.evaluate_strategies(scn, zs.library())   # 内蔵戦略の一括比較
>>> zs.plot_pareto(cmp)

制約
----
1質点・完全混合のため、室内の温湿度ムラ(A/Bの吹き分けによる分布)は
表現しません。**戦略の序列付けとメカニズム理解**が目的で、絶対値の保証や
機種選定の根拠には使えません(実機のサーモオフ・下限周波数・風量制約等は
別途)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..moist_air import MoistAirState, MoistAirProcess
from ..comfort import pmv_ppd
from ..constants import (CP_DRY_AIR as CP_DA, CP_WATER_VAPOR as CP_VAP,
                         VAPORIZATION_HEAT_0C as H_FG)
from ..plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

from .core import (
    DesiccantUnit,
    EvaporativeUnit,
    IndoorUnit,
    RadiantUnit,
    Scenario,
    SimResult,
    _H_I,
    _T0,
    _apply_desiccant_unit,
    _apply_evaporative_unit,
    _apply_radiant_unit,
    _apply_unit,
    _apply_unit_realistic,
    _empty_unit_result,
    _envelope_surface_temp,
    _init_actuator_state,
    _series,
    simulate,
)

from .strategies import (
    _STRATEGY_CATALOG,
    _proportional,
    get_strategy,
    library,
    strat_28_airflow,
    strat_adaptive_comfort,
    strat_auto_changeover,
    strat_co2_dcv,
    strat_cold_storage,
    strat_cooling_dehum,
    strat_dcv,
    strat_demand_limit,
    strat_desiccant_split,
    strat_economizer,
    strat_evaporative,
    strat_fixed_ventilation,
    strat_load_shift,
    strat_museum_rh_band,
    strat_night_purge,
    strat_pmv_neutral,
    strat_pool_dehumid,
    strat_predictive,
    strat_radiant_cool,
    strat_role_split,
    strat_role_split_airflow,
    strat_setpoint_28,
    strat_target_26,
    strat_two_zone_changeover,
    strat_two_zone_independent,
    strat_uniform_26,
    strat_winter_heat,
    strat_year_round,
    strategy_catalog,
)

from .submodels import (
    DEFAULT_BEMS_COLUMNS,
    StratifiedResult,
    StratifiedScenario,
    TwoZoneResult,
    TwoZoneScenario,
    _RHO_AIR,
    _aggregate_zone,
    displacement_scenario,
    estimate_time_constant,
    internal_gain_from_log,
    mixing_scenario,
    moisture_gen_from_log,
    scenario_from_bems,
    simulate_stratified,
    simulate_two_zone,
)

from .scenarios import (
    _SCENARIO_CATALOG,
    all_scenarios,
    annual_internal_schedule,
    arid_evap_scenario,
    arid_scenario,
    bedroom_scenario,
    build_annual_scenario,
    cold_storage_scenario,
    cold_window_scenario,
    dcv_scenario,
    demand_response_scenario,
    desiccant_scenario,
    doas_erv_scenario,
    dry_office_scenario,
    fault_degradation_scenario,
    get_scenario,
    gym_scenario,
    heatwave_undersized_scenario,
    hospital_or_scenario,
    hospital_ward_scenario,
    hotel_room_scenario,
    humid_evap_scenario,
    iaq_office_scenario,
    kitchen_scenario,
    lowmass_scenario,
    meeting_room_scenario,
    midseason_economizer_scenario,
    mpc_pricing_scenario,
    museum_scenario,
    night_setback_scenario,
    oversized_scenario,
    perimeter_solar_scenario,
    pool_scenario,
    precool_startup_scenario,
    radiant_cooling_scenario,
    rainy_office_scenario,
    realistic_unit,
    residential_defrost_scenario,
    residential_living_scenario,
    retail_bimodal_scenario,
    scenario_catalog,
    school_classroom_scenario,
    seasonal_clo,
    server_room_scenario,
    summer_office_scenario,
    swing_day_scenario,
    theater_scenario,
    tou_pricing_scenario,
    tropical_scenario,
    two_zone_scenario,
    vrf_hr_scenario,
    warehouse_highmass_scenario,
    winter_office_scenario,
    winter_residential_scenario,
    winter_retail_scenario,
    winter_school_scenario,
    winter_theater_scenario,
    winter_undersized_scenario,
)

from .analysis import (
    AnnualResult,
    COOLING_PARAM_SPACE,
    DEFAULT_PERTURB,
    RobustnessResult,
    SensitivityResult,
    TuneResult,
    _OUTPUT_FNS,
    _apply_param,
    _eval_param_point,
    _make_output_fn,
    _sens_morris,
    _sens_oat,
    _sens_sobol,
    annual_simulate,
    compare_robustness,
    evaluate_strategies,
    lifecycle,
    make_mpc_strategy,
    office_year,
    parametric_cooling_strategy,
    robustness,
    sample_scenario,
    sensitivity,
    simple_payback_years,
    sizing_sweep,
    sustainability_report,
    synthetic_bems_log,
    tune,
)

from .plots import (
    plot_annual_monthly,
    plot_pareto,
    plot_psychro_trajectory,
    plot_robustness,
    plot_sensitivity,
    plot_sizing_sweep,
    plot_stratified,
    plot_sustainability,
    plot_timeseries,
    plot_tune,
    plot_two_zone,
)

__all__ = [
    "AnnualResult",
    "COLORS",
    "COOLING_PARAM_SPACE",
    "CP_DA",
    "CP_VAP",
    "DEFAULT_BEMS_COLUMNS",
    "DEFAULT_PERTURB",
    "DesiccantUnit",
    "EvaporativeUnit",
    "H_FG",
    "IndoorUnit",
    "LEGEND_TOP",
    "MoistAirProcess",
    "MoistAirState",
    "PLOTLY_LAYOUT",
    "RadiantUnit",
    "RobustnessResult",
    "Scenario",
    "SensitivityResult",
    "SimResult",
    "StratifiedResult",
    "StratifiedScenario",
    "TuneResult",
    "TwoZoneResult",
    "TwoZoneScenario",
    "_H_I",
    "_OUTPUT_FNS",
    "_RHO_AIR",
    "_SCENARIO_CATALOG",
    "_STRATEGY_CATALOG",
    "_T0",
    "_aggregate_zone",
    "_apply_desiccant_unit",
    "_apply_evaporative_unit",
    "_apply_param",
    "_apply_radiant_unit",
    "_apply_unit",
    "_apply_unit_realistic",
    "_empty_unit_result",
    "_envelope_surface_temp",
    "_eval_param_point",
    "_init_actuator_state",
    "_make_output_fn",
    "_proportional",
    "_sens_morris",
    "_sens_oat",
    "_sens_sobol",
    "_series",
    "all_scenarios",
    "annual_internal_schedule",
    "annual_simulate",
    "arid_evap_scenario",
    "arid_scenario",
    "bedroom_scenario",
    "build_annual_scenario",
    "cold_storage_scenario",
    "cold_window_scenario",
    "compare_robustness",
    "dataclass",
    "dcv_scenario",
    "demand_response_scenario",
    "desiccant_scenario",
    "displacement_scenario",
    "doas_erv_scenario",
    "dry_office_scenario",
    "estimate_time_constant",
    "evaluate_strategies",
    "fault_degradation_scenario",
    "get_scenario",
    "get_strategy",
    "go",
    "gym_scenario",
    "heatwave_undersized_scenario",
    "hospital_or_scenario",
    "hospital_ward_scenario",
    "hotel_room_scenario",
    "humid_evap_scenario",
    "iaq_office_scenario",
    "internal_gain_from_log",
    "kitchen_scenario",
    "library",
    "lifecycle",
    "lowmass_scenario",
    "make_mpc_strategy",
    "meeting_room_scenario",
    "midseason_economizer_scenario",
    "mixing_scenario",
    "moisture_gen_from_log",
    "mpc_pricing_scenario",
    "museum_scenario",
    "night_setback_scenario",
    "np",
    "office_year",
    "oversized_scenario",
    "parametric_cooling_strategy",
    "pd",
    "perimeter_solar_scenario",
    "plot_annual_monthly",
    "plot_pareto",
    "plot_psychro_trajectory",
    "plot_robustness",
    "plot_sensitivity",
    "plot_sizing_sweep",
    "plot_stratified",
    "plot_sustainability",
    "plot_timeseries",
    "plot_tune",
    "plot_two_zone",
    "pmv_ppd",
    "pool_scenario",
    "precool_startup_scenario",
    "radiant_cooling_scenario",
    "rainy_office_scenario",
    "realistic_unit",
    "residential_defrost_scenario",
    "residential_living_scenario",
    "retail_bimodal_scenario",
    "robustness",
    "sample_scenario",
    "scenario_catalog",
    "scenario_from_bems",
    "school_classroom_scenario",
    "seasonal_clo",
    "sensitivity",
    "server_room_scenario",
    "simple_payback_years",
    "simulate",
    "simulate_stratified",
    "simulate_two_zone",
    "sizing_sweep",
    "strat_28_airflow",
    "strat_adaptive_comfort",
    "strat_auto_changeover",
    "strat_co2_dcv",
    "strat_cold_storage",
    "strat_cooling_dehum",
    "strat_dcv",
    "strat_demand_limit",
    "strat_desiccant_split",
    "strat_economizer",
    "strat_evaporative",
    "strat_fixed_ventilation",
    "strat_load_shift",
    "strat_museum_rh_band",
    "strat_night_purge",
    "strat_pmv_neutral",
    "strat_pool_dehumid",
    "strat_predictive",
    "strat_radiant_cool",
    "strat_role_split",
    "strat_role_split_airflow",
    "strat_setpoint_28",
    "strat_target_26",
    "strat_two_zone_changeover",
    "strat_two_zone_independent",
    "strat_uniform_26",
    "strat_winter_heat",
    "strat_year_round",
    "strategy_catalog",
    "summer_office_scenario",
    "sustainability_report",
    "swing_day_scenario",
    "synthetic_bems_log",
    "theater_scenario",
    "tou_pricing_scenario",
    "tropical_scenario",
    "tune",
    "two_zone_scenario",
    "vrf_hr_scenario",
    "warehouse_highmass_scenario",
    "winter_office_scenario",
    "winter_residential_scenario",
    "winter_retail_scenario",
    "winter_school_scenario",
    "winter_theater_scenario",
    "winter_undersized_scenario",
]
