"""apf のテスト(JIS C 9612:2013 附属書B 準拠計算)。

検証値は def/APF_calc_definition.tex(規格定義書)の式・数表から導いた
解析解と比較する。
"""

import os

import pytest

from hvactools import apf


# ---------------------------------------------------------------------------
# 規格の数表
# ---------------------------------------------------------------------------
def test_tokyo_bins_totals():
    # 表B.3: 冷房 1569 h、表B.6: 暖房 2707 h
    assert sum(apf.TOKYO_COOLING_BINS.values()) == 1569
    assert sum(apf.TOKYO_HEATING_BINS.values()) == 2707


# ---------------------------------------------------------------------------
# 交点温度の解析解との一致
# ---------------------------------------------------------------------------
def test_cooling_crossing_tb_is_35_with_coefficients():
    # 係数使用時(Φ(29)=1.077Φ(35))、表示値=Φ_ful(35) なら負荷線と
    # 定格能力線は t=35 で厳密に交わる(式 B.25 の恒等)
    data = apf.CoolingTestData(capacity_full_35=2800, power_full_35=780)
    res = apf.cspf(data)
    assert abs(res.crossings["t_b(負荷=定格能力)"] - 35.0) < 1e-9


def test_heating_crossing_ta_matches_B74():
    # 式(B.74)(付記の誤植訂正 0.64 を用いた形)との一致。
    # Φ_ful(7)=3600, Φc=2800 のとき t_a = −0.3137°C(手計算)
    heat = apf.HeatingTestData(capacity_full_7=3600, power_full_7=920)
    res = apf.hspf(heat, rated_cooling_capacity=2800)
    phi_ratio = 3600 / 2800
    t_expected = ((1.025 - phi_ratio * (0.64 + (1 - 0.64) * 7 / 14))
                  / (1.025 / 17 + phi_ratio * (1 - 0.64) / 14))
    assert abs(res.crossings["t_a(負荷=定格能力・無着霜)"] - t_expected) < 1e-9
    assert abs(t_expected - (-0.3137)) < 1e-3


# ---------------------------------------------------------------------------
# 恒等式による検証
# ---------------------------------------------------------------------------
def test_constant_eer_fixed_speed_cspf_equals_eer():
    # 能力・消費電力が温度によらず一定、CD=0 なら CSPF は EER に厳密一致する
    data = apf.CoolingTestData(
        capacity_full_35=2800, power_full_35=800,
        capacity_full_29=2800, power_full_29=800, cd=0.0,
    )
    res = apf.cspf(data)
    assert abs(res.factor - 2800 / 800) < 1e-6


def test_cd_lowers_cspf():
    kw = dict(capacity_full_35=2800, power_full_35=780)
    f0 = apf.cspf(apf.CoolingTestData(**kw, cd=0.0)).factor
    f25 = apf.cspf(apf.CoolingTestData(**kw, cd=0.25)).factor
    assert f25 < f0


def test_hstl_independent_of_equipment():
    # HSTL は想定負荷×時間の総和(B.33)なので機器性能によらない
    h1 = apf.hspf(apf.HeatingTestData(3600, 920), rated_cooling_capacity=2800)
    h2 = apf.hspf(apf.HeatingTestData(7200, 1500), rated_cooling_capacity=2800)
    assert abs(h1.total_load_wh - h2.total_load_wh) < 1.0


def test_tiny_heater_dominated_unit_hspf_near_one():
    # 暖房能力が極小なら負荷のほぼ全部を補助電熱(COP=1)が負担 → HSPF ≈ 1
    tiny = apf.HeatingTestData(capacity_full_7=10, power_full_7=3)
    res = apf.hspf(tiny, rated_cooling_capacity=2800)
    assert 1.0 < res.factor < 1.1


def test_apf_equals_division_of_fixed_period_totals():
    # APF = (CSTL+HSTL)/(CSEC+HSEC)(式 B.76)。
    # _typical_result の機種 × JIS C 9612:2013 東京の時間数表から定まる
    # 期間量を golden 値[kWh]として固定し、APF プロパティがこの4値を
    #「(負荷和)/(電力和)」に正しく組む(分子分母を取り違えない)ことを、
    # res.apf 自身の属性から再計算するのではなく固定値で検証する。
    res = _typical_result()
    CSTL_kwh, CSEC_kwh = 1748.8, 346.5   # 冷房期間 総合空調負荷 / 消費電力量
    HSTL_kwh, HSEC_kwh = 3547.3, 821.8   # 暖房期間 総合空調負荷 / 消費電力量
    assert abs(res.cooling.total_load_wh / 1e3 - CSTL_kwh) < 0.5
    assert abs(res.cooling.energy_wh / 1e3 - CSEC_kwh) < 0.5
    assert abs(res.heating.total_load_wh / 1e3 - HSTL_kwh) < 0.5
    assert abs(res.heating.energy_wh / 1e3 - HSEC_kwh) < 0.5
    apf_hand = (CSTL_kwh + HSTL_kwh) / (CSEC_kwh + HSEC_kwh)   # ≈ 4.533
    assert abs(res.apf - apf_hand) < 1e-3


# ---------------------------------------------------------------------------
# 現実的な機種での妥当性
# ---------------------------------------------------------------------------
def _typical_result() -> apf.APFResult:
    """2.8kW クラスの回転数制御形ルームエアコンを模した試験データ。"""
    cool = apf.CoolingTestData(
        capacity_full_35=2800, power_full_35=780,
        capacity_half_35=1400, power_half_35=300,
    )
    heat = apf.HeatingTestData(
        capacity_full_7=3600, power_full_7=920,
        capacity_half_7=1800, power_half_7=380,
        capacity_ext_f2=4200, power_ext_f2=1500,
    )
    return apf.calculate(cool, heat)


def test_typical_inverter_values_plausible():
    res = _typical_result()
    assert 3.0 < res.cooling.factor < 7.5    # CSPF
    assert 2.5 < res.heating.factor < 7.5    # HSPF
    assert 3.0 < res.apf < 7.5               # APF(家庭用エアコンの現実的範囲)


def test_inverter_beats_equivalent_fixed_speed():
    # 同じ定格性能なら、中間運転(高効率域)を使える回転数制御形が有利
    res_inv = _typical_result()
    cool_fix = apf.CoolingTestData(capacity_full_35=2800, power_full_35=780)
    heat_fix = apf.HeatingTestData(capacity_full_7=3600, power_full_7=920)
    res_fix = apf.calculate(cool_fix, heat_fix)
    assert res_inv.apf > res_fix.apf


def test_regions_present_in_tables():
    res = _typical_result()
    assert "断続(中間)" in set(res.cooling.table["領域"])
    assert "能力可変" in set(res.cooling.table["領域"])
    assert res.heating.table["着霜"].any()
    assert (~res.heating.table["着霜"]).any()


def test_custom_bins_and_load_line():
    # 特定負荷(B.1.9): 温度分布と負荷線パラメータを差し替えられる
    bins = {30: 100, 33: 50}
    data = apf.CoolingTestData(capacity_full_35=2800, power_full_35=780)
    res = apf.cspf(data, bins=bins, t0=24.0, t100=36.0)
    assert len(res.table) == 2
    assert res.total_load_wh > 0


def test_plot_renders(out_dir):
    res = _typical_result()
    apf.plot_seasonal(res.cooling).write_html(
        os.path.join(out_dir, "apf_cooling.html"), include_plotlyjs="cdn")
    apf.plot_seasonal(res.heating).write_html(
        os.path.join(out_dir, "apf_heating.html"), include_plotlyjs="cdn")


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):  # 中間能力だけで消費電力なし
        apf.CoolingTestData(2800, 780, capacity_half_35=1400)
    with pytest.raises(ValueError):
        apf.HeatingTestData(3600, 920, capacity_ext_f2=4200)


def test_results_inherit_resultbase():
    """SeasonalResult / APFResult は ResultBase(3層規約)で、str() で読める。"""
    from hvactools.results import ResultBase
    res = _typical_result()
    assert isinstance(res, ResultBase)
    assert isinstance(res.cooling, ResultBase)
    assert "APF" in str(res)                 # __str__ = summary() のテキスト
    assert "CSPF" in str(res.cooling)
