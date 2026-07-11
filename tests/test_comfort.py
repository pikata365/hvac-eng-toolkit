"""comfort のテスト(PMV/PPD・WBGT)。"""

import os


from hvactools import comfort, weather


def test_pmv_matches_iso7730_reference():
    # ISO 7730 の検証ケース: ta=tr=22°C, v=0.1, rh=60%, 1.2met, 0.5clo → PMV −0.75
    r = comfort.pmv_ppd(22, vel=0.1, rh=60, met=1.2, clo=0.5)
    assert abs(r["PMV"] - (-0.75)) <= 0.02
    assert abs(r["PPD [%]"] - 17.0) <= 1.0


def test_pmv_monotonic_in_temperature():
    vals = [comfort.pmv_ppd(t, vel=0.1, rh=50, met=1.1, clo=0.5)["PMV"]
            for t in (20, 24, 28)]
    assert vals[0] < vals[1] < vals[2]


def test_ppd_minimum_at_neutral():
    # ISO 7730 の PPD 式: PPD = 100 − 95·exp(−0.03353·PMV⁴ − 0.2179·PMV²)。
    # PMV=0 で下限 5%(=100−95)になり、暑い側・寒い側どちらへ振れても増える。
    import numpy as np

    def iso_ppd(pmv):
        return 100.0 - 95.0 * np.exp(-0.03353 * pmv ** 4 - 0.2179 * pmv ** 2)

    # ほぼ中立になる条件では PMV≈0・PPD≈5%(式の最小値)を再現する
    neutral = comfort.pmv_ppd(24.7, vel=0.1, rh=50, met=1.1, clo=0.6)
    assert abs(neutral["PMV"]) < 0.1
    assert abs(neutral["PPD [%]"] - 5.0) < 0.3          # PMV=0 → PPD=5%(手計算)

    # 暑い側(28°C)・寒い側(21°C)へ振ると PPD は中立より必ず増える
    warm = comfort.pmv_ppd(28, vel=0.1, rh=50, met=1.1, clo=0.6)
    cold = comfort.pmv_ppd(21, vel=0.1, rh=50, met=1.1, clo=0.6)
    assert warm["PMV"] > 0 and cold["PMV"] < 0
    assert warm["PPD [%]"] > neutral["PPD [%]"]
    assert cold["PPD [%]"] > neutral["PPD [%]"]
    # 返り値の PPD が ISO 7730 式(PMV→PPD)と整合していることを独立に検証
    for r in (neutral, warm, cold):
        assert abs(r["PPD [%]"] - iso_ppd(r["PMV"])) < 0.3


def test_judge_comfort_pass_and_fail():
    """judge_comfort の合否両側。カテゴリB: |PMV|≤0.5(ISO 7730 表A.1)。"""
    ok = comfort.judge_comfort(0.3, category="B")
    assert ok.ok and "ISO 7730" in ok.basis
    assert "0.30" in ok.reasons[0]                 # 実測 PMV が理由に載る
    ng = comfort.judge_comfort(0.9, category="B")
    assert not ng.ok and "暑い側" in ng.label
    assert "0.5" in ng.reasons[0] and ng.basis     # 閾値と根拠が非空
    cold = comfort.judge_comfort(-1.2, category="B")
    assert not cold.ok and "寒い側" in cold.label


def test_judge_comfort_categories():
    """カテゴリ A(0.2)/ B(0.5)/ C(0.7)の閾値(ISO 7730 表A.1)。"""
    import pytest
    pmv = 0.3
    assert not comfort.judge_comfort(pmv, "A").ok   # 0.3 > 0.2
    assert comfort.judge_comfort(pmv, "B").ok       # 0.3 ≤ 0.5
    assert comfort.judge_comfort(0.6, "C").ok       # 0.6 ≤ 0.7
    with pytest.raises(ValueError):
        comfort.judge_comfort(0.3, category="D")


def test_draught_rate_iso7730_reference():
    """ISO 7730 ドラフトリスク DR。t=24, v=0.15, Tu=40% → ≈13%。"""
    assert abs(comfort.draught_rate(24, 0.15, 40) - 12.9) < 0.5
    assert comfort.draught_rate(24, 0.03) == 0.0          # v<0.05 は 0
    # 寒い+高風速でドラフト増(単調)
    assert comfort.draught_rate(20, 0.30, 40) > comfort.draught_rate(24, 0.15, 40)


def test_vertical_and_floor_pd():
    """上下温度差・床温度の PD(ISO 7730)。"""
    assert abs(comfort.vertical_diff_pd(3) - 3.9) < 0.3
    assert comfort.vertical_diff_pd(6) > comfort.vertical_diff_pd(3)   # 差が大きい程不満
    # 床温度 PD は約25℃で最小(~6%)
    assert abs(comfort.floor_temp_pd(25) - 6.0) < 1.0
    assert comfort.floor_temp_pd(17) > comfort.floor_temp_pd(25)       # 冷たい床は不満増
    assert comfort.floor_temp_pd(33) > comfort.floor_temp_pd(25)       # 熱い床も不満増


def test_radiant_asymmetry_pd():
    """放射非対称 PD。冷たい壁より暖かい天井の方が同じ差で不満が大きい。"""
    import pytest
    assert (comfort.radiant_asymmetry_pd(15, "warm_ceiling")
            > comfort.radiant_asymmetry_pd(15, "cool_wall"))
    with pytest.raises(ValueError):
        comfort.radiant_asymmetry_pd(10, "bad_type")


def test_local_discomfort_dict():
    r = comfort.local_discomfort(22, 0.4, 40, dt_head_foot=2.5, floor_temp=21,
                                 radiant_asym=8)
    assert {"ドラフトリスク DR [%]", "上下温度差 PD [%]", "放射非対称 PD [%]",
            "床温度 PD [%]"}.issubset(r)
    assert r["ドラフトリスク DR [%]"] > 0                 # 22℃で0.4m/s はドラフト大


def test_clothing_and_airspeed_effects():
    base = comfort.pmv_ppd(26, vel=0.1, rh=50, met=1.1, clo=0.5)["PMV"]
    more_clo = comfort.pmv_ppd(26, vel=0.1, rh=50, met=1.1, clo=1.0)["PMV"]
    more_air = comfort.pmv_ppd(26, vel=0.5, rh=50, met=1.1, clo=0.5)["PMV"]
    assert more_clo > base   # 厚着 → 暑い側へ
    assert more_air < base   # 気流 → 涼しい側へ


def test_wbgt_values_and_risk():
    # 屋内式 WBGT = 0.7Twb + 0.3Tdb(黒球=乾球近似)は乾球より低い
    w = comfort.wbgt(32, 65)
    assert 25 < w < 32
    assert "厳重警戒" in comfort.wbgt_risk(28.5)
    assert comfort.wbgt_risk(35) == "危険(運動は原則中止)"
    assert comfort.wbgt_risk(15) == "ほぼ安全"


def test_wbgt_outdoor_formula():
    """屋外式 WBGT の重み係数(0.7·Twb + 0.2·Tg + 0.1·Tdb)を実値で固定する。

    黒球温度 Tg を省略すると Tg=Tdb になり屋内式と屋外式が数値的に一致して
    しまう(旧テスト `!= w or True` が常にパスしていた原因)。ここでは日射で
    黒球が乾球より高い(Tg=40 > Tdb=32)状況を明示的に与えて両式を分離する。
    """
    import psychrolib

    tdb, rh, tg = 32.0, 65.0, 40.0
    # Twb は通風湿球温度(psychrolib のプリミティブ。WBGT の重み係数とは独立)
    twb = psychrolib.GetTWetBulbFromRelHum(tdb, rh / 100.0, comfort.P_ATM)
    # 屋外式・屋内式の期待値を重み係数の式から独立に手計算(環境省/JIS Z 8504)
    expected_out = round(0.7 * twb + 0.2 * tg + 0.1 * tdb, 1)  # ≈ 29.7°C
    expected_in = round(0.7 * twb + 0.3 * tg, 1)               # ≈ 30.5°C
    assert comfort.wbgt(tdb, rh, t_globe=tg, outdoor=True) == expected_out
    assert comfort.wbgt(tdb, rh, t_globe=tg) == expected_in
    # 差の向き: 黒球が乾球より高いとき、黒球の重みが大きい屋内式(0.3)の方が
    # 屋外式(0.2)より高く出る(=屋外式は乾球で黒球の効きを薄める)。
    assert expected_in > expected_out


def test_annual_wbgt_hours():
    wx = weather.synthetic_year()
    df = comfort.annual_wbgt_hours(wx, outdoor=True)
    assert df["時間数 [h]"].sum() > 0
    assert set(df.columns) == {"区分", "時間数 [h]"}


def test_comfort_zone_plot(out_dir):
    fig = comfort.plot_comfort_zone(met=1.1, clo=0.5, vel=0.15)
    fig.write_html(os.path.join(out_dir, "comfort_zone.html"),
                   include_plotlyjs="cdn")


def test_comfort_table():
    df = comfort.comfort_table(
        {"現状": dict(tdb=26), "クールビズ": dict(tdb=28, vel=0.5)},
        rh=50, met=1.1, clo=0.5)
    assert len(df) == 2 and "PMV" in df.columns
