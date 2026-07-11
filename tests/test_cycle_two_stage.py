"""cycle_two_stage のテスト(二段圧縮エコノマイザサイクル)。"""

import os

import pytest

from hvactools import RefrigerationCycle, TwoStageCycle
from hvactools.cycle_two_stage import optimize_p_mid


@pytest.fixture(scope="module")
def ts():
    return TwoStageCycle("R410A", t_evap=-30, t_cond=40)


@pytest.fixture(scope="module")
def single():
    return RefrigerationCycle("R410A", -30, 40)


def test_two_stage_beats_single_at_high_lift(ts, single):
    assert ts.cop_cooling > single.cop_cooling


def test_lower_discharge_temp(ts, single):
    assert ts.discharge_temp < single.discharge_temp


def test_injection_ratio_above_one(ts):
    # 高段流量 = 低段流量 / (1 - x6) > 低段流量
    assert ts.m_high > 1.0


def test_optimal_pmid_near_geometric_mean():
    df = optimize_p_mid("R410A", -30, 40, n=15)
    best = df.loc[df["冷房COP [-]"].idxmax()]
    assert 0.6 < best["幾何平均比 Pm/√(PePc)"] < 1.4


def test_invalid_pmid_raises():
    with pytest.raises(ValueError):
        TwoStageCycle("R410A", -30, 40, p_mid=1e4)  # 蒸発圧未満


def test_x6_out_of_two_phase_raises():
    """状態6が二相域外(x6 が CoolProp 番兵値 -1)になる条件で ValueError。

    t_sat(p_mid) > t_cond − subcool = 30°C となる中間圧では、第一膨張弁
    出口が過冷却液のままで x6 が定義できない(m_high = 1/(1-x6) が破綻)。
    R410A の t_sat=30°C に対応する飽和圧は約 1.89 MPa なので、
    p_mid=1.95 MPa(t_sat≈31°C)では失敗しなければならない。
    """
    with pytest.raises(ValueError):
        TwoStageCycle("R410A", t_evap=0, t_cond=40, subcool=10, p_mid=1.95e6)


def test_optimize_pmid_no_contaminated_rows():
    """optimize_p_mid の結果に x6 二相域外の汚染行が混入しないこと。

    修正前は subcool=10 の条件で Pm≈1.886 MPa 以降の行が汚染され、
    COP が 4.232→4.681 へ不連続ジャンプして汚染行が「最適」に選ばれていた。
    修正後は (1) 中間飽和温度が t_cond − subcool = 30°C を超える行がなく、
    (2) COP 列の隣接差分に不連続ジャンプがない(なだらかな山)こと。
    """
    df = optimize_p_mid("R410A", 0, 40, subcool=10)
    # (1) 汚染行(状態6が二相域外になる中間圧)が残っていない
    assert (df["中間飽和温度 [°C]"] <= 30.0 + 1e-6).all()
    # (2) COP 曲線が滑らか(修正前のジャンプは +0.449。0.05 を閾値とする)
    diffs = df["冷房COP [-]"].diff().dropna().abs()
    assert (diffs < 0.05).all()
    # 最適点は幾何平均近傍(汚染行が最適に選ばれていた退行の再発防止)
    best = df.loc[df["冷房COP [-]"].idxmax()]
    assert 0.6 < best["幾何平均比 Pm/√(PePc)"] < 1.2


def test_optimize_pmid_all_fail_raises():
    """スキャン全点が失敗する条件では空 DataFrame の KeyError ではなく
    原因の分かる ValueError を送出すること。

    subcool=45(> t_cond − t_evap = 40)では、走査範囲のどの中間圧でも
    t_sat(p_mid) > t_cond − subcool となり状態6が二相域外 → 全点失敗。
    """
    with pytest.raises(ValueError):
        optimize_p_mid("R410A", 0, 40, n=10, subcool=45)


def test_compare_table_labels_and_signs(ts, single):
    """compare_with_single_stage の比較行が列ごとに適切なラベル・符号を持つこと。

    修正前は「改善率 [%]」1行に % と温度差 [K] が混在し、圧縮動力は
    負=改善・COP は正=改善と符号規約も混在していた。
    """
    df = ts.compare_with_single_stage()
    # 行が分かれている
    assert "差(二段−単段)" in df.index
    assert "COP改善率 [%](正=改善)" in df.index
    assert "動力削減率 [%](正=改善)" in df.index
    # -30/40°C の高圧力比条件では二段が有利 → 改善率は正に統一されている
    assert df.loc["COP改善率 [%](正=改善)", "冷房COP [-]"] > 0
    assert df.loc["動力削減率 [%](正=改善)", "圧縮動力 [kW]"] > 0
    # 吐出温度の改善率セルは "-"(温度差は差分行の [K] で表す)
    assert df.loc["COP改善率 [%](正=改善)", "吐出温度 [°C]"] == "-"
    # 差分行は単純な「二段 − 単段」(吐出温度は二段の方が低い=負)
    assert df.loc["差(二段−単段)", "吐出温度 [°C]"] < 0
    assert df.loc["差(二段−単段)", "冷房COP [-]"] == pytest.approx(
        ts.cop_cooling - single.cop_cooling, abs=1e-3)


def test_plot_renders(ts, out_dir):
    ax = ts.plot_ph()
    ax.figure.savefig(os.path.join(out_dir, "two_stage_ph.png"), dpi=120,
                      bbox_inches="tight")
