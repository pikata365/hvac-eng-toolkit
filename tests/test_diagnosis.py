"""diagnosis のテスト(実測値からのサイクル診断)。"""

import os

import pytest

from hvactools import CycleDiagnosis, RefrigerationCycle
from hvactools.results import ResultBase, Verdict


@pytest.fixture(scope="module")
def design():
    return RefrigerationCycle("R410A", 5, 45, superheat=5, subcool=5,
                              eta_isentropic=0.75)


def test_healthy_case_is_good(design):
    # 設計サイクル相当の測定値(絶対圧→ゲージ圧に変換して入力)
    diag = CycleDiagnosis(
        "R410A",
        p_suction=design.pt1.P_mpa - 0.101, t_suction=design.pt1.T_c,
        p_discharge=design.pt2.P_mpa - 0.101, t_discharge=design.pt2.T_c,
        t_liquid=design.pt3.T_c, t_ambient=35.0, design=design,
    )
    assert (diag.findings()["判定"] == "良好").all()
    # 逆算した断熱効率が設計値と一致する
    assert abs(diag.eta_isentropic - 0.75) < 0.02
    # verdict: 所見ゼロ → ○ 正常範囲(根拠=しきい値の要約つき)
    assert isinstance(diag, ResultBase)
    v = diag.verdict
    assert isinstance(v, Verdict)
    assert v.ok and v.label == "正常範囲" and v.reasons == ()
    assert "しきい値" in v.basis
    # summary() の末尾に判定行が入り、str() で読める
    s = diag.summary()
    assert s["項目"].iloc[-1] == "判定"
    assert "正常範囲" in str(diag)


def test_low_refrigerant_case_detected(design, out_dir):
    # 冷媒不足の模擬: 低圧低下・過熱度過大・過冷却度過小
    diag = CycleDiagnosis(
        "R410A",
        p_suction=0.70, t_suction=20.0,
        p_discharge=2.55, t_discharge=95.0,
        t_liquid=43.5, t_ambient=35.0, design=design,
    )
    f = diag.findings()
    assert (f["判定"] == "警告").any()
    assert f["所見"].str.contains("過熱度が過大").any()
    # verdict: 所見あり → ✗ 異常の疑い(reasons=所見の一覧)
    v = diag.verdict
    assert not v.ok and v.label == "異常の疑い"
    assert len(v.reasons) == len(f)              # 全所見が理由に載る
    assert any("過熱度が過大" in r for r in v.reasons)
    assert v.basis
    ax = diag.plot_ph()
    ax.figure.savefig(os.path.join(out_dir, "diagnosis_ph.png"), dpi=120,
                      bbox_inches="tight")


def test_invalid_measurements_raise():
    with pytest.raises(ValueError):  # 吸入圧 >= 吐出圧
        CycleDiagnosis("R410A", p_suction=2.0, t_suction=10,
                       p_discharge=1.0, t_discharge=80)
    with pytest.raises(ValueError):  # 過熱度が負(測定値矛盾)
        CycleDiagnosis("R410A", p_suction=0.83, t_suction=-20,
                       p_discharge=2.6, t_discharge=80)
