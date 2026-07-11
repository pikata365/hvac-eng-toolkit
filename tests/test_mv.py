"""mv のテスト(チェンジポイント回帰による M&V)。"""

import os

import numpy as np
import pandas as pd
import pytest

from hvactools import mv
from hvactools.results import Verdict


@pytest.fixture(scope="module")
def billing():
    return mv.synthetic_billing()


@pytest.fixture(scope="module")
def model(billing):
    pre = billing[billing["期間"] == "改善前"]
    return mv.fit_baseline(pre, temp_col="平均気温", energy_col="電力量")


def test_recovers_true_model(model):
    # 合成データの真のモデルは 5P(Th=14, Tc=22, base=40)
    assert model.model_type == "5P"
    assert model.r2 > 0.9
    assert abs(model.beta[0] - 40.0) < 3.0
    assert abs(model.th - 14.0) < 2.5
    assert abs(model.tc - 22.0) < 2.5


def test_g14_quality_metrics(model):
    # ASHRAE G14 の月次目安(CV(RMSE)≤15%, |NMBE|≤5%)を満たす
    assert model.cvrmse <= 15.0
    assert abs(model.nmbe) <= 5.0


def test_savings_detected(billing, model):
    post = billing[billing["期間"] == "改善後"]
    res = mv.verify_savings(model, post)
    assert res["削減量"] > 0
    # 判定は Verdict(合否・理由・根拠の4点セット)で返る
    v = res["判定"]
    assert isinstance(v, Verdict)
    assert v.ok is True and v.reasons == ()
    assert "不確かさ" in v.basis                  # 判定根拠が明記される
    # 冷房勾配40%減 → 年間全体では数%程度の削減になるはず
    assert 0.5 < res["削減率 [%]"] < 20.0


def test_no_savings_when_unchanged(billing, model):
    # 改善前データを「改善後」として渡すと削減は不確かさに埋もれる
    pre = billing[billing["期間"] == "改善前"]
    v = mv.verify_savings(model, pre)["判定"]
    assert v.ok is False
    assert v.reasons and "不確かさ" in v.reasons[0]   # 定量的な理由つき


def test_explicit_model_types(billing):
    pre = billing[billing["期間"] == "改善前"]
    for mtype in ("2P", "3PC", "3PH", "5P"):
        m = mv.fit_baseline(pre, "平均気温", "電力量", model=mtype)
        assert m.model_type == mtype
        assert np.isfinite(m.predict(20.0))


def test_too_few_points_raise():
    df = pd.DataFrame({"t": [10, 20, 30], "e": [5, 4, 6]})
    with pytest.raises(ValueError):
        mv.fit_baseline(df, "t", "e")


def test_narrow_temp_range_skips_5p_without_crash():
    """気温レンジが狭く 5P のチェンジポイント格子が組めない場合でも、

    他モデル(2P など)にフォールバックしてクラッシュしない
    (旧実装は 5P の best=None を潰せず TypeError で落ちていた)。
    """
    # 気温がほぼ一定 → チェンジポイント格子が単一値になり 5P は th<tc の
    # 組が作れない。2P/3PC/3PH は成立する。
    df = pd.DataFrame({
        "t": [20.0, 20.05, 20.1, 19.95, 20.02, 20.08, 19.98, 20.03],
        "e": [40.0, 40.2, 40.1, 39.9, 40.05, 40.15, 39.95, 40.08],
    })
    m = mv.fit_baseline(df, "t", "e")     # 例外なく返る
    assert m.model_type in ("2P", "3PC", "3PH", "5P")
    assert np.isfinite(m.predict(20.0))


def test_plot_renders(billing, model, out_dir):
    post = billing[billing["期間"] == "改善後"]
    mv.plot_baseline(model, post_df=post).write_html(
        os.path.join(out_dir, "mv_baseline.html"), include_plotlyjs="cdn")
