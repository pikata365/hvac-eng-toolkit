"""noise のテスト(dB合成・距離減衰・NC曲線)。"""

import os

import pytest

from hvactools import noise


def test_db_sum_doubles_plus_3db():
    assert abs(noise.db_sum([60, 60]) - 63.01) < 0.01


def test_db_subtract():
    total = noise.db_sum([60, 55])
    assert abs(noise.db_subtract(total, 55) - 60) < 0.01
    with pytest.raises(ValueError):
        noise.db_subtract(50, 55)  # 合成値 < 暗騒音


def test_distance_doubling_minus_6db():
    d = (noise.distance_attenuation(80, 10)
         - noise.distance_attenuation(80, 20))
    assert abs(d - 6.02) < 0.01


def test_nc_rating_exact_curve():
    levels = dict(zip(noise.OCTAVE_BANDS, noise.NC_CURVES[35]))
    assert noise.nc_rating(levels) == 35


def test_nc_rating_one_band_over():
    levels = dict(zip(noise.OCTAVE_BANDS, noise.NC_CURVES[35]))
    levels[500] += 1  # 1バンド超過 → 次の曲線
    assert noise.nc_rating(levels) == 40


def test_judge_nc_pass_and_fail():
    """judge_nc の合否両側。NC-35 の曲線そのもの vs 目標 NC-35 / NC-30。"""
    levels = dict(zip(noise.OCTAVE_BANDS, noise.NC_CURVES[35]))
    ok = noise.judge_nc(levels, target_nc=35)
    assert ok.ok and "NC曲線" in ok.basis           # 根拠(Beranek 接線判定)
    ng = noise.judge_nc(levels, target_nc=30)       # 1ランク厳しい目標では不合格
    assert not ng.ok
    assert "超過" in ng.reasons[0] and ng.basis


def test_judge_nc_dominant_band():
    """支配バンド(超過が最大の帯域)と超過 dB が理由に載る。"""
    levels = dict(zip(noise.OCTAVE_BANDS, noise.NC_CURVES[35]))
    levels[500] += 4                                # 500 Hz だけ 4 dB 超過
    v = noise.judge_nc(levels, target_nc=35)
    assert not v.ok
    assert "500 Hz" in v.reasons[0] and "4 dB" in v.reasons[0]


def test_judge_nc_invalid_inputs():
    levels = dict(zip(noise.OCTAVE_BANDS, noise.NC_CURVES[35]))
    with pytest.raises(ValueError):
        noise.judge_nc(levels, target_nc=37)        # NC_CURVES にない値
    with pytest.raises(ValueError):
        noise.judge_nc({10: 40}, target_nc=35)      # 対象帯域なし


def test_plot_renders(out_dir):
    levels = dict(zip(noise.OCTAVE_BANDS, noise.NC_CURVES[35]))
    noise.plot_nc(levels, target_nc=35).write_html(
        os.path.join(out_dir, "nc_curve.html"), include_plotlyjs="cdn")
