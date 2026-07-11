"""performance_map のテスト(双二次式回帰)。"""

import os

import pytest

from hvactools import performance_map as pm


@pytest.fixture(scope="module")
def df():
    return pm.synthetic_test_data()


@pytest.fixture(scope="module")
def fit(df):
    return pm.fit_map(df, x1="外気温度", x2="室内湿球", y="COP")


def test_synthetic_data_grid(df):
    assert len(df) == 15  # 5水準 × 3水準


def test_fit_quality(fit):
    assert fit.r2 > 0.99


def test_predict_matches_measurement(df, fit):
    pred = fit.predict(35, 19)
    meas = df[(df["外気温度"] == 35) & (df["室内湿球"] == 19)]["COP"].iloc[0]
    assert abs(pred / meas - 1) < 0.02


def test_extrapolation_warns(fit, capsys):
    fit.predict(50, 20)  # 学習範囲(25〜43°C)の外
    assert "範囲外" in capsys.readouterr().out


def test_predict_scalar_returns_float(fit):
    # スカラー2つはスカラー(float)を返す
    y = fit.predict(35, 19)
    assert isinstance(y, float)


def test_predict_mixed_scalar_and_array(fit):
    # スカラーと配列の混在入力を正しくブロードキャスト(旧実装はクラッシュ
    # または先頭要素のみ返していた)
    import numpy as np
    x1 = np.array([30.0, 35.0, 40.0])
    y = fit.predict(x1, 19)               # x2 はスカラー
    assert y.shape == (3,)
    # 各要素が個別スカラー呼び出しと一致
    for i, v in enumerate(x1):
        assert abs(y[i] - fit.predict(float(v), 19)) < 1e-9
    # 2D 配列 × スカラーもブロードキャストできる
    X1 = np.array([[30.0, 35.0], [40.0, 43.0]])
    y2 = fit.predict(X1, 19)
    assert y2.shape == (2, 2)


def test_too_few_points_raise(df):
    with pytest.raises(ValueError):
        pm.fit_map(df.head(4), x1="外気温度", x2="室内湿球", y="COP")


def test_plot_renders(fit, out_dir):
    pm.plot_map(fit).write_html(os.path.join(out_dir, "perf_map.html"),
                                include_plotlyjs="cdn")
