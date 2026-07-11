"""weather のテスト(気象データの読込・外気活用分析)。"""

import pytest

from hvactools import weather


@pytest.fixture(scope="module")
def wx():
    return weather.classify_air_modes(weather.synthetic_year())


def test_synthetic_year_shape(wx):
    assert len(wx) == 8760


def test_seasonal_pattern(wx):
    # 8月は1月より十分暑い(合成データの季節性)
    assert (wx[wx["month"] == 8]["tdb"].mean()
            > wx[wx["month"] == 1]["tdb"].mean() + 15)


def test_three_modes(wx):
    assert wx["モード"].nunique() == 3


def test_potential_summary_positive(wx):
    pot = weather.potential_summary(wx, airflow_m3h=6000)
    assert (pot["ポテンシャル [kWh]"] > 0).all()
    assert pot["時間数 [h]"].sum() > 0


def test_synthetic_bems_labels():
    bems = weather.synthetic_bems()
    assert set(bems["期間"]) == {"正常期間", "ドリフト発生後"}
    # ドリフト後は出口温度が高い(異常の作り込みが機能している)
    g = bems.groupby("期間")["tdb"].mean()
    assert g["ドリフト発生後"] > g["正常期間"]


def test_normalize_roundtrip():
    import pandas as pd

    raw = pd.DataFrame({"温度": [20.0, 25.0], "湿度": [50.0, 60.0]})
    df = weather.normalize(raw, tdb_col="温度", rh_col="湿度")
    assert list(df["tdb"]) == [20.0, 25.0]
    assert {"w", "w_g", "h", "month", "hour"} <= set(df.columns)
