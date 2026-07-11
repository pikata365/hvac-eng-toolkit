"""insulation のテスト(放熱・防露・経済保温厚)。"""

import os

from hvactools import insulation as ins


def test_thicker_reduces_heat_loss():
    q25 = abs(ins.heat_loss(60, 25, 90, 20)["熱損失 [W/m]"])
    q50 = abs(ins.heat_loss(60, 50, 90, 20)["熱損失 [W/m]"])
    assert q50 < q25


def test_surface_temp_between_fluid_and_air():
    """保温表面温度は流体温度と外気温の間にある。"""
    t_s = ins.surface_temperature(60, 25, t_fluid=7, t_air=27)
    assert 7 < t_s < 27


def test_min_thickness_prevents_dew():
    """求めた最小厚で表面温度が露点以上になる。"""
    r = ins.min_thickness_for_dew(60, t_fluid=7, t_air=27, rh=70, margin_k=1.0)
    assert r["最小保温厚 [mm]"] is not None
    assert r["その時の表面温度 [°C]"] >= r["露点 [°C]"] + 1.0 - 0.5


def test_thicker_insulation_raises_cold_surface_temp():
    """冷配管では厚くするほど表面温度が室温に近づく(結露しにくい)。"""
    t_thin = ins.surface_temperature(60, 10, 7, 27)
    t_thick = ins.surface_temperature(60, 40, 7, 27)
    assert t_thick > t_thin


def test_economic_thickness_minimizes_total():
    res = ins.economic_thickness(60, 90, 20, cop=0.85)
    # 最適厚で合計コストが最小
    row = res.table.loc[res.table["保温厚 [mm]"] == res.optimal_mm]
    assert row["合計コスト [円/m]"].iloc[0] == res.table["合計コスト [円/m]"].min()


def test_cop_semantics_boiler_efficiency():
    """cop は「割る」係数(annual_kwh=熱損失/cop)。ボイラ効率 η はそのまま

    cop に与える(1/η ではない)。η を小さくすると必要燃料が増え、熱損失
    コストは増える(∝ 1/cop)ことを確認する(docstring修正の裏付け)。
    """
    hi = ins.economic_thickness(60, 90, 20, cop=0.9)
    lo = ins.economic_thickness(60, 90, 20, cop=0.6)
    # 同じ保温厚で比較(先頭行)。効率0.6の方が熱損失コストが高い
    c_hi = hi.table["熱損失コスト [円/m]"].iloc[0]
    c_lo = lo.table["熱損失コスト [円/m]"].iloc[0]
    assert c_lo > c_hi
    # 比はほぼ cop の逆比(0.9/0.6)
    assert abs(c_lo / c_hi - 0.9 / 0.6) < 0.02


def test_economic_summary_schema():
    """EconomicResult.summary() は 項目/値/単位 形式で経済厚とコストを叙述する。"""
    from hvactools.results import ResultBase

    res = ins.economic_thickness(60, 90, 20, cop=0.85, years=10)
    assert isinstance(res, ResultBase)
    df = res.summary()
    assert list(df.columns) == ["項目", "値", "単位"]
    opt_row = df[df["項目"] == "経済保温厚"].iloc[0]
    assert opt_row["値"] == res.optimal_mm and opt_row["単位"] == "mm"
    # 合計コスト行は table の最小値と一致
    total = df[df["項目"].str.startswith("合計コスト")]["値"].iloc[0]
    assert total == res.table["合計コスト [円/m]"].min()
    # 年間コスト = 累計 / 年数
    annual = df[df["項目"] == "年間熱損失コスト"]["値"].iloc[0]
    cum = df[df["項目"].str.startswith("熱損失コスト")]["値"].iloc[0]
    assert abs(annual - round(cum / 10, 0)) < 1e-9
    assert "経済保温厚" in str(res)               # ResultBase の __str__


def test_plot(out_dir):
    res = ins.economic_thickness(60, 90, 20, cop=0.85)
    fig = ins.plot_economic(res)
    fig.write_html(os.path.join(out_dir, "insulation_economic.html"))
