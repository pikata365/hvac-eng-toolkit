"""lcc のテスト(ライフサイクルコスト比較)。"""

import os

from hvactools import lcc

_ALTS = {
    "標準機": dict(initial=8_000_000, annual_energy_kwh=50_000),
    "高効率機": dict(initial=11_000_000, annual_energy_kwh=38_000),
}


def test_crossover():
    res = lcc.compare(_ALTS, years=15, price_kwh=25, discount_rate=0.03)
    # 初年度は安価な標準機が有利、15年では高効率機が逆転
    assert res.table["標準機"].iloc[0] < res.table["高効率機"].iloc[0]
    assert res.table["高効率機"].iloc[-1] < res.table["標準機"].iloc[-1]


def test_zero_discount_is_simple_sum():
    res = lcc.compare(_ALTS, years=10, price_kwh=25, discount_rate=0.0)
    expected = 8_000_000 + 50_000 * 25 * 10
    assert abs(res.table["標準機"].iloc[-1] - expected) < 1


def test_replacement_cost_counted():
    alts = {"更新あり": dict(initial=1_000_000, annual_energy_kwh=0,
                             replacement_cost=500_000, replacement_every=5)}
    res = lcc.compare(alts, years=12, discount_rate=0.0)
    # 5年目と10年目に更新費が乗る
    assert abs(res.table["更新あり"].iloc[-1] - 2_000_000) < 1


def test_summary_has_crossover_year():
    res = lcc.compare(_ALTS, years=15, price_kwh=25, discount_rate=0.03)
    s = res.summary()
    row = s[s["案"] == "標準機"].iloc[0]
    assert row["最安案に逆転される年"] != "-"


def test_result_base_str():
    """LCCResult は ResultBase 継承(str() で summary が読める)。"""
    from hvactools.results import ResultBase

    res = lcc.compare(_ALTS, years=15, price_kwh=25, discount_rate=0.03)
    assert isinstance(res, ResultBase)
    assert "標準機" in str(res) and "高効率機" in str(res)


def test_plot_renders(out_dir):
    res = lcc.compare(_ALTS, years=15, price_kwh=25, discount_rate=0.03)
    lcc.plot_lcc(res).write_html(os.path.join(out_dir, "lcc.html"),
                                 include_plotlyjs="cdn")
