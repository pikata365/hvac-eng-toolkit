"""uncertainty のテスト(測定不確かさの伝播)。"""

import os

import pytest

from hvactools import uncertainty as unc


@pytest.fixture(scope="module")
def result():
    return unc.capacity_uncertainty(
        airflow_m3h=(6000, 120),
        tdb_in=(27.0, 0.1), twb_in=(19.0, 0.15),
        tdb_out=(14.0, 0.1), twb_out=(13.0, 0.15),
    )


def test_capacity_sensible(result):
    assert 20 < result.value < 60  # 6000 m³/h 級の能力として妥当


def test_contributions_sum_to_100(result):
    assert result.u_combined > 0
    assert abs(result.contributions["寄与率 [%]"].sum() - 100) < 1


def test_linear_propagation_analytic():
    # 線形関数 y = 0.01x なら u(y) = 0.01·u(x)(解析解との一致)
    res = unc.propagate(lambda x: x * 0.01, {"x": (6000, 120)})
    assert abs(res.u_combined - 1.2) < 1e-3


def test_combined_and_expanded_analytic():
    # 既知の解析例 y = a + b(感度係数はどちらも 1)の伝播則:
    #   u_y = √(u_a² + u_b²)。u_a=0.3, u_b=0.4 なら
    #   u_y = √(0.09+0.16) = 0.5、拡張不確かさ U = k·u = 2×0.5 = 1.0。
    res = unc.propagate(lambda a, b: a + b,
                        {"a": (10.0, 0.3), "b": (20.0, 0.4)})
    assert abs(res.value - 30.0) < 1e-9
    assert abs(res.u_combined - 0.5) < 1e-9     # 合成標準不確かさ(手計算)
    assert abs(res.u_expanded - 1.0) < 1e-9     # 拡張不確かさ(k=2, 手計算)


def test_cop_uncertainty_includes_power():
    res = unc.capacity_uncertainty(
        airflow_m3h=(6000, 120),
        tdb_in=(27.0, 0.1), twb_in=(19.0, 0.15),
        tdb_out=(14.0, 0.1), twb_out=(13.0, 0.15),
        power_kw=(8.2, 0.041),
    )
    assert res.name == "COP"
    assert "消費電力 [kW]" in set(res.contributions["要因"])


def test_result_base_str(result):
    """UncertaintyResult は ResultBase 継承(str() で summary が読める)。"""
    from hvactools.results import ResultBase

    assert isinstance(result, ResultBase)
    assert "拡張不確かさ" in str(result)


def test_plot_renders(result, out_dir):
    unc.plot_budget(result).write_html(
        os.path.join(out_dir, "unc_budget.html"), include_plotlyjs="cdn")
