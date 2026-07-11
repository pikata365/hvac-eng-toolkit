"""staging のテスト(台数制御・IPLV)。"""

import os

from hvactools import staging

COP = lambda plr: -1.2 * plr ** 2 + 1.6 * plr + 4.0   # noqa: E731


def test_fewest_units_at_low_load():
    """低負荷では最少台数(1台)が最適(丸め比較のバグ回帰テスト)。"""
    d = staging.optimal_dispatch(3.0, 3, 300, COP)
    assert d["運転台数"] == 1


def test_more_units_at_high_load():
    d = staging.optimal_dispatch(700, 3, 300, COP)
    assert d["運転台数"] == 3


def test_capacity_shortage_raises():
    try:
        staging.optimal_dispatch(1000, 3, 300, COP)
        assert False
    except ValueError:
        pass


def test_switch_points_monotonic():
    pts = staging.switch_points(COP, 300, 3)
    loads = [p["切替負荷 [kW]"] for p in pts]
    assert loads == sorted(loads)
    assert len(pts) >= 1


def test_iplv_weights_sum_to_one():
    """IPLV の重み 0.01+0.42+0.45+0.12 = 1。全PLRで同一COPなら IPLV=そのCOP。"""
    const = staging.iplv(lambda plr: 5.0)
    assert abs(const["IPLV"] - 5.0) < 1e-9


def test_zero_load_all_stopped():
    """負荷0は全台停止(運転台数0・電力0)の正常結果を返す(ゼロ除算しない)。"""
    d = staging.optimal_dispatch(0.0, 3, 300, COP)
    assert d["運転台数"] == 0
    assert d["総電力 [kW]"] == 0.0


def test_nonpositive_cop_curve_message():
    """COP曲線が全域非正なら「容量不足」でなく実態のメッセージで ValueError。"""
    bad_cop = lambda plr: -1.0   # noqa: E731  全域で非正
    try:
        staging.optimal_dispatch(300, 3, 300, bad_cop)
        assert False
    except ValueError as e:
        assert "容量不足" not in str(e)   # 容量は足りている(実態はCOP異常)


def test_plot(out_dir):
    fig = staging.plot_staging(COP, 300, 3)
    fig.write_html(os.path.join(out_dir, "staging.html"))
