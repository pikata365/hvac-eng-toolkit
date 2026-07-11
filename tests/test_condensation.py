"""condensation のテスト(結露リスク判定)。"""

import os

import pytest

from hvactools import MoistAirState
from hvactools import condensation as cond


@pytest.fixture(scope="module")
def room():
    return MoistAirState.from_rh(22, 50, name="室内(冬)")


def test_single_glass_condenses(room):
    # 単板ガラス(U=4.7)・外気0°C → 表面 10.5°C < 露点 11.1°C で結露
    ts = cond.surface_temp(t_in=22, t_out=0, u_value=4.7)
    r = cond.condensation_risk(room, ts)
    assert "結露" in r["判定"]
    assert r["余裕 [K]"] < 0
    # 判定層: verdict は不合格側で、理由に表面温度 vs 露点、根拠に飽和判定
    v = r["verdict"]
    assert not v.ok and v.label == "結露"
    assert "露点" in v.reasons[0]
    assert "表面温度 < 露点" in v.basis


def test_verdict_three_levels(room):
    """結露(余裕<0)/注意(<2K)/安全(≥2K)。ok は安全のみ True。

    しきい値 2K は condensation_risk の既定 margin_warn(モジュール docstring
    の「余裕 +2K 未満なら注意」の慣行値)。
    """
    tdp = room.tdp                                    # ≈ 11.1°C
    safe = cond.condensation_risk(room, tdp + 3.0)
    warn = cond.condensation_risk(room, tdp + 1.0)
    wet = cond.condensation_risk(room, tdp - 1.0)
    assert safe["verdict"].ok and safe["verdict"].label == "安全"
    assert not warn["verdict"].ok and "注意" in warn["verdict"].label
    assert not wet["verdict"].ok
    for r in (safe, warn, wet):
        assert r["verdict"].basis                     # 根拠は必ず非空
        assert r["判定"].startswith(r["verdict"].mark)  # 表示は記号+ラベル


def test_insulation_monotonic(room):
    # 断熱が良い(U値が小さい)ほど余裕が大きい
    rt = cond.risk_table(room, {"単板": 4.7, "ペア": 2.9, "Low-E": 1.7},
                         t_out=0)
    assert rt["余裕 [K]"].is_monotonic_increasing


def test_allowable_humidity_consistent(room):
    # 「許容RHまで下げれば結露しない」ことの自己整合性チェック
    ts = cond.surface_temp(22, 0, 2.9)
    r = cond.condensation_risk(room, ts)
    room_at_limit = MoistAirState.from_rh(22, r["許容相対湿度 [%]"])
    assert abs(room_at_limit.tdp - ts) < 0.2   # 露点 ≈ 表面温度になる


def test_direct_surface_temp_mode():
    # t_out を与えなければ値を表面温度として扱う(夏の配管など)
    attic = MoistAirState.from_rh(32, 70)
    rt = cond.risk_table(attic, {"冷水管(断熱欠損)": 8.0, "保温外面": 28.0})
    assert "結露" in rt[rt["部位"] == "冷水管(断熱欠損)"]["判定"].iloc[0]
    assert "安全" in rt[rt["部位"] == "保温外面"]["判定"].iloc[0]
    # 表(叙述層)には Verdict オブジェクト列は出さない(判定列で表す)
    assert "verdict" not in rt.columns


def test_plot_renders(room, out_dir):
    ax = cond.plot_risk_chart(room, {"単板ガラス": 4.7, "Low-Eペア": 1.7},
                              t_out=0, t_min=-5, t_max=35, w_max_g=20)
    ax.figure.savefig(os.path.join(out_dir, "condensation.png"), dpi=120,
                      bbox_inches="tight")
