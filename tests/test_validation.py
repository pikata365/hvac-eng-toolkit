"""validation(入力検証ユーティリティ)のテスト。

各ヘルパーの合格(値がそのまま返ること)・不合格(ValueError)と、
エラーメッセージに 名前・単位・受け取った値・有効値一覧 が
含まれることを確認する。
"""

import math

import pytest

from hvactools.validation import (
    require_in,
    require_nonnegative,
    require_positive,
    require_range,
)


# ---------------------------------------------------------------------------
# require_positive
# ---------------------------------------------------------------------------
def test_require_positive_passes_and_returns_value():
    assert require_positive(1.5, "流量") == 1.5
    assert require_positive(1e-12, "流量") == 1e-12  # 微小でも正なら通る


def test_require_positive_rejects_zero_and_negative():
    with pytest.raises(ValueError):
        require_positive(0, "流量", "m³/h")
    with pytest.raises(ValueError):
        require_positive(-3, "流量", "m³/h")


def test_require_positive_rejects_nan():
    with pytest.raises(ValueError):
        require_positive(math.nan, "流量")


def test_require_positive_message_contents():
    with pytest.raises(ValueError, match=r"換気回数 ach") as ei:
        require_positive(-2, "換気回数 ach", "回/h")
    msg = str(ei.value)
    assert "(回/h)" in msg          # 単位
    assert "正の値" in msg           # 何が必要か
    assert "-2" in msg               # 受け取った値
    # 単位なしなら括弧を付けない
    with pytest.raises(ValueError) as ei2:
        require_positive(0, "eta")
    assert "eta は正の値" in str(ei2.value)


def test_require_positive_hint_is_appended():
    with pytest.raises(ValueError) as ei:
        require_positive(0, "UA", "kW/K", hint="完全断熱は時定数が発散するため非対応")
    assert "完全断熱" in str(ei.value)


# ---------------------------------------------------------------------------
# require_nonnegative
# ---------------------------------------------------------------------------
def test_require_nonnegative():
    assert require_nonnegative(0, "過熱度") == 0      # 0 は合格
    assert require_nonnegative(5.0, "過熱度") == 5.0
    with pytest.raises(ValueError) as ei:
        require_nonnegative(-0.1, "過熱度", "K")
    msg = str(ei.value)
    assert "0 以上" in msg and "-0.1" in msg and "(K)" in msg
    with pytest.raises(ValueError):
        require_nonnegative(math.nan, "過熱度")


# ---------------------------------------------------------------------------
# require_range(閉区間)
# ---------------------------------------------------------------------------
def test_require_range_closed_interval():
    assert require_range(0.5, "効率", 0, 1) == 0.5
    assert require_range(0, "効率", 0, 1) == 0    # 両端は含む
    assert require_range(1, "効率", 0, 1) == 1
    with pytest.raises(ValueError):
        require_range(1.0001, "効率", 0, 1)
    with pytest.raises(ValueError):
        require_range(-0.0001, "効率", 0, 1)
    with pytest.raises(ValueError):
        require_range(math.nan, "効率", 0, 1)


def test_require_range_message_contents():
    with pytest.raises(ValueError) as ei:
        require_range(1.5, "断熱効率 eta", 0, 1)
    msg = str(ei.value)
    assert "断熱効率 eta" in msg
    assert "0〜1" in msg            # 区間
    assert "1.5" in msg             # 受け取った値


# ---------------------------------------------------------------------------
# require_in(有効値一覧)
# ---------------------------------------------------------------------------
def test_require_in_passes_and_returns_value():
    assert require_in("water", "mode", ("water", "ice")) == "water"
    # dict を渡すとキーが有効値になる(loads.py の方位テーブルの使い方)
    table = {"S": 1, "N": 2}
    assert require_in("S", "方位", table) == "S"


def test_require_in_message_lists_allowed_values():
    with pytest.raises(ValueError) as ei:
        require_in("steam", "mode", ("water", "ice"))
    msg = str(ei.value)
    assert "'steam'" in msg                      # 受け取った値
    assert "water" in msg and "ice" in msg       # 有効値一覧
    assert "未知の mode" in msg


# ---------------------------------------------------------------------------
# 既存モジュールとの結合(移行後も ValueError のまま)
# ---------------------------------------------------------------------------
def test_migrated_guards_still_raise_valueerror():
    from hvactools import cleanroom, hydronics, room_model, thermal_storage

    with pytest.raises(ValueError):
        hydronics.required_flow_lpm(q_kw=100, delta_t=0.0)
    with pytest.raises(ValueError):
        cleanroom.predict_concentration(0, 30, 1e9)
    with pytest.raises(ValueError):
        thermal_storage.size_tank(800, mode="steam")
    with pytest.raises(ValueError):
        room_model.simulate(ua_kw_k=0.5, c_kj_k=20000, t_out=35, t_init=33,
                            setpoint=26, capacity_kw=-15, control="pid")
