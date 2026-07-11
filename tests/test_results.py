"""results(計算結果の共通基底と判定)のテスト。"""

from dataclasses import dataclass

import pandas as pd
import pytest

from hvactools.results import ResultBase, Verdict, all_ok


def test_verdict_str_and_mark():
    ok = Verdict(True, "合格", basis="テスト基準")
    ng = Verdict(False, "不合格", reasons=("快適時間率 68% < 目標 80%",),
                 basis="ASHRAE 55 の 80% 受容")
    assert ok.mark == "○" and str(ok) == "○ 合格"
    assert ng.mark == "✗"
    assert "快適時間率 68%" in str(ng)          # 理由が文字列表現に含まれる


def test_verdict_is_immutable():
    v = Verdict(True, "合格", basis="根拠")
    with pytest.raises(AttributeError):
        v.ok = False                             # frozen dataclass


def test_verdict_as_row_schema():
    row = Verdict(False, "結露リスクあり", reasons=("余裕 -1.2 K",),
                  basis="表面温度 < 露点").as_row()
    assert row["項目"] == "判定" and "✗" in row["値"] and "余裕 -1.2 K" in row["値"]


def test_all_ok():
    v1 = Verdict(True, "合格", basis="a")
    v2 = Verdict(False, "不合格", basis="b")
    assert all_ok([v1]) and not all_ok([v1, v2])


@dataclass
class _DemoResult(ResultBase):
    value: float = 1.0
    verdict: Verdict | None = None

    def summary(self) -> pd.DataFrame:
        rows = [{"項目": "値", "値": self.value, "単位": "-"}]
        rows += self.verdict_rows()
        return pd.DataFrame(rows)


def test_resultbase_summary_and_str():
    res = _DemoResult(2.5, Verdict(True, "合格", basis="テスト"))
    df = res.summary()
    assert list(df["項目"]) == ["値", "判定"]     # verdict_rows が行に変換される
    assert "○ 合格" in str(res)                   # __str__ = summary のテキスト


def test_resultbase_requires_summary():
    @dataclass
    class _NoSummary(ResultBase):
        x: int = 0

    with pytest.raises(NotImplementedError):
        _NoSummary().summary()


def test_frozen_subclass_allowed():
    """frozen な Result も基底を継承できる(基底がプレーンクラスである根拠)。"""

    @dataclass(frozen=True)
    class _Frozen(ResultBase):
        x: float = 1.0

        def summary(self) -> pd.DataFrame:
            return pd.DataFrame([{"項目": "x", "値": self.x, "単位": "-"}])

    assert "x" in str(_Frozen())
