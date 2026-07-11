"""
results — 計算結果の共通基底と判定(Verdict)の共通語彙
========================================================

「計算(物理量)→ 判定(受入基準との合否)→ 叙述(根拠付きサマリー)」の
3層規約(CLAUDE.md / docs/REBUILD_PROMPTS.md A章)を、全モジュールで
同じ形に揃えるための基盤モジュールです。

なぜこの層があるか
------------------
- 各モジュールが Result dataclass + summary() を独自実装しており、
  判定の表現(bool / "合格"文字列 / dict のコメント)がばらばらだった。
  判定を :class:`Verdict` に一本化すると、可視化・レポート・意思決定層
  (opportunity)が判定を機械的に扱える。
- summary() の**スキーマは強制しない**(負荷内訳と案別比較では自然な表の
  形が違う)。共通化するのは「summary() を持つこと」「__str__ で読めること」
  「判定は Verdict で表すこと」の3点だけ。

使い方
------
>>> from hvactools.results import ResultBase, Verdict
>>> @dataclass
... class MyResult(ResultBase):
...     value: float
...     verdict: Verdict | None = None
...     def summary(self) -> pd.DataFrame: ...

設計メモ(1年後の自分へ)
--------------------------
- ResultBase は意図的に「弱い」基底にしてある。強い基底(共通スキーマの
  強制)は案別比較表のような自然な表現を壊すため却下した。
- Verdict.reasons はタプル(イミュータブル)。判定は作った時点で確定させ、
  後から理由を書き足す運用を防ぐ。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# ---------------------------------------------------------------------------
# 判定(Verdict)— 合否と定量的な理由、根拠の4点セット
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """1件の判定。「合否・ラベル・定量的な理由・根拠」を必ず持つ。

    Attributes
    ----------
    ok : bool
        判定結果(True=合格・問題なし)。
    label : str
        表示ラベル。例: "合格" / "不合格" / "結露リスクあり" / "基準内"。
    reasons : tuple of str
        定量的な理由(不合格・リスク側で必須)。
        例: "快適時間率 68% < 目標 80%"。
    basis : str
        判定基準の根拠(規格・法規・慣行)。例: "建築物衛生法(CO2 1000 ppm)"。
        根拠のない判定を作らないための必須フィールド(空文字は原則禁止)。
    """

    ok: bool
    label: str
    reasons: tuple[str, ...] = ()
    basis: str = ""

    @property
    def mark(self) -> str:
        """記号1文字("○" / "✗")。表・図のラベルに使う。"""
        return "○" if self.ok else "✗"

    def __str__(self) -> str:
        text = f"{self.mark} {self.label}"
        if self.reasons:
            text += "(" + " / ".join(self.reasons) + ")"
        return text

    def as_row(self) -> dict:
        """summary() の1行として使える dict(項目/値/単位 スキーマ)。"""
        note = f" — {' / '.join(self.reasons)}" if self.reasons else ""
        return {"項目": "判定", "値": f"{self.mark} {self.label}{note}", "単位": "-"}


def all_ok(verdicts) -> bool:
    """複数判定の総合(すべて合格なら True)。"""
    return all(v.ok for v in verdicts)


# ---------------------------------------------------------------------------
# 計算結果の共通基底
# ---------------------------------------------------------------------------


class ResultBase:
    """計算結果 dataclass の共通基底(叙述層の規約)。

    ※ 意図的に dataclass にしていない: frozen な Result dataclass は
    非 frozen の dataclass 基底を継承できないため、プレーンクラスにして
    frozen / 非 frozen のどちらのサブクラスも許す。

    サブクラスの契約:

    - :meth:`summary` を実装する(pandas.DataFrame を返す。スキーマは自由)。
    - 判定を持つ場合はフィールド名 ``verdict``(単数)または
      ``verdicts``(複数)で :class:`Verdict` を持つ。

    基底が提供するもの:

    - ``__str__`` — summary() のテキスト表現(print で読める)。
    - :meth:`verdict_rows` — verdict / verdicts を summary() の行 dict に
      変換するヘルパー(項目/値/単位 スキーマの表で使う)。
    """

    def summary(self) -> pd.DataFrame:
        raise NotImplementedError(
            f"{type(self).__name__} は summary() を実装してください(3層規約)"
        )

    def verdict_rows(self) -> list[dict]:
        """このResultが持つ判定を summary() 用の行 dict に変換する。"""
        rows = []
        v = getattr(self, "verdict", None)
        if isinstance(v, Verdict):
            rows.append(v.as_row())
        for v in getattr(self, "verdicts", ()) or ():
            if isinstance(v, Verdict):
                rows.append(v.as_row())
        return rows

    def __str__(self) -> str:
        return self.summary().to_string(index=False)


__all__ = ["Verdict", "ResultBase", "all_ok"]
