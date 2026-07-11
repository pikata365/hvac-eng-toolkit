"""
validation — 入力検証ユーティリティ
=====================================

各モジュールに散在していた入力ガード(``if x <= 0: raise ValueError(...)``
の類)を定型化する基盤層モジュールです。

なぜこの層があるか(1年後の自分へ)
------------------------------------
- 同じ「正の値チェック」でもモジュールごとにメッセージの流儀が揺れ、
  **受け取った値が書かれていない**エラーが多かった(デバッグのたびに
  print を仕込む羽目になる)。ここで書式を統一する。
- いずれのヘルパーも**検証を通れば値をそのまま返す**ので、
  ``x = require_positive(x, "流量", "m³/h")`` のように代入と同時に使える。
- 例外型はすべて ``ValueError``(既存コード・既存テストとの互換)。

メッセージ書式
--------------
    「{name} ({unit}) は正の値が必要です(受け取った値: {value})」
    「未知の {name} '{value}' です。有効値: [...]」

使い方
------
>>> from hvactools.validation import require_positive, require_in
>>> ach = require_positive(ach, "換気回数 ach", "回/h")
>>> mode = require_in(mode, "mode", ("water", "ice"))
"""

from __future__ import annotations


def _label(name: str, unit: str) -> str:
    """エラーメッセージ用の「名前 (単位)」ラベルを作る。"""
    return f"{name} ({unit})" if unit else name


def _fail(message: str, hint: str) -> None:
    """hint(補足説明)があれば付けて ValueError を送出する。"""
    raise ValueError(message + (f"。{hint}" if hint else ""))


def require_positive(value, name: str, unit: str = "", hint: str = ""):
    """値が正(> 0)であることを検証し、値をそのまま返す。

    Parameters
    ----------
    value : float
        検証する値。
    name : str
        エラーメッセージに使う変数の呼び名(例: "換気回数 ach")。
    unit : str, optional
        単位表示(例: "m³/h")。
    hint : str, optional
        メッセージ末尾に付ける補足(なぜ必要か・どうすればよいか)。

    Raises
    ------
    ValueError
        value <= 0(NaN 含む非正)の場合。
    """
    if not (value > 0):
        _fail(f"{_label(name, unit)} は正の値が必要です"
              f"(受け取った値: {value})", hint)
    return value


def require_nonnegative(value, name: str, unit: str = "", hint: str = ""):
    """値が 0 以上であることを検証し、値をそのまま返す。"""
    if not (value >= 0):
        _fail(f"{_label(name, unit)} は 0 以上の値が必要です"
              f"(受け取った値: {value})", hint)
    return value


def require_range(value, name: str, lo, hi, unit: str = "", hint: str = ""):
    """値が閉区間 [lo, hi] に入っていることを検証し、値をそのまま返す。"""
    if not (lo <= value <= hi):
        _fail(f"{_label(name, unit)} は {lo}〜{hi} の範囲で指定してください"
              f"(受け取った値: {value})", hint)
    return value


def require_in(value, name: str, allowed, hint: str = ""):
    """値が有効値の一覧に含まれることを検証し、値をそのまま返す。

    Parameters
    ----------
    value : Any
        検証する値。
    name : str
        変数の呼び名(例: "方位", "mode")。
    allowed : iterable
        有効値の一覧(dict を渡した場合はそのキーが有効値)。

    Raises
    ------
    ValueError
        有効値一覧に含まれない場合。メッセージに有効値の一覧を含める。
    """
    if value not in allowed:
        _fail(f"未知の {name} '{value}' です。有効値: {list(allowed)}", hint)
    return value
