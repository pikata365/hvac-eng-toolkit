"""
plot_style — 描画スタイルの共通設定
====================================

matplotlib / plotly で使う共通のスタイル(日本語フォント・配色)を
一箇所に集約したモジュールです。

なぜこのモジュールがあるか
--------------------------
- matplotlib は初期設定のままだと日本語が「豆腐(□)」になるため、
  OS にインストール済みの日本語フォントを自動検出して設定します。
- 配色をモジュール間で統一するため、意味ごとに色を定義しています
  (例: 冷凍サイクルの線は常に同じ色、飽和線は常に同じ色)。

使い方
------
>>> from hvactools.plot_style import set_japanese_font
>>> set_japanese_font()   # ノートブックの冒頭で1回呼べばよい

※ hvactools の各描画関数は内部で自動的に呼ぶため、通常は明示的に
   呼ぶ必要はありません。
"""

from __future__ import annotations

import matplotlib
from matplotlib import font_manager

# ---------------------------------------------------------------------------
# 配色の定義(意味ベースで固定。系列が増えても色を使い回さないこと)
# ---------------------------------------------------------------------------
COLORS = {
    # 冷凍サイクル関連
    "cycle": "#1f6feb",        # サイクルの線(青)
    "saturation": "#57606a",   # 飽和線(グレー)
    "isotherm": "#c9d1d9",     # 等温線などの補助線(薄いグレー)
    "point": "#cf222e",        # 状態点マーカー(赤)
    # 湿り空気線図関連
    "rh_line": "#8c959f",      # 相対湿度線(グレー)
    "enthalpy_line": "#c9d1d9",# 等比エンタルピー線(薄いグレー)
    "process": "#1f6feb",      # プロセス線(青)
    "state": "#cf222e",        # 状態点(赤)
    # 比較・感度分析用の系列色(固定順で使用する)
    "series": ["#1f6feb", "#cf222e", "#2da44e", "#bf8700", "#8250df", "#57606a"],
}

# 日本語フォントの候補(上から順に探す)。Windows / macOS / Linux を想定。
_JP_FONT_CANDIDATES = [
    "Meiryo",           # Windows 標準
    "Yu Gothic",        # Windows 標準
    "MS Gothic",        # Windows 旧標準
    "Hiragino Sans",    # macOS
    "Noto Sans CJK JP", # Linux (fonts-noto-cjk)
    "IPAexGothic",      # Linux (fonts-ipaexfont)
]

_font_configured = False  # 二重設定を避けるためのフラグ


def set_japanese_font(verbose: bool = False) -> str | None:
    """matplotlib に日本語フォントを設定する。

    OS にインストールされているフォントから候補リスト
    (Meiryo, Yu Gothic, ...)の先頭一致を探して設定します。
    見つからない場合は警告を表示し、デフォルトのまま
    (日本語が□で表示される)動作を続けます。

    Parameters
    ----------
    verbose : bool
        True のとき、採用したフォント名を表示する。

    Returns
    -------
    str or None
        採用したフォント名。見つからなければ None。
    """
    global _font_configured
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in _JP_FONT_CANDIDATES:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            # マイナス記号が豆腐になる問題への対処(日本語フォント使用時の定番設定)
            matplotlib.rcParams["axes.unicode_minus"] = False
            _font_configured = True
            if verbose:
                print(f"日本語フォントを設定しました: {name}")
            return name
    print(
        "警告: 日本語フォントが見つかりませんでした。"
        "図の日本語が正しく表示されない場合は、Meiryo / Noto Sans CJK JP 等を"
        "インストールしてください。"
    )
    return None


def ensure_japanese_font() -> None:
    """未設定の場合のみ日本語フォントを設定する(各描画関数から呼ばれる)。"""
    if not _font_configured:
        set_japanese_font()


def apply_clean_style(ax) -> None:
    """matplotlib の Axes に控えめなグリッド・枠線のスタイルを適用する。

    グラフの主役はデータであり、グリッドや枠は背景に退くべき、
    という方針を一箇所に集約しています。
    """
    ax.grid(True, color="#d0d7de", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8c959f")


# plotly 用の共通レイアウト設定(dict をそのまま update_layout に渡せる形)
PLOTLY_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Meiryo, Yu Gothic, Noto Sans CJK JP, sans-serif", size=13),
    hoverlabel=dict(font_size=13),
    margin=dict(l=70, r=30, t=60, b=60),
)

# グラフ上部・右寄せの横並び凡例(多くの図で共通に使う配置)。
# 使い方: fig.update_layout(..., legend=LEGEND_TOP)
LEGEND_TOP = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
