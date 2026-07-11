"""
report — 分析結果のHTMLレポート出力
======================================

各モジュールの表(DataFrame)と図(plotly / matplotlib)を1枚のHTMLに
束ねるモジュールです。ノートブックを開けない相手(上司・顧客)への
共有や、定型報告の自動化に使います。

- 出力は**自己完結のHTMLファイル1つ**(plotly はCDN読み込み、
  matplotlib は PNG を base64 埋め込み)。ブラウザで開くだけで
  インタラクティブ図(ホバー・ズーム)も動く。
- 依存パッケージの追加なし。

使い方
------
>>> from hvactools import report
>>> rep = report.Report("○○ビル 空調診断レポート", author="設備部")
>>> rep.add_heading("1. 冷凍サイクル診断")
>>> rep.add_text("実測値から逆算した結果、過熱度過大の所見が得られた。")
>>> rep.add_table(diag.summary(), caption="逆算した運転状態")
>>> rep.add_figure(cyc.plot_ph_plotly(), caption="p-h線図")
>>> rep.save("diagnosis_report.html")
"""

from __future__ import annotations

import base64
import html
import io

import pandas as pd

_CSS = """
body { font-family: 'Meiryo','Yu Gothic',sans-serif; max-width: 960px;
       margin: 2em auto; padding: 0 1em; color: #1f2328; line-height: 1.7; }
h1 { border-bottom: 3px solid #1f6feb; padding-bottom: .3em; }
h2 { border-left: 6px solid #1f6feb; padding-left: .5em; margin-top: 2em; }
table { border-collapse: collapse; margin: 1em 0; font-size: 14px; }
th, td { border: 1px solid #d0d7de; padding: 4px 10px; text-align: right; }
th { background: #f6f8fa; }
.caption { color: #57606a; font-size: 13px; margin: .2em 0 1.2em; }
.meta { color: #57606a; font-size: 13px; }
.figure { margin: 1em 0; }
"""


class Report:
    """HTMLレポートのビルダー(add_* で部品を追加し save() で書き出す)。

    Parameters
    ----------
    title : str
        レポートのタイトル(ページ見出しとブラウザタブに使われる)。
    author : str
        作成者・部署名(省略可)。
    date : str
        日付の表示文字列(省略時は表示しない。再現性のため自動取得は
        しない方針 — 明示的に渡すこと)。
    """

    def __init__(self, title: str, author: str = "", date: str = ""):
        self.title = title
        self.author = author
        self.date = date
        self._parts: list[str] = []
        self._plotly_js_included = False

    # ------------------------------------------------------------------
    def add_heading(self, text: str, level: int = 2) -> "Report":
        """見出しを追加する(level: 2〜4)。"""
        level = min(max(level, 2), 4)
        self._parts.append(f"<h{level}>{html.escape(text)}</h{level}>")
        return self

    def add_text(self, text: str) -> "Report":
        """本文の段落を追加する(改行2つで段落分け)。"""
        for para in text.split("\n\n"):
            self._parts.append(f"<p>{html.escape(para).replace(chr(10), '<br>')}</p>")
        return self

    def add_table(self, df: pd.DataFrame, caption: str = "",
                  index: bool = False) -> "Report":
        """表(DataFrame)を追加する。"""
        self._parts.append(df.to_html(index=index, border=0))
        if caption:
            self._parts.append(f"<div class='caption'>{html.escape(caption)}</div>")
        return self

    def add_figure(self, fig, caption: str = "") -> "Report":
        """図を追加する(plotly Figure / matplotlib Figure・Axes に対応)。"""
        html_frag = None
        # plotly
        if hasattr(fig, "to_html"):
            include = "cdn" if not self._plotly_js_included else False
            html_frag = fig.to_html(full_html=False, include_plotlyjs=include,
                                    default_height=450)
            self._plotly_js_included = True
        else:
            # matplotlib(Axes が来たら Figure に遡る)
            mpl_fig = fig.figure if hasattr(fig, "figure") and fig.figure else fig
            if hasattr(mpl_fig, "savefig"):
                buf = io.BytesIO()
                mpl_fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                html_frag = (f"<img src='data:image/png;base64,{b64}' "
                             f"style='max-width:100%'>")
        if html_frag is None:
            raise TypeError("plotly Figure または matplotlib Figure/Axes を渡してください。")
        self._parts.append(f"<div class='figure'>{html_frag}</div>")
        if caption:
            self._parts.append(f"<div class='caption'>{html.escape(caption)}</div>")
        return self

    # ------------------------------------------------------------------
    def to_html(self) -> str:
        """レポート全体のHTML文字列を返す。"""
        meta = " / ".join(x for x in (self.author, self.date) if x)
        meta_html = f"<div class='meta'>{html.escape(meta)}</div>" if meta else ""
        return (
            "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
            f"<title>{html.escape(self.title)}</title>"
            f"<style>{_CSS}</style></head><body>"
            f"<h1>{html.escape(self.title)}</h1>{meta_html}"
            + "\n".join(self._parts)
            + "</body></html>"
        )

    def save(self, path: str) -> str:
        """HTMLファイルとして書き出し、パスを返す。"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_html())
        return path
