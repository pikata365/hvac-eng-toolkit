"""GitHub Pages 用の静的サイトをノートブックから生成する。

各ノートブックを **plotly.js をインライン埋め込みするレンダラ(notebook)** で
再実行してから HTML 化するため、GitHub Pages 上で plotly 図がインタラクティブに動く。
併せて一覧ページ(index.html)を生成する。

使い方:
    python scripts/build_site.py                 # 全ノートブックをビルド
    python scripts/build_site.py notebooks/01_refrigeration_cycle.ipynb  # 指定のみ(検証用)

出力先は _site/(GitHub Actions がこのフォルダを Pages として公開する)。
注: plotly.js は各 HTML にインライン埋め込みする(ファイルは大きくなるが、閲覧時の
ネット接続に依存しない)。CDN 読み込みの 'notebook_connected' レンダラは plotly.py 6.x
で静的 HTML では描画されなくなるため**使わない**(下記 PREAMBLE のコメント参照)。
"""
from __future__ import annotations

import html as html_lib
import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor, TagRemovePreprocessor
from traitlets.config import Config

NB_DIR = Path("notebooks")
OUT_DIR = Path("_site")
# 実行時に plotly を「HTML にインライン埋め込み」で描画させ、日本語フォントも
# 設定する前置きセル。このセルは出力から除去する(タグ remove_cell)。
# 'notebook'(=plotly.js をインライン埋め込み)にするのが要点。'notebook_connected'
# は plotly.py 6.x で ESM(import "cdn…")を吐き、静的HTMLでは描画されないため使わない。
PREAMBLE = (
    "import plotly.io as pio\n"
    "pio.renderers.default = 'notebook'\n"
    "try:\n"
    "    from hvactools.plot_style import set_japanese_font\n"
    "    set_japanese_font()\n"
    "except Exception:\n"
    "    pass"
)
TIMEOUT = 900  # 1ノートブックあたりの実行上限 [秒]


def _exporter() -> HTMLExporter:
    """前置きセル(タグ remove_cell)を出力から除くよう設定した HTML エクスポータ。"""
    cfg = Config()
    cfg.TagRemovePreprocessor.remove_cell_tags = ("remove_cell",)
    cfg.TagRemovePreprocessor.enabled = True
    exp = HTMLExporter(config=cfg, embed_images=True)
    exp.register_preprocessor(TagRemovePreprocessor(config=cfg), enabled=True)
    return exp


def build_one(path: Path, exporter: HTMLExporter) -> None:
    """1ノートブックを再実行し HTML 化して _site/<name>.html に書き出す。"""
    nb = nbformat.read(path, as_version=4)
    preamble = nbformat.v4.new_code_cell(PREAMBLE)
    preamble.metadata["tags"] = ["remove_cell"]
    nb.cells.insert(0, preamble)
    ep = ExecutePreprocessor(timeout=TIMEOUT, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
    body, _ = exporter.from_notebook_node(nb)
    (OUT_DIR / f"{path.stem}.html").write_text(body, encoding="utf-8")


def title_of(path: Path) -> str:
    """最初の markdown 見出し(# …)をタイトルに使う。無ければファイル名。"""
    nb = nbformat.read(path, as_version=4)
    for c in nb.cells:
        if c.cell_type == "markdown":
            for line in c.source.splitlines():
                if line.lstrip().startswith("#"):
                    return line.lstrip("#").strip()
    return path.stem


def write_index(items: list[tuple[str, str]]) -> None:
    """ノートブック一覧の index.html を生成する。"""
    rows = "\n".join(
        f'      <li><a href="{stem}.html">{html_lib.escape(title)}</a> '
        f'<span class="file">{stem}.ipynb</span></li>'
        for stem, title in items
    )
    doc = f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>hvac-eng-toolkit — ノートブック集</title>
  <style>
    body {{ font-family: system-ui, "Segoe UI", sans-serif; max-width: 860px;
           margin: 2rem auto; padding: 0 1rem; line-height: 1.7; color: #1a1a1a; }}
    h1 {{ border-bottom: 2px solid #2a6; padding-bottom: .3rem; }}
    li {{ margin: .3rem 0; }}
    .file {{ color: #888; font-size: .85em; margin-left: .4rem; }}
    .note {{ background: #f4f7f5; border-left: 4px solid #2a6; padding: .8rem 1rem;
             border-radius: 4px; }}
    a {{ color: #178; }}
  </style>
</head>
<body>
  <h1>hvac-eng-toolkit — ノートブック集</h1>
  <p>空調・空質技術者のための実用計算・可視化ツールキット
     (<a href="https://github.com/pikata365/hvac-eng-toolkit">GitHub リポジトリ</a>)の
     ノートブックを、plotly のインタラクティブ図つきで公開しています。</p>
  <p class="note">スライダー式ダッシュボード(<code>03_interactive_dashboard</code>)は
     ライブカーネルが必要なため、この静的サイトでは操作できません。実際に動かすには
     リポジトリの Binder リンクをご利用ください。</p>
  <h2>ノートブック</h2>
  <ul>
{rows}
  </ul>
</body>
</html>
"""
    (OUT_DIR / "index.html").write_text(doc, encoding="utf-8")


def main() -> None:
    args = sys.argv[1:]
    targets = [Path(a) for a in args] if args else sorted(NB_DIR.glob("*.ipynb"))
    OUT_DIR.mkdir(exist_ok=True)
    exporter = _exporter()
    items: list[tuple[str, str]] = []
    for path in targets:
        print(f"building {path.name} ...", flush=True)
        build_one(path, exporter)
        items.append((path.stem, title_of(path)))
    write_index(items)
    print(f"done: {len(items)} notebooks -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
