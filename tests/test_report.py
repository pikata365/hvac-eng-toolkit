"""report のテスト(HTMLレポート出力)。"""

import os

import pytest

from hvactools import RefrigerationCycle, report


def test_report_builds_and_saves(out_dir):
    cyc = RefrigerationCycle("R410A", 5, 45, capacity_kw=10)
    rep = report.Report("テストレポート", author="設備部", date="2026-07-09")
    rep.add_heading("1. サイクル計算")
    rep.add_text("標準条件での計算結果を示す。\n\n2段落目のテスト。")
    rep.add_table(cyc.summary(), caption="主要性能値")
    rep.add_figure(cyc.plot_ph_plotly(), caption="p-h線図(plotly)")
    rep.add_figure(cyc.plot_ph(), caption="p-h線図(matplotlib)")
    path = rep.save(os.path.join(out_dir, "sample_report.html"))

    html_text = open(path, encoding="utf-8").read()
    assert "テストレポート" in html_text
    assert "冷房COP" in html_text          # 表が埋め込まれている
    assert "plotly" in html_text.lower()   # plotly 図
    assert "data:image/png;base64" in html_text  # matplotlib 図


def test_plotly_js_included_once(out_dir):
    import plotly.graph_objects as go

    rep = report.Report("t")
    rep.add_figure(go.Figure())
    rep.add_figure(go.Figure())
    html_text = rep.to_html()
    assert html_text.count("cdn.plot.ly") <= 1  # CDN読み込みは1回だけ


def test_invalid_figure_raises():
    rep = report.Report("t")
    with pytest.raises(TypeError):
        rep.add_figure("これは図ではない")


def test_html_escaping():
    rep = report.Report("<script>alert(1)</script>")
    assert "<script>alert" not in rep.to_html()
