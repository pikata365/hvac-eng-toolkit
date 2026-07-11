"""interactive のテスト(ダッシュボードの構築と初期計算)。

表示自体はブラウザが必要なためテストできないが、ウィジェットの構築と
初期 update()(計算+図生成)がエラーなく通ることを確認する。
"""

import ipywidgets

from hvactools.interactive import (cycle_explorer, psychro_explorer,
                                   ventilation_explorer)


def test_cycle_explorer_builds():
    assert isinstance(cycle_explorer(), ipywidgets.VBox)


def test_psychro_explorer_builds():
    assert isinstance(psychro_explorer(), ipywidgets.VBox)


def test_ventilation_explorer_builds():
    assert isinstance(ventilation_explorer(), ipywidgets.VBox)
