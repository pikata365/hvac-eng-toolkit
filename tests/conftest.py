"""pytest の共通設定。

- matplotlib をヘッドレス(Agg)で動かす(画面なしで図を生成できる)
- ``out_dir`` フィクスチャ: 図の出力先 tests/_output。
  テストは検証と同時に図のサンプルを書き出すので、環境構築後に
  ここを開けば各図の見た目を目視確認できる。

実行方法(リポジトリ直下で):
    .venv\\Scripts\\python.exe -m pytest            # 全テスト
    .venv\\Scripts\\python.exe -m pytest tests\\test_cycle.py -v   # 一部だけ
"""

import os

import matplotlib

matplotlib.use("Agg")  # 描画テストをヘッドレスで実行するため最初に設定

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def out_dir() -> str:
    """図の出力先ディレクトリ(tests/_output)を作成して返す。"""
    d = os.path.join(os.path.dirname(__file__), "_output")
    os.makedirs(d, exist_ok=True)
    return d
