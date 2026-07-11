# hvac-eng-toolkit 開発規約

空調・空質技術者のための実務計算・可視化ツールキット(hvactools + notebooks)。
規約の背景・設計判断の経緯は docs/REBUILD_PROMPTS.md(特に D・E 章)を参照。

## 開発環境
- 依存は `.venv` に隔離。コマンドは必ず `.\.venv\Scripts\python.exe` のように
  venv のインタプリタを明示して実行する(素の `python` を使わない)
- 依存の実体は pyproject.toml。requirements.txt は `-e .[notebook,dev]` の1行のみ
  (Binder がこれを読む。二重管理しない)

## 技術選定
- 物性は自作しない: 冷媒=CoolProp、湿り空気=PsychroLib。scipy 非依存
- 静的図(報告書向け)=matplotlib、インタラクティブ(検討向け)=plotly。
  体裁は plot_style.py、物性定数は constants.py に一元化

## モジュール構成
- 2層構造: 基盤層は理論・横断単位(moist_air / cycle / constants / plot_style /
  props / validation / results)、応用層は「実務の問い」単位(condensation=結露するか? 等)
- CoolProp の乾き度・飽和線・ゲージ圧変換は **props.py 経由のみ**
  (番兵値 Q=-1 の検証と bubble/dew の使い分けを1箇所に閉じ込めるため)
- 入力ガードは **validation.py のヘルパー**(require_positive 等)を使う
- 「計算(物理量)→ 判定(受入基準との合否)→ 叙述(根拠付きサマリー)」の
  3層規約: Result dataclass は results.ResultBase を継承し summary() を実装、
  判定は results.Verdict(合否・ラベル・定量的理由・根拠の4点セット)で表す。
  合否が自然に定義できない結果(選択・不確かさ等)には無理に判定を足さない
- 肥大化ルール: 約1,000行を超えるか問いがサブ問いに分解できたら、
  パッケージ(ディレクトリ)に昇格して分割する(実例: zonesim/)

## コーディング規約
- 全モジュール・全関数に日本語 docstring(Parameters / Returns / 根拠)。
  設計の迷い・却下案は「1年後の自分へ」のメモとしてモジュール冒頭に残す
- 単位: 表記は °C / kW / g/kg、CoolProp 呼び出しは SI(K / Pa / J)。
  DataFrame 列名・dict キーに単位を含める(例: "電力量 [kWh]")
- 不正入力・到達不能な仕様は黙って誤答を返さず、理由文付き ValueError
- 判定閾値には必ず出典・根拠をコメント(ISO / ASHRAE / JIS / 法規 / 慣行)。
  docstring に理論・規格名を書くと docs/THEORY_INDEX.md の索引に載る
  (再生成: `.\.venv\Scripts\python.exe scripts\build_theory_index.py`)

## 数値計算規約
- 数値積分は無条件安定な形(解析解・サブステップ分割)を優先。
  素の陽的オイラーは書かない
- 外部ライブラリの番兵値を信用しない(CoolProp の Q は二相域外で -1.0)
- 逆問題ソルバ(required_*)は収束後に残差を検証し、到達不能なら ValueError

## テスト規約
- 基本パターン: 手計算アンカー(導出コメント必須)・物理恒等式の閉合・単調性・
  逆関数ラウンドトリップ。本体と同じ式の再計算(トートロジー)は禁止
- golden 値には出典コメント必須。乱数は seed 固定。skip / xfail は原則使わない
- 変更後は `pytest -q` と `ruff check hvactools tests scripts` を両方通す

## notebook・公開インフラ
- notebook はコミット前に `jupyter nbconvert --to notebook --execute --inplace` で
  全セル実行済みにする。kernelspec は全冊 python3 で統一
- GitHub の静的表示は JS を実行しない: ipywidgets セルの直後に
  「静的表示用スナップショット」(matplotlib 静止画+説明 markdown)を必ず置く
- Binder は Linux コンテナ: 日本語フォントは apt.txt(fonts-noto-cjk)で入れる
