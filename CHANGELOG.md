# 変更履歴(CHANGELOG)

本プロジェクト `hvac-eng-toolkit`(パッケージ `hvactools`)の変更を記録します。
形式は [Keep a Changelog](https://keepachangelog.com/ja/1.1.0/) に準じ、バージョンは
[セマンティック バージョニング](https://semver.org/lang/ja/)に従います。
次版以降の変更は、この上に追記していきます。

## [1.0.0] - 2026-07-11 — 初版

空調・空質技術者のための実務計算・可視化ツールキットの初版。
Jupyter Lab / VS Code 上で、冷凍サイクルと湿り空気の計算・可視化から、機器選定・
通年評価・制御戦略の検討、そして開発・企画の意思決定支援までを一気通貫で行えます。
物性は CoolProp(冷媒)・PsychroLib(湿り空気)に委ねています。詳細は
[README.md](README.md)、仕様は [docs/SPEC.md](docs/SPEC.md)、設計背景は
[docs/DESIGN_RATIONALE.md](docs/DESIGN_RATIONALE.md)。

### 収録するもの
- **基盤**: 湿り空気(`moist_air` / `psychro_chart` / `condensation`)、
  冷凍サイクル(`cycle` / `cycle_two_stage` / `cycle_plot` / `performance_map` /
  `exergy`)、基盤ユーティリティ(`props`=CoolProp ラッパー(番兵値検証・
  飽和線 bubble/dew の明示)/ `validation`=入力検証 / `results`=Result 共通基底と
  判定 `Verdict` / `constants` / `plot_style`)。
- **快適・空質**: `comfort`(PMV/PPD・WBGT・ISO 7730 局所不快)、`ventilation`
  (CO2・Wells-Riley)、`filtration`、`cleanroom`。
- **負荷・室・機器**: `loads` / `insulation` / `room_model` / `solar`、
  `heat_exchanger` / `cooling_tower` / `hydronics` / `transport` / `sizing` /
  `thermal_storage`。
- **性能・エネルギー・環境・経済**: `apf`(JIS C 9612)/ `energy` / `units` /
  `staging` / `demand`、`lcc` / `refrigerant_env`。
- **制御・診断・計測**: `control`、`diagnosis` / `fdd` / `mv` /
  `reconciliation` / `uncertainty`、`weather`。
- **制御戦略サンドボックス `zonesim`**(パッケージ: core / strategies /
  scenarios / analysis / submodels / plots、依存は一方向): 温湿度連成の
  単一/2ゾーン+複数室内機で、制御則をユーザー関数として注入して戦略を
  横並び比較。以下の拡張 A〜P を内蔵:
  - 評価を深くする: **A** 通年 / **B** ロバスト性 / **C** 自動チューニング / **N** 感度分析
  - 物理を深くする: **D** 実機リアリズム / **E** 放射・MRT / **O** 局所快適 / **P** 成層
  - 機器の種類: **F** デシカント / **G** 気化冷却 / **H** 放射パネル / **I** 熱回収(ERV・VRF)
  - 評価軸: **J** 空質(IAQ) / **K** 一次エネ・CO2・エクセルギー / **L** LCC
  - 最適制御: **M** 真のMPC
  各拡張の設計方針・実測値・限界は [docs/EXTENSIONS.md](docs/EXTENSIONS.md)。
- **機会分析・意思決定支援 `opportunity`**: 根拠を明記した受入基準
  (`AcceptanceCriteria`)での合否判定、気候・用途セグメント×戦略のクロス評価、
  どの戦略でも基準を満たせない「未充足セグメント」の機会マップ、
  「指標→閾値→根拠→有効な機器仕様」の示唆と企画者向け自然文サマリーの自動生成。
- **横断**: `interactive`(冷凍サイクル・空調プロセス・CO2・機会分析の
  4ダッシュボード)/ `report` / `noise`。
- ノートブック 24 冊(全冊実行済み・静的表示用スナップショット付き)。

### 品質・規約
- **3層規約**: 「計算(物理量)→ 判定(受入基準との合否)→ 叙述(根拠付き
  サマリー)」。Result dataclass は `results.ResultBase` を継承、判定は
  `results.Verdict`(合否・ラベル・定量的理由・根拠の4点セット)に統一。
- pytest による回帰テスト 525 件(手計算アンカー・物理恒等式の閉合・
  外部規格値照合・単調性・ラウンドトリップ)、ruff によるコード規約チェック、
  GitHub Actions の CI(Python 3.10〜3.12+全ノートブック実行検証)。
- GitHub Pages(ノートブックの HTML 公開)と Binder(ブラウザ実行、
  日本語フォントは apt.txt で導入)に対応。
- 全モジュール・全関数に日本語 docstring。開発規約は [CLAUDE.md](CLAUDE.md)、
  理論・規格名→モジュールの索引は [docs/THEORY_INDEX.md](docs/THEORY_INDEX.md)
  (ソースから自動生成)。

[1.0.0]: #100---2026-07-11--初版
