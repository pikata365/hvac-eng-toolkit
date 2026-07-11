# hvac-eng-toolkit

空調・空質技術者のための実用計算・可視化ツールキット(Python / Jupyter Lab)

冷凍サイクルの **p-h線図(モリエル線図)**、**湿り空気線図** の描画と、
**COP・圧縮動力・コイル負荷** などの実務計算を、Jupyter Lab 上で対話的に行えます。
可視化は報告書向けの静的な図(matplotlib)と、検討作業向けのインタラクティブな図
(plotly:ホバーで状態量を読める)の両方を用意しています。

| 機能                                            | モジュール                  | 静的図 | インタラクティブ図 |
| ----------------------------------------------- | --------------------------- | ------ | ------------------ |
| 冷凍サイクル計算(COP・圧縮動力・吐出温度 等)    | `hvactools.cycle`         | —     | —                 |
| p-h線図、COPマップ(感度分析)                    | `hvactools.cycle_plot`    | ✔     | ✔                 |
| 実測値からのサイクル診断(冷媒不足・凝縮器汚れ等の所見) | `hvactools.diagnosis` | ✔     | ✔                 |
| 湿り空気の状態量・プロセス(混合・冷却コイル・全熱交換器 等) | `hvactools.moist_air` | —     | —                 |
| 湿り空気線図(状態点・プロセス線・点群の重ね描き) | `hvactools.psychro_chart` | ✔     | ✔                 |
| 気象・BEMSデータ分析(外気冷房/全熱交換のポテンシャル) | `hvactools.weather`   | ✔     | ✔                 |
| CO2濃度・換気(必要換気量・時系列・汚染物質減衰) | `hvactools.ventilation`   | —     | ✔                 |
| 年間エネルギー(binメソッド・期間成績係数)       | `hvactools.energy`        | —     | ✔                 |
| 結露リスク(判定・許容湿度・線図可視化)          | `hvactools.condensation`  | ✔     | —                 |
| スライダー付きダッシュボード(条件を動かすと図と性能値が即時更新) | `hvactools.interactive` | —     | ✔(ipywidgets)   |
| 熱交換器設計(ε-NTU法: 能力・出口温度・必要UA) | `hvactools.heat_exchanger` | —     | ✔                 |
| 二段圧縮(エコノマイザ)サイクル・最適中間圧      | `hvactools.cycle_two_stage` | ✔    | —                 |
| 性能マップ回帰(試験データ→双二次式→等高線図)   | `hvactools.performance_map` | —    | ✔                 |
| 測定不確かさ(能力試験のバジェット分析)          | `hvactools.uncertainty`   | —     | ✔                 |
| 搬送動力(回転数制御 vs ダンパ絞りの比較)        | `hvactools.transport`     | —     | ✔                 |
| 騒音(dB合成・距離減衰・NC曲線評価)              | `hvactools.noise`         | —     | ✔                 |
| フィルタ・PM2.5(室内粉じん濃度・等級比較)       | `hvactools.filtration`    | —     | ✔                 |
| 室温応答(1R1C: 予冷時間・発停シミュレーション)  | `hvactools.room_model`    | —     | ✔                 |
| ライフサイクルコスト(現在価値比較・ペイバック)  | `hvactools.lcc`           | —     | ✔                 |
| JIS準拠 APF(JIS C 9612:2013 附属書B の CSPF/HSPF/APF) | `hvactools.apf`     | —     | ✔                 |
| 温熱快適性(PMV/PPD・快適域の線図表示・WBGT暑さ指数) | `hvactools.comfort` | —     | ✔                 |
| 冷却塔(湿球→出口水温、NTU逆算、補給水量)       | `hvactools.cooling_tower` | —  | ✔                 |
| M&V 効果検証(チェンジポイント回帰・削減量の有意判定) | `hvactools.mv`      | —     | ✔                 |
| 異常検知 FDD(スパイク・ドリフト・回帰残差)      | `hvactools.fdd`           | —     | ✔                 |
| サイジング(ダクト等摩擦法・冷媒配管の管径選定)  | `hvactools.sizing`        | —     | —                 |
| 単位換算(USRt・kcal/h・CFM・mmAq・一次エネルギー・CO2) | `hvactools.units`   | —     | —                 |
| HTMLレポート出力(表+図を自己完結HTMLに)        | `hvactools.report`        | —     | —                 |
| 設計熱負荷・U値(方位別ピーク負荷の積み上げ)     | `hvactools.loads`         | —     | ✔                 |
| エクセルギー損失分解(改善の効きどころ)          | `hvactools.exergy`        | —     | ✔                 |
| 冷媒の環境影響(GWP・CO2・TEWI・フロン法点検)    | `hvactools.refrigerant_env` | —   | ✔                 |
| 蓄熱・ピークシフト(槽容量・デマンド削減・経済効果) | `hvactools.thermal_storage` | — | ✔                 |
| 水搬送系・低ΔT症候群(搬送効率・変流量化)        | `hvactools.hydronics`     | —     | ✔                 |
| 太陽位置・傾斜面日射(庇の日除け効果)            | `hvactools.solar`         | —     | ✔                 |
| クリーンルーム清浄度(ISO 14644)                | `hvactools.cleanroom`     | —     | ✔                 |
| 保温設計(放熱・防露最小厚・経済保温厚)          | `hvactools.insulation`    | —     | ✔                 |
| 制御チューニング(FOPDT同定・IMC-PID・ハンチング) | `hvactools.control`      | —     | ✔                 |
| 熱源台数制御・負荷配分・IPLV                     | `hvactools.staging`       | —     | ✔                 |
| 電力デマンド分析(契約電力最適化・監視予測)      | `hvactools.demand`        | —     | ✔                 |
| 計測整合性診断(熱収支・粗大誤差検出)            | `hvactools.reconciliation` | —    | ✔                 |
| 空気感染リスク(Wells-Riley・必要換気量)         | `hvactools.ventilation`   | —     | ✔                 |
| **制御戦略サンドボックス**(温湿度連成・冷暖房・外気冷房・湿度厳格・2ゾーン) | `hvactools.zonesim` | — | ✔               |
| **機会分析・意思決定支援**(受入基準の合否・気候×用途クロス評価・機会マップ・示唆の自動生成) | `hvactools.opportunity` | — | ✔ |

物性計算は実績あるライブラリに委ねています:
冷媒物性は [CoolProp](http://www.coolprop.org/)、湿り空気物性は
[PsychroLib](https://github.com/psychrometrics/psychrolib)(ASHRAE 準拠)。

---

## オンラインで見る(インストール不要)

環境構築をせずに、ブラウザだけで中身を確認できます。

- **📊 ノートブック閲覧サイト(GitHub Pages)** …
  **<https://pikata365.github.io/hvac-eng-toolkit/>**
  全ノートブックを **plotly のインタラクティブ図つき**で公開しています(ホバーで数値表示・
  ズーム可)。まずはここを見るのが手軽です。
- **🚀 その場で実行(Binder)** …
  [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/pikata365/hvac-eng-toolkit/main?labpath=notebooks/03_interactive_dashboard.ipynb)
  スライダー式ダッシュボード(`03_interactive_dashboard`)など、**ライブカーネルが必要な
  対話操作**はこちらから(初回はコンテナ構築に数分かかります)。

> GitHub 上でノートブックを直接開くと、plotly 図とダッシュボードは空白になります
> (GitHub の表示は JavaScript を実行しないため)。動く図は上の Pages / Binder で見てください。

> **公開の初回設定(リポジトリ所有者向け)**: GitHub の **Settings → Pages** で
> 「Build and deployment」の **Source** を **「GitHub Actions」** に一度だけ設定してください。
> 以降は `main` へ push するたびに `.github/workflows/pages.yml` が全ノートブックを実行・
> HTML 化して自動公開します(`scripts/build_site.py`)。

---

## 1. セットアップ(初回のみ)

前提: Python 3.10 以上がインストールされていること(動作確認は 3.11.9)。

リポジトリ直下で PowerShell(またはコマンドプロンプト)を開き、以下を実行します。

```powershell
# 1) 仮想環境(venv)を作成 → 「.venv」フォルダができる
python -m venv .venv

# 2) hvactools 本体と依存パッケージをインストール
#    (開発モード: hvactools/ のソース編集が即座に反映される。
#     依存関係の定義は pyproject.toml にある)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3)(任意)この venv を Jupyter のカーネルとして登録
#    ノートブックは標準の「python3」カーネルを使う設定なので、venv 内の
#    Jupyter Lab(2-1 節の起動方法)から開けば登録なしでそのまま動く。
#    venv の外にある Jupyter から開きたい場合のみ、以下で名前付きカーネルを登録する。
.\.venv\Scripts\python.exe -m ipykernel install --user --name hvac-eng-toolkit --display-name "Python (hvac-eng-toolkit)"
```

> **社内プロキシ環境で SSL エラーが出る場合**は、以下のように
> `--trusted-host` を付けてください。
>
> ```powershell
> .\.venv\Scripts\python.exe -m pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
> ```

### 動作確認

```powershell
.\.venv\Scripts\python.exe -m pytest
```

`380 passed` のように全件パスすれば環境構築は完了です。あわせて
`tests\_output\` フォルダに各種の図のサンプル(PNG と HTML)が
生成されるので、開いて見た目を確認できます。
モジュール単位で実行したい場合は `-m pytest tests\test_cycle.py -v` のように
ファイルを指定します。

コード規約チェック(lint)は ruff で行います:

```powershell
.\.venv\Scripts\python.exe -m ruff check hvactools tests
```

> **CI について**: `.github/workflows/ci.yml` により、GitHub へ push /
> Pull Request するたびに Python 3.10〜3.12 で ruff と pytest が自動実行
> されます(GitHub の runner はクリーンなSSL環境のため `--trusted-host` は不要)。

## 2. 実行の仕方

Jupyter Lab(ブラウザ)と VS Code のどちらでも実行できます。好みの方を使ってください。

### 2-1. Jupyter Lab で実行する

```powershell
# 仮想環境の Jupyter Lab を起動(ブラウザが自動で開く)
.\.venv\Scripts\jupyter-lab.exe
```

起動したら、左のファイルブラウザから `notebooks/` を開き、
以下のノートブックを上から順にセル実行(Shift+Enter)してください。

| ノートブック                     | 内容                                                                         |
| -------------------------------- | ---------------------------------------------------------------------------- |
| `01_refrigeration_cycle.ipynb` | 冷凍サイクル計算、p-h線図、COP感度分析、冷媒比較、凝縮器汚れの影響試算       |
| `02_psychrometrics.ipynb`      | 湿り空気の状態量、混合・冷却コイル計算、湿り空気線図、外気導入率見直しの試算 |
| `03_interactive_dashboard.ipynb` | スライダー付きダッシュボード(条件を動かすと p-h線図/湿り空気線図と性能値が即時更新) |
| `04_cycle_diagnosis.ipynb`     | 実測値(圧力・温度)からのサイクル診断 — 冷媒不足・凝縮器汚れなどの所見と推奨アクション |
| `05_weather_erv_bems.ipynb`    | 気象データ×湿り空気線図 — 外気冷房・全熱交換器のポテンシャル、BEMS点群での異常発見 |
| `06_air_quality.ipynb`         | CO2濃度と換気 — 必要換気量、会議室シミュレーション、デマンド換気、汚染物質減衰 |
| `07_annual_energy.ipynb`       | binメソッドによる年間電力量・期間成績係数(APF風指標とJISとの関係の解説つき) |
| `08_condensation.ipynb`        | 結露リスク — 冬の窓・夏の冷水配管の判定、加湿上限の逆算、線図可視化 |
| `09_equipment_design.ipynb`    | 機器設計 — ε-NTU法の熱交換器計算、二段圧縮サイクルの採否判断 |
| `10_test_data_analysis.ipynb`  | 試験データ分析 — 性能マップ回帰(双二次式)、能力試験の測定不確かさ |
| `11_transport_and_noise.ipynb` | 搬送と騒音 — 回転数制御vsダンパ絞りの省エネ比較、NC曲線評価 |
| `12_pm25_room_lcc.ipynb`       | PM2.5とフィルタ、室温応答(予冷時間)、ライフサイクルコスト比較 |
| `13_jis_apf.ipynb`             | JIS C 9612 準拠の APF 計算 — 試験データ入力、負荷線と能力線の可視化、中間効率の感度検討 |
| `14_comfort_wbgt.ipynb`        | 温熱快適性 — クールビズのPMV検証、線図上の快適域、WBGT年間リスク時間 |
| `15_cooling_tower.ipynb`       | 冷却塔 — 湿球→冷却水温→チラーCOPの一気通貫、補給水量 |
| `16_mv_fdd.ipynb`              | 効果検証と異常検知 — ベースライン回帰と削減の有意判定、CUSUMドリフト検知 |
| `17_sizing_units_report.ipynb` | ダクト・冷媒配管サイジング、単位換算、HTMLレポート生成 |
| `18_design_loads.ipynb`        | 設計熱負荷 — U値、方位別ピーク負荷の積み上げ、エクセルギー損失分解、傾斜面日射 |
| `19_refrigerant_env.ipynb`     | 冷媒転換 — GWP・CO2換算・フロン法点検、TEWI(直接/間接)、一次エネルギー換算 |
| `20_storage_demand_hydronics.ipynb` | 蓄熱ピークシフト、電力デマンド最適化、水搬送系(低ΔT症候群・変流量化) |
| `21_iaq_cleanroom_insulation.ipynb` | 空気感染リスク(Wells-Riley)、クリーンルーム清浄度、保温設計(防露・経済厚) |
| `22_control_staging_reconciliation.ipynb` | 制御チューニング(FOPDT同定・IMC-PID)、熱源台数制御・IPLV、計測整合性診断 |
| `23_zonesim_control_strategies.ipynb` | **制御戦略サンドボックス** — 温湿度連成の室で制御戦略を比較、快適性×省エネのパレート、役割分担仮説の検証 |
| `24_product_opportunity.ipynb` | **機会分析ダッシュボード** — 受入基準で合否判定、気候×用途のクロス評価、未充足ニーズの機会マップ、技術者向け根拠+企画者向けサマリーの自動生成 |

> **カーネルについて**: ノートブックは標準の「**python3**」カーネルを使う設定です。
> 上記のとおり venv 内の Jupyter Lab(`.\.venv\Scripts\jupyter-lab.exe`)から開けば、
> python3 カーネル = この venv の Python なので、**そのまま実行できます**。
> venv の外にある Jupyter から開くと別の Python が使われて `ModuleNotFoundError` に
> なることがあります。その場合は venv の Jupyter Lab で開き直すか、メニューの
> Kernel → Change Kernel でセットアップ手順 3 で登録したカーネルを選んでください。

### 2-2. VS Code で実行する

VS Code はノートブック(.ipynb)をそのまま開いて実行できます。plotly の
インタラクティブ操作(ホバー・ズーム)もエディタ内で動作します。

**準備(初回のみ)**

1. 拡張機能をインストールする(左端のブロックのアイコン → 検索):
   - **Python**(Microsoft 製, `ms-python.python`)
   - **Jupyter**(Microsoft 製, `ms-toolsai.jupyter`)
2. メニューの **ファイル → フォルダーを開く** で、このリポジトリの
   フォルダ(README.md がある階層)を開く。
3. インタープリターを venv に切り替える:
   `Ctrl+Shift+P` → 「**Python: Select Interpreter**」→
   `.venv\Scripts\python.exe`(「Python 3.11 ('.venv')」のような表示)を選択。

**ノートブックの実行**

1. エクスプローラーから `notebooks/01_refrigeration_cycle.ipynb` を開く。
2. 右上の **カーネル選択**(「Select Kernel / カーネルの選択」)をクリックし、
   **Python Environments → .venv** を選ぶ
   (一覧に「Jupyter Kernel → Python (hvac-eng-toolkit)」が出る場合はそれでも可。
   どちらも同じ venv の Python を指す)。
3. あとは Jupyter Lab と同じく、セルを上から `Shift+Enter` で実行。

**スクリプト(動作確認など)の実行**

`Ctrl+@` でターミナルを開くと、インタープリター設定済みなら venv が
自動で有効化されます(プロンプトに `(.venv)` と表示される)。そのまま:

```powershell
python -m pytest
```

> VS Code のテストエクスプローラー(フラスコのアイコン)からも
> pytest を実行できます(初回に「テストを構成する」→ pytest → tests を選択)。

> **ヒント**: `.py` ファイル内に `# %%` と書くとセル区切りとして認識され、
> ノートブックを作らなくても「Interactive Window」でセル単位実行ができます。
> ちょっとした試算に便利です。

### 最短の使用例(ノートブックの新規セルで)

```python
from hvactools import RefrigerationCycle

cyc = RefrigerationCycle("R410A", t_evap=5, t_cond=45, capacity_kw=10)
cyc.summary()          # COP・圧縮動力などの一覧表
cyc.plot_ph_plotly()   # インタラクティブな p-h 線図
```

## 3. リポジトリ構成

```
.
├── README.md                  ← このファイル(セットアップ・実行方法)
├── CHANGELOG.md               ← 変更履歴(版ごとの追加・変更)
├── LICENSE                    ← ライセンス(MIT)
├── pyproject.toml             ← パッケージ定義(依存関係の実体はここ)
├── requirements.txt           ← pip install -r 用(中身は -e .[notebook,dev] の1行)
├── apt.txt                    ← Binder 用の OS パッケージ定義(日本語フォント)
├── .gitignore
├── .github/
│   └── workflows/             ← GitHub Actions(ci.yml: lint+テスト、pages.yml: Pages 公開)
├── scripts/
│   └── build_site.py          ← ノートブックを実行して HTML 化する Pages ビルドスクリプト
├── hvactools/                 ← 本体パッケージ
│   ├── __init__.py            ← パッケージ概要と公開API
│   ├── cycle.py               ← 冷凍サイクル計算(状態点・COP・感度分析・冷媒比較)
│   ├── cycle_plot.py          ← p-h線図・COPマップの描画
│   ├── diagnosis.py           ← 実測値からのサイクル診断(逆算+所見)
│   ├── moist_air.py           ← 湿り空気の状態量・プロセス計算(全熱交換器含む)
│   ├── psychro_chart.py       ← 湿り空気線図の描画(点群の重ね描き対応)
│   ├── weather.py             ← 気象・BEMSデータの読込と外気活用分析
│   ├── ventilation.py         ← CO2濃度・換気の計算(空質)
│   ├── energy.py              ← binメソッドによる年間エネルギー見積もり
│   ├── condensation.py        ← 結露リスクの判定と可視化
│   ├── heat_exchanger.py      ← ε-NTU法による熱交換器計算
│   ├── cycle_two_stage.py     ← 二段圧縮(エコノマイザ)サイクル
│   ├── performance_map.py     ← 試験データの性能マップ回帰
│   ├── uncertainty.py         ← 測定不確かさの伝播計算
│   ├── transport.py           ← ファン・ポンプの搬送動力
│   ├── noise.py               ← 騒音(dB合成・NC曲線)
│   ├── filtration.py          ← フィルタ・PM2.5濃度
│   ├── room_model.py          ← 室温応答(1R1C熱回路)
│   ├── lcc.py                 ← ライフサイクルコスト比較
│   ├── apf.py                 ← JIS C 9612 準拠の CSPF/HSPF/APF 計算
│   ├── comfort.py             ← 温熱快適性 PMV/PPD(ISO 7730)・WBGT
│   ├── cooling_tower.py       ← 冷却塔(ε-NTU蒸発冷却)
│   ├── mv.py                  ← M&V効果検証(チェンジポイント回帰)
│   ├── fdd.py                 ← 異常検知(MAD・CUSUM・回帰残差)
│   ├── sizing.py              ← ダクト・冷媒配管サイジング
│   ├── units.py               ← 単位換算
│   ├── report.py              ← HTMLレポート出力
│   ├── loads.py               ← 設計熱負荷・U値(方位別ピーク負荷)
│   ├── exergy.py              ← 冷凍サイクルのエクセルギー損失分解
│   ├── refrigerant_env.py     ← 冷媒の環境影響(GWP・CO2・TEWI・フロン法)
│   ├── thermal_storage.py     ← 蓄熱槽サイジング・ピークシフト運転
│   ├── hydronics.py           ← 水搬送系・低ΔT症候群・変流量化
│   ├── solar.py               ← 太陽位置・傾斜面日射・庇の日除け
│   ├── cleanroom.py           ← クリーンルーム清浄度(ISO 14644)
│   ├── insulation.py          ← 保温設計(放熱・防露・経済保温厚)
│   ├── control.py             ← 制御チューニング(FOPDT同定・IMC-PID)
│   ├── staging.py             ← 熱源台数制御・負荷配分・IPLV
│   ├── demand.py              ← 電力デマンド分析・契約電力最適化
│   ├── reconciliation.py      ← 計測整合性診断(データ・リコンシリエーション)
│   ├── zonesim/               ← 制御戦略サンドボックス(パッケージ: core/strategies/scenarios/analysis/submodels/plots)
│   ├── opportunity.py         ← 機会分析・意思決定支援(受入基準・機会マップ・示唆生成)
│   ├── interactive.py         ← スライダー付きダッシュボード(ipywidgets)
│   ├── props.py               ← CoolProp の薄いラッパー(番兵値検証・飽和線の使い分けを一元化)
│   ├── validation.py          ← 入力検証ユーティリティ(require_positive 等)
│   ├── results.py             ← 計算結果の共通基底(ResultBase)と判定の共通語彙(Verdict)
│   ├── constants.py           ← 共通の物性定数(水・空気の密度・比熱・潜熱等を一元管理)
│   └── plot_style.py          ← 日本語フォント・配色の共通設定
├── notebooks/                 ← Jupyter Lab 用デモ(ここから使い始める)
│   ├── 01_refrigeration_cycle.ipynb
│   ├── 02_psychrometrics.ipynb
│   ├── 03_interactive_dashboard.ipynb
│   ├── 04_cycle_diagnosis.ipynb
│   ├── 05_weather_erv_bems.ipynb
│   ├── 06_air_quality.ipynb
│   ├── 07_annual_energy.ipynb
│   ├── 08_condensation.ipynb
│   ├── 09_equipment_design.ipynb
│   ├── 10_test_data_analysis.ipynb
│   ├── 11_transport_and_noise.ipynb
│   ├── 12_pm25_room_lcc.ipynb
│   ├── ...(13〜22)
│   ├── 23_zonesim_control_strategies.ipynb
│   └── 24_product_opportunity.ipynb
├── docs/
│   ├── SPEC.md                ← モジュール仕様書(計算モデル・式・引数・制約)
│   ├── EXTENSIONS.md          ← zonesim 拡張 A〜P の設計方針と実装状況
│   ├── DESIGN_RATIONALE.md    ← 既存機能の設計背景(課題・設計判断・却下案・限界・検証)
│   ├── REBUILD_PROMPTS.md     ← 本プロジェクトを AI にゼロから作らせる場合のプロンプト・スキル集
│   └── THEORY_INDEX.md        ← 理論・規格名→モジュールの索引(scripts/build_theory_index.py で自動生成)
└── tests/                     ← pytest テスト(モジュールごとに1ファイル)
    ├── conftest.py            ← 共通設定(ヘッドレス描画・出力先)
    ├── test_cycle.py
    ├── test_moist_air.py
    ├── ...(モジュールごとの test_*.py・全525テスト)
    └── _output/               ← テストが生成する図のサンプル(git管理外)
```

## 4. ドキュメント

- **実行の仕方** … この README(上記 1〜2 章)
- **モジュール仕様** … [docs/SPEC.md](docs/SPEC.md)
  (計算モデルの前提、式の定義、引数と単位、制約事項、検証方法)
- **拡張機能の設計方針** … [docs/EXTENSIONS.md](docs/EXTENSIONS.md)
  (zonesim を深める・広げる別クラス機能 A〜P の設計方針と実装状況。A〜P はすべて実装済み)
- **既存機能の設計背景** … [docs/DESIGN_RATIONALE.md](docs/DESIGN_RATIONALE.md)
  (実装済み機能を「なぜこの形か」で振り返る。課題・設計判断・却下案・限界・検証をモジュール群単位で)
- **AI 開発プロンプト集** … [docs/REBUILD_PROMPTS.md](docs/REBUILD_PROMPTS.md)
  (本プロジェクトをゼロから AI に作らせる場合の規約・フェーズ別プロンプト・スキル・教訓)
- **理論・規格名の索引** … [docs/THEORY_INDEX.md](docs/THEORY_INDEX.md)
  (ISO 7730・ε-NTU・Wells-Riley 等の理論名からモジュールを引く。ソースから自動生成)
- **開発規約** … [CLAUDE.md](CLAUDE.md)(AI・人間共通のコーディング/テスト/数値計算規約)
- **変更履歴** … [CHANGELOG.md](CHANGELOG.md)(版ごとの追加・変更)
- **各関数の詳細** … 全モジュール・全関数に日本語 docstring を記載。
  ノートブック上で `help(RefrigerationCycle)` や `Shift+Tab` で参照可能。

### zonesim 拡張の地図(どの問いに、どの拡張を使うか)

制御戦略サンドボックス zonesim には評価・物理・機器・制御の 16 拡張(A〜P)があります。
「何を知りたいか」から引けるようにした早見表です(各拡張の実測値・限界は
[docs/EXTENSIONS.md](docs/EXTENSIONS.md)、使い方は [docs/SPEC.md](docs/SPEC.md) の zonesim 節)。

| 知りたいこと・やりたいこと | 使う拡張 | 主な API |
|---|---|---|
| 通年(標準年8760h)で勝つ戦略は | **A** 通年 | `office_year` / `annual_simulate` |
| 外れ日・ばらつきに強いか | **B** ロバスト性 | `robustness` / `compare_robustness` |
| その物件の最良「設定」は | **C** 自動チューニング | `tune` |
| その日の最良「運転」は(先読み) | **M** 真のMPC | `make_mpc_strategy` |
| どのパラメータを磨くべきか | **N** 感度分析 | `sensitivity`(oat/morris/sobol) |
| 過大能力の短サイクル・発停は | **D** 実機リアリズム | `sizing_sweep` / `t_target` モード |
| 冷たい窓・放射冷房の体感(MRT)は | **E** 放射・MRT | `RadiantUnit` / `mrt_enabled` |
| 冷やさず潜熱だけ抜きたい(潜顕分離) | **F** デシカント | `DesiccantUnit` |
| 圧縮機なしで冷やしたい(乾燥地) | **G** 気化冷却 | `EvaporativeUnit` |
| 放射パネル/床暖房の評価 | **H**(E と一体) | `RadiantUnit` |
| 換気負荷を回収したい / 同時冷暖房 | **I** 熱回収 | `erv_*` / `vrf_heat_recovery` |
| CO2・PM・感染リスクと省エネの両立 | **J** 空質(IAQ) | `iaq_enabled` / `strat_co2_dcv` |
| 一次エネ・CO2・エクセルギーで評価 | **K** 環境価値 | `primary_energy_mj`/`co2_kg`/`exergy` |
| 初期費に見合うか(投資回収) | **L** LCC | `lifecycle` / `simple_payback_years` |
| 気流の局所不快(ドラフト等) | **O** 局所快適 | `comfort.local_discomfort` / `draught_risk` |
| 置換換気の上下温度分布 | **P** 成層 | `simulate_stratified` |

> 系統で言うと、**評価を深くする**(A/B/C/N)、**物理を深くする**(D/E/O/P)、
> **機器の種類を増やす**(F/G/H/I)、**評価軸を増やす**(J/K/L)、**最適制御**(M)。

## 5. トラブルシューティング

| 症状                                       | 対処                                                                                                                                                                                                                 |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 図の日本語が □(豆腐)になる                | 日本語フォント(Meiryo 等)が無い環境。`hvactools/plot_style.py` の候補リストに手元のフォント名を追加                                                                                                                |
| pip install で SSL エラー                  | 上記の`--trusted-host` オプションを付ける                                                                                                                                                                          |
| `ModuleNotFoundError: hvactools`         | セットアップ手順 2(`pip install -r requirements.txt`)で hvactools 本体がインストールされていない。venv 上で再実行する                                                                                              |
| `ModuleNotFoundError: plotly` 等         | カーネルが venv を指していない。Jupyter Lab: venv 内の `jupyter-lab.exe` から開き直す(ノートブックは標準の python3 カーネルを使うため、venv の Jupyter なら python3 = venv の Python になる)。venv 外の Jupyter の場合は Kernel → Change Kernel で「Python (hvac-eng-toolkit)」(セットアップ手順 3 で登録)を選択。VS Code: 右上のカーネル選択から Python Environments → .venv を選択 |
| VS Code でノートブックの実行ボタンが出ない | 拡張機能「Jupyter」(Microsoft 製)が未インストール。2-2 節の準備 1 を実施                                                                                                                                             |
| CoolProp で`ValueError`(冷媒名)          | 冷媒名の綴りを確認(例:`R410A` は大文字 A)。使える名前は [CoolProp 流体一覧](http://www.coolprop.org/fluid_properties/PurePseudoPure.html)                                                                           |
| 凝縮温度で`ValueError`(臨界温度)         | その冷媒の臨界温度以上を指定している(例: CO2 で 31°C 以上)。本ツールは亜臨界サイクルのみ対応                                                                                                                        |

## 6. ライセンス・免責

- 計算結果は理論モデルに基づく **見積もり** です。機器選定・保証値の根拠には
  メーカーの性能データを用いてください。
- 依存ライブラリのライセンス: CoolProp (MIT), PsychroLib (MIT)。
