# hvactools モジュール仕様書

- 対象バージョン: 1.0.0(初版)
- 作成日: 2026-07-11(機能が出揃った完成版としての初版。冷凍サイクル・湿り空気の
  基盤から、快適・空質、負荷・機器、性能・エネルギー・環境・経済評価、制御・診断、
  制御戦略サンドボックス zonesim(拡張 A〜P)、機会分析 opportunity までを収録。
  収録物の一覧は変更履歴 [CHANGELOG.md](../CHANGELOG.md)、各機能の設計背景は
  [DESIGN_RATIONALE.md](DESIGN_RATIONALE.md))
- 目的: 空調・空質技術者が Jupyter Lab 上で、冷凍サイクルと湿り空気の
  実務計算・可視化を行い、**課題の把握と改善の示唆**につなげる。

この文書は「計算モデルの前提」「式の定義」「引数と単位」「制約事項」を
まとめたものです。セットアップと実行方法は [README.md](../README.md) を、
関数ごとの詳細は各モジュールの docstring を参照してください。

---

## 1. 全体構成

```
hvactools/
├── cycle.py          冷凍サイクル計算(物性: CoolProp)
├── cycle_plot.py     p-h線図・COPマップの描画(複数サイクル比較を含む)
├── diagnosis.py      実測値からのサイクル診断(逆算 + ルールベース所見)
├── moist_air.py      湿り空気計算(物性: PsychroLib, ASHRAE準拠。全熱交換器含む)
├── psychro_chart.py  湿り空気線図の描画(点群の重ね描き対応)
├── weather.py        気象・BEMS時系列の読込と外気活用分析
├── ventilation.py    CO2濃度・換気の計算(空質)
├── energy.py         binメソッドによる年間エネルギー見積もり
├── condensation.py   結露リスクの判定と可視化
├── heat_exchanger.py ε-NTU法による熱交換器計算
├── cycle_two_stage.py 二段圧縮(エコノマイザ)サイクル
├── performance_map.py 試験データの性能マップ回帰(双二次式)
├── uncertainty.py    測定不確かさの伝播計算(GUM)
├── transport.py      ファン・ポンプの搬送動力と流量制御比較
├── noise.py          騒音(dB合成・距離減衰・NC曲線)
├── filtration.py     フィルタ・PM2.5濃度
├── room_model.py     室温応答(1R1C熱回路モデル)
├── lcc.py            ライフサイクルコスト比較
├── apf.py            JIS C 9612:2013 附属書B 準拠の CSPF/HSPF/APF
├── comfort.py        温熱快適性 PMV/PPD(ISO 7730)・WBGT
├── cooling_tower.py  冷却塔(ε-NTU蒸発冷却モデル)
├── mv.py             M&V 効果検証(チェンジポイント回帰)
├── fdd.py            異常検知(MAD・CUSUM・回帰残差)
├── sizing.py         ダクト・冷媒配管のサイジング
├── units.py          単位換算(一次エネルギー・CO2 換算を含む)
├── report.py         HTMLレポート出力
├── loads.py          設計熱負荷・U値(方位別ピーク負荷の積み上げ)
├── exergy.py         冷凍サイクルのエクセルギー損失分解
├── refrigerant_env.py 冷媒の環境影響(GWP・CO2・TEWI・フロン法)
├── thermal_storage.py 蓄熱槽サイジング・ピークシフト運転
├── hydronics.py      水搬送系・低ΔT症候群・変流量化
├── solar.py          太陽位置・傾斜面日射・庇の日除け
├── cleanroom.py      クリーンルーム清浄度(ISO 14644)
├── insulation.py     保温設計(放熱・防露・経済保温厚)
├── control.py        制御チューニング(FOPDT同定・IMC-PID・ハンチング)
├── staging.py        熱源台数制御・負荷配分・IPLV
├── demand.py         電力デマンド分析・契約電力最適化
├── reconciliation.py 計測整合性診断(データ・リコンシリエーション)
├── zonesim/          制御戦略サンドボックス(パッケージ: core/strategies/scenarios/analysis/submodels/plots)
├── opportunity.py    機会分析・意思決定支援(受入基準・クロス評価・機会マップ・示唆生成)
├── interactive.py    スライダー付きダッシュボード(ipywidgets)
├── props.py          CoolProp の薄いラッパー(番兵値検証・飽和線 bubble/dew の明示)
├── validation.py     入力検証ユーティリティ(require_positive 等)
├── results.py        計算結果の共通基底 ResultBase と判定の共通語彙 Verdict
├── constants.py      共通の物性定数(水・空気の密度・比熱・潜熱等)
└── plot_style.py     日本語フォント・配色の共通設定
```

設計方針:

- **パッケージとしてインストールして使う**(pyproject.toml で定義。
  `pip install -e .` の開発モード導入により、ノートブック・テスト・
  他プロジェクトのどこからでも `import hvactools` できる)。
- **計算と描画を分離**する(`cycle.py` は図を知らない。`cycle_plot.py` が
  `RefrigerationCycle` を受け取って描く)。計算だけ使う・図だけ差し替える、が容易。
- **物性値は自作しない**。冷媒は CoolProp、湿り空気は PsychroLib に委ねる。
  ただし CoolProp の乾き度・飽和線・ゲージ圧変換は **props.py 経由のみ**
  (番兵値 Q=-1 の検証と bubble/dew の使い分けを一元化)。
- 入出力の温度は実務で使いやすい **摂氏 [°C]**、内部計算は SI(K, Pa, J/kg)。
- すべての公開関数・クラスに日本語 docstring(引数・単位・使用例)を付す。
- **3層規約**: 各モジュールは「計算(物理量)→ 判定(受入基準との合否)→
  叙述(根拠付きサマリー)」を持つ。Result dataclass は `results.ResultBase` を
  継承して summary() を実装し、判定は `results.Verdict`(合否・ラベル・
  定量的理由・根拠の4点セット)で表す。合否が自然に定義できない結果
  (案の選択・不確かさの幅など)には無理に判定を足さない。
- 入力ガードは `validation.py` のヘルパー(require_positive / require_range /
  require_in 等)を使い、理由文付き ValueError に統一する。

---

## 2. 冷凍サイクル計算(`cycle.py`)

### 2.1 計算モデル

単段の蒸気圧縮式冷凍サイクル。4 状態点で構成する。

```
  1: 圧縮機入口(蒸発圧力の露点 + 過熱度)
  2: 圧縮機出口(等エントロピー圧縮を断熱効率で補正)
  3: 凝縮器出口(凝縮圧力の沸点 − 過冷却度)
  4: 膨張弁出口(等エンタルピー膨張: h4 = h3)

  サイクル: 1 →(圧縮)→ 2 →(凝縮)→ 3 →(膨張)→ 4 →(蒸発)→ 1
```

**前提(制約事項)**

| 項目 | 扱い |
|---|---|
| 配管・熱交換器の圧力損失 | 無視(蒸発側・凝縮側とも等圧) |
| 圧縮機からの熱損失 | 無視(断熱効率にのみ集約) |
| 蒸発温度 `t_evap` の定義 | 蒸発圧力における**飽和蒸気温度(露点)** |
| 凝縮温度 `t_cond` の定義 | 凝縮圧力における**飽和液温度(沸点)** |
| 非共沸混合冷媒(R410A等) | 上記定義により温度すべりがあっても一意に計算可能 |
| 超臨界サイクル(CO2 等) | **対象外**(凝縮温度 ≥ 臨界温度で ValueError) |
| 二段圧縮・エコノマイザ | 対象外(単段のみ) |

**断熱効率の定義**

```
η_isen = (h2s − h1) / (h2 − h1)
  h2s: 等エントロピー圧縮後の比エンタルピー(s2s = s1, P = P_cond)
  h2 : 実際の吐出比エンタルピー
```

### 2.2 性能指標の定義式

| 指標 | 式 | 単位 |
|---|---|---|
| 冷凍効果 | q_e = h1 − h4 | J/kg |
| 比圧縮仕事 | w = h2 − h1 | J/kg |
| 冷房COP | COP_c = q_e / w | - |
| 暖房COP | COP_h = (h2 − h3) / w(= COP_c + 1) | - |
| カルノーCOP | COP_carnot = T_e / (T_c − T_e)(絶対温度) | - |
| 冷媒循環量 | m = Q_cool / q_e | kg/s |
| 圧縮動力 | W = m × w | W |
| 凝縮器放熱量 | Q_cond = m × (h2 − h3)(≒ Q_cool + W) | W |
| 圧力比 | π = P_cond / P_evap | - |
| 体積能力 | VCC = q_e / v1(v1: 圧縮機入口比容積) | kJ/m³ |

### 2.3 公開 API

#### `RefrigerationCycle(refrigerant, t_evap, t_cond, superheat=5, subcool=5, eta_isentropic=0.75, capacity_kw=10)`

| 引数 | 型 | 単位 | 説明 |
|---|---|---|---|
| `refrigerant` | str | - | CoolProp の流体名(R410A, R32, R134a, R290, R717 等) |
| `t_evap` | float | °C | 蒸発温度(< t_cond) |
| `t_cond` | float | °C | 凝縮温度(< 臨界温度) |
| `superheat` | float | K | 過熱度(0 で飽和蒸気吸込み) |
| `subcool` | float | K | 過冷却度(0 で飽和液) |
| `eta_isentropic` | float | - | 断熱効率(0 < η ≤ 1)。実測がなければ 0.6〜0.8 |
| `capacity_kw` | float | kW | 冷凍能力(循環量・動力の絶対値算出に使用) |

主なプロパティ / メソッド:
`cop_cooling`, `cop_heating`, `cop_carnot`, `compressor_power_kw`,
`condenser_heat_kw`, `mass_flow`, `pressure_ratio`, `discharge_temp`,
`volumetric_capacity`, `pt1`〜`pt4`(状態点), `states_table()`,
`summary()`, `plot_ph()`, `plot_ph_plotly()`

#### `cop_sensitivity(refrigerant, t_evap_range, t_cond_range, ...)`

蒸発温度 × 凝縮温度の全組合せで冷房COPを計算し、DataFrame
(行=蒸発温度、列=凝縮温度)で返す。計算不能な組合せは NaN。
→ `cycle_plot.plot_cop_map()` でヒートマップ化。

#### `compare_refrigerants(refrigerants, t_evap, t_cond, ...)`

同一運転条件で複数冷媒の COP・圧力・吐出温度・体積能力等を比較する
DataFrame を返す。冷媒転換の初期検討用。GWP・安全区分は対象外。

### 2.4 描画(`cycle_plot.py`)

| 関数 | 出力 | 用途 |
|---|---|---|
| `plot_ph(cycle, show_isotherms=True, ax=None)` | matplotlib Axes | 報告書用の静的 p-h 線図。`ax` 指定で重ね描き可 |
| `plot_ph_plotly(cycle, show_isotherms=True)` | plotly Figure | ホバーで状態量を読めるインタラクティブ p-h 線図 |
| `plot_cop_map(df, refrigerant="", current=None)` | plotly Figure | COPマップ。`current=(te,tc)` で現運転点を×表示 |

図の構成: 飽和線(グレー)、等温線 20K 刻み(薄グレー)、サイクル(青)、
状態点(赤)。縦軸は圧力の対数軸 [MPa]、横軸は比エンタルピー [kJ/kg]。

---

## 3. 湿り空気計算(`moist_air.py`)

### 3.1 前提

- PsychroLib(ASHRAE Handbook 準拠)を SI 単位系で使用。
- 大気圧はデフォルト 101325 Pa。高地は各関数の `pressure` 引数で変更。
- 絶対湿度の内部単位は kg/kg(DA)、線図表示は g/kg(DA)。
- 比エンタルピーは乾き空気 1 kg 基準 [kJ/kg(DA)]。

### 3.2 公開 API

#### `MoistAirState` — 状態点

生成(クラスメソッド):

| メソッド | 入力 |
|---|---|
| `from_rh(tdb, rh_percent)` | 乾球温度 [°C] + 相対湿度 [%] |
| `from_twb(tdb, twb)` | 乾球温度 + 湿球温度 [°C] |
| `from_w(tdb, w)` | 乾球温度 + 絶対湿度 [kg/kg] |
| `from_h_w(h, w)` | 比エンタルピー [kJ/kg] + 絶対湿度 |

プロパティ: `rh` [%], `twb` [°C], `tdp` [°C], `h` [kJ/kg], `v` [m³/kg],
`density` [kg/m³], `w_g` [g/kg], `to_dict()`(表化用)

#### `MoistAirProcess` — プロセス計算(静的メソッド)

| メソッド | モデル | 備考 |
|---|---|---|
| `sensible(state, t_out)` | 絶対湿度一定の顕熱加熱・冷却 | 出口が露点未満なら ValueError |
| `mix(s1, s2, ratio)` | 断熱混合(W・h の質量比線形混合) | ratio は s1 の質量割合 |
| `cooling_coil(inlet, t_adp, bypass_factor=0.15)` | 装置露点+バイパスファクタ法 | 出口 = 入口と ADP の内分点 |
| `humidify_steam(state, dw_g)` | 蒸気加湿(乾球一定の近似) | |
| `erv(oa, ra, eff_sensible, eff_latent)` | 全熱交換器通過後の外気状態 | 効率定義式による(風量平衡前提) |
| `erv_analysis(oa, ra, airflow, ...)` | 全熱交換器の負荷削減量とバイパス推奨判定 | エンタルピー比較で判定 |
| `coil_load(inlet, outlet, airflow_m3h)` | 負荷計算 | 下記 3.3 |

### 3.3 コイル負荷の定義式

```
m_da       = 風量 / v_in / 3600                 [kg(DA)/s] ※入口比容積基準
全熱負荷    = m_da × (h_in − h_out)              [kW]
顕熱負荷    = m_da × 1.006 × (t_in − t_out)      [kW]  ※cp=1.006 kJ/(kg·K) の慣用近似
潜熱負荷    = 全熱 − 顕熱                        [kW]
SHF        = 顕熱 / 全熱                         [-]
除湿量      = m_da × (W_in − W_out) × 3600       [kg/h]
```

符号規約: 冷却(取り除く熱)が正、加熱は負。

### 3.4 描画(`psychro_chart.py`)

| 関数 | 出力 |
|---|---|
| `plot_chart(states=None, processes=None, t_min=-10, t_max=50, w_max_g=30, pressure=101325, ...)` | matplotlib Axes |
| `plot_chart_plotly(同上)` | plotly Figure |

- 座標系: 横軸=乾球温度、縦軸=絶対湿度の **直交座標(ASHRAE式)**。
  JIS 慣用の h-x 斜交座標ではない(プログラム描画と読み取りの容易さを優先)。
- 背景: 相対湿度線 10% 刻み(100%=飽和線は強調)、等比エンタルピー線 20 kJ/kg 刻み
  (近似式 h = 1.006·t + w·(2501 + 1.86·t) による)。
- `states` は `MoistAirState` のリスト、`processes` は `(始点, 終点)` タプルの
  リスト。プロセス線は矢印付き直線で描く(実経路の曲率は表現しない)。

---

## 4. インタラクティブダッシュボード(`interactive.py`)

ipywidgets のスライダー・ドロップダウンで条件を変えると、図(plotly)と
性能値がその場で再計算・再描画されるダッシュボード。Jupyter Lab / VS Code の
両方で動作する。パッケージ `__init__` からは import せず、使用時に
`from hvactools.interactive import ...` と明示的に読み込む(遅延インポート)。

### 4.1 公開 API

#### `cycle_explorer(refrigerants=..., t_evap=5, t_cond=45, superheat=5, subcool=5, eta_isentropic=0.75, capacity_kw=10, show_isotherms=True)`

冷凍サイクル検討用。操作できるもの: 冷媒(ドロップダウン)、蒸発温度
(-25〜20°C)、凝縮温度(25〜65°C)、過熱度/過冷却度(0〜20K)、
断熱効率(0.40〜0.95)、冷凍能力(1〜200kW)。
表示: p-h 線図(plotly)+ 主要性能値(COP・圧縮動力・凝縮器放熱量・
吐出温度・圧力比・冷媒循環量)。引数はスライダーの初期値。
戻り値は `ipywidgets.VBox`(セル最終行に置くと表示される)。

#### `psychro_explorer(oa_tdb=34, oa_rh=60, ra_tdb=26, ra_rh=50, oa_ratio=0.30, t_adp=9, bypass_factor=0.15, airflow_m3h=6000)`

空調プロセス(還気+外気の混合 → 冷却コイル)検討用。操作できるもの:
外気/還気の乾球温度・相対湿度、外気導入率(0〜100%)、装置露点 ADP
(4〜18°C)、バイパスファクタ(0〜0.4)、風量(500〜30,000 m³/h)。
表示: 湿り空気線図(plotly)+ コイル負荷(全熱/顕熱/潜熱・SHF・除湿量)
と混合・給気の状態。戻り値は `ipywidgets.VBox`。

#### `ventilation_explorer(floor_area_m2=50, ceiling_h_m=2.7, occupants=10, vent_m3h=300, duration_h=8)`

CO2濃度検討用。操作できるもの: 床面積・天井高・在室人数・換気量。
表示: CO2 濃度の時系列(plotly、1000ppm 基準線つき)+ 定常濃度・
必要換気量・換気回数。戻り値は `ipywidgets.VBox`。

#### `opportunity_explorer(segment="蒸し暑いオフィス", comfort_min_pct=80, humid_max_pct=10)`

開発・企画アクション検討用(opportunity モジュールの UI)。操作できるもの:
セグメント(zonesim.all_scenarios のキー)、外気温補正(±5K)、外気湿度補正
(±5 g/kg)、内部発熱・換気量の倍率、受入基準(快適目標・RH過多許容)。
表示: 判定ラベル付きトレードオフ散布図(★=推奨戦略)+ 企画者向け自然文
サマリー + 技術者向け比較表と示唆の定量根拠。戻り値は `ipywidgets.VBox`。

### 4.2 挙動の仕様

- スライダーは `continuous_update=False`。**マウスを離した時**に再計算する
  (ドラッグ中の連続再計算は CoolProp + plotly 描画が重いため)。
- 物理的に成立しない入力(蒸発温度 ≥ 凝縮温度、ADP ≥ 混合空気温度 等)は
  例外を握りつぶさず、赤字のエラーメッセージを性能値欄に表示して
  図の更新を止める。スライダーを戻せば復帰する。
- 図の更新方式は「Output ウィジェットへの再表示」。plotly の FigureWidget
  (トレース差し替え)の方が滑らかだが、plotly 6 系では追加依存
  (anywidget)が必要なため採用していない(拡張するならここが候補)。

---

## 5. 冷凍サイクル診断(`diagnosis.py`)

現場測定値から実運転サイクルを逆算し、ルールベースで健全性を診断する
(cycle.py の逆問題)。

### 5.1 公開 API

#### `CycleDiagnosis(refrigerant, p_suction, t_suction, p_discharge, t_discharge, t_liquid=None, t_ambient=None, t_source=None, design=None, capacity_kw=10, pressure_unit="MPaG", thresholds={})`

- 圧力は既定で**ゲージ圧 [MPaG]**(現場ゲージの読みをそのまま入力)。
- 逆算する量: 過熱度(吸入温度 − 低圧の露点)、過冷却度(高圧の沸点 −
  液管温度)、断熱効率(η = (h2s − h1)/(h2 − h1)、h2 は吐出温度から)。
- 逆算パラメータで `RefrigerationCycle` を再構築するため、COP・p-h線図
  などの既存機能をそのまま利用できる。
- メソッド: `summary()`(逆算結果の表)、`findings()`(所見・原因仮説・
  推奨アクションの表)、`plot_ph()`(design 指定時は設計との重ね描き)。

### 5.2 診断ルール

しきい値は `DEFAULT_THRESHOLDS`(過熱度 2〜10 K、過冷却度 2〜10 K、
吐出温度 105°C、断熱効率 0.60、凝縮アプローチ 15 K、蒸発アプローチ 12 K、
圧力比 8)。`thresholds` 引数で部分上書き可。所見は仮説の提示であり、
複数所見の組合せ(例: 過熱度過大+過冷却度過小=冷媒不足の典型)で
確度を判断する使い方を想定。

### 5.3 制約

- 測定誤差(特に表面温度の放熱影響)がそのまま逆算値に乗る。
  吐出温度が低く測れると断熱効率が過大評価される点に注意。
- インバータ低速運転では断熱効率が下がるのが正常。定格付近での測定を推奨。

---

## 6. 気象・BEMSデータ分析(`weather.py`)

### 6.1 データ標準形式

全関数が共通の DataFrame 形式(datetime, month, hour, tdb, rh, w, w_g, h)を
使う。読込関数: `load_epw(path)`(EnergyPlus Weather)、
`load_csv(path, tdb_col, rh_col, ...)`(気象庁・BEMSの汎用CSV)、
`normalize(df, ...)`(既存 DataFrame の変換)。
デモ用に `synthetic_year()`(東京近郊風の合成 8760 時間、乱数シード固定)と
`synthetic_bems()`(コイル出口のドリフト異常を含む合成データ)を用意。
**実務判断には実データを使うこと。**

### 6.2 外気活用分析

- `classify_air_modes(df, room_cooling=26°C/50%, t_heating_limit=15)`:
  各時刻を「暖房期(全熱交換有効)/中間期(外気冷房有効)/冷房期・高負荷
  (全熱交換有効)」の 3 モードに分類(エンタルピー基準)。
- `potential_summary(df, airflow_m3h, eff_sensible, eff_latent, ...)`:
  モード別の時間数と省エネポテンシャル [kWh] を集計。
  ポテンシャルは理論上限(制御・最小外気量の制約で実際は減る)。
- 高速化のため、比エンタルピー h = 1.006t + W(2501+1.86t) と
  理想気体近似の比容積を用いたベクトル計算(psychrolib のループ回避)。

### 6.3 線図への点群プロット

`psychro_chart.plot_chart(cloud=df)` / `plot_chart_plotly(cloud=df,
cloud_color="列名")` で点群を重ね描きできる。plotly 版は Scattergl
(WebGL)を使い 8760 点でも軽快。cloud_color が数値列なら単一色相の
グラデーション、文字列列ならカテゴリ別の固定色(凡例クリックで絞り込み)。

---

## 7. CO2濃度・換気(`ventilation.py`)

### 7.1 計算モデル

瞬時一様拡散(完全混合)の単一ゾーン質量収支。時系列計算は各ステップ内で
条件一定とみなした解析解 C(t) = C_ss + (C0 − C_ss)e^(−ACH·t) を用いる
(刻み幅誤差なし)。

### 7.2 公開 API

| 関数 | 内容 |
|---|---|
| `steady_state_ppm(vent_m3h, occupants, ...)` | 定常濃度 C_ss = C_out + G/Q |
| `required_ventilation_m3h(occupants, target_ppm=1000, ...)` | 必要換気量(既定条件で約34 m³/h/人) |
| `co2_timeseries(volume, vent_m3h, occupants_series, dt_min=10, ...)` | 時系列計算。換気量は配列可(デマンド換気) |
| `decay_curve(ach_list, ...)` | 発生停止後の減衰曲線 C/C0 = e^(−ACH·t) |
| `clearance_time_table(...)` | 90/99/99.9% 除去時間の一覧(CDC 表と同じ理論値) |
| `plot_co2_timeseries(df)` / `plot_decay_curves()` | plotly 描画(1000ppm基準線つき) |

定数: CO2 発生量 0.020 m³/h/人(事務作業)、外気 420 ppm、基準 1000 ppm
(建築物衛生法)。

### 7.3 制約

完全混合仮定のため換気効率(気流の短絡・濃度ムラ)は表現できない。

---

## 8. 年間エネルギー: binメソッド(`energy.py`)

### 8.1 計算モデル

外気温度を 1 K 幅の bin に集計し、bin ごとに
電力量 = 負荷 × 時間 ÷ (全負荷COP × 部分負荷倍率) を積み上げる。

- **負荷線**: 外気温度の一次式(t_balance でゼロ、t_design で設計負荷)。
- **機器**: RefrigerationCycle で bin ごとの全負荷COPを計算。
  冷房: 凝縮温度 = 外気 + approach(既定 12 K)、蒸発温度固定。
  暖房: 蒸発温度 = 外気 − approach(既定 7 K)、凝縮温度固定 45°C、
  外気 5°C 以下は defrost_penalty(既定 10%)で COP を減じる。
- **部分負荷**: `partload_inverter`(中間負荷で最大 +15%、PLR<0.2 で低下)
  または `partload_onoff`(PLF = 1 − Cd(1−PLR))。任意の関数に差し替え可。
  **メーカーの部分負荷データがあれば必ず差し替えること。**

### 8.2 公開 API

- `bin_method(weather_df, mode, design_load_kw, ...) -> BinResult`
  (BinResult: bin別内訳の table、期間合計の totals、summary())
- `apf_style_summary(cooling, heating)`: 通年指標
  (冷房+暖房熱負荷)/(通年電力量)。
- `plot_bin_result(result)`: 出現時間・電力量・COP の3段サブプロット。

### 8.3 JIS C 9612(APF)との関係 ★重要★

本モジュールの期間成績係数・APF風指標は JIS の APF と**同じ考え方**だが
**JIS 準拠値ではない**(規格の温度発生時間表・負荷線・実測評価点を
使っていないため)。カタログ APF と数値を直接比較しないこと。
規格文書を入手した場合、規格の温度発生時間どおりの DataFrame と
負荷線パラメータを与えれば本モジュールの枠組みでほぼ再現できる。

---

## 9. 結露リスク(`condensation.py`)

### 9.1 計算モデル

判定原理: 表面温度 < 空気の露点温度 → 結露。
表面温度の推定は定常一次元 t_s = t_in − U(t_in − t_out)/h_in
(h_in 既定 9 W/m²K。家具裏など気流のよどむ場所は下げて安全側評価)。

### 9.2 公開 API

| 関数 | 内容 |
|---|---|
| `surface_temp(t_in, t_out, u_value, h_in=9)` | U値から室内側表面温度を推定 |
| `condensation_risk(air, t_surface)` | 判定(✗結露/✗注意/○安全 の `Verdict` つき)+ 許容絶対湿度・許容RH の逆算 |
| `risk_table(air, surfaces, t_out=None)` | 複数部位の一括判定。t_out 指定時は値をU値、省略時は表面温度とみなす |
| `plot_risk_chart(air, surfaces, ...)` | 線図上に室内状態・露点・各表面を描画(露点より左=結露と直読できる) |

### 9.3 制約

定常一次元のみ。熱橋の二次元効果・壁体内の内部結露(グレーザー法)は対象外。

---

## 10. 機器開発・評価系モジュール

### 10.1 熱交換器: ε-NTU法(`heat_exchanger.py`)

- モデル: ε = f(NTU, Cr, 流れ方式)。向流・並流は解析式、直交流は
  両流体非混合の近似式(Incropera)。片側相変化は Cr=0。顕熱のみ。
- API: `capacity_rate_air(m³/h)` / `capacity_rate_water(L/min)`(C=m·cp)、
  `solve_hx(UA, C_hot, C_cold, t_hot_in, t_cold_in, flow)`(順問題)、
  `required_ua(Q, ...)`(逆問題・二分法)、`plot_effectiveness_curves()`、
  `plot_temperature_profile(result)`(向流・並流のみ、区間分割の数値積分)。
- 制約: UA一定の仮定(流量を大きく変えると実際は UA も変わる)。
  湿りコイルの潜熱は対象外(moist_air.coil_load を使う)。

### 10.2 二段圧縮サイクル(`cycle_two_stage.py`)

- モデル: フラッシュタンク式ガスインジェクション(二段圧縮一段膨張)。
  中間圧の飽和蒸気を高段吸入に混合。質量収支 m_high = 1/(1−x6)。
  中間圧の既定は幾何平均 √(Pe·Pc)。
- API: `TwoStageCycle(refrigerant, t_evap, t_cond, p_mid=None, eta_low,
  eta_high, ...)` — `summary()` / `compare_with_single_stage()` /
  `plot_ph()`(9状態点とインジェクション経路を描画)、
  `optimize_p_mid()`(中間圧スイープ)。
- 検証点: 大圧力比(−30/40°C)で単段より COP 向上・吐出温度低下、
  最適中間圧が幾何平均の近傍にあること(smoke_test で確認)。

### 10.3 性能マップ回帰(`performance_map.py`)

- モデル: 双二次式 y = a0+a1x1+a2x1²+a3x2+a4x2²+a5x1x2
  (EnergyPlus/DOE-2 の機器カーブと同形式)。最小二乗(numpy.lstsq)。
- API: `fit_map(df, x1, x2, y) -> MapFit`(coef, R², RMSE)、
  `MapFit.predict(x1, x2)`(**学習範囲外は警告**)、`plot_map(fit)`
  (等高線+試験点+内挿域の白破線枠)、`synthetic_test_data()`(デモ用)。
- 制約: 多項式は外挿に弱い。試験点は各軸3水準以上の格子を推奨
  (2水準では二次項が決まらず rank 警告)。

### 10.4 測定不確かさ(`uncertainty.py`)

- モデル: GUM の伝播則 u(y)² = Σ(∂f/∂xi)²·u(xi)²(入力間無相関)。
  感度係数は中心差分の数値微分(f は任意の Python 関数でよい)。
  拡張不確かさ U = 2u(約95%)。
- API: `propagate(func, {名前: (値, u)})` (汎用)、
  `capacity_uncertainty(...)`(空気エンタルピー法の能力/COP)、
  `plot_budget(result)`(寄与率のパレート図)。
- 換算の注意: カタログ「±a」(一様分布)は u=a/√3 で渡す。

### 10.5 搬送動力(`transport.py`)

- モデル: 系の抵抗 Δp∝Q²(+固定圧項)、ファン曲線 Δp=Δp0(1.3−0.3(Q/Q0)²)
  (係数は fit_fan_curve でカタログ点に合わせ替え可)、相似則(Q∝N,
  Δp∝N², W∝N³)、W=QΔp/η(η一定)。インバータ側は総合効率 η_vfd で割る。
- API: `damper_vs_vfd(q0, dp0, eta, ...)`(流量比別の比較表)、
  `plot_damper_vs_vfd(...)`(性能曲線+運転点+動力比較の2段図)。
- 制約: η一定の仮定はダンパ絞り側に有利(実際は効率も落ちる)ため、
  計算されるインバータ化の削減効果は控えめな見積もりになる。

### 10.6 騒音(`noise.py`)

- モデル: dB のエネルギー合成、点音源の距離減衰
  Lp = Lw − 20log10(r) − 11 + 10log10(Q)(Q: 指向係数)、
  NC 曲線(Beranek の数表、63〜8000 Hz)によるタンジェント法評価。
- API: `db_sum` / `db_subtract`(暗騒音補正、差3dB未満は警告)/
  `distance_attenuation` / `nc_rating(octave_levels)` / `plot_nc` /
  `guideline_table()`(用途別NC目安)。
- 制約: 自由空間伝搬のみ。反射・回折・室内残響・遮音は対象外。

### 10.7 フィルタ・PM2.5(`filtration.py`)

- モデル: ventilation.py と同じ完全混合の質量収支に、フィルタ捕集
  (外気側 η_oa・循環側 η_rec)と沈着(k_dep、既定 0.2 /h)を追加。
  C_ss = (Q_oa(1−η_oa)C_out + G)/(Q_oa + Q_rec·η_rec + k_dep·V)。
- API: `steady_state_pm` / `io_ratio` / `pm_timeseries`(ステップ解析解、
  入力は配列可)/ `filter_comparison`(等級別比較)/
  `filter_fan_penalty`(圧損増加の動力コスト)/ `plot_pm_timeseries`。
- 注意: FILTER_PRESETS の捕集率は概算の目安。実務はメーカーの
  粒径別捕集率を使う。環境基準 35 µg/m³(日平均)を基準線に採用。

### 10.8 室温応答(`room_model.py`)

- モデル: 1質点熱回路(1R1C) C·dT/dt = Q_hvac + Q_int − UA(T − T_out)。
  各ステップ内解析解(時定数 τ = C/UA)。制御は proportional
  (0〜定格の連続可変)/ thermostat(不感帯つきON/OFF)/ off(自然応答)。
- API: `simulate(ua_kw_k, c_kj_k, t_out, t_init, setpoint, capacity_kw,
  ...)`、`startup_time(df)`、`plot_response(df)`。
- 制約: 放射・壁体内温度分布・日射の時間遅れは表現できない。
  パラメータは実測の冷めカーブから τ を逆算して合わせるのが実用的。

### 10.9 ライフサイクルコスト(`lcc.py`)

- モデル: 累計現在価値 ΣX_n/(1+r)^n。エネルギー費は電力量×単価×
  (1+e)^n(e: 価格上昇率)。更新費は指定周期で計上。
- API: `compare({案名: dict(initial, annual_energy_kwh, annual_maintenance,
  replacement_cost, replacement_every)}, years, price_kwh, discount_rate,
  energy_escalation)` → LCCResult(table, summary(): 合計・差・逆転年)、
  `plot_lcc(result)`(累計曲線。交点=投資回収年)。
- 運用上の注意: 割引率・電力単価の感度確認(結論の頑健性)を必ず行う。

### 10.10 JIS準拠 APF(`apf.py`)★ JIS C 9612:2013 附属書B 準拠 ★

- **位置づけ**: energy.py の「APF風指標(非JIS)」と異なり、規格の
  計算方法そのものを実装した **JIS準拠値**。カタログAPFとの比較・
  機器間比較にはこちらを使う。実装の式番号(B.1〜B.76)はコード中の
  コメントに明記。規格の数表は埋め込み済み:
  東京温度発生時間(表B.3: 冷房計1569h / 表B.6: 暖房計2707h)、
  試験省略時の係数(表B.1: Φ(29)=1.077Φ(35), P(29)=0.914P(35) /
  表B.4: Φ(−7)=0.64Φ(7), P(−7)=0.82P(7), Φ_f(2)=Φ(2)/1.12,
  Φ_ext(2)=1.12Φ_ext,f(2), Φ_ext(−7)=0.734Φ_ext(2) 等)、C_D=0.25。
- **計算モデル**: 想定負荷線(冷房 B.2: t0=23/t100=35、
  暖房 B.28: 1.025Φc×(17−t)/17)と、試験2点を結ぶ能力・消費電力の一次式
  との大小関係で温度binごとに運転領域を判定して積算。
  回転数制御形は 断続(中間能力・PLF=1−CD(1−X))/中間〜定格の能力可変
  (EER/COP を交点温度間で線形補間: B.14, B.49〜B.52)/定格(暖房は
  最大)超は能力不足(暖房は補助電熱 COP=1: B.37)。
  暖房は着霜域(−7<t<5.5°C)で着霜能力線(B.30 等)に切り替える。
- **公開 API**: `CoolingTestData` / `HeatingTestData`(試験値入力。
  省略点は係数で自動補完。中間データの有無で定速/回転数制御形を判別)、
  `cspf(data, bins, t0, t100)` / `hspf(data, rated_cooling_capacity, ...)`
  → SeasonalResult(CSTL/HSTL・CSEC/HSEC・bin別内訳表・交点温度)、
  `calculate(cool, heat)` → APFResult(式 B.76)、
  `plot_seasonal(result)`(負荷線・能力線+温度分布の2段図)。
  特定地域・特定負荷(B.1.9/B.2.9)は bins と t0/t100 の差し替えで対応。
- **誤植対応**: 規格原文の式(B.74)の 0.064 は 0.64 の誤植(定義書付記の
  導出による)。本実装は交点を一次式の連立から直接解くため影響なし
  (訂正版 B.74 との一致をテストで検証)。
- **制約**: ルームエアコン(JIS C 9612)のみ。ビル用マルチ等
  (JIS B 8616)は評価条件が異なるため対象外。表示・認証の正式用途は
  規格原本を参照のこと。

---

## 11. 運用・実務支援系モジュール

### 11.1 温熱快適性(`comfort.py`)

- **PMV/PPD**: ISO 7730 附属書のアルゴリズムを移植(着衣表面温度の
  反復解を含む完全実装)。ISO の検証ケース(22°C/60%/1.2met/0.5clo →
  PMV=−0.75, PPD≈17%)との一致をテストで確認済み。
- API: `pmv_ppd(tdb, tr, vel, rh, met, clo)`(判定つき dict)、
  `comfort_table(cases)`(条件比較表)、
  `plot_comfort_zone(met, clo, vel, ...)`(湿り空気線図に |PMV|≤0.5 の
  領域を塗り+等値線。状態点・BEMS点群の重ね描き可)。
- **WBGT(暑さ指数)**: 屋内 0.7Twb+0.3Tg / 屋外 0.7Twb+0.2Tg+0.1Tdb。
  黒球温度省略時は Tg=Tdb 近似(放射がある環境では実測必須・
  安全側でない旨を docstring に明記)。環境省5段階の判定
  `wbgt_risk()`、気象データからの年間集計 `annual_wbgt_hours()`。
- 制約: PMV は定常・一様環境。局所不快(ドラフト等)は対象外。

### 11.2 冷却塔(`cooling_tower.py`)

- モデル: ε-NTU 蒸発冷却(Braun のエンタルピーポテンシャル法)。
  飽和空気エンタルピーの傾き Cs を水温範囲平均で評価して反復。
- API: `required_ntu(定格点)`(NTU逆算・二分法)、
  `tower_performance(t_in, 水量, twb, 風量, ntu)`(出口水温・レンジ・
  アプローチ・蒸発量)、`performance_vs_wetbulb()` / `plot_vs_wetbulb()`、
  `water_loss(放熱量, 循環量, 濃縮倍数)`(蒸発+ブロー+飛散)。
- 検証点: 定格点ラウンドトリップ、出口水温 > 湿球、蒸発量 = Q/2450。
- 制約: NTU一定(風量・水量を大きく変える検討では要補正)。開放式のみ。

### 11.3 M&V 効果検証(`mv.py`)

- モデル: チェンジポイント回帰 2P/3PC/3PH/5P(IPMVP Option C /
  ASHRAE Guideline 14 の考え方)。チェンジポイントは 0.5K 格子の
  グリッドサーチ+線形最小二乗。"auto" は自由度調整済みR²で選択。
- API: `fit_baseline(df, temp_col, energy_col)` → BaselineModel
  (R²・CV(RMSE)・NMBE。月次の目安 CV(RMSE)≤15%・|NMBE|≤5% を表示)、
  `verify_savings(model, post_df)`(削減量と ±95% 不確かさ・判定は
  `results.Verdict`(削減量>不確かさ を根拠付きで))、
  `synthetic_billing()`(デモ)、`plot_baseline()`。
- 不確かさは ±1.96·RMSE·√m の簡易推定(残差独立を仮定)。
- 制約: 気温1変数。稼働状況の変化は補正できない(docstring 参照)。

### 11.4 異常検知 FDD(`fdd.py`)

- 手法: ①移動中央値+MAD(突発異常。頑健)、②CUSUM(緩やかな
  ドリフト。k=0.5σ、h は既定10σ — σ推定誤差と誤報間隔 ARL を考慮した
  実用値)、③回帰残差(基準期間の 電力=f(気温) からの逸脱)。
- API: `rolling_anomaly` / `cusum_drift`(警報開始位置を返す)/
  `regression_residual_anomaly` / `plot_anomalies`。
- 検証点: synthetic_bems のドリフト(1200点目開始)を1263点目で検知、
  正常系列で誤報なし、仕込んだスパイクのピンポイント検知。
- 運用: 検知は仮説。diagnosis / 線図プロットで裏取りする。

### 11.5 サイジング(`sizing.py`)

- ダクト: Darcy-Weisbach + Swamee-Jain(亜鉛めっき粗さ 0.15mm)。
  `duct_table()` / `size_round_duct(風量, 目標Pa/m, 最大風速)` /
  `rect_equivalent_diameter()`(Huebscher)。
- 冷媒配管: RefrigerationCycle から流量・物性を取得し、JIS銅管の
  候補ごとに流速・圧損・**ΔTsat(飽和温度換算損失)**を計算。
  判定: ガス管 ΔTsat≤1K・油戻り最低流速(横引き4/立上り6 m/s 目安)、
  液管 流速≤1.5 m/s・ΔTsat<過冷却度の半分。
  `refrigerant_line_table()` / `recommend_refrigerant_line()`。
- 制約: 直管ベースの一次選定(継手は相当長で考慮)。詳細はメーカー資料。

### 11.6 単位換算(`units.py`)

- 次元グループ(power/airflow/waterflow/pressure/energy)ごとの係数表で
  `convert(値, 単位, 単位)`。複数グループに属す単位(m3/h)は共通次元が
  一意なら自動判別、曖昧なら dimension 指定。温度は c_to_f / f_to_c。

### 11.7 レポート出力(`report.py`)

- `Report(title)` に add_heading / add_text / add_table(DataFrame) /
  add_figure(plotly・matplotlib 両対応)で部品を積み、`save()` で
  **自己完結HTML**(plotlyはCDN 1回読み込み、matplotlibはbase64埋め込み)
  を書き出す。日付は再現性のため自動取得せず明示指定。
  タイトル等は HTML エスケープ済み。

---

## 12. 設計・運用・制御系モジュール

### 12.1 設計熱負荷・U値(`loads.py`)

- `u_value(layers)`: 材料層の熱抵抗直列合成 U=1/(Rsi+Σd/λ+Rso)。
  代表的な建材の λ を内蔵(`LAMBDA`)。空気層は熱抵抗で扱う。
- `cooling_load()` / `heating_load()`: 外壁・屋根の実効温度差 ETD、
  ガラス貫流+日射(方位別ピーク日射×遮蔽係数)、換気/隙間風の
  顕熱(0.34·Q·Δt)・潜熱(0.83·Q·Δx)、内部発熱を積み上げ。
  `LoadResult.summary()` は W・kW・W/m²・SHF、`plot_breakdown()` は積み上げ棒。
- 制約: ピーク負荷の**定常近似**(蓄熱遅れは厳密には解かない)。年間・
  非定常負荷は HASP/BEST 等の専用ツール。

### 12.2 エクセルギー分析(`exergy.py`)

- `analyze(cycle, t_source, t_ambient)`: Gouy-Stodola I=T0·S_gen で
  圧縮機・凝縮器・膨張弁・蒸発器の破壊を分解。理論最小仕事
  W_min=Q·(T0−T_L)/T_L、エクセルギー効率 η_ex=W_min/W。
- 恒等式 W_actual = W_min + ΣI を満たす(テストで検証、誤差<0.01kW)。
- `plot_waterfall()` で圧縮動力→有効仕事の滝グラフ。
- 制約: T0・T_L の取り方で絶対値が変わるため要素間の相対比較に使う。

### 12.3 冷媒の環境影響(`refrigerant_env.py`)

- GWP(AR5)・安全クラスの内蔵表、`co2_equivalent()`(充填量→tCO2-eq)、
  `inspection_requirement()`(フロン排出抑制法の点検頻度目安)。
- `tewi()`: 直接(漏洩 GWP·L·n·m + 廃棄 GWP·m·(1−α))+ 間接
  (E·β·n)。`compare_tewi()` / `plot_tewi()` で冷媒転換を性能面
  (cycle.compare_refrigerants)と環境面の両面から比較。
- 検証点: 空調は間接影響が支配的、低GWP冷媒で直接影響が減る、内訳の和=合計。
- 出典注意: 数値は代表値。正式値はフロン法政令・SDS・最新告示を参照。

### 12.4 蓄熱・ピークシフト(`thermal_storage.py`)

- `size_tank()`: 水蓄熱 Q=ρcVΔT、氷蓄熱は潜熱(334kJ/kg)+顕熱で
  遥かにコンパクト。`peak_shift()`: 夜間蓄熱でチラー電力ピークを削り、
  時間帯別単価+デマンド基本料金差でコスト評価。lcc.py に接続可。
- 検証点: 水蓄熱の Q 恒等式、氷<水の容量、ピーク電力<負荷ピーク、
  蓄熱でコスト減。

### 12.5 水搬送系・低ΔT症候群(`hydronics.py`)

- `water_heat_kw` / `required_flow_lpm` は Q=ρc·流量·ΔT の順逆。
- `delta_t_diagnosis()`: 実測 ΔT と設計 ΔT の比、水搬送係数 WTF=
  搬送熱量/ポンプ動力、低ΔT警告。`vwv_saving()`: 定流量→変流量で
  ポンプ動力 W∝流量³(相似則)の削減。
- 検証点: 熱流量の順逆一致、ΔT比0.6で低ΔT検出、0.5負荷で0.5³=1/8。

### 12.6 太陽位置・傾斜面日射(`solar.py`)

- `sun_position()`: 赤緯(Cooper)・均時差・時角から高度/方位(南=0・西正)。
- `surface_irradiance()`: 簡易晴天モデル I_dn=I0·τ^(1/sinα) を面へ投影
  (直達=I_dn·cosθ、天空=(1+cosΣ)/2、反射=ρ(1−cosΣ)/2)。
- `overhang_shading()`: プロファイル角 tanΩ=tanα/cosγ から庇の日影割合。
- 検証点: 正午に高度最大・南向き、夏>冬、夜間0、東面は朝/西面は午後、
  正午ほど庇の日影増。loads のガラス日射項の根拠づけに。

### 12.7 クリーンルーム清浄度(`cleanroom.py`)

- ISO 14644-1: C=10^N·(0.1/D)^2.08。`predict_concentration()` は
  発塵と換気(ACH×フィルタ)の釣り合いで定常濃度→クラス。
  `required_ach()` で目標クラスの必要換気回数。
- 検証点: クラス5・0.5µm≈3520個/m³、クラス⇔濃度のラウンドトリップ、
  換気回数↑で清浄、求めた ACH が目標達成。
- 制約: 乱流(非一方向流)方式の概算。クラス5以上の一方向流は CFD・実測。

### 12.8 保温設計(`insulation.py`)

- 円筒断熱の単位長さ熱貫流 Q/L=Δt/[ln(r2/r1)/(2πλ)+1/(2πr2·ho)]。
  `heat_loss()`(放熱・表面温度)、`min_thickness_for_dew()`(防露:
  表面温度≥露点+余裕の最小厚。condensation の考えを円筒に展開)、
  `economic_thickness()`(保温材コスト+放熱損失コスト最小の経済厚)。
- 検証点: 厚いほど放熱減、表面温度は流体と外気の間、冷配管は厚いほど
  表面温度上昇(結露しにくい)、経済厚で合計コスト最小。

### 12.9 制御チューニング(`control.py`)

- `identify_fopdt()`: ステップ応答の2点法(28.3%/63.2%到達時刻)で
  一次遅れ+むだ時間 G=K·e^{-Ls}/(Ts+1) を同定。`imc_pid()`: IMC 法で
  Kp,Ti,Td(τc=むだ時間の1〜3倍)。`hunting_index()`: ゼロ交差(周期性)
  と滑らかさ指標 std(差分)/std(信号) で振動とノイズを判別。
- 検証点: 既知FOPDTの復元(K±0.05, T±10%, L±5s)、slow で Kp↓、
  正弦波はハンチング判定・白色ノイズは非判定。
- 制約: FOPDT で近似できる単調応答が対象。

### 12.10 熱源台数制御・IPLV(`staging.py`)

- `optimal_dispatch()`: 運転台数 k ごとに均等配分 PLR=load/(k·cap) の
  総電力を評価し最小を選ぶ(**生の値で比較**。丸め値と比較すると
  低負荷で誤って多台数を選ぶバグに注意——回帰テストあり)。
  `switch_points()` 切替負荷、`iplv()`=0.01A+0.42B+0.45C+0.12D。
- 検証点: 低負荷で最少台数、高負荷で全台、切替点の単調性、
  定COPで IPLV=そのCOP。
- 制約: 同一機・単純 PLR→COP 曲線の概算。

### 12.11 電力デマンド分析(`demand.py`)

- `analyze()`: 30分デマンドの最大・平均・負荷率・95%tile。
  `contract_optimization()`: 目標契約電力(既定95%tile)への削減幅と
  年間基本料金削減。`predict_demand()`/`demand_alarm()`: 時限途中の
  予測デマンド(=積算電力量/経過時間)と警報。
- 検証点: ピーク/平均/負荷率、予測ペース(20分90kWh→270kW)、警報段階。
- 制約: 実量制(高圧)の一般的考え方の概算。

### 12.12 計測整合性診断(`reconciliation.py`)

- `energy_balance_check()`: 入力−出力−損失の相対残差で不整合を検出。
  `reconcile()`: 線形拘束つき重み付き最小二乗
  x=y+W⁻¹Aᵀ(AW⁻¹Aᵀ)⁻¹(b−Ay) で最尤補正、標準化補正量(分母は補正量自身の
  標準偏差)が大きい点を「怪しい」候補に(グロスエラー検出)。判定は
  `ReconcileResult.verdict`(○整合 / ✗粗大誤差の疑い)。uncertainty と地続き。
- 検証点: 補正後に拘束 A·x=b を厳密充足、最大標準化補正量の点を検出
  (手計算アンカー 5.77 で固定)。
- 制約: 線形拘束・正規誤差の基本形。

### 12.13 空気感染リスク Wells-Riley(`ventilation.py` 拡張)

- `wells_riley_risk()`: P=1−exp(−I·q·p·(1−m)²·t/Q)。マスクは吸気・
  呼気の両方に効くため (1−m)²。`required_ventilation_for_risk()` で
  目標感染確率の必要清浄空気量を逆算。QUANTA_RATE に活動別の目安。
- 検証点: 換気↑・マスクで確率低下、逆算換気量で目標確率に一致。
- 制約: quanta 発生率の不確かさが大きく相対比較向き。

### 12.14 制御戦略サンドボックス(`zonesim/` パッケージ)

6ファイルのパッケージ構成(core=物理と simulate / strategies=戦略カタログ /
scenarios=シナリオカタログ / analysis=評価・チューニング・MPC /
submodels=BEMS逆算・2ゾーン・成層 / plots=描画。依存は一方向)。
公開 API は `from hvactools import zonesim` からすべて利用できる。

- **温湿度連成の集中定数室モデル**:顕熱 C·dT/dt(1R1C・解析解)+
  水分 m_air·dw/dt(内部発生+換気−除湿、換気項を解析解)。
- **複数室内機**(`IndoorUnit`): コイルはバイパスファクタ法
  (moist_air.cooling_coil)で顕熱・潜熱・除湿を分離、COP は解析モデル
  η_sys·T_evap/(T_cond−T_evap)(T_evap≈ADP, T_cond≈外気+凝縮器
  アプローチ)。能力は定格で頭打ち。
- **制御則は関数**: `strategy(state, units)→{機器名:{"t_adp","airflow_ratio"}}`。
  特殊キー `_air_velocity` で気流(送風・ファン)を変えて PMV を制御可能。
- 評価: PMV(comfort.pmv_ppd)による快適時間率、消費電力量、湿度過多率。
  `evaluate_strategies()` で複数戦略を一括比較、`plot_pareto()`(快適性×
  省エネ、色=湿度過多率)、`plot_psychro_trajectory()`(湿り空気線図の軌跡)。
- **シナリオ・ライブラリ** `all_scenarios()`(7種): 蒸し暑い/乾いた
  オフィス、サーバー室(高顕熱)、厨房(高潜熱)、猛暑・能力不足、
  プレクール、会議室(間欠=内部発熱を時系列で付与)。負荷条件を変えると
  最適戦略が入れ替わることを示す。内部発熱 `q_internal_sensible_kw` と
  `moisture_gen_kg_h` はスカラ・配列(在室スケジュール)の両対応。
  検証結果の要旨: 役割分担は潜熱支配(厨房・蒸し暑い)で湿度制御に有効、
  低潜熱(乾いた日・サーバー室)や能力不足(猛暑・立ち上げ)では顕熱処理が
  痩せて逆効果——**最適戦略は負荷条件依存**、という「地図」を出す。
- **実測(BEMS)からのシナリオ生成**(雛形): `scenario_from_bems()` は、
  BEMS が直接測れない**内部発熱・内部発生水分を熱/水分収支の逆算で推定**して
  `Scenario` を起こす。`internal_gain_from_log`(顕熱: q_int=UA·(t_eq−t_out)+
  q_hvac−q_solar)、`moisture_gen_from_log`(水分収支の同型逆算)、
  `estimate_time_constant`(空調停止時の自由応答から**逐次差分法**
  ΔT_i=(1−e)(T_inf−T_i) で τ を推定。平衡温度を知らなくても求まる)、
  `synthetic_bems_log`(実データが無くても試せる合成ログ。真値を attrs に格納)。
  検証点: 既知の内部発熱を誤差0.2kW未満・発生水分0.3kg/h未満で復元、
  クリーンな減衰から τ を5%以内、外気一定の冷め方から C を15%以内で較正、
  起こしたシナリオの再運転が実測室温を再現。
  制約: 逆算はセンサ誤差を増幅(reconciliation/fdd/平滑化で前処理)、τ 較正は
  平衡一定の窓が前提、日射は分離しないと内部発熱に混ざる、1ゾーン近似。
  simulate 履歴に「除湿量 [kg/h]」列を追加(水分収支の逆算に使う)。
- **通年・多用途への拡張**(冷房のみ→暖房・加湿・外気冷房まで):
  設定 dict に `heat_kw`(ヒートポンプ暖房。`cop_heating` は外気が低いほど
  COP 低下)・`humidify_kg_h`(蒸気加湿 ~0.7kWh/kg)を追加。特殊キー
  `_ventilation_ratio` で外気導入率を変え、外気冷房(フリークーリング)や
  需要制御換気(DCV)を扱う(基準換気は UA に含むため差分のみ明示計上)。
  Scenario に時系列対応の `price_kwh`(時間帯別料金→`cost_jpy` が各ステップ
  料金の積算)・`capacity_factor`(経年劣化・フォールト)・`rh_target_low/high`
  (湿度厳格空間。`rh_band_fraction` で遵守率評価)を追加。冷房のみの既存
  シナリオは全列ゼロ・換気率1.0で**後方互換**。追加戦略: load_shift /
  economizer / winter_heat / museum_rh_band / dcv。追加シナリオ(A:現行API/
  B:小改修/C:コア拡張): perimeter_solar・retail_bimodal・night_setback・
  tou_pricing・dcv・fault_degradation・winter_office・midseason_economizer・museum。
- **マルチゾーン(2ゾーン)** `simulate_two_zone(TwoZoneScenario, strategy)`:
  各ゾーンが自前の T・w・室内機を持ち、顕熱コンダクタンス `inter_ua_kw_k` と
  空気交換 `inter_mix_m3h` で結合。陽的オイラーで結合系を解く。A/B の吹き分け
  による**室内の温湿度ムラ**(1ゾーン=完全混合では表せない)を扱う。
  検証点: 高負荷ゾーン(西面日射)が低負荷ゾーンより高温、ゾーン間に有意な
  温度差。制約: 2質点の集中定数(詳細な空間分布は CFD の領域)。
- **カタログ**(制御の適用範囲の整理): `scenario_catalog()`(40件)/
  `strategy_catalog()`(18件)が、分類・**種別(新機能/派生/基本)**・モデル
  (1/2ゾーン)・「適用範囲の検討」つきの DataFrame を返す。`get_scenario(名前)`
  /`get_strategy(名前)`で関数を取り出し任意に組み合わせ可能。
  制御目的が快適/省エネと異なる**新機能**戦略: デマンドリミット(電力上限の
  ハード制約)、予測制御(先読み=state の price_next/solar_next を使う
  MPC-lite)、適応快適(EN15251 で設定温度を外気追従)、ナイトパージ、
  自動切替(暖房↔冷房)。適用範囲を広げる**派生**シナリオ: ジム(高代謝)、
  手術室(大量外気+RHバンド)、住宅HP霜取り(能力の周期低下)、倉庫
  (超大熱容量)、寒波(暖房能力不足)、スイングデー(1日で暖房↔冷房)、
  デマンドレスポンス(電力上限イベント)。Scenario に power_cap_kw(時系列)を
  追加、state に price_next/solar_next/power_cap を追加(後方互換)。
- **用途×季節の空白を埋める派生シナリオ**(モルフォロジー分析で抽出): 梅雨
  (中温高湿・低SHF)、住宅居室(軽量高断熱・間欠)、寝室(met0.8/clo1.2)、
  劇場(超高密度・開演前予冷)、屋内プール(超高潜熱・高室温維持=除湿+再熱、
  `strat_pool_dehumid`)、冷蔵倉庫(低温維持4℃・低ADP、`strat_cold_storage`、
  units の min_adp を下げて構成)、過大能力、熱帯、乾燥地(昼夜差大)、学校教室。
  これらはすべて既存パラメータの組み合わせで表現(制御の適用範囲を体系的に拡張)。
  さらに非オフィス用途の冬(住宅・学校・商業・劇場=`strat_auto_changeover`)と
  新用途(ホテル客室・一般病室)を追加し、「用途×季節」のマトリクスの空白を解消。
  冬シナリオは冬の着衣(clo1.0)で快適評価。内部発熱主導の建物(商業・劇場)は
  混雑時に暖房需要が下がる(大空間は蓄熱で緩慢)ことも確認。

  **カバレッジ・マトリクス(用途×季節)と記号の意味** — 記号は「グリッドの
  埋まり具合」ではなく**編集方針**を表す(重要: △・— は**能力の欠落ではなく**、
  全セルはパラメータ変更で生成可能。✓は「マス目」でなく "distinct な制御の
  教訓" に対して与える。用途×季節は 17 設計軸の射影で、多くのセルは設計空間で
  同一点に潰れるため、重複するセルは登録しない):
  - **✓**: その組み合わせが**別個の制御の教訓**を持つため名前付きシナリオとして登録。
  - **△**: 表現可能だが教訓が他セルと重複する near-duplicate。独立登録せず
    `get_scenario`+パラメータ変更で作る(例: 住宅・居室(梅雨)=住宅+梅雨の
    既存2件の掛け合わせで新規性なし)。
  - **—**: 未作成かつ独立させる価値が低い(実務で稀、または季節がその用途の
    支配的課題を変えない。例: 劇場(梅雨)は在室密度が支配的で季節に非依存)。

  | 用途＼季節 | 盛夏 | 梅雨 | 中間期 | 冬 | 寒波 |
  |---|---|---|---|---|---|
  | 一般オフィス | ✓ | ✓ | ✓ | ✓ | ✓ |
  | 住宅・居室 | ✓ | △ | △ | ✓ | △ |
  | 住宅・寝室 | ✓ | △ | — | △ | — |
  | 学校教室 | ✓ | △ | △ | ✓ | — |
  | 劇場・ホール | ✓ | — | △ | ✓ | — |
  | 商業施設 | ✓ | △ | — | ✓ | — |
  | ホテル客室 | ✓ | — | — | △ | — |
  | 一般病室 | ✓ | — | — | △ | — |
  | 厨房・レストラン | ✓ | △ | — | — | — |
  | ジム・運動施設 | ✓ | △ | — | — | — |

  季節に依らない/特殊気候(上表と別枠): サーバー室・美術館・手術室・屋内プール・
  冷蔵倉庫・倉庫(大熱容量)・熱帯・乾燥地。運用軸(どの用途にも重ねられる横断):
  時間帯別料金・デマンドレスポンス・DCV・機器劣化・過大能力・立ち上げ・
  夜間セットバック・2ゾーン。

- **自動チューニング(拡張C・最適化)**: `tune(base_factory, param_space,
  make_strategy, budget, comfort_target, robust_n)` が、パラメータ化した戦略族
  (`parametric_cooling_strategy`: 設定温度・最低ADP・偏差ゲイン・気流)を
  ランダム探索+座標降下(scipy不要)で最適化。目的=comfort_weight·max(0,
  目標快適−快適)+energy_weight·電力。`robust_n>1` で評価をロバスト化(最悪10%=
  B と連成)。`TuneResult.best_theta`/`.best_strategy()`/`.pareto()`(非劣解)、
  `plot_tune`(全試行+パレートfront+最適点)。検証点: 同 seed で再現、パレートが
  電力昇順で快適単調、最適解が基準26℃より省エネで目標快適を確保。知見: 最適解は
  「設定27℃+気流0.3」——強冷房より2割省エネで同等快適(気流が効く原理を自動発見)。
- **通年運転(拡張A・実気象年)**: `office_year(weather_df, strategy)` /
  `annual_simulate(scenario, strategy, weather_df)` が、標準年8760時間(dt=60分)を
  既存 `simulate` で1回回し、`AnnualResult`(年間電力量・年間快適時間率・月別内訳)を
  返す。外気は `weather.synthetic_year`/`load_epw`、内部発熱は `annual_internal_schedule`、
  **着衣 clo は `seasonal_clo` で季節追従**(夏0.5/冬1.0)——そのため Scenario の met/clo も
  時系列対応にした(後方互換)。検証点: 8760行、夏>冬の平均室温、冷暖(通年快適)が
  冷房のみより年間快適が高い。知見: 単日(夏・冬)では見えない**中間期の快適の谷**
  (広帯の自動切替が春秋に落ちる)が通年で表面化。`energy`/`apf` と地続き。
- **ロバスト性評価(拡張B・モンテカルロ)**: `robustness(base_factory, strategy,
  n, seed)` が、外気温・湿度・内部発熱・発生水分をランダムに振った n 日で戦略を
  評価し、**分布(中央値/p10/p90/最悪/最悪10%平均=CVaR)**を返す。
  `compare_robustness` は複数戦略を**同じ日の集合**で公平比較し最悪10%で降順。
  `sample_scenario`(摂動生成)・`plot_robustness`(箱ひげ)。物理は変えず
  `simulate` をラップするだけ(既存の全シナリオ×戦略に適用可)。
  検証点: 摂動ゼロで分布が潰れる(中央値=p10=p90)、同 seed で再現、外れ日に
  強い戦略(PMV基準)が脆い戦略(28℃緩和)より最悪日の快適が高い。
  知見: 単日で良く見える「28℃+気流」は最悪日に快適0%へ崩れ、基準26℃/PMV
  基準は最悪10%でも快適を維持する(平均でなく tail で判断すべき)。
- **感度分析(拡張N・DOE)**: `sensitivity(base_factory, parameters={名:(低,高)},
  strategy, method, output)` が、どの**機器/制御パラメータ**が快適・省エネに効くかを
  定量化し重要度ランキングを返す(R&D投資・設計の優先順位付け)。3手法を numpy のみで
  実装: `oat`(トルネード=各1本を低↔高に振る/頑健)、`morris`(elementary effects の
  μ*=効き・σ=非線形/交互作用でスクリーニング)、`sobol`(Saltelli+Jansen推定で1次 Si・
  全次 ST を分散分解)。パラメータ名は Scenario 属性、`'unit.<field>'` で全室内機属性
  (例 `'unit.eta_sys'`)を振れる。`plot_sensitivity` が手法別に可視化。B と同じく
  `simulate` をラップするだけ。検証点: `output="energy"` で圧縮機効率・内部発熱が上位・
  気流は振れ幅≈0(電力に無関係)、`output="comfort"` では逆に気流が効き効率は≈0
  (設定温度を保つ限りCOPは室内状態を変えない)、3手法とも同じ序列、同 seed で再現、
  指数は[0,1]。知見: **磨くべきは圧縮機効率と負荷側(内部発熱)**、快適の伸びしろは
  **気流**——効かせたい出力ごとに投資先が入れ替わることを定量で示す。
- **実機リアリズム(拡張D・機器の癖)**: 戦略が `t_target`(目標室温)を返すと、
  ADP直接指定でなく**アクチュエータ層**(`_apply_unit_realistic`)を通す。P制御で能力要求を
  作り、圧縮機の**下限周波数**(`min_freq_ratio`。未満は連続変調できず ON/OFF 発停)・
  **サーモ不感帯**(`deadband_k`)・**最小ON/OFF時間**・**起動立ち上がり**(`startup_tau_min`。
  発停のたびに実効COPが低下)を経て実際に出せる能力を決める。`IndoorUnit` に各フィールドを
  追加(既定=理想インバータで従来と完全同一挙動=後方互換)。`SimResult.cycle_count`/
  `runtime_fraction`、`sizing_sweep(capacities)`(容量掃引で発停/COP/電力を集計)、
  `plot_sizing_sweep`、戦略 `strat_target_26`、簡便関数 `realistic_unit`/`lowmass_scenario`。
  検証点: 軽負荷・低熱容量の室で定格 5→18kW と過大にすると**発停 0→33回・平均COP
  4.11→2.82・電力量+67%**(同一負荷で快適は100%維持)、理想インバータは発停0、ADP直接指定は
  運転列も出ず `cycle_count=0`、`hunting_index` 振幅が過大能力で増大。知見: **過大能力は
  「余裕」でなく短サイクルで損をする**。ただし高熱容量の室はフライホイール効果で発停しない
  ため、現象の観察には低熱容量の室(`lowmass_scenario`)が要る。
- **放射・MRT(拡張E・H)**: 空気温だけでなく**平均放射温度 MRT**を快適評価に入れる
  (`Scenario.mrt_enabled`)。MRT は放射面の面積加重平均+残りは室空気温で、`pmv_ppd(tr=MRT)`
  に渡す(作用温度=(空気温+MRT)/2 も記録)。**受動外皮**は内表面温度を準定常
  `T_surf=T_room−(U/h_i)(T_room−T_out)` で算定(冬の冷たい窓=室温より低温)。**能動放射面**は
  `RadiantUnit`(表面温度 `surface_temp` を制御、放射+対流で顕熱授受・除湿なし・表面<露点で
  結露判定・冷水運転で高COP)。`SimResult.mean_mrt`/`condensation_fraction`、戦略
  `strat_radiant_cool`、シナリオ `radiant_cooling_scenario`/`cold_window_scenario`。既定
  `mrt_enabled=False` で従来と完全同一(tr=空気温=後方互換)。検証点: 冷たい窓で MRT<空気温→
  同一空気温でも PMV 悪化(−0.97→−1.31)、放射冷房は**空気温26.9℃でも MRT23.8℃→作用温度
  25.4℃→快適100%**・気流0.10(ドラフトレス)・結露0%、表面を露点未満に強制で結露判定が立つ。
  知見: **放射は「低い MRT で高めの空気温でも快適」を作れる**(全空気式と別の快適の作り方)。
- **デシカント除湿(拡張F・潜顕分離)**: 冷却除湿と別原理の新ユニット `DesiccantUnit`。
  吸着材が水蒸気を直接つかまえ、**冷やさず潜熱だけ除去**する(絶対湿度↓)。吸着熱で空気は
  **乾いて暖かくなる**(顕熱付加=室の net_gain に加算)。再生エネルギー=除湿量×潜熱÷`regen_cop`
  を電力に計上。戦略 `strat_desiccant_split`(デシカントで除湿・通常機は温度制御に専念)/
  `strat_cooling_dehum`(比較)、シナリオ `desiccant_scenario`(高潜熱・低顕熱)。設定
  `{"desiccant_on": True}`。検証点: `_apply_desiccant_unit` は除湿(moisture>0)と顕熱付加
  (desiccant_sensible>0・冷却の sensible_kw=0)を同時に返す=潜顕分離、**同じ26℃でもデシカント
  分離 RH51%・冷却除湿のみ RH74%**(冷却除湿は温度を保つ限り乾かせない)、再生エネルギーで電力増、
  既定 off で後方互換。知見: **潜熱が高く冷却除湿が過冷却/乾かしきれない用途(外気処理・プール・
  厨房)で、潜顕分離が室温を保ったまま湿度を下げられる**(代償は再生エネルギー)。
- **気化冷却(拡張G・非圧縮式冷房)**: 水の蒸発潜熱で**圧縮機なし**に冷却する新ユニット
  `EvaporativeUnit`。デシカント(温めて乾かす)と対で、**加湿して冷やす**。**外気**を入口に
  給気温度=外気乾球−ε(外気乾球−外気湿球)。`mode="direct"`(給気が加湿される)/`"indirect"`
  (顕熱のみ冷却・室は加湿しない)。電力はファン+ポンプのみ、水を消費(`SimResult.water_liters`)。
  戦略 `strat_evaporative`、シナリオ `arid_evap_scenario`/`humid_evap_scenario`、設定
  `{"evap_on": True}`。検証点: 乾燥地で**室温27.8℃・電力DXの約1/9・水358L**、湿潤地では
  湿球が高く冷却量が小さい(乾燥地専用)、直接は加湿し間接は加湿しない、圧縮機なしで電力小、
  既定 off で後方互換。知見: **乾燥地なら圧縮機なしで大幅省エネ**(代償は水消費と、直接式では
  加湿)。デシカント(乾かす)と気化冷却(冷やす)を組み合わせれば湿潤地でも成立し得る
  (デシカント空調サイクル)。
- **全熱交換・VRF熱回収(拡張I・熱回収)**: 換気とゾーン間の熱を回収する。
  **ERV(全熱交換)**は排気↔給気で顕熱・潜熱を交換し外気負荷を下げる(`Scenario.erv_sensible_eff`/
  `erv_latent_eff`。既定0=回収なし)。顕熱回収は基準換気負荷を eff だけ打ち消し、潜熱回収は給気の
  絶対湿度を室内側へ寄せる。`doas_erv_scenario`。**VRF熱回収**は2ゾーンで片冷房・片暖房のとき冷房
  排熱を暖房へ融通(`TwoZoneScenario.vrf_heat_recovery`)、回収量=min(総冷房,総暖房)ぶん暖房動力が
  浮く(室温は不変・電力だけ削減)。`vrf_hr_scenario`/`strat_two_zone_changeover`、履歴列「熱回収 [kW]」。
  検証点: 高換気の室で ERV は**快適0%→78%・電力−31%**(同じ機器で快適を可能に)、全熱型は顕熱型より
  RH↓、VRF熱回収は同時冷暖房で合計電力↓・室温不変、既定で後方互換。知見: **換気負荷が支配的な用途
  (病院・厨房)ほど ERV が効き、同時冷暖房が起きる建物では VRF熱回収で捨てる熱を再利用できる**。
- **一次エネ・CO2・エクセルギー(拡張K・評価軸)**: kWh でなく環境価値のものさしで評価する。
  `SimResult.primary_energy_mj`(電力×9.76)/`primary_energy_gj`/`co2_kg`(×0.43)は `units` の係数で換算。
  **室系エクセルギー**(`exergy()`/`exergy_efficiency`)は供給エクセルギー(電力≒全量エクセルギー)vs
  快適維持の最小仕事(逆カルノー `W_min=Q·|T_out−T_room|/T_room`)を比べ、効率=最小/供給・破壊=供給−最小。
  `sustainability_report(scenario, strategies)`(CO2昇順)・`plot_sustainability`。検証点: 電力→一次エネ×9.76・
  CO2×0.43、効率0〜1(冷房~0.08=低ΔTを高質な電力で賄うため低い)、**低外気温暖房ほどエクセルギー破壊が
  増える**(0℃19.0 vs 10℃12.2 kWh)。知見: **バラバラなエネルギー源(電力・廃熱・水)を一次エネ・CO2という
  共通の尺度に乗せて機器を横並び評価できる**。エクセルギーは「質の浪費」(小さな温度差を高質な電力で賄う無駄)を
  可視化し、放射・気化冷却・熱回収の価値を2次法で裏付ける。
- **空質 IAQ(拡張J・評価軸)**: `simulate` の各ステップに CO2・PM2.5・感染リスクの物質収支を
  追加(`Scenario.iaq_enabled`。既定オフ=計算せず=後方互換)。CO2=在室発生と外気換気の収支、
  PM2.5=外気持込×(1−`filter_efficiency`)+室内発生−換気・沈着・空気清浄機(CADR)、感染=Wells-Riley
  (清浄空気量=外気換気+清浄機)。戦略は `state["co2"]`/`state["pm"]` を見て換気(`_ventilation_ratio`)や
  清浄機(`_purifier_ratio`)を判断。`SimResult.mean_co2`/`co2_exceed_fraction`/`mean_pm`/`infection_risk`、
  `strat_co2_dcv`(CO2需要制御換気)・`iaq_office_scenario`。検証点: 換気150→600で CO2 2685→1066 ppm・感染
  59→20%(省エネ×空質のトレードオフ)、**空気清浄機は感染・PM を下げるが CO2 は不変**(換気だけが CO2 を除く)、
  CO2-DCV は換気一定より CO2↓、既定で後方互換。知見: **快適×省エネに空質を足した多目的評価ができ、
  換気(全部下がるが電力増)と空気清浄機(感染・PMだけ下がる)の役割分担・機器価値を定量化できる**。
- **LCC・投資回収(拡張L・評価軸)**: 高機能機器・制御が**初期費に見合うか**を機器寿命の総コストで評価。
  `lifecycle(options, years, price_kwh, discount_rate)` は各案の年間電力量(直接指定か通年計算=拡張A)と
  初期費・保守費・更新費を `lcc.compare` に渡し、現在価値で比較(`lcc` の `.summary()` で逆転=回収年、
  `plot_lcc` で図)。`simple_payback_years(base, option)`=初期費差÷年間電気代削減。検証点: 高効率+ERV機は
  標準機を**単純回収5.1年・割引後7年で逆転**し15年LCC最安、デシカント併用は回収22.7年で不利、省エネにならない
  案は回収不能。知見: **省エネ量を初期費差と突き合わせ「何年で回収するか」という経営判断の物差しが加わる**。
  K(環境価値)と合わせ、機器の価値を環境・経済の両面で語れる。
- **真のMPC(拡張M・最適制御)**: 固定ルールでなく、1R1C線形室モデルで数時間先の外気・日射・料金
  の予報を用い、**後退ホライズンの動的計画法(DP、scipy不要)**で冷房出力軌道を最適化する予測制御。
  目的=電気代+快適帯逸脱ペナルティ。毎ステップ DP を解き最初の一手を適用(出力を `u=gain·(T−ADP)` で
  ADP に逆変換)。`make_mpc_strategy(scenario, horizon_h, comfort_lo/hi, weights)`・`mpc_pricing_scenario`
  (午後高料金)。検証点: **反応型499円→MPC 194円(−61%)・快適96%維持**、高料金帯の電力を先回り予冷で
  ほぼ0にシフト、手書きロードシフト(279円・快適62%)よりコスト・快適とも上、ホライズン延長で改善→頭打ち。
  知見: **C(パラメータ最適化)が「設定の最良」なら M は「運転そのものの最良」**——ロードシフト・プレクールを
  賢さで自動的に導き、その機器で到達可能な制御の上限(ベンチマーク)を示す。内部モデルは顕熱の理想化なので、
  乾き・十分能力の条件で実挙動とよく一致する。
- **局所不快(拡張O・ISO 7730)**: 全身 PMV では見えない部位ごとの不快を指標化。`comfort` に
  `draught_rate`(気流ドラフト DR)・`vertical_diff_pd`(上下温度差)・`floor_temp_pd`(床温度)・
  `radiant_asymmetry_pd`(放射非対称・冷壁/暖天井)・`local_discomfort` を実装(ISO 7730 の式)。
  zonesim は `SimResult.draught_risk()`(気流・室温履歴から DR 平均/最大/不満時間率)・`local_discomfort()`
  (MRT があれば放射非対称を自動算定)。検証点: ISO 7730 参照値一致(DR(24,0.15,40)=12.9%・floorPD 25℃で
  最小6%・放射非対称は暖天井>冷壁)、**気流で快適を補う戦略はドラフト DR を 9%→27%に増やす裏コスト**。
  知見: **「気流で28℃を快適に」は全身PMVを助けるが局所ドラフトを生む**——スポット/パーソナル空調や
  床暖房(足元PD)の評価に、全身指標と別の物差しが要ることを定量で示す(詳細な分布はCFD領域)。
- **鉛直成層(拡張P・上下温度分布)**: 室を高さ K 層に分け、層間混合・**鉛直移流**(給気が下から上へ
  上昇し上端で排気)・外皮貫流・内部発熱(プルームで上層へ)で結合する nodal ODE を陽的オイラー+
  自動サブステップ(強混合でも安定)で解く。`StratifiedScenario`・`simulate_stratified` →
  `StratifiedResult`(`.gradient_k`/`.head_foot_dt`/`.profile`)、`displacement_scenario`/`mixing_scenario`、
  `plot_stratified`。検証点: 置換換気で床20.5→天井31.6℃(上下差11.1K・頭足差3.0K)、**混合換気は上下差
  3.1K でほぼ均一**、給気位置を上げると成層縮小、強混合でも発散しない、頭足差を拡張O の上下温度差PD
  (置換4.0% vs 混合0.6%)へ供給。知見: **置換換気の「下涼・上暖」を1Dで近似でき、吹出口位置・
  換気方式が上下温度分布=足元快適に与える影響を評価できる**(真の3次元気流・噴流はCFD=範囲外)。
- **内蔵戦略カタログ** `library()`(検討結果は「蒸し暑い日 / 乾いた日」で
  快適時間率[%]・湿度過多率[%]・電力[kWh]。詳細な一覧表と各案の実体は
  ノートブック 23 と `zonesim/strategies.py` の `strat_*` docstring を参照):

  | 戦略 | 制御ロジック | 有利な条件 | 総評 |
  |---|---|---|---|
  | 基準:全機一律26℃ | 同一ADPで室温26℃の比例制御 | 無難な基準線 | 快適だが電力大・湿度放置 |
  | 緩和:28℃設定 | 28℃狙い(ADP高め) | 省エネ最優先 | 単独では快適域に入らない |
  | 28℃+気流0.4 | 28℃+気流0.4 m/s | 乾いた日 | 乾いた日は快適×省エネで最良 |
  | 役割分担:A除湿/B顕熱 | A=低ADP除湿専任, B=高ADP顕熱 | 潜熱負荷が高い環境 | 湿度制御は唯一無二・快適は伸びず |
  | 役割分担+気流0.4 | 上記+気流0.4 | 蒸し暑い日 | 蒸し暑い日のバランス点 |
  | PMV基準制御 | PMV≈0を目標に湿度込みで能力決定 | 快適最優先 | 快適最高クラス・電力大 |

- **設計上の知見**(校正で確認): 同一温度では湿度が PMV に与える影響は
  小さく(RH10%でPMV≈0.1)、快適性は**温度と気流が支配**。役割分担
  (ユーザー仮説「A除湿/B顕熱で快適性と省エネ両立」)は潜熱負荷が高い環境で
  湿度制御に効くが、快適性の両立には気流併用が鍵で、乾いた日には1台を除湿
  固定すると顕熱処理が手薄になり**逆効果**になり得る(=最適戦略は負荷条件依存)。
- 検証点: シミュレーション実行と記録長、停止戦略で電力0・室温非低下、
  低ADPで除湿増、高ADPで高COP、気流で快適時間率向上、役割分担で
  湿度過多率低下、evaluate_strategies の行数・列。
- 制約: 1質点・完全混合(室内の温湿度ムラは非対象=CFD領域)。戦略の
  序列付けとメカニズム理解が目的で、絶対値・機種選定の根拠には使えない
  (実機のサーモオフ・下限周波数・風量制約は別途)。

### 12.15 機会分析・意思決定支援(`opportunity.py`)

zonesim の戦略比較を「次の開発・企画アクション」に変換する意思決定層
(詳細はノートブック 24)。

- **受入基準** `AcceptanceCriteria(comfort_min_pct=80, humid_max_pct=10,
  energy_budget_kwh=None, peak_kw_max=None)`: 既定値の根拠は
  ASHRAE 55(80%受容)・ASHRAE 62.1(RH>60% の微生物リスク)。
  `judge(metrics)` は `results.Verdict` を返す。
- **トレードオフ比較** `tradeoff_study(scenario, strategies, criteria, baseline)`
  → `TradeoffResult`(判定付き比較表・パレート最適・推奨戦略=合格中の
  電力最小・省エネ余地)。
- **示唆生成** `find_insights(study)`: 「指標→閾値→根拠→有効な機器仕様」の
  4点セットを持つルール5本(未充足セグメント / 潜熱ボトルネック(潜熱比率
  >0.30=設計SHF 0.7相当) / 体感補助の機会 / デマンド機会(負荷率<0.5) /
  制御ソフト機会(省エネ余地≥15%))。`summarize_for_planner(study)` は
  企画者向け自然文サマリー。
- **セグメント俯瞰** `cross_evaluate(scenarios, strategies, criteria)`(直積の
  縦持ち表)、`opportunity_map(...)`(制御機会スコア=省エネ余地 [%] と
  製品機会スコア=快適・湿度・潜熱の未充足の2軸。重みは引数 weights で変更可)、
  `unmet_needs(om)`(自然文リスト)。
- **可視化** `plot_tradeoff` / `plot_cross_matrix` / `plot_opportunity_map`
  (★=推奨、✗=不合格、4象限マップ)。
- 検証点: judge の Verdict(根拠非空)、パレート支配関係、未充足/充足
  セグメントで示唆ルールの発火/非発火、スコアの非負・順序。
- 制約: スコアの合成重みは判断の出発点であり、事業性(市場規模・開発費)は
  含まない。zonesim の制約(1質点・完全混合)をそのまま引き継ぐ。

### 12.16 基盤ユーティリティ(`props.py` / `validation.py` / `results.py`)

応用層を支える基盤層(設計背景は docs/REBUILD_PROMPTS.md E 章)。

- **`props.py`** — CoolProp の危険パターン専用ラッパー。
  `quality(p, h, ref, strict=False)`(二相域外の番兵値 -1.0 を NaN または
  ValueError に)、`t_sat` / `p_sat` / `dp_dt_sat`(飽和線 `line="dew"|"bubble"`
  を必須で明示 — 非共沸冷媒の温度すべり対応)、`gauge_to_abs_mpa` /
  `abs_to_gauge_mpa`。単純な物性取得(密度・エンタルピー等)は対象外
  (ラッパーは危険パターン専用)。
- **`validation.py`** — `require_positive` / `require_nonnegative` /
  `require_range` / `require_in`。検証通過時は値をそのまま返す(代入と併用可)。
  例外はすべて理由文付き ValueError。
- **`results.py`** — `ResultBase`(summary() 契約・`str()` で可読・
  verdict_rows() ヘルパー。スキーマは強制しない)と `Verdict`(合否・
  ラベル・定量的理由・根拠の4点セット、イミュータブル)。
  パッケージ直下から `from hvactools import Verdict, ResultBase` 可。
- 検証点: 番兵値→NaN/strict時ValueError、bubble/dew の差が R407C で出る、
  移行前後の代表計算のビット単位一致、frozen dataclass が ResultBase を
  継承できる。

---

## 13. 検証(バリデーション)

`tests/` の pytest スイート(モジュールごとに test_*.py、計525テスト)が
以下を自動確認する。実行は `python -m pytest`(一部だけなら
`python -m pytest tests/test_cycle.py -v`)。あわせて `tests/_output/` に
各図のサンプルを書き出すので、見た目の目視確認にも使える。
主な検証観点:

1. R410A 標準条件(蒸発5°C/凝縮45°C, η=0.75)で COP が常識的範囲(2〜6)
2. 暖房COP = 冷房COP + 1(熱力学的恒等式)
3. 熱収支: 凝縮器放熱 = 冷凍能力 + 圧縮動力(誤差 < 0.05 kW)
4. 膨張弁出口が二相域(乾き度 0〜1)
5. COP 感度の単調性(蒸発温度↑で COP↑、凝縮温度↑で COP↓)
6. 湿り空気: 湿球<乾球、混合点の内分性、全熱=顕熱+潜熱、0<SHF<1
7. 全 4 種の図(matplotlib×2, plotly×2)がエラーなく生成される
8. ERV: 出口温度の内分性、夏の熱交換推奨/中間期のバイパス推奨の判定
9. 診断: 健全ケースが「良好」、冷媒不足ケースで警告(過熱度過大)を検出、
   逆算断熱効率が設計値と一致(±0.02)
10. 気象: 合成データが 8760 時間、夏冬の温度差、3 モード分類、
    ポテンシャルが正値
11. 換気: 必要換気量 ≈ 34 m³/h/人(慣用値と整合)、時系列が定常解に収束、
    ACH6 の 99% 除去 ≈ 46 分(CDC 表と整合)
12. bin: 冷房・暖房の期間成績係数が常識的範囲(2〜8)、APF風指標の算出
13. 結露: 単板ガラス(外気 0°C・室内 22°C/50%)が結露判定、
    断熱性能と余裕の単調関係
14. ε-NTU: Cr=0 の解析解一致、両側熱収支の一致、逆算UAの整合、向流>並流
15. 二段圧縮: 大圧力比で単段よりCOP向上・吐出温度低下、最適中間圧が
    幾何平均近傍
16. 性能マップ: 合成データで R²>0.99、定格点予測が実測と±2%
17. 不確かさ: 寄与率合計=100%、線形関数の伝播が解析解と一致
18. 搬送動力: 60%流量で回転数制御がダンパ絞りの半分未満、
    定格点では両者ほぼ同等
19. 騒音: 60+60=63dB、距離2倍で−6dB、NC曲線どおりの入力がそのNC判定
20. PM2.5: フィルタ性能と室内濃度の単調関係、I/O比<1、時系列の定常収束
21. 室温応答: 設定温度到達、能力2倍で立ち上がり短縮、サーモ制御の発停
22. LCC: 初年度は安価な案が有利、期間末で高効率案が逆転
23. JIS APF: 東京分布の合計時間(冷房1569h/暖房2707h)、交点温度の解析解
    (係数使用時 t_b=35.0、訂正版 式B.74 の t_a)との厳密一致、
    定数EER・CD=0 で CSPF=EER の恒等、HSTL の機器非依存性、
    極小能力機で HSPF→1(電熱支配)、現実的な機種で APF が妥当な範囲
24. 快適性: ISO 7730 検証ケースとの一致(PMV=−0.75±0.02)、温度・着衣・
    気流に対する単調性、WBGT の区分判定
25. 冷却塔: 定格点ラウンドトリップ、出口水温>湿球、湿球単調性、
    蒸発量の熱収支整合
26. M&V: 合成データの真のモデル(5P・CP温度・ベース)復元、G14品質指標、
    削減の有意判定(変化なしデータでは非有意)
27. FDD: 仕込んだスパイク・ドリフトの検知、正常系列での誤報なし、
    回帰残差の勾配復元
28. サイジング: 圧損の径単調性、実務感覚値(3000m³/h・φ400 ≈ 6.6m/s、
    10kW R410A 吸入管 φ19.05)との整合
29. 単位換算: 既知係数(1USRt=3.517kW 等)・ラウンドトリップ・次元エラー
30. レポート: HTML生成・表と図の埋め込み・plotly JS の単一読み込み・
    エスケープ処理
31. ダッシュボード(cycle_explorer / psychro_explorer / ventilation_explorer)
    の構築と初期計算がエラーなく通る(表示自体はブラウザが必要なため対象外)
32. 設計負荷: U値の直列合成一致、断熱で U↓、負荷が正で 0<SHF<1、
    暖房は日射・内部発熱を見込まない
33. エクセルギー: 収支恒等式 W=W_min+ΣI(±0.01kW)、0<η_ex<1、破壊は非負
34. 冷媒環境: CO2換算、点検頻度しきい値、TEWI内訳の和=合計、間接>直接、
    低GWPで直接影響減
35. 蓄熱: 水蓄熱の容量恒等式、氷<水、ピーク電力<負荷ピーク、蓄熱でコスト減
36. 水搬送: 熱流量の順逆一致、ΔT比0.6で低ΔT検出、0.5負荷で0.5³
37. 日射: 正午に高度最大・南向き、夏>冬、夜間0、東朝/西午後、正午ほど庇日影増
38. クリーンルーム: クラス5・0.5µm≈3520、クラス⇔濃度往復、ACH↑で清浄、
    求めた ACH が目標達成
39. 保温: 厚いほど放熱減、表面温度が流体と外気の間、冷配管は厚いほど表面温度上昇、
    経済厚で合計コスト最小
40. 制御: FOPDT復元(K±0.05/T±10%/L±5s)、slowでKp↓、正弦波=ハンチング判定・
    ノイズ=非判定
41. 台数制御: 低負荷で最少台数(丸め比較バグの回帰)、高負荷で全台、切替点単調、
    定COPでIPLV一致
42. デマンド: ピーク/平均/負荷率、予測ペース(20分90kWh→270kW)、警報段階
43. 計測整合: 補正後に拘束 A·x=b を厳密充足、最大標準化補正量の点を検出
44. Wells-Riley: 換気↑・マスクで確率低下、逆算換気量で目標確率に一致
45. zonesim: 実行と記録長、停止戦略で電力0・室温非低下、低ADPで除湿増、
    高ADPで高COP、気流で快適時間率向上、役割分担で湿度過多率低下
46. 参照値との照合(`test_reference_values.py`。内部恒等式ではなく**外部の
    公表値・解析値**との答え合わせ): 太陽の南中高度=90−緯度+赤緯(至点で
    厳密一致、分点は近似式の誤差を許容)、湿り空気の ASHRAE 代表点
    (25°C/50%RH で W≈9.9g/kg・h≈50.4kJ/kg・湿球≈18°C・露点≈13.9°C)、
    ε-NTU の教科書閉形式解、ISO 7730 の PMV 検証ケース、単位換算の定義係数。

参考値: 上記標準条件で 冷房COP ≈ 4.0、吐出温度 ≈ 75°C(実行時の出力で確認可)。

---

## 14. 既知の制約と拡張のヒント

| 制約 | 拡張するなら |
|---|---|
| 単段サイクルのみ | `cycle.py` に二段圧縮クラスを追加(状態点を 8 点に拡張) |
| 超臨界 CO2 非対応 | ガスクーラ出口圧力を独立変数にしたクラスを別途実装 |
| 断熱効率が一定値 | 圧力比の関数 η(π) を引数で受け取れるよう拡張 |
| 湿り空気線図が直交座標 | JIS 斜交座標が必要なら変換行列を `psychro_chart.py` に追加 |
| プロセス線が直線表現 | 冷却コイルの実経路(曲線)は中間点を数点計算して折れ線化 |
| 設計負荷が定常近似 | 蓄熱遅れ・年間積算は非定常モデル(2R2C 以上や動的計算)へ |
| zonesim が1質点・完全混合 | 室内の温湿度ムラ・吹き分けは多ゾーン化 or CFD 連携 |
| COP が解析(カルノー比)モデル | performance_map の実測マップを zonesim の COP に差し込む |

## 15. 依存ライブラリ

| ライブラリ | 役割 | ライセンス |
|---|---|---|
| CoolProp ≥ 6.4 | 冷媒物性(REFPROP 相当の状態方程式) | MIT |
| PsychroLib ≥ 2.5 | 湿り空気物性(ASHRAE 2017 準拠) | MIT |
| numpy / pandas | 数値計算・表形式出力 | BSD |
| matplotlib / plotly | 静的・インタラクティブ描画 | PSF系 / MIT |
| ipywidgets ≥ 8.0 | スライダー付きダッシュボード | BSD |
