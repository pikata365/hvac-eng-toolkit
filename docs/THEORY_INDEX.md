# 理論・規格名 → モジュール索引

「理論名では探せない」問題(docs/REBUILD_PROMPTS.md E 章)への補償として、
ソースコードから機械生成した索引です。**手で編集しないでください**
(再生成: `.\.venv\Scripts\python.exe scripts\build_theory_index.py`)。

| 理論・規格 | 説明 | モジュール |
|---|---|---|
| ISO 7730(PMV/PPD・局所不快) | 温熱快適性の国際規格 | `comfort`, `opportunity`, `zonesim.core`, `zonesim.submodels` |
| ASHRAE 55(温熱環境) | 快適域・80%受容の根拠 | `opportunity` |
| ASHRAE 62.1(換気・湿度) | 必要換気量・湿度上限の根拠 | `opportunity` |
| JIS C 9612(APF) | ルームエアコンの通年効率 | `apf`, `energy` |
| 建築物衛生法(CO2 1000ppm 等) | 室内環境基準の法的根拠 | `results`, `ventilation`, `zonesim.core` |
| PMV / PPD | 予測平均温冷感申告・予測不満足者率 | `comfort`, `opportunity`, `zonesim`, `zonesim.analysis`, `zonesim.core`, `zonesim.plots`, `zonesim.scenarios`, `zonesim.strategies`, `zonesim.submodels` |
| WBGT(暑さ指数) | 熱中症リスク指標 | `comfort` |
| ε-NTU 法 | 熱交換器の性能計算 | `cooling_tower`, `heat_exchanger` |
| Wells-Riley モデル | 空気感染リスクの確率モデル | `ventilation`, `zonesim.core` |
| カルノーサイクル / カルノーCOP | 冷凍サイクルの理論上限 | `cycle`, `exergy`, `interactive`, `zonesim`, `zonesim.core` |
| モリエル線図(p-h 線図) | 冷凍サイクルの状態表示 | `cycle`, `cycle_plot`, `cycle_two_stage`, `diagnosis`, `interactive`, `report` |
| 湿り空気線図 | 空調プロセスの状態表示 | `comfort`, `condensation`, `interactive`, `moist_air`, `plot_style`, `psychro_chart`, `weather`, `zonesim.plots` |
| 装置露点 ADP / バイパスファクタ | 冷却コイルのモデル | `interactive`, `moist_air`, `zonesim`, `zonesim.analysis`, `zonesim.core`, `zonesim.strategies` |
| SHF(顕熱比) | 顕熱/全熱の比率 | `interactive`, `loads`, `moist_air`, `opportunity`, `zonesim`, `zonesim.core`, `zonesim.submodels` |
| Gouy-Stodola の定理 | エクセルギー破壊とエントロピー生成 | `exergy` |
| TEWI / GWP | 冷媒の温暖化影響評価 | `cycle`, `refrigerant_env` |
| FOPDT / IMC-PID | プロセス同定と PID 整定 | `control` |
| CUSUM 管理図 | ドリフト検出 | `fdd` |
| MAD(中央絶対偏差) | ロバストな外れ値検出 | `fdd` |
| Morris 法 / Sobol 指標 | グローバル感度分析 | `zonesim`, `zonesim.analysis`, `zonesim.plots` |
| CVaR(条件付きバリューアットリスク) | 最悪ケースのロバスト評価 | `zonesim.analysis` |
| モデル予測制御(MPC) | 先読み最適制御 | `zonesim.analysis`, `zonesim.scenarios`, `zonesim.strategies` |
| データ・リコンシリエーション | 計測値の整合化と粗大誤差検定 | `reconciliation` |
| GUM(測定不確かさ) | 不確かさ評価の国際文書 | `uncertainty` |
| IPMVP / M&V | 省エネ効果の検証 | `mv` |
| NC 曲線(騒音評価) | 室内騒音の評価曲線 | `noise` |
| IPLV / 部分負荷特性 | 熱源の実運用効率 | `apf`, `diagnosis`, `energy`, `performance_map`, `staging` |
| CoolProp | 冷媒物性ライブラリ(委譲先) | `constants`, `cycle`, `cycle_plot`, `cycle_two_stage`, `diagnosis`, `interactive`, `props`, `sizing` |
| PsychroLib | 湿り空気物性ライブラリ(委譲先) | `comfort`, `condensation`, `constants`, `cooling_tower`, `moist_air`, `psychro_chart`, `uncertainty`, `weather` |
