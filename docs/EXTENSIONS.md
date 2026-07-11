# 拡張機能の設計方針(A〜P)

zonesim(制御戦略サンドボックス)を「別クラスの機能」で深める・広げるための設計方針書です。
もとは実装前の**企画・検討用**でしたが、**A〜P はすべて実装済み**です(各節見出しに ✅ と
実測値を追記)。各項目は共通様式でまとめています:

- **ねらい**: 何が新しく分かる/企画できるか(現状の限界)
- **モデル化**: どう表現するか(要点の式・手法)
- **接続**: 再利用する既存モジュール・データ
- **API骨子**: 新設する関数・データ構造の当たり
- **検証**: 物理恒等式・参照値・既知の脆弱性で確かめる観点
- **重さ/限界**: 実装コスト・リスク・Python(集中定数)での限界

分類(縦に深める4系統):
- **評価を深くする**: A 通年 / B ロバスト性 / C 自動チューニング / N 感度分析
- **物理を深くする**: D 機器リアリズム / E 放射・MRT / O 局所快適 / P 成層
- **機器の種類を増やす**: F デシカント / G 気化冷却 / H 放射パネル / I DOAS・VRF熱回収
- **評価軸を増やす**: J 空質(IAQ) / K 一次エネ・CO2・エクセルギー / L LCC

> 共通の前提: いずれも土台は1〜2質点の集中定数モデル。A〜Pは「評価の厳密さ・機器/放射の忠実度・評価軸」を上げるもので、**詳細な3次元空間分布は範囲外(CFD)**。O・P はその境界に位置する(下記に明示)。

---

## A. 通年運転(実気象年)  [評価]  ✅ 実装済み(zonesim.office_year / annual_simulate)

- **ねらい**: 代表1日でなく標準年8760時間で戦略・機器を評価。年間電力量[kWh/年]・年間快適時間・季節別のAPF風指標。「選んだ日で勝つ」を「1年で勝つ」に。
- **モデル化**: 既存 `simulate()` の1ステップを年間分ループ(状態を連続してウォームスタート)。外気は EPW/標準年(乾球・相対湿度→絶対湿度、直達/水平面日射→`solar`で傾斜面 or EPW直読)。内部発熱・在室は年間スケジュール(平日/休日/季節・学期)。
- **接続**: `weather.load_epw`(EPW読込)、`solar`(傾斜面日射)、`energy`(年間集計・bin)、`apf`(季節指標)。Scenario は既に配列対応なので原理的に8760長を渡せる。
- **API骨子**: `annual_simulate(scenario_template, weather_df, schedule, strategy) -> AnnualResult`(年間電力量・快適時間率・月別/季節別内訳・ピーク日抽出)。
- **検証**: 既存 `energy.bin_method` の年間電力量と桁一致、猛暑期に快適低下・中間期に外気冷房が効く、季節別APFが妥当範囲。
- **重さ/限界**: 中。**性能が肝**(pmv/psychrolib が8760×ステップ×ユニットで数十万回→ dt を15〜60分に、PMVをテーブル近似 or キャッシュ、ベクトル化)。1ゾーンのまま。

## B. ロバスト性評価(モンテカルロ)  [評価]  ✅ 実装済み(zonesim.robustness)

- **ねらい**: 決定論的1日でなく、外気・在室のばらつきに対する**分布**(平均でなく最悪10%・CVaR)。「平均は良いが外れ日に弱い戦略」を炙り出す。
- **モデル化**: シナリオ生成器をパラメータ化(外気ピーク・湿度・在室率・内部発熱を確率分布からサンプル)。N日(100〜1000)を `simulate`、指標のヒストグラム・percentile。
- **接続**: `simulate` をラップ、`numpy.random`。`uncertainty` の発想と地続き。
- **API骨子**: `robustness(scenario_sampler, strategy, n=200) -> Distribution`(快適/電力の p10/p50/p90・worst-case、分布プロット)。
- **検証**: 分布平均が単一決定論ケースに整合、ばらつき増で分布が広がる、既知の脆弱戦略(28℃無気流)が最悪日で崩れる。
- **重さ/限界**: 低〜中。N回のsim(並列化余地大)。**最も費用対効果が高い**(既存40×18に重ねられる)。

## C. 自動チューニング(最適化)  [評価]  ✅ 実装済み(zonesim.tune)

- **ねらい**: 固定18戦略の比較でなく、パラメータ化した戦略族の**最良設定**を探索。「その物件の最良」を出す。
- **モデル化**: 戦略を θ(設定温度・ADP深さ・気流閾値・料金閾値…)を持つ関数に一般化。目的 J(θ)=電力+ペナルティ(快適<目標)。探索はランダム+局所改善/ベイズ最適化(scipy/skopt があれば)。各評価はフルsim。
- **接続**: `simulate`、B(ロバスト目的にするなら合成)、A(通年目的)。
- **API骨子**: `tune(strategy_family, scenario(s), objective, budget) -> best_theta, パレート`(快適-電力)。
- **検証**: 単純凸目的で既知最適に収束、既存18戦略のベストを上回る/同等、**過適合の検出**(別シナリオで劣化)。
- **重さ/限界**: 中〜高。評価回数×sim時間。過適合対策で A/B と組む。

## D. 制御・機器のリアリズム  [物理]  ✅ 実装済み(zonesim: t_target モード / sizing_sweep)

- **ねらい**: 理想ADP指定でなく実機の癖(圧縮機の下限周波数→発停、サーモ不感帯、起動過渡)。**過大能力の短サイクル**やハンチングが初めて再現される。
- **モデル化(実装)**: 戦略が `t_target`(目標室温)を返すと `_apply_unit_realistic` のアクチュエータ層が働く。P制御(比例帯 `p_band_k`)で能力要求を作り、下にアクチュエータ層:
  - 下限周波数 `min_freq_ratio`: 要求がこれ未満だと連続変調できず ON/OFF 発停(ヒステリシス=`deadband_k`、最小 ON/OFF 時間 `min_on_min`/`min_off_min`)。理想インバータ(=0)は0まで連続変調し発停しない。
  - 起動立ち上がり `startup_tau_min`: 発停のたびに能力が鈍り、電力は要求周波数ぶん消費するので**実効COPが低下**(短サイクル損失)。
  - コイルは `design_adp` で運転し SHF(顕潜比)を決める。
- **接続**: `control`(`hunting_index` で発停の振動を診断)。`IndoorUnit` に上記フィールドを追加(既定=理想で従来と完全同一挙動)。`SimResult.cycle_count`/`runtime_fraction`。
- **API**: 戦略は `{unit: {"t_target": 26}}` を返す(ADP直接指定と選択可能=後方互換)。`zs.strat_target_26`・`zs.realistic_unit(...)`・`zs.lowmass_scenario(...)`・`zs.sizing_sweep(capacities)` → 発停/運転率/平均COP/電力/快適の表、`zs.plot_sizing_sweep`。
- **検証(実測)**: 軽負荷・低熱容量の室で容量を掃引すると、定格 5→18kW で **発停 0→33回・平均COP 4.11→2.82・電力量 +67%**(同一負荷、快適は100%維持)。理想インバータは発停0、ADP直接指定は運転列も出ず `cycle_count=0`(後方互換)。`hunting_index` の振幅が過大能力で増大。回帰テストで固定。
- **重さ/限界**: 高。`simulate` の能力決定に別モードを併存させた(既存結果は完全保全)。1ゾーンのまま。**高熱容量の室は物理的に短サイクルしない**(フライホイール効果)ため、発停の観察には低熱容量・軽負荷の室が要る=`lowmass_scenario`。

## E. 放射空調・MRT  [物理]  ✅ 実装済み(zonesim: mrt_enabled / RadiantUnit)

- **ねらい**: 空気温度だけでなく**平均放射温度(MRT)**を評価に入れる。冷たい窓・暖かい床の体感、放射パネル/床暖房の評価。
- **モデル化(実装)**:
  - MRT は放射面の面積加重平均+残りは室空気温: `MRT = Σ frac_i·T_surf_i + (1−Σfrac_i)·T_room`。これを `comfort.pmv_ppd(tr=MRT)` に渡す(tr引数は既存)。作用温度=(空気温+MRT)/2 も記録。
  - **受動外皮**(`mrt_enabled`): 内表面温度を準定常で算定 `T_surf = T_room − (U/h_i)(T_room − T_out)`(h_i=8 W/m²K)。冬は外気で冷えた窓が室温より低温、夏は日射で高温。追加の動的状態は持たない(軽量)。
  - **能動放射面**(`RadiantUnit`): 表面温度 `surface_temp` を戦略が制御し、室と総合熱伝達率(放射+対流)で顕熱授受(**除湿なし**)。面積割合ぶん MRT を動かす。表面<室内露点で**結露判定**。冷水運転なので高蒸発温度=高COP。
- **接続**: `comfort`(tr)、`MoistAirState.tdp`(表面結露)。`SimResult.mean_mrt`/`condensation_fraction`。既定 `mrt_enabled=False` で従来と完全同一(tr=空気温)。
- **API**: Scenario に `mrt_enabled`/`envelope_frac`/`envelope_u_wm2k`、`RadiantUnit(area_m2, surface_temp制御)`、戦略は `{unit: {"surface_temp": 18}}`。`zs.strat_radiant_cool`・`zs.radiant_cooling_scenario`・`zs.cold_window_scenario`。
- **検証(実測)**: 冬の冷たい窓で MRT<空気温→同一空気温でも PMV 悪化(−0.97→−1.31、快適15%→0%)。放射冷房は**空気温26.9℃でも MRT23.8℃→作用温度25.4℃→快適100%**・気流0.10 m/s(ドラフトレス)・結露0%。表面を露点未満に強制すると結露判定が立つ。回帰テストで固定。
- **重さ/限界**: 中。受動MRTは追加状態なし(準定常)。能動放射面は1ステップ顕熱授受のみ(壁体の熱容量遅れは簡略)。1ゾーンでも成立。**H(放射パネル)はこの `RadiantUnit` で実装済み**(チルドビームの誘引対流は未実装)。

## F. デシカント(吸着)除湿  [機器]  ★企画の幅  ✅ 実装済み(zonesim.DesiccantUnit)

- **ねらい**: 冷却によらず**潜熱だけを独立処理**(潜顕分離)。「Aは除湿・Bは室温」を実現する方式の企画。
- **モデル化(実装)**: 吸着ロータを「絶対湿度を下げ、顕熱を上げる(吸着発熱≒潜熱回収+湿潤熱)」プロセスに。処理風量×除湿効率 `dehum_efficiency` で入口w→出口w(下限 `w_floor_g`)、除湿量 = 吸着熱として室に顕熱付加(`sorption_heat_ratio`×潜熱)。再生に熱を要する→再生エネルギー = 除湿量×潜熱 ÷ `regen_cop`(電気ヒータ~0.85、廃熱なら実効高)を電力に計上。
- **接続**: `moist_air`(状態)、`units` の新型 `DesiccantUnit`(既存の潜熱/顕熱/電力集計に map)。吸着発熱は室の顕熱収支(net_gain)に加算。
- **API**: `DesiccantUnit(process_air_m3h, dehum_efficiency, regen_cop, sorption_heat_ratio, w_floor_g)` が `{"desiccant_on": True}`(または `dehum_fraction`)を受ける。戦略 `strat_desiccant_split`/`strat_cooling_dehum`(比較)、シナリオ `desiccant_scenario`。
- **検証(実測)**: `_apply_desiccant_unit` は除湿(moisture>0)と顕熱付加(desiccant_sensible>0、`sensible_kw`=0=冷却しない)を同時に返す=**潜顕分離**。高潜熱・低顕熱の室で、**同じ室温26℃でもデシカント分離は RH51%・冷却除湿のみは RH74%**(冷却除湿は温度を保つ限り乾かしきれない)。再生エネルギーの分だけ電力量は増える(51.2 vs 15.6 kWh)。既定 off で従来と同一(後方互換)。回帰テストで固定。
- **重さ/限界**: 中。デシカント性能は代表値の簡易モデル(等温線・ロータ回転の詳細は非対象)。吸着熱は理論比で近似。プロセスは `moist_air` の枠で成立。

## G. 気化冷却(直接/間接)  [機器]  ✅ 実装済み(zonesim.EvaporativeUnit)

- **ねらい**: 乾燥地で水の蒸発潜熱により**圧縮機なし**で冷却(直接=給気を湿球側へ、間接=湿度を上げず顕熱冷却)。
- **モデル化(実装)**: **外気**を入口にとる(直接気化は乾いた外気を once-through で処理する機器)。給気温度 = 外気乾球 − ε·(外気乾球 − 外気湿球)。直接: 給気は定湿球で加湿され、室へ(給気−室内空気)の水分が加わる。間接: 給気の絶対湿度=外気のまま、顕熱のみ冷却。水消費=蒸発量(直接)/排熱÷潜熱(間接)。電力=ファン+ポンプのみ(圧縮機なし)。
- **接続**: `moist_air`(`twb` 湿球・`from_twb`)、`units` の `EvaporativeUnit`。`SimResult.water_liters`。
- **API**: `EvaporativeUnit(process_air_m3h, effectiveness, mode="direct"/"indirect", fan_power_kw, pump_power_kw)` が `{"evap_on": True}` を受け、顕熱冷却+(直接は)加湿+水消費+小電力を返す。戦略 `strat_evaporative`、シナリオ `arid_evap_scenario`/`humid_evap_scenario`。
- **検証(実測)**: 乾燥地(38℃/湿球低)で**室温27.8℃(DXの30.2℃より涼しい)・電力3.0 kWh(DX 25.6 の約1/9)・水358 L**。湿潤地(33℃/湿球高)ではほとんど冷えない(乾燥地専用)。直接は室を加湿(RH58%)、間接は加湿せず(RH30%)。既定 off で後方互換。回帰テストで固定。
- **重さ/限界**: 低〜中。`moist_air` の湿球で成立。間接の二次側効率は簡略(既定 ε は直接と共通)。once-through 供給は集中定数で近似。

## H. 放射パネル/チルドビーム  [機器](Eと一体)  ✅ 実装済み(パネル/床。zonesim.RadiantUnit)

- **ねらい**: 気流に依らない冷暖房機器(静音・ドラフトレス)の評価。
- **モデル化(実装)**: 冷温水の表面(パネル)温度 `surface_temp` で室と放射+対流授受(`RadiantUnit`、E と一体で実装)。パネル表面<露点で結露→`MoistAirState.tdp` で判定。**チルドビームの誘引対流は未実装**(パネル/床の放射+自然対流のみ)。
- **接続**: E(MRT・tr)、露点。
- **API**: `RadiantUnit(name, area_m2, h_combined_wm2k, mrt_area_frac)`、setting `{"surface_temp": 18}` で水温相当を制御。`simulate` が表面温度・MRT・結露を更新。
- **検証(実測)**: 気流0級でドラフトレス、表面が露点未満で結露警告、放射で MRT を下げ高め空気温でも快適(E の検証と共通)。
- **重さ/限界**: 中(E依存)。チルドビームの誘引・二次側水回路は簡略。

## I. DOAS+ファンコイル / VRF熱回収  [機器・システム]  ✅ 実装済み(zonesim: ERV / vrf_heat_recovery)

- **ねらい**: 外気負荷の回収(全熱交換 ERV)、ゾーン間の**同時冷暖房の熱回収**(VRF)。システム構成の企画。
- **モデル化(実装)**:
  - **全熱交換 ERV**(1ゾーン): 排気↔給気で顕熱・潜熱を交換。顕熱回収=基準換気負荷を `erv_sensible_eff` だけ打ち消す項を net_gain に加算。潜熱回収=給気の絶対湿度を室内側へ `erv_latent_eff` 寄せる(取り込む水分を減らす)。既定 0=回収なし。
  - **VRF熱回収**(2ゾーン): 片ゾーン冷房・片ゾーン暖房のとき、冷房側の凝縮熱を暖房側へ融通。回収量=min(総冷房, 総暖房)、その割合ぶん暖房の圧縮機動力が浮く(`simulate_two_zone` で power から控除)。室温は不変で電力だけ削減。
- **接続**: `Scenario`(erv_*)、`TwoZoneScenario.vrf_heat_recovery`、`moist_air`。
- **API**: Scenario に `erv_sensible_eff`/`erv_latent_eff`/`erv_fan_power_kw`、`doas_erv_scenario`。TwoZoneScenario に `vrf_heat_recovery`、`vrf_hr_scenario`・`strat_two_zone_changeover`、履歴列「熱回収 [kW]」。
- **検証(実測)**: 高換気の室で ERV は快適 **0%→78%**・電力 **32.5→22.5 kWh(−31%)**(同じ機器で快適を可能にし省エネ)、全熱型は顕熱型より RH を下げる。同時冷暖房で VRF熱回収は**合計電力を削減しつつ室温は不変**(電力だけ削減)。既定で後方互換。回帰テストで固定。
- **重さ/限界**: 中。ERV は基準換気に対する簡易回収項(バイパス・着霜は非対象)。VRF熱回収は理想化(回収COPのペナルティなし=マッチした暖房動力を全額控除)で、上限の目安。DOAS+FC の詳細結線は `RadiantUnit`/`DesiccantUnit` との組合せで代替。

## J. 空質(IAQ)の連成  [評価軸]  ★企画の幅  ✅ 実装済み(zonesim: iaq_enabled)

- **ねらい**: CO2・PM2.5・感染リスクを**制御ループに取り込み**、快適×省エネ×空質の多目的化。空気清浄・換気・除菌機器の価値評価。
- **モデル化(実装)**: `simulate` の各ステップに物質収支を追加(既定 `iaq_enabled=False` で計算せず=後方互換):
  - **CO2**: 単一ゾーン収支(発生=在室×`co2_gen_per_person`、除去=外気換気のみ)。ステップ内解析解。
  - **PM2.5**: 外気持込×(1−`filter_efficiency`)+室内発生 − 換気排出・自然沈着・空気清浄機(CADR)。
  - **感染**: Wells-Riley(清浄空気量 Q=外気換気+空気清浄機。指数を積算)。
  換気率(`_ventilation_ratio`)・清浄機出力(`_purifier_ratio`)が空質と省エネのトレードオフに。
- **接続**: `ventilation`(CO2収支・Wells-Riley の式)、既存の換気(`m_vent`/`_ventilation_ratio`)と直結。
- **API**: Scenario に IAQ設定(`occupants`/`pm_outdoor_ugm3`/`filter_efficiency`/`purifier_cadr_m3h`/`infectors`/…)、`SimResult.mean_co2`/`co2_exceed_fraction`/`mean_pm`/`infection_risk`、戦略が `state["co2"]`/`state["pm"]` を見て換気判断。`strat_co2_dcv`・`iaq_office_scenario`。
- **検証(実測)**: 換気 150→600 m³/h で CO2 2685→1066 ppm・感染 59→20%(省エネと空質のトレードオフ)、**空気清浄機(CADR 0→600)は感染 36→14%・PM 22→8 に下げるが CO2 は不変**(清浄機は CO2 を除けない)、CO2-DCV は換気一定より平均 CO2 を下げる。既定で後方互換。回帰テストで固定。
- **重さ/限界**: 中。単一ゾーン完全混合の物質収支(局所濃度分布は非対象)。quanta 率等は代表値。

## K. 一次エネルギー・CO2・エクセルギー  [評価軸]  ✅ 実装済み(zonesim: SimResult K指標 / sustainability_report)

- **ねらい**: kWhでなく**一次エネ・CO2・2次法(エクセルギー)効率**で評価。環境価値を訴求する機器の企画。
- **モデル化(実装)**: `simulate` の電力・熱量履歴を後処理。一次エネ=`units.to_primary_energy`(電力×9.76)、CO2=`units.to_co2`(×0.43)。**室系エクセルギー**は供給エクセルギー(電力=ほぼ全量エクセルギー)vs 快適維持の最小仕事(逆カルノーで室↔外気の熱を汲む `W_min=Q·|T_out−T_room|/T_room`)を比べ、効率=最小/供給、破壊=供給−最小。
- **接続**: `units`(一次エネ・CO2係数)、`exergy`(逆カルノーの考え)。既存の全機器(デシカント再生・気化冷却・熱回収)の電力がそのまま共通のものさしに乗る。
- **API**: `SimResult.primary_energy_mj`/`.primary_energy_gj`/`.co2_kg`/`.exergy()`/`.exergy_efficiency`、`sustainability_report(scenario, strategies)`(CO2昇順)、`plot_sustainability`。
- **検証(実測)**: 電力40 kWh→一次エネ390 MJ(×9.76)・CO2 17.2 kg(×0.43)、エクセルギー効率0〜1(冷房 ~0.08:低ΔTを高質な電力で賄うため低い)、**低外気温暖房ほどエクセルギー破壊が増える**(0℃で19.0 vs 10℃で12.2 kWh)。回帰テストで固定。
- **重さ/限界**: 低(既存モジュールの後処理)。現状は全電力を買電として換算(デシカント再生をガス/廃熱にする多燃料区分は今後)。冷媒漏洩(TEWI)は `refrigerant_env` を別途参照。

## L. LCC・投資回収の連成  [評価軸]  ✅ 実装済み(zonesim.lifecycle / simple_payback_years)

- **ねらい**: 高機能機器・制御が**コストに見合うか**。企画の経済的裏付け。
- **モデル化(実装)**: 各案の年間電力量を、直接指定するか **A(通年)** の `annual_simulate` で求め、初期費・保守費・更新費と合わせて `lcc.compare` へ渡し現在価値で比較。制御・機器の省エネ効果を投資回収(逆転年)で評価。
- **接続**: A(通年 `annual_simulate`)・`lcc`(現在価値比較・`plot_lcc`)・`units`(料金)。
- **API**: `lifecycle(options, years, price_kwh, discount_rate, energy_escalation, weather_df) -> lcc.LCCResult`(`options` は案ごとに `initial`/`annual_energy_kwh` か `scenario`+`strategy`/保守・更新費)、`simple_payback_years(base, option)`。結果は `lcc` の `.summary()`(逆転年)・`plot_lcc` がそのまま使える。
- **検証(実測)**: 高効率+ERV機(初期費+90万・年間−7000 kWh)は標準DX機を**単純回収5.1年・割引後7年で逆転**し15年LCC最安、デシカント併用は回収22.7年で不利(初期費が重い)。省エネにならない案は回収不能(inf)。通年シミュレーション経由でも動く。回帰テストで固定。
- **重さ/限界**: 低(既存 `lcc` 接続)。年間電力は通年計算(A)か直接入力。冷媒・水・保守の詳細費目は `annual_maintenance` に一括計上。

## M. 真のMPC/最適制御  [評価・制御]  ✅ 実装済み(zonesim.make_mpc_strategy)

- **ねらい**: 固定ルール(C・strat_predictive)でなく、モデルで**制御軌道そのものを最適化**。その機器で到達可能な性能上限=制御余地の把握。
- **モデル化(実装)**: 1R1C の線形室モデルで予測ホライズン(数時間)ぶんの外気・日射・料金の予報を用い、温度を離散グリッド化した**後退ホライズンの動的計画法(DP)**で冷房出力軌道を最適化(scipy不要)。目的=電気代 + 快適帯 [comfort_lo, comfort_hi] 逸脱ペナルティ。毎ステップ DP を解き最初の一手だけ適用(receding horizon)。出力 u は `u=gain·(T−ADP)` で装置露点に逆変換。
- **接続**: `simulate`(同じ 1R1C モデル)、予報は `scenario` の時系列(外気・料金・日射)から取得。
- **API**: `make_mpc_strategy(scenario, horizon_h, comfort_lo, comfort_hi, energy_weight, comfort_weight)` が `strat(state, units)` を返す。デモ `mpc_pricing_scenario`(午後高料金)。
- **検証(実測)**: 午後高料金のデモで **反応型 499円 → MPC 194円(−61%)・快適96%維持**、高料金帯(13-17時)の電力を**先回り予冷でほぼ0にシフト**、手書きロードシフト(279円・快適62%)よりコスト・快適とも上、ホライズン延長(1→5h)で改善し頭打ち。回帰テストで固定。
- **重さ/限界**: 中。DP は毎ステップ O(ホライズン×温度グリッド×出力段)で数百ステップでも高速。内部モデルは顕熱1R1C の理想化(能力上限・潜熱・COP変動は簡略)なので、潜熱過多・能力律速では実挙動とずれる(乾き・十分能力で最良)。冷房方向のデモ実装。

## N. 感度分析・実験計画法(DOE)  [評価]  ✅ 実装済み(zonesim.sensitivity)

- **ねらい**: どの**機器/制御パラメータ**が快適/省エネに最も効くか→**R&D投資の優先順位**。
- **モデル化**: 3手法を numpy のみで実装。OAT/トルネード(各1本を低↔高、頑健で説明可能)、Morris法(elementary effects の μ*=効き・σ=非線形/交互作用でスクリーニング)、Sobol指数(Saltelliサンプリング+Jansen推定量で1次 Si・全次 ST を分散分解)。各評価はフルsim(Bのサンプリング発想)。
- **接続**: `uncertainty`(伝播の発想)、B(サンプリング基盤)。パラメータ名は Scenario 属性、`'unit.<field>'` で全室内機属性(例 `'unit.eta_sys'`)を振れる。
- **API**: `sensitivity(base_factory, parameters={名:(低,高)}, strategy, method="oat"/"morris"/"sobol", output="energy"/"comfort"/…) -> SensitivityResult(.table ランキング / .top)`、`plot_sensitivity`(oat=トルネード / morris=μ*-σ / sobol=Si・ST棒)。
- **検証(実測)**: `output="energy"` では圧縮機効率 `eta_sys`・内部発熱が上位、気流 `air_velocity` は振れ幅≈0(電力に無関係)。`output="comfort"` では逆に気流が効き `eta_sys` は≈0(設定温度を保つ限りCOPは室内状態を変えない)。3手法とも同じ序列を再現。回帰テストで固定。
- **重さ/限界**: 中。Sobol は n×(k+2) 回のsim。小サンプルでは Sobol の ST≥Si は保証されない(漸近的性質)ため、スクリーニングは OAT/Morris、定量は n を増やして Sobol、と使い分ける。

## O. 局所快適性  [物理 — CFD境界]  ✅ 実装済み(comfort 局所指標 / zonesim.SimResult.draught_risk)

- **ねらい**: 全身PMVでなく**局所不快**(ドラフト・上下温度差・放射非対称)。スポット/パーソナル空調機器の評価。
- **モデル化(実装)**: ISO 7730 の指標を `comfort` に実装:
  - `draught_rate(t, v, Tu)` = (34−t)·(v−0.05)^0.62·(0.37·v·Tu+3.14)(気流ドラフト)
  - `vertical_diff_pd(Δt)`(上下温度差)、`floor_temp_pd(t_f)`(床温度)、`radiant_asymmetry_pd(Δt_pr, kind)`(放射非対称・冷壁/暖天井等)、`local_discomfort(...)` で一括。
  zonesim 側は `SimResult.draught_risk()`(気流・室温の履歴から DR の平均/最大/不満時間率)と `local_discomfort()`(MRT があれば放射非対称を室温との差から自動算定)。
- **接続**: `comfort`(局所指標)、E(MRT・表面温度)、P(上下温度差の供給元)。
- **API**: `comfort.draught_rate`/`vertical_diff_pd`/`floor_temp_pd`/`radiant_asymmetry_pd`/`local_discomfort`、`SimResult.draught_risk`/`local_discomfort`。
- **検証(実測)**: ISO 7730 参照値と一致(DR(24,0.15,40)=12.9%・vertPD(3)=3.9%・floorPD(25)=6%最小・放射非対称は暖天井>冷壁)。zonesim で「**気流で快適を補う戦略はドラフト DR を 9%→27%に増やす**」裏コストを定量化。回帰テストで固定。
- **重さ/限界**: **境界**。指標(ISO 7730の式)はPythonで実装したが、駆動入力(局所気流・上下温度差・表面温度)は仮定 or E(MRT)/P(成層)から供給。**「指標はPython、詳細な空間分布はCFD」**が線引き。

## P. 1次元成層/ゾーナルモデル  [物理 — CFD境界]  ✅ 実装済み(zonesim.simulate_stratified)

- **ねらい**: 置換換気・大空間の**上下温度分布**。吹出口・気流制御機器の評価。
- **モデル化(実装)**: 鉛直1D多層モデル(室を高さ K 層に分割)。各層温度を、層間の混合コンダクタンス・**鉛直移流**(給気が下層から上へ上昇し上端で排気=upwind)・外皮貫流・内部発熱(プルームで主に上層へ)で結合する nodal ODE。陽的オイラー+**自動サブステップ**で強混合でも安定。置換換気(給気=床)は「下涼・上暖」、混合換気(全層投入・強混合)は均一を近似。
- **接続**: `two_zone`(多ゾーンの一般化)、O(頭足差 → `vertical_diff_pd`)。
- **API**: `StratifiedScenario(n_layers, supply_layer, mixing_cond_w_k, ...)`・`simulate_stratified` → `StratifiedResult`(`.gradient_k`/`.head_foot_dt`/`.profile`)、`displacement_scenario`/`mixing_scenario`、`plot_stratified`。
- **検証(実測)**: 置換換気で床20.5→天井31.6℃(上下差11.1K・頭足差3.0K)、**混合換気は上下差3.1K・頭足差0.8K でほぼ均一**、給気位置を上げると成層が縮小(層0=11.1K→層3=小)、強混合でも発散しない。頭足差を O の上下温度差 PD(置換4.0% vs 混合0.6%)へ供給。回帰テストで固定。
- **重さ/限界**: **境界**。1D鉛直成層は nodal ODE で妥当に Python 実装。プルーム・移流は簡易(upwind 上昇+集中プルーム)。**真の3次元気流・吹出噴流はCFD=本ツールキットの外**。線引きは「1D成層まではPython、3D気流はCFD」。

---

## 優先度の目安(機器開発の企画という観点)

| 目的 | 一押し | 補足 |
|---|---|---|
| 評価を厳密に(掛け算で全体の価値↑) | **B → A → C** | Bが最小コスト最大効果。通年A・自動調整Cへ積み上げ |
| 新方式の機器を企画 | **F(デシカント)/ G(気化)/ I(DOAS・熱回収)** | 潜顕分離・非圧縮式・システム構成。企画の幅が最も広がる |
| "空気を整える"の質(空質) | **J(IAQ連成)** | 温熱だけの sandbox を温度・湿度・空気質の総合ツールへ |
| 評価軸を製品価値に合わせる | **K / L** | 既存 exergy/units/lcc の後処理で軽い |
| R&D投資の的を絞る | **N(感度分析)** | どのパラメータを磨くべきか |
| 制御の理論上限 | **M(MPC)** | 機器の制御余地の把握 |
| 忠実度(機種選定・放射) | D / E / H | 重いが特化的に有効 |
| 局所・分布(CFD手前) | O / P | 指標・1D成層まではPython、3D気流はCFD |

**総括**: 「評価を深くする」B・A・C と、「機器種類を増やす」F・I、「評価軸を増やす」J が、機器開発企画の幅を広げる中核。D・E・H・M は重いが特化価値。O・P は指標・1D成層までがPythonの守備範囲で、それ以上の3次元気流はCFDに委ねる。
