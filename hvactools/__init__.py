"""
hvactools — 空調・空質技術者のための実用計算・可視化ツールキット
=================================================================

このパッケージは、空調設備の設計・評価・改善検討で日常的に必要となる
以下の計算と可視化を提供します。

主な機能
--------
1. 冷凍サイクル計算(``hvactools.cycle``)
   - 蒸気圧縮式冷凍サイクルの状態点計算(CoolProp を利用)
   - COP・圧縮動力・冷媒循環量・吐出温度・圧力比の見積もり
   - 蒸発温度/凝縮温度を振った感度分析(改善余地の定量化)

2. 冷凍サイクルの可視化(``hvactools.cycle_plot``)
   - p-h線図(モリエル線図)の静的描画(matplotlib)
   - p-h線図のインタラクティブ描画(plotly、ホバーで状態量を確認可能)
   - COPマップ(蒸発温度×凝縮温度)のヒートマップ

3. 湿り空気計算(``hvactools.moist_air``)
   - 湿り空気の状態点(乾球温度・湿度・比エンタルピー等)の計算(PsychroLib を利用)
   - 加熱・冷却・混合・冷却コイル(バイパスファクタ法)などのプロセス計算

4. 湿り空気線図の可視化(``hvactools.psychro_chart``)
   - 湿り空気線図の静的描画(matplotlib)
   - インタラクティブ描画(plotly)と状態点・プロセス線の重ね描き

5. スライダー付きダッシュボード(``hvactools.interactive``)
   - cycle_explorer():       冷凍サイクル(条件を動かすと p-h 線図と性能値が更新)
   - psychro_explorer():     空調プロセス(湿り空気線図とコイル負荷が更新)
   - ventilation_explorer(): CO2濃度・換気(時系列グラフと必要換気量が更新)

6. 冷凍サイクル診断(``hvactools.diagnosis``)
   - 実測値(圧力・温度)からサイクルを逆算し、過熱度・過冷却度・断熱効率を評価
   - ルールベースの所見(冷媒不足疑い、凝縮器汚れ疑い 等)と推奨アクション

7. 気象・BEMSデータ分析(``hvactools.weather``)
   - EPW/CSV の読み込み、湿り空気線図への年間点群プロット
   - 外気冷房・全熱交換器の省エネポテンシャル集計

8. CO2濃度・換気(``hvactools.ventilation``)
   - 必要換気量・定常濃度・時系列シミュレーション・汚染物質減衰

9. 年間エネルギー(``hvactools.energy``)
   - binメソッドによる期間消費電力量・期間成績係数(APF風指標。JIS非準拠)

10. 結露リスク(``hvactools.condensation``)
   - 表面温度と露点の比較による結露判定、許容湿度の逆算、線図上の可視化

11. 熱交換器設計(``hvactools.heat_exchanger``)
   - ε-NTU法による交換熱量・出口温度・必要UAの計算、温度プロファイル図

12. 二段圧縮サイクル(``hvactools.cycle_two_stage``)
   - フラッシュタンク式エコノマイザサイクル、最適中間圧探索、単段との比較

13. 性能マップ回帰(``hvactools.performance_map``)
   - 試験データの双二次式フィッティングと等高線マップ(外挿域の明示)

14. 測定不確かさ(``hvactools.uncertainty``)
   - 不確かさの伝播計算(GUM)、能力試験のバジェット分析(パレート図)

15. 搬送動力(``hvactools.transport``)
   - ファン・ポンプの運転点、回転数制御 vs ダンパ絞りの動力比較

16. 騒音(``hvactools.noise``)
   - dB合成・距離減衰・NC曲線評価とプロット

17. フィルタ・PM2.5(``hvactools.filtration``)
   - 室内粉じん濃度の予測、フィルタ等級比較、圧損増加のコスト評価

18. 室温応答(``hvactools.room_model``)
   - 1R1C熱回路モデルによる立ち上がり・発停シミュレーション

19. ライフサイクルコスト(``hvactools.lcc``)
   - 複数案の現在価値比較とペイバックの可視化

20. JIS準拠 APF(``hvactools.apf``)
   - JIS C 9612:2013 附属書B に準拠した CSPF / HSPF / APF の算出
   - 試験データ(定格・中間・最大)と規格の東京温度分布・係数を使用

21. 温熱快適性(``hvactools.comfort``)
   - PMV/PPD(ISO 7730)、湿り空気線図への快適域の重ね描き、WBGT暑さ指数

22. 冷却塔(``hvactools.cooling_tower``)
   - ε-NTU蒸発冷却モデル。湿球温度→出口水温、NTU逆算、補給水量

23. M&V 効果検証(``hvactools.mv``)
   - チェンジポイント回帰(2P/3P/5P)によるベースライン、削減量の検証

24. 異常検知 FDD(``hvactools.fdd``)
   - 移動中央値+MAD(スパイク)、CUSUM(ドリフト)、回帰残差(説明できない変化)

25. サイジング(``hvactools.sizing``)
   - 丸ダクトの等摩擦法選定、冷媒配管の管径選定(ΔTsat・油戻り判定)

26. 単位換算(``hvactools.units``)
   - kW⇔USRt⇔kcal/h、CFM⇔m³/h、Pa⇔mmAq など実務頻出の換算

27. レポート出力(``hvactools.report``)
   - 表と図(plotly/matplotlib)を自己完結HTML 1枚に束ねる

28. 設計熱負荷・U値(``hvactools.loads``)
   - 材料構成からの熱貫流率、方位別の冷暖房ピーク負荷の積み上げ

29. エクセルギー分析(``hvactools.exergy``)
   - 冷凍サイクルの要素別エクセルギー破壊(改善の効きどころ)

30. 冷媒の環境影響(``hvactools.refrigerant_env``)
   - GWP・CO2換算・フロン法点検・TEWI(冷媒転換の環境比較)

31. 蓄熱・ピークシフト(``hvactools.thermal_storage``)
   - 水/氷蓄熱の槽容量、夜間蓄熱運転とデマンド削減・経済効果

32. 水搬送系・低ΔT症候群(``hvactools.hydronics``)
   - 往還温度差診断・水搬送係数、変流量化の動力削減

33. 太陽位置・傾斜面日射(``hvactools.solar``)
   - 太陽高度/方位、傾斜面日射、庇の日除け効果

34. クリーンルーム清浄度(``hvactools.cleanroom``)
   - ISO 14644、換気回数と粒子濃度・達成クラス

35. 保温設計(``hvactools.insulation``)
   - 配管の放熱損失・防露最小厚・経済保温厚

36. 制御チューニング(``hvactools.control``)
   - ステップ応答のFOPDT同定、IMC-PID整定、ハンチング診断

37. 熱源台数制御(``hvactools.staging``)
   - 最適運転台数・負荷配分・IPLV(部分負荷効率)

38. 電力デマンド分析(``hvactools.demand``)
   - 最大デマンド・契約電力最適化・デマンド監視予測

39. 計測整合性診断(``hvactools.reconciliation``)
   - 熱収支によるデータ整合、粗大誤差(怪しいセンサ)検出

40. 制御戦略サンドボックス(``hvactools.zonesim``)
   - 温湿度連成の室モデル+複数室内機で、制御戦略を関数として試す
   - 快適性×省エネ性のパレート比較、湿り空気線図上の状態軌跡

使い方の最短例
--------------
>>> from hvactools import RefrigerationCycle
>>> cyc = RefrigerationCycle(refrigerant="R32", t_evap=5, t_cond=45,
...                          superheat=5, subcool=5, eta_isentropic=0.75,
...                          capacity_kw=10)
>>> cyc.summary()          # 主要性能値の一覧(DataFrame)
>>> cyc.plot_ph()          # matplotlib による p-h 線図
>>> cyc.plot_ph_plotly()   # plotly によるインタラクティブ p-h 線図

詳細はリポジトリの README.md(実行方法)と docs/SPEC.md(仕様)を参照してください。
"""

from .cycle import RefrigerationCycle, cop_sensitivity, compare_refrigerants
from .moist_air import MoistAirState, MoistAirProcess
from .diagnosis import CycleDiagnosis
from . import cycle_plot
from . import psychro_chart
from . import weather
from . import ventilation
from . import energy
from . import condensation
from . import heat_exchanger
from . import performance_map
from . import uncertainty
from . import transport
from . import noise
from . import filtration
from . import room_model
from . import lcc
from . import apf
from . import comfort
from . import cooling_tower
from . import mv
from . import fdd
from . import sizing
from . import units
from . import report
from . import loads
from . import exergy
from . import refrigerant_env
from . import thermal_storage
from . import hydronics
from . import solar
from . import cleanroom
from . import insulation
from . import control
from . import staging
from . import demand
from . import reconciliation
from . import zonesim
from . import opportunity
from .cycle_two_stage import TwoStageCycle
from .plot_style import set_japanese_font
from .results import ResultBase, Verdict

# interactive(スライダー付きダッシュボード)は ipywidgets に依存するため
# 遅延インポートとし、ノートブック側で明示的に
# `from hvactools.interactive import cycle_explorer` として使う。

__version__ = "1.0.0"

__all__ = [
    "RefrigerationCycle",
    "cop_sensitivity",
    "compare_refrigerants",
    "CycleDiagnosis",
    "TwoStageCycle",
    "MoistAirState",
    "MoistAirProcess",
    "cycle_plot",
    "psychro_chart",
    "weather",
    "ventilation",
    "energy",
    "condensation",
    "heat_exchanger",
    "performance_map",
    "uncertainty",
    "transport",
    "noise",
    "filtration",
    "room_model",
    "lcc",
    "apf",
    "comfort",
    "cooling_tower",
    "mv",
    "fdd",
    "sizing",
    "units",
    "report",
    "loads",
    "exergy",
    "refrigerant_env",
    "thermal_storage",
    "hydronics",
    "solar",
    "cleanroom",
    "insulation",
    "control",
    "staging",
    "demand",
    "reconciliation",
    "zonesim",
    "opportunity",
    "set_japanese_font",
    "ResultBase",
    "Verdict",
]
