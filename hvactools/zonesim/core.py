"""zonesim の中核: 機器・シナリオ・結果の dataclass 群と 1室シミュレータ :func:`simulate`。

他のサブモジュールはすべて本モジュールへ一方向に依存する(本モジュールは
パッケージ内の他ファイルを import しない)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..moist_air import MoistAirState, MoistAirProcess
from ..comfort import pmv_ppd
from ..results import ResultBase
from ..constants import (CP_DRY_AIR as CP_DA, CP_WATER_VAPOR as CP_VAP,
                         VAPORIZATION_HEAT_0C as H_FG)

_T0 = 273.15
_H_I = 8.0   # 室内表面の総合熱伝達率(放射+対流)[W/m²K](MRT算定の膜係数)


@dataclass
class IndoorUnit:
    """室内機(コイル+圧縮機)の仕様。

    Attributes
    ----------
    name : str
        機器名(戦略の設定キーと一致させる)。
    airflow_m3h : float
        定格風量 [m³/h]。
    rated_capacity_kw : float
        最大処理能力(顕熱+潜熱の合計)[kW]。これを超える要求は頭打ち。
    bypass_factor : float
        コイルのバイパスファクタ [-]。
    condenser_approach : float
        凝縮温度と外気温の差 [K](空冷 15 目安)。
    eta_sys : float
        COP のシステム効率(カルノー比)[-]。0.4〜0.5 目安。
    min_adp, max_adp : float
        設定可能な装置露点 ADP の下限・上限 [°C]。

    実機リアリズム(拡張D。既定値=理想機器で従来と同一挙動)
    -------------------------------------------------------
    戦略が ``t_target``(目標室温)を返したときだけ働くアクチュエータ層の
    パラメータ。既定はすべて「理想」(下限周波数0・不感帯0・発停制約0)なので
    ``t_adp`` 直接指定の既存挙動には一切影響しない。

    min_freq_ratio : float
        圧縮機の下限周波数比 [-]。要求がこれ未満だと連続変調できず ON/OFF 発停。
        0=理想インバータ(0まで連続変調)、0.3=30%が下限。
    deadband_k : float
        サーモ不感帯 [K]。目標±(db/2) の内側では発停しない(ヒステリシス)。
    min_on_min, min_off_min : float
        最小 ON / OFF 時間 [min](頻繁な発停の抑制。短サイクル保護)。
    startup_tau_min : float
        起動時の能力立ち上がり時定数 [min]。発停のたびに立ち上がり損失が生じる。
    p_band_k : float
        比例帯 [K]。目標超過 p_band で能力100%要求(P制御のゲイン)。
    design_adp : float
        target モードでコイルが取る装置露点 [°C](SHF=顕潜比を決める)。
    """

    name: str
    airflow_m3h: float = 1200.0
    rated_capacity_kw: float = 5.0
    bypass_factor: float = 0.12
    condenser_approach: float = 15.0
    eta_sys: float = 0.45
    min_adp: float = 5.0
    max_adp: float = 18.0
    # --- 実機リアリズム(拡張D。既定=理想) ---
    min_freq_ratio: float = 0.0
    deadband_k: float = 0.0
    min_on_min: float = 0.0
    min_off_min: float = 0.0
    startup_tau_min: float = 0.0
    p_band_k: float = 2.0
    design_adp: float = 10.0

    def cop(self, t_adp: float, t_out: float) -> float:
        """ADP と外気温から冷房 COP を返す(解析モデル)。"""
        t_evap = t_adp
        t_cond = max(t_out + self.condenser_approach, t_adp + 8.0)
        te, tc = t_evap + _T0, t_cond + _T0
        return self.eta_sys * te / (tc - te)

    def cop_heating(self, t_out: float, t_supply: float = 40.0) -> float:
        """外気温から暖房 COP を返す(ヒートポンプの解析モデル)。

        暖房時は屋外コイルが蒸発器(外気より低温)、室内が凝縮器(給気温度)。
        COP_h = η_sys · T_cond/(T_cond − T_evap)、T_evap = 外気 − 8K。
        寒いほど COP が下がる(低温時のヒートポンプ暖房の弱点を再現)。
        """
        t_evap = t_out - 8.0
        tc, te = t_supply + _T0, t_evap + _T0
        return self.eta_sys * tc / (tc - te)


@dataclass
class RadiantUnit:
    """放射パネル/放射床(拡張E・H)。表面温度で室と放射+対流授受する。

    冷温水の表面(パネル・床)温度 ``surface_temp`` を戦略が設定し、室空気とは
    総合熱伝達率 ``h_combined_wm2k``(放射+対流)で熱をやり取りする。**除湿は
    しない**(顕熱のみ)ので、表面温度が室内露点を下回ると結露する(判定を出す)。
    面積割合 ``mrt_area_frac`` ぶん MRT(平均放射温度)を表面温度側へ動かすので、
    「放射冷房で低い MRT→高めの空気温でも快適」「気流ゼロでドラフトレス」を扱える。

    Attributes
    ----------
    name : str
        機器名(戦略の設定キーと一致させる)。
    area_m2 : float
        放射面の面積 [m²]。
    h_combined_wm2k : float
        放射+対流の総合熱伝達率 [W/m²K](パネル ~8, 床 ~9)。
    eta_sys : float
        COP のシステム効率。放射は高い蒸発温度(冷水)で運転でき高 COP。
    mrt_area_frac : float
        MRT に占めるこの放射面の面積割合 [-]。
    condenser_approach : float
        凝縮温度と外気温の差 [K](COP 算定用)。
    """

    name: str
    area_m2: float = 20.0
    h_combined_wm2k: float = 8.0
    eta_sys: float = 0.5
    mrt_area_frac: float = 0.35
    condenser_approach: float = 15.0

    def cop_cooling(self, surface_temp: float, t_out: float) -> float:
        """放射冷房の COP。蒸発温度 ≈ 表面温度 − 2K(冷水)で高効率。"""
        t_evap = surface_temp - 2.0
        t_cond = max(t_out + self.condenser_approach, t_evap + 8.0)
        te, tc = t_evap + _T0, t_cond + _T0
        return self.eta_sys * te / (tc - te)

    def cop_heating(self, surface_temp: float, t_out: float) -> float:
        """放射暖房(床暖房等)の COP。凝縮温度 ≈ 表面温度 + 2K(温水)。"""
        t_cond = surface_temp + 2.0
        t_evap = t_out - 8.0
        tc, te = t_cond + _T0, t_evap + _T0
        return self.eta_sys * tc / (tc - te)


@dataclass
class DesiccantUnit:
    """デシカント(吸着)除湿ロータ(拡張F)。**冷却せず潜熱だけ**を除去する。

    冷却除湿(ADPを露点未満に下げて凝縮)と全く別の原理で、吸着材が水蒸気を
    直接つかまえる。吸着熱が放出されるため空気は**乾いて温度が上がる**(潜顕分離。
    「除湿しても室温が下がらない/むしろ上がる」)。吸着材の再生(乾燥)には熱が
    要り、その**再生エネルギー**を計上する(電気ヒータ/ガス/廃熱)。

    Attributes
    ----------
    name : str
        機器名(戦略の設定キーと一致させる)。
    process_air_m3h : float
        処理風量 [m³/h]。
    dehum_efficiency : float
        入口絶対湿度をどれだけ下げるか [-](0.5=約半分まで、下限 w_floor_g)。
    regen_cop : float
        再生の効率 [-](電気ヒータ~0.85、廃熱利用なら実効的に高い)。
    sorption_heat_ratio : float
        吸着熱/蒸発潜熱の比 [-](>1。吸着は潜熱回収+湿潤熱)。
    w_floor_g : float
        除湿の下限絶対湿度 [g/kg](これ以下には乾かさない)。
    """

    name: str
    process_air_m3h: float = 1000.0
    dehum_efficiency: float = 0.5
    regen_cop: float = 0.85
    sorption_heat_ratio: float = 1.1
    w_floor_g: float = 3.0


@dataclass
class EvaporativeUnit:
    """気化冷却ユニット(拡張G)。水の蒸発潜熱で**圧縮機なし**に冷却する。

    デシカント(温めて乾かす)とちょうど対の原理で、**加湿して冷やす**。
    乾燥地では湿球温度が低く大きく冷却できるが、湿潤地では効かない。電力は
    ファン+ポンプのみ(DX冷房より圧倒的に小さい)。水を消費する。

    - ``mode="direct"``:   給気を湿球温度側へ効率εで近づける(冷えて**加湿**される)。
    - ``mode="indirect"``: 二次側で気化冷却し一次空気を**顕熱のみ**冷却(室は加湿されない)。

    Attributes
    ----------
    name : str
        機器名。
    process_air_m3h : float
        処理風量 [m³/h](気化冷却は大風量が要る)。
    effectiveness : float
        飽和効率 ε [-](出口が湿球にどれだけ近づくか。直接~0.85, 間接~0.65)。
    mode : str
        "direct"(加湿冷却)/ "indirect"(顕熱冷却・湿度一定)。
    fan_power_kw, pump_power_kw : float
        送風動力・ポンプ動力 [kW](圧縮機は無い)。
    """

    name: str
    process_air_m3h: float = 2000.0
    effectiveness: float = 0.85
    mode: str = "direct"
    fan_power_kw: float = 0.20
    pump_power_kw: float = 0.05


@dataclass
class Scenario:
    """シミュレーション条件一式。"""

    units: list                       # IndoorUnit のリスト
    t_out: object                     # 外気温 [°C](スカラ or 長さnの配列)
    w_out_g: object                   # 外気絶対湿度 [g/kg](スカラ or 配列)
    floor_area: float = 100.0
    ceiling_height: float = 2.7
    ua_kw_k: float = 0.35             # 顕熱の熱損失係数(外皮+換気)[kW/K]
    c_kj_k: float = 20000.0           # 室の実効熱容量 [kJ/K]
    ventilation_m3h: float = 300.0    # 外気導入(水分収支用)[m³/h]
    # 内部発熱・発生水分はスカラ(一定)でも配列(在室スケジュール)でも可
    q_internal_sensible_kw: object = 4.0
    moisture_gen_kg_h: object = 1.5   # 内部発生水分(人体・厨房等)[kg/h]
    q_solar_kw: object = 0.0          # 日射取得 [kW](スカラ or 配列)
    t_init: float = 30.0
    rh_init: float = 60.0
    duration_h: float = 10.0
    dt_min: float = 5.0
    start_hour: float = 0.0           # シミュレーション開始の時刻 [h](0=0時始まり)
    # 快適性の評価条件(met/clo はスカラ or 時系列=季節で着衣を変える等)
    met: object = 1.1
    clo: object = 0.5
    air_velocity: float = 0.15
    # 電力単価(コスト評価用。スカラ or 時系列=時間帯別料金)
    price_kwh: object = 25.0
    # 機器の能力係数(1.0=定格。スカラ or 時系列=経年劣化・フォールト)
    capacity_factor: object = 1.0
    # 湿度厳格空間の目標RHバンド [%](美術館・書庫等。指定時は遵守率を評価)
    rh_target_low: float | None = None
    rh_target_high: float | None = None
    # デマンドレスポンス等の電力上限 [kW](スカラ or 時系列。None=上限なし)
    power_cap_kw: object = None
    # --- 放射・MRT(拡張E。既定オフ=tr は空気温と同じ=従来と同一挙動) ---
    mrt_enabled: bool = False         # 平均放射温度 MRT を快適評価に使うか
    envelope_frac: float = 0.25       # MRT のうち外皮(窓・外壁)表面が占める割合 [-]
    envelope_u_wm2k: float = 3.0      # その外皮要素の熱貫流率 [W/m²K](窓~3, 壁~0.5)
    # --- 全熱交換 ERV(拡張I。既定0=回収なし=従来と同一挙動) ---
    erv_sensible_eff: float = 0.0     # 顕熱交換効率 [-](排気↔給気。0=なし, 顕熱型~0.7)
    erv_latent_eff: float = 0.0       # 潜熱交換効率 [-](全熱型~0.6。顕熱型は0)
    erv_fan_power_kw: float = 0.0     # ERV の追加送風動力 [kW](圧損ぶん)
    # --- 空質 IAQ(拡張J。既定オフ=CO2/PM/感染を計算しない=従来と同一) ---
    iaq_enabled: bool = False         # CO2・PM2.5・感染リスクを計算・記録するか
    occupants: float = 0.0            # 在室人数(CO2発生・感染の感受性者)
    co2_gen_per_person: float = 0.020  # 1人あたり CO2 発生 [m³/h]
    outdoor_co2_ppm: float = 420.0    # 外気 CO2 濃度 [ppm]
    co2_limit_ppm: float = 1000.0     # CO2 上限(建築物衛生法)[ppm]
    pm_outdoor_ugm3: float = 20.0     # 外気 PM2.5 濃度 [µg/m³]
    pm_gen_mg_h: float = 0.0          # 室内 PM 発生 [mg/h](喫煙・調理等)
    pm_deposition_ach: float = 0.2    # PM の自然沈着 [1/h]
    filter_efficiency: float = 0.0    # 給気フィルタの PM 除去率 [-]
    purifier_cadr_m3h: float = 0.0    # 空気清浄機の清浄空気供給量 CADR [m³/h]
    infectors: int = 0                # 室内の感染者数(Wells-Riley)
    quanta_per_h: float = 10.0        # キューム発生率 [quanta/h]
    breathing_m3h: float = 0.5        # 1人あたり呼吸量 [m³/h]
    mask_efficiency: float = 0.0      # マスク効率 [-]


@dataclass
class SimResult(ResultBase):
    """simulate() の結果。

    .. note:: SimResult は物理量(指標)のみを持ち、Verdict(合否判定)は
       持たせない。受入基準(快適80%等)は利用者の目標であって物理結果では
       なく、同じ SimResult でも基準次第で合否が変わるため。判定は意思決定層
       の :mod:`hvactools.opportunity`(AcceptanceCriteria.judge)の責務。
    """

    history: pd.DataFrame
    scenario: Scenario
    strategy_name: str = ""

    # --- 集計指標 ---
    @property
    def energy_kwh(self) -> float:
        dt_h = self.scenario.dt_min / 60.0
        return float(self.history["総電力 [kW]"].sum() * dt_h)

    @property
    def mean_cop(self) -> float:
        """平均システムCOP = 供給熱量(総冷房+総暖房の絶対値合計)÷ 総電力。

        分子は冷房だけでなく暖房(加熱)も含む「供給した熱量の絶対値合計」。
        分母は加湿・再生・ファン等を含む総電力なので、冷暖混在戦略でも
        「投入電力あたりに供給した熱量」として物理的に意味を保つ実効値になる。
        (旧実装は分子が総冷房のみで、暖房を含む戦略では過小評価だった。)
        """
        cool = self.history["総冷房 [kW]"].sum()
        heat = (self.history["加熱 [kW]"].sum()
                if "加熱 [kW]" in self.history.columns else 0.0)
        supply = abs(cool) + abs(heat)
        power = self.history["総電力 [kW]"].sum()
        return float(supply / power) if power > 0 else float("nan")

    @property
    def comfort_fraction(self) -> float:
        return float((self.history["PMV"].abs() <= 0.5).mean())

    @property
    def mean_abs_pmv(self) -> float:
        return float(self.history["PMV"].abs().mean())

    @property
    def humid_fraction(self) -> float:
        """相対湿度 60% 超の時間率(蒸し暑さの指標)。"""
        return float((self.history["相対湿度 [%]"] > 60).mean())

    @property
    def cost_jpy(self) -> float:
        """電気代 [円]。時間帯別料金にも対応(各ステップの料金を積算)。"""
        if "料金 [円]" in self.history.columns:
            return float(self.history["料金 [円]"].sum())
        return self.energy_kwh * float(self.scenario.price_kwh)

    # --- 一次エネルギー・CO2・エクセルギー(拡張K。電力履歴の後処理) ---
    @property
    def primary_energy_mj(self) -> float:
        """一次エネルギー [MJ](電力→×9.76。買電の代表換算)。"""
        from ..units import to_primary_energy
        return to_primary_energy(self.energy_kwh, "電力 [kWh]")

    @property
    def primary_energy_gj(self) -> float:
        """一次エネルギー [GJ]。"""
        return self.primary_energy_mj / 1000.0

    @property
    def co2_kg(self) -> float:
        """CO2 排出量 [kgCO2](電力→×0.43。系統平均の代表値)。"""
        from ..units import to_co2
        return to_co2(self.energy_kwh, "電力 [kWh]")

    def exergy(self) -> dict:
        """室系のエクセルギー収支(拡張K)。

        供給エクセルギー(電力=ほぼ全量エクセルギー)に対し、快適維持に理論上
        最小限必要なエクセルギー(逆カルノーで室↔外気の熱を汲む仕事)を比べる。
        効率 = 最小 / 供給、破壊 = 供給 − 最小。低ΔT の冷暖房を大電力で行うほど
        効率は下がる(質の高い電力を低質な熱需要に浪費している)。
        """
        h = self.history
        dt_h = self.scenario.dt_min / 60.0
        t_room = h["室温 [°C]"].to_numpy() + _T0
        t_out = h["外気温 [°C]"].to_numpy() + _T0
        q_cool = h["総冷房 [kW]"].to_numpy()
        q_heat = h["加熱 [kW]"].to_numpy() if "加熱 [kW]" in h.columns else np.zeros(len(h))
        # 最小仕事(逆カルノー): 冷房=室から外気へ熱を汲む、暖房=外気から室へ
        w_min_cool = q_cool * np.clip(t_out - t_room, 0, None) / t_room
        w_min_heat = q_heat * np.clip(t_room - t_out, 0, None) / t_room
        w_min_kwh = float((w_min_cool + w_min_heat).sum() * dt_h)
        supplied_kwh = self.energy_kwh
        eff = w_min_kwh / supplied_kwh if supplied_kwh > 1e-9 else float("nan")
        return {
            "最小エクセルギー [kWh]": round(w_min_kwh, 3),
            "供給エクセルギー [kWh]": round(supplied_kwh, 3),
            "エクセルギー破壊 [kWh]": round(supplied_kwh - w_min_kwh, 3),
            "エクセルギー効率": round(eff, 4) if eff == eff else float("nan"),
        }

    @property
    def exergy_efficiency(self) -> float:
        """エクセルギー効率 [0〜1](最小/供給)。1に近いほど質の浪費が少ない。"""
        return self.exergy()["エクセルギー効率"]

    def cycle_count(self, unit_name: str) -> int:
        """実機リアリズム(target モード)での圧縮機の発停回数(OFF→ON)。

        過大能力の短サイクルの指標。列 ``{unit}_運転`` が無い(ADP直接指定)
        場合は 0 を返す。
        """
        col = f"{unit_name}_運転"
        if col not in self.history.columns:
            return 0
        on = self.history[col].to_numpy()
        return int(np.sum((on[1:] == 1) & (on[:-1] == 0)))

    def runtime_fraction(self, unit_name: str) -> float:
        """圧縮機の運転時間率 [-](target モード。列が無ければ nan)。"""
        col = f"{unit_name}_運転"
        if col not in self.history.columns:
            return float("nan")
        return float(self.history[col].mean())

    @property
    def mean_mrt(self) -> float:
        """平均放射温度 MRT の平均 [°C](拡張E。列が無ければ室温平均)。"""
        if "MRT [°C]" in self.history.columns:
            return float(self.history["MRT [°C]"].mean())
        return float(self.history["室温 [°C]"].mean())

    @property
    def condensation_fraction(self) -> float:
        """放射面が室内露点を下回った時間率 [-](拡張E。結露リスク)。"""
        if "結露リスク" in self.history.columns:
            return float(self.history["結露リスク"].mean())
        return 0.0

    @property
    def water_liters(self) -> float:
        """気化冷却の水消費の積算 [L](拡張G。列が無ければ0)。"""
        if "水消費 [L/h]" in self.history.columns:
            dt_h = self.scenario.dt_min / 60.0
            return float(self.history["水消費 [L/h]"].sum() * dt_h)
        return 0.0

    # --- 空質 IAQ 指標(拡張J。iaq_enabled 時のみ) ---
    @property
    def co2_exceed_fraction(self) -> float:
        """CO2 が上限(既定1000ppm)を超えた時間率 [-]。"""
        if "CO2 [ppm]" not in self.history.columns:
            return 0.0
        return float((self.history["CO2 [ppm]"] > self.scenario.co2_limit_ppm).mean())

    @property
    def mean_co2(self) -> float:
        """平均 CO2 濃度 [ppm](列が無ければ nan)。"""
        if "CO2 [ppm]" not in self.history.columns:
            return float("nan")
        return float(self.history["CO2 [ppm]"].mean())

    @property
    def mean_pm(self) -> float:
        """平均 PM2.5 濃度 [µg/m³](列が無ければ nan)。"""
        if "PM2.5 [µg/m³]" not in self.history.columns:
            return float("nan")
        return float(self.history["PM2.5 [µg/m³]"].mean())

    @property
    def infection_risk(self) -> float:
        """滞在終了時点の累積感染確率 [%](Wells-Riley。列が無ければ0)。"""
        if "感染確率 [%]" not in self.history.columns:
            return 0.0
        return float(self.history["感染確率 [%]"].iloc[-1])

    # --- 局所不快(拡張O。ISO 7730。気流の履歴から動的に評価) ---
    def draught_risk(self, turbulence_pct: float = 40.0) -> dict:
        """気流と室温の履歴からドラフトリスク DR [%] を評価する(ISO 7730)。

        「気流で快適を補う」戦略(28℃+気流等)は全身 PMV を下げる一方、局所には
        ドラフト不快を生む。その裏コストを DR の平均・最大・不満時間率で示す。
        """
        from ..comfort import draught_rate
        h = self.history
        v = h["気流 [m/s]"].to_numpy()
        t = h["室温 [°C]"].to_numpy()
        dr = np.array([draught_rate(t[i], v[i], turbulence_pct) for i in range(len(t))])
        return {
            "平均DR [%]": round(float(dr.mean()), 1),
            "最大DR [%]": round(float(dr.max()), 1),
            "DR>15%の時間率 [%]": round(float((dr > 15).mean()) * 100, 1),
        }

    def local_discomfort(self, dt_head_foot: float = 0.0,
                         floor_temp: float | None = None,
                         asym_type: str = "cool_wall",
                         turbulence_pct: float = 40.0) -> dict:
        """ISO 7730 の局所不快をまとめて返す(拡張O)。

        DR は履歴の平均室温・平均気流で、放射非対称は MRT がある場合は室温との差
        (冷たい窓等)から自動算定。上下温度差・床温度は引数で与える(成層=拡張P
        や表面温度=拡張E から供給できる)。
        """
        from ..comfort import local_discomfort as _ld
        h = self.history
        t_mean = float(h["室温 [°C]"].mean())
        v_mean = float(h["気流 [m/s]"].mean())
        # 放射非対称: MRT があれば室温との差を使う(冷たい窓=cool_wall)
        radiant_asym = 0.0
        if "MRT [°C]" in h.columns:
            radiant_asym = abs(t_mean - float(h["MRT [°C]"].mean())) * 2.0
        return _ld(air_temp=t_mean, air_velocity=v_mean, turbulence_pct=turbulence_pct,
                   dt_head_foot=dt_head_foot, floor_temp=floor_temp,
                   radiant_asym=radiant_asym, asym_type=asym_type)

    def rh_band_fraction(self, low: float | None = None,
                         high: float | None = None) -> float:
        """相対湿度が目標バンド [low, high] に収まる時間率(湿度厳格空間の遵守率)。

        引数省略時は Scenario の rh_target_low/high を使う。
        """
        low = self.scenario.rh_target_low if low is None else low
        high = self.scenario.rh_target_high if high is None else high
        if low is None or high is None:
            raise ValueError("RHバンド(low, high)を指定してください。")
        rh = self.history["相対湿度 [%]"]
        return float(((rh >= low) & (rh <= high)).mean())

    def summary(self) -> pd.DataFrame:
        h = self.history
        return pd.DataFrame([
            {"指標": "総消費電力量", "値": round(self.energy_kwh, 2), "単位": "kWh"},
            {"指標": "電気代", "値": round(self.cost_jpy, 0), "単位": "円"},
            {"指標": "平均システムCOP", "値": round(self.mean_cop, 2), "単位": "-"},
            {"指標": "平均室温", "値": round(h["室温 [°C]"].mean(), 1), "単位": "°C"},
            {"指標": "平均相対湿度", "値": round(h["相対湿度 [%]"].mean(), 1), "単位": "%"},
            {"指標": "平均PMV", "値": round(h["PMV"].mean(), 2), "単位": "-"},
            {"指標": "快適時間率(|PMV|≤0.5)", "値": round(self.comfort_fraction * 100, 1), "単位": "%"},
            {"指標": "湿度過多時間率(RH>60%)", "値": round(self.humid_fraction * 100, 1), "単位": "%"},
        ])


def _series(value, n):
    """スカラ or 配列を長さ n の配列に整える。"""
    arr = np.asarray(value, float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if len(arr) == n:
        return arr
    # 長さが違えば線形補間でリサンプル
    xp = np.linspace(0, 1, len(arr))
    return np.interp(np.linspace(0, 1, n), xp, arr)


def _empty_unit_result():
    # evap_air_kg_s / evap_supply_w は気化冷却の once-through 給気を水分収支の
    # 減衰係数側で解くための追加項(既定0=寄与なし)。
    return {"sensible_kw": 0.0, "latent_kw": 0.0, "moisture_kg_s": 0.0,
            "heat_kw": 0.0, "humidify_kg_s": 0.0, "power_kw": 0.0,
            "cop": 0.0, "t_adp": None, "on": 0,
            "evap_air_kg_s": 0.0, "evap_supply_w": 0.0}


def _apply_unit(room_air: MoistAirState, unit: IndoorUnit, setting: dict,
                t_out: float, capacity_factor: float = 1.0) -> dict:
    """1台の室内機の1ステップの処理を計算する。

    設定 dict のキー(冷房・暖房・加湿を1台で扱える):
    - ``t_adp``       : 冷却コイルの装置露点 [°C](冷房)
    - ``heat_kw``     : 加熱出力 [kW](暖房。ヒートポンプ)
    - ``humidify_kg_h``: 加湿量 [kg/h](蒸気加湿)
    - ``airflow_ratio``: 風量比(冷房時)
    ``capacity_factor`` は経年劣化・フォールトで能力が落ちた割合(1.0=定格)。
    """
    if setting is None or setting.get("off"):
        return _empty_unit_result()

    res = _empty_unit_result()
    cap = unit.rated_capacity_kw * capacity_factor

    # --- 冷房(装置露点 ADP を指定)---
    t_adp = setting.get("t_adp")
    if t_adp is not None:
        t_adp = float(np.clip(t_adp, unit.min_adp, unit.max_adp))
        res["t_adp"] = t_adp
        if t_adp < room_air.tdb:
            outlet = MoistAirProcess.cooling_coil(room_air, t_adp, unit.bypass_factor)
            airflow = unit.airflow_m3h * float(setting.get("airflow_ratio", 1.0))
            m_da = airflow / room_air.v / 3600.0
            q_total = m_da * (room_air.h - outlet.h)
            cp = CP_DA + CP_VAP * room_air.w
            q_sens = min(m_da * cp * (room_air.tdb - outlet.tdb), q_total)
            q_lat = max(q_total - q_sens, 0.0)
            m_w = m_da * max(room_air.w - outlet.w, 0.0)
            if q_total > cap and q_total > 0:
                s = cap / q_total
                q_total, q_sens, q_lat, m_w = q_total * s, q_sens * s, q_lat * s, m_w * s
            cop = unit.cop(t_adp, t_out)
            res["sensible_kw"], res["latent_kw"], res["moisture_kg_s"] = q_sens, q_lat, m_w
            res["cop"] = cop
            res["power_kw"] += q_total / cop if cop > 0 else 0.0

    # --- 暖房(加熱出力を指定)---
    heat = setting.get("heat_kw")
    if heat is not None and heat > 0:
        heat = min(float(heat), cap)
        coph = unit.cop_heating(t_out)
        res["heat_kw"] = heat
        res["power_kw"] += heat / coph if coph > 0 else 0.0

    # --- 加湿(加湿量を指定)---
    hum = setting.get("humidify_kg_h")
    if hum is not None and hum > 0:
        res["humidify_kg_s"] = float(hum) / 3600.0
        res["power_kw"] += float(hum) * 0.7      # 蒸気加湿 ~0.7 kWh/kg

    # 実機リアリズム(target モード)の運転記録用: 実際に熱を供給していれば
    # 運転中(=1)。ADP直接指定と target モードが混在する run でも、この機器が
    # 冷房・暖房・加湿で稼働したステップは運転=1 として正しく記録される。
    res["on"] = int(res["power_kw"] > 1e-9 or res["sensible_kw"] > 1e-9
                    or res["heat_kw"] > 1e-9 or res["humidify_kg_s"] > 1e-9)
    return res


def _init_actuator_state():
    """実機リアリズム(target モード)の1台分の内部状態。"""
    return {"on": False, "time_in_state_min": 1e9}


def _apply_unit_realistic(room_air: MoistAirState, unit: IndoorUnit, setting: dict,
                          t_out: float, capacity_factor: float, st: dict,
                          dt_min: float) -> dict:
    """戦略が ``t_target``(目標室温)を返したときの実機アクチュエータ層。

    P制御で能力要求を作り、下限周波数(ON/OFF発停)・サーモ不感帯・最小
    ON/OFF時間・起動立ち上がりを経て**実際に出せる冷房能力**を決める。
    過大能力の短サイクルや発停損失(平均COP低下)が再現される。``st`` は
    ステップ間で保持する内部状態(この関数が更新する)。
    """
    res = _empty_unit_result()
    t_set = float(setting["t_target"])
    error = room_air.tdb - t_set                       # 正=暑い=冷房要求
    db = unit.deadband_k
    # P制御の能力要求(比例帯 p_band で 0→100%)
    demand = float(np.clip(error / max(unit.p_band_k, 1e-6), 0.0, 1.0))
    st["time_in_state_min"] += dt_min

    if unit.min_freq_ratio <= 1e-9:
        # 理想インバータ: 0まで連続変調。発停なし(不感帯でのチャタリング回避)。
        st["on"] = demand > 0.0
        phi_cmd = demand
    else:
        # --- 下限周波数あり: 発停(ヒステリシス+最小ON/OFF時間)---
        if st["on"]:
            # 冷えすぎ(目標−db/2 を下回る)で停止。最小ON時間は守る。
            if error < -db / 2.0 and st["time_in_state_min"] >= unit.min_on_min:
                st["on"] = False
                st["time_in_state_min"] = 0.0
        else:
            # 暑い(目標+db/2 を超える)で起動。最小OFF時間は守る。
            if error > db / 2.0 and st["time_in_state_min"] >= unit.min_off_min:
                st["on"] = True
                st["time_in_state_min"] = 0.0
        # 下限周波数未満は出せない(下限で運転→冷えすぎて発停=短サイクル)
        phi_cmd = min(max(demand, unit.min_freq_ratio), 1.0)

    res["on"] = int(st["on"])
    # OFF、または理想機で要求0(min_freq=0 なら phi_cmd=demand)なら無出力。
    # 下限周波数がある機は ON の間 min_freq を出し続ける(=過冷却→発停の源)。
    if not st["on"] or phi_cmd <= 0.0:
        return res
    # 起動立ち上がり(発停のたびに能力が鈍る=短サイクルで実効COP低下)
    if unit.startup_tau_min > 1e-9:
        ramp = 1.0 - np.exp(-st["time_in_state_min"] / unit.startup_tau_min)
    else:
        ramp = 1.0
    phi_eff = phi_cmd * ramp

    cap = unit.rated_capacity_kw * capacity_factor
    delivered = phi_eff * cap                           # 実際に出る総能力 [kW]

    # コイルを design_adp で運転して SHF(顕潜比)を得る
    t_adp = float(np.clip(unit.design_adp, unit.min_adp, unit.max_adp))
    res["t_adp"] = t_adp
    if t_adp < room_air.tdb and delivered > 0:
        outlet = MoistAirProcess.cooling_coil(room_air, t_adp, unit.bypass_factor)
        airflow = unit.airflow_m3h / room_air.v / 3600.0
        q_total_full = airflow * (room_air.h - outlet.h)
        cp = CP_DA + CP_VAP * room_air.w
        q_sens_full = min(airflow * cp * (room_air.tdb - outlet.tdb), q_total_full)
        shf = q_sens_full / q_total_full if q_total_full > 1e-9 else 1.0
        res["sensible_kw"] = delivered * shf
        res["latent_kw"] = delivered * (1.0 - shf)
        res["moisture_kg_s"] = res["latent_kw"] / H_FG          # kW / (kJ/kg) = kg/s
        cop = unit.cop(t_adp, t_out)
        res["cop"] = cop
        # 電力は要求周波数 phi_cmd 相当を消費するが、能力は phi_eff しか出ない。
        # 立ち上がり中や短サイクルでは delivered<要求 となり実効COPが下がる。
        if cop > 0:
            res["power_kw"] = (phi_cmd * cap) / cop
    return res


def _envelope_surface_temp(t_room: float, t_out: float, u_wm2k: float) -> float:
    """外皮内表面温度 [°C](準定常)。q=U·(Troom−Tout)=h_i·(Troom−Tsurf) より
    Tsurf = Troom − (U/h_i)·(Troom−Tout)。冬は外気で冷えた窓→室温より低い。"""
    return t_room - (u_wm2k / _H_I) * (t_room - t_out)


def _apply_radiant_unit(room_air: MoistAirState, unit: "RadiantUnit", setting: dict,
                        t_out: float) -> dict:
    """放射パネル/床の1ステップ。表面温度で室と顕熱授受(除湿なし)。

    返り値は他ユニットと同じ形。追加で ``surface_temp``・``mrt_frac``(MRT寄与)、
    ``condensation``(表面が室内露点未満=結露リスク)を持つ。
    """
    res = _empty_unit_result()
    res["surface_temp"] = None
    res["mrt_frac"] = 0.0
    res["condensation"] = False
    if setting is None or setting.get("off") or "surface_temp" not in setting:
        return res

    t_s = float(setting["surface_temp"])
    res["surface_temp"] = t_s
    res["mrt_frac"] = unit.mrt_area_frac
    # 顕熱授受 [kW]: 正=室から表面へ(冷房)、負=表面から室へ(暖房)
    q = unit.h_combined_wm2k * unit.area_m2 / 1000.0 * (room_air.tdb - t_s)
    if q >= 0:                                  # 放射冷房
        res["sensible_kw"] = q
        res["condensation"] = t_s < room_air.tdp   # 表面が露点未満なら結露
        cop = unit.cop_cooling(t_s, t_out)
        res["cop"] = cop
        res["power_kw"] = q / cop if cop > 0 else 0.0
    else:                                       # 放射暖房(床暖房等)
        res["heat_kw"] = -q
        coph = unit.cop_heating(t_s, t_out)
        res["power_kw"] = (-q) / coph if coph > 0 else 0.0
    return res


def _apply_desiccant_unit(room_air: MoistAirState, unit: "DesiccantUnit",
                          setting: dict) -> dict:
    """デシカント除湿の1ステップ。潜熱だけ除去し、吸着熱で室を温める。

    返り値は他ユニットと同じ形。除湿は ``moisture_kg_s``、吸着発熱は
    ``desiccant_sensible_kw``(室を加熱=顕熱付加)、再生エネルギーは ``power_kw``。
    """
    res = _empty_unit_result()
    res["desiccant_sensible_kw"] = 0.0
    if setting is None or setting.get("off") or not setting.get("desiccant_on"):
        return res

    # 除湿率(戦略が絞れる。既定は定格 dehum_efficiency)
    frac = float(setting.get("dehum_fraction", 1.0))
    eff = np.clip(unit.dehum_efficiency * frac, 0.0, 1.0)
    m_da = unit.process_air_m3h / room_air.v / 3600.0        # 乾き空気 [kg/s]
    w_in = room_air.w * 1000.0                               # [g/kg]
    w_out = max(unit.w_floor_g, w_in * (1.0 - eff))
    dw = max(w_in - w_out, 0.0) / 1000.0                     # [kg/kg]
    m_removed = m_da * dw                                    # 除湿量 [kg/s]
    if m_removed <= 0:
        return res
    res["moisture_kg_s"] = m_removed
    # 吸着発熱(潜熱回収+湿潤熱)→ 室に顕熱付加(乾いて暖かくなる)
    res["desiccant_sensible_kw"] = m_removed * H_FG * unit.sorption_heat_ratio
    # 再生エネルギー: 吸着した水分を追い出す熱 ÷ 再生効率
    regen_heat = m_removed * H_FG * unit.sorption_heat_ratio
    res["power_kw"] = regen_heat / unit.regen_cop if unit.regen_cop > 0 else 0.0
    return res


def _apply_evaporative_unit(room_air: MoistAirState, oa: MoistAirState,
                            unit: "EvaporativeUnit", setting: dict) -> dict:
    """気化冷却の1ステップ。水の蒸発で圧縮機なしに冷却する。

    直接気化冷却は本来**外気**(乾燥地では湿球が低い)を処理して冷たい給気を作り、
    室へ once-through で供給する。ここでも外気 ``oa`` を入口にとる。直接式は給気を
    外気湿球へ近づけ(加湿される)、間接式は湿度を上げず顕熱のみ下げる。
    返り値は他ユニットと同じ形。追加で ``water_kg_s``(水消費)。電力は小さい。
    """
    res = _empty_unit_result()
    res["water_kg_s"] = 0.0
    if setting is None or setting.get("off") or not setting.get("evap_on"):
        return res

    frac = float(setting.get("evap_fraction", 1.0))
    eff = np.clip(unit.effectiveness * frac, 0.0, 1.0)
    t_wb = oa.twb                                           # 外気の湿球(乾燥地=低)
    t_supply = oa.tdb - eff * (oa.tdb - t_wb)               # 給気温度
    m_da = unit.process_air_m3h / oa.v / 3600.0            # 給気の乾き空気 [kg/s]
    cp = CP_DA + CP_VAP * room_air.w
    q_sens = m_da * cp * (room_air.tdb - t_supply)         # 室から奪う顕熱 [kW]
    if q_sens <= 0:
        # 給気が室より暖かい=冷却にならない(送風のみ)
        res["power_kw"] = unit.fan_power_kw
        return res
    res["sensible_kw"] = q_sens
    # 気化冷却は大風量の once-through(給気を室へ通し、室空気を排気する)。室の
    # 水分収支はこの給気湿度 w_supply への「一次緩和」m_da·(w_supply − w_room)
    # であり、定数ソース(humidify_kg_s)にすると大風量では1ステップ写像の勾配が
    # -1 を超えて振動発散する。そこで給気流量 m_da を減衰係数側(evap_air_kg_s)、
    # 給気湿度を evap_supply_w として返し、simulate 側で解析解に組み込む。
    res["evap_air_kg_s"] = m_da
    if unit.mode == "direct":
        # 外気を定湿球で加湿した給気。室は給気湿度 supply.w へ緩和(加湿)。
        supply = MoistAirState.from_twb(t_supply, t_wb)
        res["water_kg_s"] = m_da * max(supply.w - oa.w, 0.0)   # 蒸発した水
        res["evap_supply_w"] = supply.w
    else:                                                    # indirect
        # 顕熱のみ冷却(給気の絶対湿度=外気のまま)。二次側で排熱=水消費。
        # 室は外気湿度 oa.w へ緩和(外気導入ぶんの水分)。
        res["water_kg_s"] = q_sens / H_FG
        res["evap_supply_w"] = oa.w
    res["power_kw"] = unit.fan_power_kw + unit.pump_power_kw
    return res


def simulate(scenario: Scenario, strategy, strategy_name: str = "") -> SimResult:
    """制御戦略を1つ与えてシミュレーションする。

    Parameters
    ----------
    scenario : Scenario
        室・外気・機器・評価条件一式。
    strategy : callable
        ``strategy(state: dict, units: list[IndoorUnit]) -> dict`` の関数。
        state のキー: t_room, rh_room, w_room_g, pmv, t_out, w_out_g,
        rh_out, hour, step。返り値は {機器名: 設定dict}。
        設定 dict のキー: "t_adp"(装置露点 [°C]; None/省略で停止),
        "airflow_ratio"(0〜1)。
    strategy_name : str
        記録用の戦略名。

    Returns
    -------
    SimResult
    """
    scn = scenario
    n = int(scn.duration_h * 60 / scn.dt_min)
    dt_s = scn.dt_min * 60.0
    tout = _series(scn.t_out, n)
    wout = _series(scn.w_out_g, n) / 1000.0          # kg/kg
    qsolar = _series(scn.q_solar_kw, n)
    # 内部発熱・内部発生水分はスカラ(一定)でも時系列(在室スケジュール)でも可
    q_int = _series(scn.q_internal_sensible_kw, n)   # 顕熱 [kW]
    g_moist = _series(scn.moisture_gen_kg_h, n) / 3600.0  # 発生水分 [kg/s]
    price = _series(scn.price_kwh, n)                # 電力単価 [円/kWh](時間帯別可)
    cap_fac = _series(scn.capacity_factor, n)        # 能力係数(劣化・フォールト)
    p_cap = _series(scn.power_cap_kw, n) if scn.power_cap_kw is not None else None
    met_arr = _series(scn.met, n)                    # 代謝量(季節で変える等)
    clo_arr = _series(scn.clo, n)                    # 着衣量(季節で変える等)
    look = max(1, int(60 / scn.dt_min))              # 予測制御の先読み(約1時間先)

    # 室内乾き空気質量 [kg](水分収支の分母)
    m_air = 1.2 * scn.floor_area * scn.ceiling_height
    m_vent = scn.ventilation_m3h * 1.2 / 3600.0      # 基準換気の乾き空気質量流量 [kg/s]
    tau = scn.c_kj_k / scn.ua_kw_k
    dt_h = scn.dt_min / 60.0

    # 初期状態
    room = MoistAirState.from_rh(scn.t_init, scn.rh_init)
    t, w = room.tdb, room.w
    vel = scn.air_velocity            # 気流速度 [m/s](戦略が変更可能)
    # 実機リアリズム(target モード)の1台ごとの内部状態(発停・経過時間)
    act_state = {u.name: _init_actuator_state() for u in scn.units}
    realism_used = False
    # 空質 IAQ(拡張J)の状態
    volume = scn.floor_area * scn.ceiling_height
    co2 = scn.outdoor_co2_ppm
    pm = scn.pm_outdoor_ugm3
    infection_exp = 0.0
    power_prev = 0.0                   # 直近ステップの総電力 [kW](DR判定用)

    rows = []
    for i in range(n):
        room = MoistAirState.from_w(t, w)
        oa = MoistAirState.from_w(tout[i], wout[i])
        comfort = pmv_ppd(tdb=t, rh=room.rh, vel=vel,
                          met=met_arr[i], clo=clo_arr[i])
        state = {
            "t_room": t, "rh_room": room.rh, "w_room_g": room.w_g,
            "h_room": room.h, "pmv": comfort["PMV"], "air_velocity": vel,
            "t_out": tout[i], "w_out_g": wout[i] * 1000, "h_out": oa.h,
            "rh_out": oa.rh, "hour": i * scn.dt_min / 60.0, "step": i,
            # 時刻(0〜24時)。hour(経過時間)と別に、開始時刻からの実時刻を渡す。
            # 時間帯で切り替える戦略(DCV・ナイトパージ)はこちらを使う。
            "hour_of_day": (scn.start_hour + i * scn.dt_min / 60.0) % 24.0,
            "price": price[i],
            # 予測制御用の先読み(約1時間先の料金・日射)
            "price_next": price[min(i + look, n - 1)],
            "solar_next": qsolar[min(i + look, n - 1)],
            # デマンドレスポンスの電力上限 [kW](None=なし)と直近の総電力 [kW]
            "power_cap": (float(p_cap[i]) if p_cap is not None else None),
            "power_total_prev": power_prev,
            # 空質(拡張J): 戦略が CO2/PM を見て換気・清浄を判断できる
            "co2": co2, "pm": pm, "co2_limit": scn.co2_limit_ppm,
        }
        settings = strategy(state, scn.units) or {}

        # 気流(送風・シーリングファン等)を戦略が上げられる。快適指標は物理
        # 更新後の状態でまとめて再評価するため(下記)、ここでは値の確定のみ。
        vel = float(settings.get("_air_velocity", scn.air_velocity))

        # 外気冷房・DCV: 戦略が換気量を基準の何倍にするか(既定1.0)
        vent_ratio = float(settings.get("_ventilation_ratio", 1.0))

        # 各機器の処理を集計(冷房・暖房・加湿・放射・デシカント・気化冷却)
        q_sens_total = q_lat_total = m_dehum = power_total = 0.0
        q_heat_total = m_humid = q_desiccant = water_total = 0.0
        m_evap_flow = m_evap_wsupply = 0.0   # 気化冷却の給気流量と給気湿度×流量
        mrt_surfaces = []                 # (面積割合, 表面温度) 放射面 for MRT
        condensation = False
        per_unit = {}
        for unit in scn.units:
            uset = settings.get(unit.name)
            if isinstance(unit, RadiantUnit):
                # 放射パネル/床(拡張E): 表面温度で顕熱授受・MRTへ寄与
                r = _apply_radiant_unit(room, unit, uset, tout[i])
                if r.get("surface_temp") is not None:
                    mrt_surfaces.append((r["mrt_frac"], r["surface_temp"]))
                    condensation = condensation or r["condensation"]
            elif isinstance(unit, DesiccantUnit):
                # デシカント除湿(拡張F): 潜熱除去+吸着発熱で室を温める
                r = _apply_desiccant_unit(room, unit, uset)
                q_desiccant += r.get("desiccant_sensible_kw", 0.0)
            elif isinstance(unit, EvaporativeUnit):
                # 気化冷却(拡張G): 圧縮機なしで冷却(直接は加湿)、水を消費
                r = _apply_evaporative_unit(room, oa, unit, uset)
                water_total += r.get("water_kg_s", 0.0)
            elif uset is not None and "t_target" in uset:
                # 戦略が t_target を返したら実機アクチュエータ層(拡張D)
                realism_used = True
                r = _apply_unit_realistic(room, unit, uset, tout[i], cap_fac[i],
                                          act_state[unit.name], scn.dt_min)
            else:
                # 従来の理想ADP指定(後方互換)
                r = _apply_unit(room, unit, uset, tout[i], cap_fac[i])
            q_sens_total += r["sensible_kw"]
            q_lat_total += r["latent_kw"]
            m_dehum += r["moisture_kg_s"]
            q_heat_total += r["heat_kw"]
            m_humid += r["humidify_kg_s"]
            power_total += r["power_kw"]
            # 気化冷却 once-through: 給気流量を減衰係数側、給気湿度×流量をソース側へ
            m_evap_flow += r["evap_air_kg_s"]
            m_evap_wsupply += r["evap_air_kg_s"] * r["evap_supply_w"]
            per_unit[unit.name] = r

        # 気流(サーキュレータ/シーリングファン)の電力。戦略が基準気流を超えて
        # 送風したステップにのみ、室面積比例の小電力(~0.3 W/m²。120 m² で ~36W)を
        # 計上する。これを無視すると気流で PMV を稼ぐ戦略が電力ゼロで有利になり、
        # 戦略比較が偏る(DX冷房よりは桁違いに小さい)。
        if vel > max(scn.air_velocity, 0.10) + 1e-9:
            power_total += 0.3e-3 * scn.floor_area

        # 外気冷房/DCV による追加換気(基準からの差分ぶんを顕熱に明示計上)。
        # 基準換気は UA に含まれるので、ここは (比率−1) の差分のみを扱う。
        extra_vent = (vent_ratio - 1.0) * m_vent          # [kg/s](負=DCVで削減)
        q_econo = extra_vent * CP_DA * (t - tout[i])      # 正=室から熱を運び出す(冷却)
        m_vent_eff = m_vent * vent_ratio                  # 水分収支に使う実効換気

        # --- 全熱交換 ERV(拡張I): 排気↔給気で顕熱・潜熱を回収し換気負荷を減らす ---
        # 顕熱回収は基準換気ぶんの負荷を eff だけ打ち消す(net_gain に加算)。
        # 潜熱回収は給気の絶対湿度を室内側へ寄せる(取り込む水分を減らす)。
        w_supply = wout[i]
        erv_sens = 0.0
        if scn.erv_sensible_eff > 0.0 or scn.erv_latent_eff > 0.0:
            erv_sens = scn.erv_sensible_eff * m_vent * CP_DA * (t - tout[i])
            w_supply = wout[i] + scn.erv_latent_eff * (w - wout[i])
            power_total += scn.erv_fan_power_kw

        # --- 顕熱の更新(冷房で除去・暖房+デシカント吸着熱で付加・外気冷房で除去・ERV回収)---
        net_gain = (q_int[i] + qsolar[i] + q_heat_total + q_desiccant + erv_sens
                    - q_sens_total - q_econo)
        t_eq = tout[i] + net_gain / scn.ua_kw_k
        t = t_eq + (t - t_eq) * np.exp(-dt_s / tau)

        # --- 水分の更新(換気+気化冷却給気について解析解。加湿で付加・除湿で除去)---
        # 換気(m_vent_eff)と気化冷却の once-through 給気(m_evap_flow)はどちらも
        # 「給気湿度への一次緩和」なので減衰係数 a に入れる。気化冷却の給気湿度は
        # m_evap_wsupply(= Σ m_da·w_supply)としてソースに加える。これで大風量でも
        # 1ステップ写像が安定(勾配が (0,1) に収まり無条件収束)する。
        a = (m_vent_eff + m_evap_flow) / m_air            # [1/s]
        src = (g_moist[i] + m_vent_eff * w_supply + m_evap_wsupply
               - m_dehum + m_humid) / m_air
        if a > 1e-12:
            w_eq = src / a
            w = w_eq + (w - w_eq) * np.exp(-a * dt_s)
        else:
            w = w + src * dt_s
        w = max(w, 1e-4)

        # --- 平均放射温度 MRT と快適指標(拡張E)---
        # 快適指標(PMV/PPD/MRT/作用温度)は物理更新後の (t, w) で計算して記録し、
        # 快適が1ステップ遅れる不整合を解消する(記録の室温・湿度も更新後の値)。
        # 外皮(窓・外壁)の内表面と放射面を面積加重、残りは室空気温とみなす。
        room = MoistAirState.from_w(t, w)
        if scn.mrt_enabled:
            t_env = _envelope_surface_temp(t, tout[i], scn.envelope_u_wm2k)
            mrt_surfaces.append((scn.envelope_frac, t_env))
        if mrt_surfaces:
            frac_sum = sum(f for f, _ in mrt_surfaces)
            if frac_sum > 1.0:            # 面積割合の合計が1を超えたら正規化
                mrt_surfaces = [(f / frac_sum, ts) for f, ts in mrt_surfaces]
                frac_sum = 1.0
            mrt = sum(f * ts for f, ts in mrt_surfaces) + (1.0 - frac_sum) * t
            comfort = pmv_ppd(tdb=t, tr=mrt, rh=room.rh, vel=vel,
                              met=met_arr[i], clo=clo_arr[i])
        else:
            mrt = t
            comfort = pmv_ppd(tdb=t, rh=room.rh, vel=vel,
                              met=met_arr[i], clo=clo_arr[i])

        # --- 空質 IAQ(拡張J): CO2・PM2.5・感染リスクの物質収支 ---
        if scn.iaq_enabled:
            vent_m3h = scn.ventilation_m3h * vent_ratio          # 実効外気換気 [m³/h]
            purifier = scn.purifier_cadr_m3h * float(settings.get("_purifier_ratio", 1.0))
            # CO2: 外気換気のみが除去(清浄機は CO2 を除けない)。ステップ内解析解
            if vent_m3h > 1e-9:
                c_ss = scn.outdoor_co2_ppm + (scn.occupants * scn.co2_gen_per_person
                                              / vent_m3h * 1e6)
                ach_co2 = vent_m3h / volume
                co2 = c_ss + (co2 - c_ss) * np.exp(-ach_co2 * dt_h)
            else:
                co2 += scn.occupants * scn.co2_gen_per_person / volume * 1e6 * dt_h
            # PM2.5: 外気持込×(1−フィルタ)+室内発生 − 換気排出・沈着・清浄機
            clean = vent_m3h + purifier + scn.pm_deposition_ach * volume  # 除去 [m³/h]
            src_pm = (vent_m3h * scn.pm_outdoor_ugm3 * (1 - scn.filter_efficiency)
                      + scn.pm_gen_mg_h * 1000.0)                # [µg/h]
            pm_ss = src_pm / clean if clean > 1e-9 else pm
            k_pm = clean / volume
            pm = pm_ss + (pm - pm_ss) * np.exp(-k_pm * dt_h)
            # 感染(Wells-Riley): 清浄空気量 Q=外気換気+清浄機+自然沈着。換気ゼロ
            # (最悪条件)でも病原体は室内に滞留して被曝が進むため、沈着による除去
            # (pm_deposition_ach×体積)を最小の Q として必ず加える。これでゼロ除算を
            # 避けつつ、換気ゼロでも被曝が積算される(旧実装は換気ゼロで積算停止=
            # リスク過小評価だった)。
            q_clean = vent_m3h + purifier + scn.pm_deposition_ach * volume
            if scn.infectors > 0 and q_clean > 1e-9:
                infection_exp += (scn.infectors * scn.quanta_per_h * scn.breathing_m3h
                                  * (1 - scn.mask_efficiency) ** 2 * dt_h / q_clean)

        row = {
            "時刻 [h]": round((i + 1) * scn.dt_min / 60.0, 3),
            "室温 [°C]": round(t, 3),
            "相対湿度 [%]": round(MoistAirState.from_w(t, w).rh, 1),
            "絶対湿度 [g/kg]": round(w * 1000, 2),
            "PMV": round(comfort["PMV"], 3),
            "PPD [%]": round(comfort["PPD [%]"], 1),
            "気流 [m/s]": round(vel, 2),
            "外気温 [°C]": round(tout[i], 1),
            "総冷房 [kW]": round(q_sens_total + q_lat_total, 3),
            "顕熱処理 [kW]": round(q_sens_total, 3),
            "潜熱処理 [kW]": round(q_lat_total, 3),
            "除湿量 [kg/h]": round(m_dehum * 3600.0, 4),
            "加熱 [kW]": round(q_heat_total, 3),
            "加湿量 [kg/h]": round(m_humid * 3600.0, 4),
            "換気率": round(vent_ratio, 2),
            "総電力 [kW]": round(power_total, 3),
            "料金 [円]": round(power_total * dt_h * price[i], 2),
        }
        if scn.mrt_enabled or mrt_surfaces:
            row["MRT [°C]"] = round(mrt, 2)
            row["作用温度 [°C]"] = round((t + mrt) / 2.0, 2)   # 空気温とMRTの平均
            row["結露リスク"] = int(condensation)
        if q_desiccant > 0:
            row["デシカント発熱 [kW]"] = round(q_desiccant, 3)
        if water_total > 0:
            row["水消費 [L/h]"] = round(water_total * 3600.0, 3)
        if scn.iaq_enabled:
            row["CO2 [ppm]"] = round(co2, 1)
            row["PM2.5 [µg/m³]"] = round(pm, 2)
            row["感染確率 [%]"] = round((1 - np.exp(-infection_exp)) * 100, 3)
        for name, r in per_unit.items():
            row[f"{name}_電力 [kW]"] = round(r["power_kw"], 3)
            row[f"{name}_顕熱 [kW]"] = round(r["sensible_kw"], 3)
            row[f"{name}_潜熱 [kW]"] = round(r["latent_kw"], 3)
            if realism_used:
                row[f"{name}_運転"] = int(r["on"])
            if r.get("surface_temp") is not None:
                row[f"{name}_表面温度 [°C]"] = round(r["surface_temp"], 2)
        rows.append(row)
        power_prev = power_total          # 次ステップの DR 判定に渡す直近総電力

    df = pd.DataFrame(rows)
    # 運転列(target モード)は途中から realism が有効化された run では前半行が
    # 欠損(NaN)になり得る。その前半は「未運転」= 0 として埋め、整数化する。
    for u in scn.units:
        col = f"{u.name}_運転"
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)
    return SimResult(history=df, scenario=scn, strategy_name=strategy_name)
