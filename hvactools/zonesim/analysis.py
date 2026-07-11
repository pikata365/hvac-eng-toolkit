"""評価・解析ラッパ: 戦略一括評価・ロバスト性・自動チューニング・感度分析・
通年評価・MPC・容量スイープなど(simulate と SimResult をラップする)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..moist_air import MoistAirState
from ..constants import CP_DRY_AIR as CP_DA
from ..results import ResultBase
from .core import Scenario, _series, simulate
from .strategies import strat_target_26, strat_uniform_26, strat_year_round
from .scenarios import (annual_internal_schedule, build_annual_scenario,
                        lowmass_scenario, summer_office_scenario)

# ---------------------------------------------------------------------------
# 戦略の一括評価と可視化
# ---------------------------------------------------------------------------
def evaluate_strategies(scenario: Scenario, strategies: dict) -> pd.DataFrame:
    """複数戦略を同一シナリオで走らせ、比較表を返す。

    Parameters
    ----------
    scenario : Scenario
    strategies : dict
        {戦略名: strategy関数}。:func:`library` の返り値をそのまま渡せる。

    Returns
    -------
    pandas.DataFrame
        戦略ごとの 電力量・COP・快適時間率・平均PMV・湿度過多率など。
    """
    rows = []
    for name, strat in strategies.items():
        res = simulate(scenario, strat, strategy_name=name)
        rows.append({
            "戦略": name,
            "電力量 [kWh]": round(res.energy_kwh, 2),
            "電気代 [円]": round(res.cost_jpy, 0),
            "平均COP": round(res.mean_cop, 2),
            "平均室温 [°C]": round(res.history["室温 [°C]"].mean(), 1),
            "平均RH [%]": round(res.history["相対湿度 [%]"].mean(), 1),
            "平均PMV": round(res.history["PMV"].mean(), 2),
            "快適時間率 [%]": round(res.comfort_fraction * 100, 1),
            "湿度過多率(RH>60%)[%]": round(res.humid_fraction * 100, 1),
        })
    df = pd.DataFrame(rows)
    # 快適性(高いほど良)と省エネ(低いほど良)の総合順位の目安
    df = df.sort_values(["快適時間率 [%]", "電力量 [kWh]"],
                        ascending=[False, True]).reset_index(drop=True)
    return df


def sustainability_report(scenario: Scenario, strategies: dict) -> pd.DataFrame:
    """複数戦略を一次エネルギー・CO2・エクセルギー効率で比較する(拡張K)。

    kWh でなく**一次エネルギー・CO2・2次法(エクセルギー)効率**という環境価値の
    ものさしで並べる。CO2 の少ない順にソート(環境訴求の順位)。
    """
    rows = []
    for name, strat in strategies.items():
        res = simulate(scenario, strat, strategy_name=name)
        rows.append({
            "戦略": name,
            "電力量 [kWh]": round(res.energy_kwh, 2),
            "一次エネ [MJ]": round(res.primary_energy_mj, 1),
            "CO2 [kg]": round(res.co2_kg, 2),
            "エクセルギー効率": res.exergy_efficiency,
            "快適時間率 [%]": round(res.comfort_fraction * 100, 1),
        })
    df = pd.DataFrame(rows)
    return df.sort_values("CO2 [kg]").reset_index(drop=True)


def lifecycle(options: dict, years: int = 15, price_kwh: float = 25.0,
              discount_rate: float = 0.03, energy_escalation: float = 0.0,
              weather_df=None):
    """機器・制御の各案を**ライフサイクルコスト**で比較する(拡張L)。

    高機能機器や高度制御が初期費に見合うか(投資回収)を、通年電力量(拡張A)と
    初期費・保守費・更新費から現在価値で評価する。既存 :mod:`hvactools.lcc` に接続。

    Parameters
    ----------
    options : dict
        {案名: 条件dict}。条件dictのキー:

        - ``initial`` : 初期費 [円]
        - ``annual_energy_kwh`` : 年間電力量 [kWh]。直接指定するか、無ければ
          下記の ``scenario``+``strategy`` から通年計算(拡張A)する。
        - ``scenario`` : Scenario または生成関数(通年計算に使う)
        - ``strategy`` : 制御戦略(通年計算に使う)
        - ``annual_maintenance`` / ``replacement_cost`` / ``replacement_every``
    years, price_kwh, discount_rate, energy_escalation : 評価条件(lcc.compare へ)。
    weather_df : 通年計算に使う気象(省略時は weather.synthetic_year)。

    Returns
    -------
    lcc.LCCResult
        `.summary()` で案別 LCC・最安案との差・逆転(回収)年、`lcc.plot_lcc` で図。
    """
    from .. import lcc as _lcc
    wdf = weather_df
    alts = {}
    for name, opt in options.items():
        if "annual_energy_kwh" in opt:
            kwh = float(opt["annual_energy_kwh"])
        else:
            if wdf is None:
                from ..weather import synthetic_year
                wdf = synthetic_year()
            scn = opt["scenario"]
            scn = scn() if callable(scn) else scn
            kwh = annual_simulate(scn, opt["strategy"], wdf).annual_energy_kwh
        alts[name] = {
            "initial": opt.get("initial", 0.0),
            "annual_energy_kwh": kwh,
            "annual_maintenance": opt.get("annual_maintenance", 0.0),
            "replacement_cost": opt.get("replacement_cost", 0.0),
            "replacement_every": opt.get("replacement_every"),
        }
    return _lcc.compare(alts, years=years, price_kwh=price_kwh,
                        discount_rate=discount_rate, energy_escalation=energy_escalation)


def simple_payback_years(base: dict, option: dict, price_kwh: float = 25.0) -> float:
    """単純投資回収年 = 初期費差 ÷ 年間の電気代削減額(拡張L)。

    base/option は少なくとも ``initial`` と ``annual_energy_kwh`` を持つ dict。
    年間削減がなければ inf(回収不能)。割引を含む厳密な回収年は
    :func:`lifecycle` の結果の ``summary()`` の「逆転年」を参照。
    """
    d_init = option["initial"] - base["initial"]
    saving = (base["annual_energy_kwh"] - option["annual_energy_kwh"]) * price_kwh
    if saving <= 0:
        return float("inf")
    return d_init / saving


def make_mpc_strategy(scenario: Scenario, horizon_h: float = 3.0,
                      comfort_lo: float = 23.5, comfort_hi: float = 26.5,
                      energy_weight: float = 1.0, comfort_weight: float = 40.0,
                      n_levels: int = 7, temp_margin: float = 4.0,
                      dt_grid: float = 0.25):
    """真のモデル予測制御(MPC)戦略を作る(拡張M)。

    1R1C の線形室モデルで数時間先までの外気・日射・料金の予報を用い、後退ホライズン
    の**動的計画法**(scipy不要)で冷房出力の軌道を最適化して次の一手を返す。固定
    ルール(C・strat_predictive)と違い、料金・日射スパイクに**モデルで先回り**して
    安いうちに予冷し、快適帯 [comfort_lo, comfort_hi] の幅を蓄冷に使う。

    Parameters
    ----------
    scenario : Scenario
        予報(t_out・内部発熱・日射・料金)と室モデル(UA・C)の出所。冷房1台前提。
    horizon_h : float
        予測ホライズン [h](延ばすほど賢いが頭打ち)。
    comfort_lo, comfort_hi : float
        快適室温の帯 [°C]。この幅が蓄冷の自由度。
    energy_weight, comfort_weight : float
        目的関数の重み(電気代 vs 帯逸脱ペナルティ)。
    n_levels : int
        冷房出力の離散化数。temp_margin/dt_grid は温度グリッドの幅・刻み。

    Returns
    -------
    callable
        ``strat(state, units)`` 形式の戦略(内部で毎ステップ小最適化を解く)。
    """
    scn = scenario
    n = int(scn.duration_h * 60 / scn.dt_min)
    dt_h = scn.dt_min / 60.0
    dt_s = scn.dt_min * 60.0
    tout = _series(scn.t_out, n)
    qint = _series(scn.q_internal_sensible_kw, n)
    qsolar = _series(scn.q_solar_kw, n)
    price = _series(scn.price_kwh, n)
    ua = scn.ua_kw_k
    decay = float(np.exp(-dt_s / (scn.c_kj_k / ua)))
    unit = scn.units[0]
    m_da = unit.airflow_m3h * 1.2 / 3600.0
    gain = m_da * CP_DA * (1.0 - unit.bypass_factor)      # 顕熱: u = gain·(T−ADP)
    cop_nom = unit.cop(10.0, float(np.mean(tout)))
    u_max = unit.rated_capacity_kw
    horizon = max(1, int(round(horizon_h / dt_h)))
    grid = np.arange(comfort_lo - temp_margin, comfort_hi + temp_margin + dt_grid, dt_grid)
    u_levels = np.linspace(0.0, u_max, n_levels)
    penalty = (np.clip(comfort_lo - grid, 0, None)
               + np.clip(grid - comfort_hi, 0, None)) ** 2      # 帯逸脱(グリッド上)

    def _teq_base(kk):
        return tout[kk] + (qint[kk] + qsolar[kk]) / ua

    def strat(state, units_):
        k = int(state["step"])
        t0 = state["t_room"]
        h = min(horizon, n - k)
        if h <= 0:
            return {unit.name: {"off": True}}
        # 後退DP: V は「そのステップ開始時の温度」に対する残り最小コスト。V_h=0。
        v = np.zeros_like(grid)
        for j in range(h - 1, 0, -1):                     # j=h-1..1 → V_1 を得る
            teq_b = _teq_base(k + j)
            best = np.full_like(grid, 1e18)
            for u in u_levels:
                t_next = (teq_b - u / ua) + (grid - (teq_b - u / ua)) * decay
                stage = (energy_weight * (u / cop_nom) * price[k + j] * dt_h
                         + comfort_weight * penalty * dt_h)
                best = np.minimum(best, stage + np.interp(t_next, grid, v))
            v = best
        # 前進: 現在温度 t0 に対し最初の一手 u0 を選ぶ
        teq_b = _teq_base(k)
        best_u, best_c = 0.0, 1e18
        for u in u_levels:
            t_next = (teq_b - u / ua) + (t0 - (teq_b - u / ua)) * decay
            c = (energy_weight * (u / cop_nom) * price[k] * dt_h
                 + float(np.interp(t_next, grid, v)))
            if c < best_c:
                best_c, best_u = c, u
        # 冷房出力 u0 → 装置露点 ADP に変換(u = gain·(T−ADP))
        if best_u <= 1e-6 or gain <= 1e-9:
            return {unit.name: {"off": True}}
        adp = t0 - best_u / gain
        adp = float(np.clip(adp, unit.min_adp, unit.max_adp))
        if adp >= t0:
            return {unit.name: {"off": True}}
        return {unit.name: {"t_adp": adp}}

    return strat


# ---------------------------------------------------------------------------
# 拡張B: ロバスト性評価(モンテカルロ)
# ===========================================================================
# 決定論的な1日でなく、外気・在室のばらつきをサンプルした多数の日で戦略を
# 評価し、平均でなく**分布(最悪10%=CVaR)**まで見る。「平均は良いが外れ日に
# 弱い戦略」を炙り出す。物理は変えず、既存 simulate をラップするだけ。
# ---------------------------------------------------------------------------

#: 既定のばらつき(1日ごとに引く摂動の大きさ=標準偏差)
DEFAULT_PERTURB = {
    "t_out_offset_sd": 1.5,     # 外気温オフセット [K]
    "w_out_offset_sd": 1.5,     # 外気絶対湿度オフセット [g/kg]
    "internal_scale_sd": 0.15,  # 内部発熱の倍率ばらつき(±)
    "moisture_scale_sd": 0.20,  # 発生水分の倍率ばらつき
    "t_init_offset_sd": 1.0,    # 初期室温 [K]
}


def sample_scenario(base_factory, rng, perturb: dict | None = None) -> Scenario:
    """基準シナリオに1日分のばらつき(摂動)を与えた Scenario を返す。

    外気温・外気湿度にオフセット、内部発熱・発生水分に倍率、初期室温にオフセットを
    正規分布から引いて加える(日々の外気・在室のばらつきの近似)。
    """
    p = {**DEFAULT_PERTURB, **(perturb or {})}
    scn = base_factory()
    n = int(scn.duration_h * 60 / scn.dt_min)
    scn.t_out = _series(scn.t_out, n) + rng.normal(0, p["t_out_offset_sd"])
    scn.w_out_g = np.clip(_series(scn.w_out_g, n) + rng.normal(0, p["w_out_offset_sd"]),
                          0.5, None)
    i_scale = max(0.1, rng.normal(1.0, p["internal_scale_sd"]))
    m_scale = max(0.0, rng.normal(1.0, p["moisture_scale_sd"]))
    scn.q_internal_sensible_kw = _series(scn.q_internal_sensible_kw, n) * i_scale
    scn.moisture_gen_kg_h = np.clip(_series(scn.moisture_gen_kg_h, n) * m_scale, 0.0, None)
    scn.t_init = scn.t_init + rng.normal(0, p["t_init_offset_sd"])
    return scn


@dataclass
class RobustnessResult(ResultBase):
    """robustness() の結果。runs は1行=1日の指標。"""

    runs: pd.DataFrame
    strategy_name: str = ""

    def summary(self) -> pd.DataFrame:
        """快適・電力・湿度過多の分布統計(中央値/p10/p90/最悪/CVaR)。"""
        r = self.runs

        def stats(col: str, worst: str):
            v = np.sort(r[col].to_numpy())
            k = max(1, int(len(v) * 0.1))
            worst10 = v[:k].mean() if worst == "min" else v[-k:].mean()
            return {
                "中央値": round(float(np.median(v)), 1),
                "p10": round(float(np.percentile(v, 10)), 1),
                "p90": round(float(np.percentile(v, 90)), 1),
                "最悪": round(float(v.min() if worst == "min" else v.max()), 1),
                "最悪10%平均(CVaR)": round(float(worst10), 1),
            }
        return pd.DataFrame([
            {"指標": "快適時間率 [%]", **stats("快適時間率 [%]", "min")},
            {"指標": "電力量 [kWh]", **stats("電力量 [kWh]", "max")},
            {"指標": "湿度過多率 [%]", **stats("湿度過多率 [%]", "max")},
        ])

    @property
    def worst_comfort(self) -> float:
        """最悪日の快適時間率 [%](ロバスト性の代表指標)。"""
        return float(self.runs["快適時間率 [%]"].min())


def robustness(base_factory, strategy, n: int = 200, seed: int = 0,
               perturb: dict | None = None, strategy_name: str = "") -> RobustnessResult:
    """戦略を n 日分の摂動シナリオで評価し、指標の分布を返す。

    Parameters
    ----------
    base_factory : callable
        基準シナリオの生成関数(例 zs.summer_office_scenario)。
    strategy : callable
        評価する制御戦略。
    n : int
        サンプルする日数。
    seed : int
        乱数シード(再現性)。同じ seed なら同じ日の集合を使う。
    perturb : dict, optional
        ばらつきの大きさ(DEFAULT_PERTURB を上書き)。
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        scn = sample_scenario(base_factory, rng, perturb)
        res = simulate(scn, strategy)
        rows.append({
            "快適時間率 [%]": res.comfort_fraction * 100,
            "電力量 [kWh]": res.energy_kwh,
            "湿度過多率 [%]": res.humid_fraction * 100,
            "平均PMV": float(res.history["PMV"].mean()),
        })
    return RobustnessResult(runs=pd.DataFrame(rows), strategy_name=strategy_name)


def compare_robustness(base_factory, strategies: dict, n: int = 200, seed: int = 0,
                       perturb: dict | None = None) -> pd.DataFrame:
    """複数戦略のロバスト性を横並び比較する(同じ日の集合で公平に評価)。

    最悪10%(CVaR)の快適時間率が高いほど"外れ日に強い"。中央値でなく
    最悪側で並べるのが要点。
    """
    rows = []
    for name, strat in strategies.items():
        rr = robustness(base_factory, strat, n=n, seed=seed, perturb=perturb,
                        strategy_name=name)
        s = rr.summary()
        comfort = s[s["指標"] == "快適時間率 [%]"].iloc[0]
        energy = s[s["指標"] == "電力量 [kWh]"].iloc[0]
        rows.append({
            "戦略": name,
            "快適 中央値 [%]": comfort["中央値"],
            "快適 最悪 [%]": comfort["最悪"],
            "快適 最悪10% [%]": comfort["最悪10%平均(CVaR)"],
            "電力 中央値 [kWh]": energy["中央値"],
            "電力 p90 [kWh]": energy["p90"],
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["快適 最悪10% [%]", "電力 中央値 [kWh]"],
                          ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 拡張C: 自動チューニング(最適化)
# ===========================================================================
# 固定戦略の比較でなく、パラメータθを持つ戦略族の最良設定を探索する。
# 「18本のベスト」でなく「その物件のベスト」を出す。評価は simulate(単日)でも
# robustness(ばらつき)でも可(robust_n>1 で B と連成)。探索はランダム探索+
# 座標降下(scipy 不要)。物理は変えず、既存の評価をラップするだけ。
# ---------------------------------------------------------------------------
def parametric_cooling_strategy(theta: dict):
    """チューニング対象の冷房戦略族(θ で挙動が決まる)。

    θ のキー: t_cool(設定温度), adp_min(最低ADP=除湿の深さ),
    gain(温度偏差→ADP の効き), air_vel(気流)。
    """
    t_cool = theta["t_cool"]
    adp_min = theta["adp_min"]
    gain = theta["gain"]
    air_vel = theta["air_vel"]

    def strat(state, units):
        err = state["t_room"] - t_cool
        if err <= 0:
            return {u.name: {"off": True} for u in units}
        adp = float(np.clip(15 - err * gain, adp_min, 15))
        out = {u.name: {"t_adp": adp} for u in units}
        if air_vel > 0.16:
            out["_air_velocity"] = air_vel
        return out
    return strat


#: 冷房戦略族の探索範囲(下限, 上限)
COOLING_PARAM_SPACE = {
    "t_cool": (26.0, 29.0), "adp_min": (7.0, 13.0),
    "gain": (1.0, 4.0), "air_vel": (0.15, 0.5),
}


@dataclass
class TuneResult(ResultBase):
    """tune() の結果。"""

    history: pd.DataFrame       # 各θとメトリクス・スコア
    best_theta: dict
    best_metrics: dict
    param_space: dict
    make_strategy: object

    def best_strategy(self):
        """最適パラメータの戦略関数を返す。"""
        return self.make_strategy(self.best_theta)

    def summary(self) -> pd.DataFrame:
        rows = [{"パラメータ": k, "最適値": v} for k, v in self.best_theta.items()]
        rows.append({"パラメータ": "→ 快適時間率 [%]", "最適値": self.best_metrics["快適時間率 [%]"]})
        rows.append({"パラメータ": "→ 電力量 [kWh]", "最適値": self.best_metrics["電力量 [kWh]"]})
        return pd.DataFrame(rows)

    def pareto(self) -> pd.DataFrame:
        """快適-電力の非劣解(パレート front)。電力昇順で快適が単調増加する点。"""
        h = self.history.sort_values("電力量 [kWh]")
        front, best_c = [], -np.inf
        for _, r in h.iterrows():
            if r["快適時間率 [%]"] > best_c:
                front.append({"電力量 [kWh]": r["電力量 [kWh]"], "快適時間率 [%]": r["快適時間率 [%]"]})
                best_c = r["快適時間率 [%]"]
        return pd.DataFrame(front)


def tune(base_factory, param_space: dict | None = None, make_strategy=None,
         budget: int = 60, seed: int = 0, comfort_target: float = 65.0,
         comfort_weight: float = 2.0, energy_weight: float = 1.0,
         robust_n: int = 1, refine: bool = True) -> TuneResult:
    """戦略族のパラメータを最適化する(ランダム探索+座標降下)。

    目的(最小化): comfort_weight·max(0, 目標快適−快適) + energy_weight·電力量。
    快適が目標を満たす範囲で電力最小を狙う。robust_n>1 で評価をロバスト化
    (最悪10%快適・中央値電力を使う=B と連成)。

    Parameters
    ----------
    base_factory : callable
        評価に使う基準シナリオの生成関数。
    param_space : dict, optional
        {パラメータ名: (下限, 上限)}(既定 COOLING_PARAM_SPACE)。
    make_strategy : callable, optional
        θ→戦略 の関数(既定 parametric_cooling_strategy)。
    budget : int
        ランダム探索の試行数。
    comfort_target : float
        目標快適時間率 [%]。
    robust_n : int
        1なら単日評価、>1ならロバスト評価(その日数)。
    """
    if param_space is None:
        param_space = COOLING_PARAM_SPACE
    if make_strategy is None:
        make_strategy = parametric_cooling_strategy
    rng = np.random.default_rng(seed)
    names = list(param_space)
    lows = np.array([param_space[k][0] for k in names])
    highs = np.array([param_space[k][1] for k in names])

    def evaluate(vec):
        theta = {k: float(v) for k, v in zip(names, vec)}
        strat = make_strategy(theta)
        if robust_n > 1:
            s = robustness(base_factory, strat, n=robust_n, seed=seed).summary()
            comfort = float(s[s["指標"] == "快適時間率 [%]"].iloc[0]["最悪10%平均(CVaR)"])
            energy = float(s[s["指標"] == "電力量 [kWh]"].iloc[0]["中央値"])
        else:
            res = simulate(base_factory(), strat)
            comfort, energy = res.comfort_fraction * 100, res.energy_kwh
        score = comfort_weight * max(0.0, comfort_target - comfort) + energy_weight * energy
        rows.append({**{k: round(float(v), 3) for k, v in zip(names, vec)},
                     "快適時間率 [%]": round(comfort, 1), "電力量 [kWh]": round(energy, 2),
                     "スコア": round(score, 2)})
        return score

    rows = []
    best_vec, best_sc = None, np.inf
    for _ in range(budget):                       # ランダム探索
        vec = lows + rng.random(len(names)) * (highs - lows)
        sc = evaluate(vec)
        if sc < best_sc:
            best_sc, best_vec = sc, vec
    if refine:                                     # 座標降下で局所改善
        step = (highs - lows) * 0.15
        for _ in range(3):
            for j in range(len(names)):
                for sign in (+1, -1):
                    trial = best_vec.copy()
                    trial[j] = np.clip(trial[j] + sign * step[j], lows[j], highs[j])
                    sc = evaluate(trial)
                    if sc < best_sc:
                        best_sc, best_vec = sc, trial
            step *= 0.5

    hist = pd.DataFrame(rows)
    best_row = hist.loc[hist["スコア"].idxmin()]
    best_theta = {k: round(float(best_row[k]), 3) for k in names}
    best_metrics = {"快適時間率 [%]": float(best_row["快適時間率 [%]"]),
                    "電力量 [kWh]": float(best_row["電力量 [kWh]"])}
    return TuneResult(history=hist, best_theta=best_theta, best_metrics=best_metrics,
                      param_space=param_space, make_strategy=make_strategy)


# ---------------------------------------------------------------------------
# 拡張N: 感度分析・実験計画法(DOE)
# ===========================================================================
# 「どの機器/制御パラメータが快適・省エネに最も効くか」を定量化し、
# R&D投資・設計の優先順位を決める。各評価はフルsim(Bのサンプリング発想)。
#  - OAT/トルネード: 1本ずつ低↔高に振って出力の振れ幅を見る(頑健・説明可能)
#  - Morris: elementary effects の μ*(効き)と σ(非線形・交互作用)でスクリーニング
#  - Sobol: 分散分解で1次感度 Si と全感度 ST を定量(Saltelliサンプリング)
# パラメータ名は Scenario の属性、'unit.<field>' で全室内機の属性を振る。
# ---------------------------------------------------------------------------
def _apply_param(scn: Scenario, name: str, value: float) -> Scenario:
    """パラメータ名に対応する値を Scenario(または全室内機)へ設定する。

    'unit.<field>' は全室内機の属性(例 'unit.eta_sys')、それ以外は
    Scenario の属性(例 'ua_kw_k')をスカラで上書きする。
    """
    if name.startswith("unit."):
        field = name.split(".", 1)[1]
        for u in scn.units:
            # 無検証の setattr はタイポで存在しない属性を新設して黙殺してしまう。
            # Scenario 分岐と同様に存在を確認し、無ければ ValueError を投げる。
            if not hasattr(u, field):
                raise ValueError(f"室内機に属性 '{field}' がありません")
            setattr(u, field, value)
    else:
        if not hasattr(scn, name):
            raise AttributeError(f"Scenario に属性 '{name}' がありません")
        setattr(scn, name, value)
    return scn


_OUTPUT_FNS = {
    "energy": (lambda r: r.energy_kwh, "電力量 [kWh]"),
    "comfort": (lambda r: r.comfort_fraction * 100, "快適時間率 [%]"),
    "cost": (lambda r: r.cost_jpy, "電気代 [円]"),
    "pmv": (lambda r: r.mean_abs_pmv, "平均|PMV|"),
    "humid": (lambda r: r.humid_fraction * 100, "湿度過多率 [%]"),
}


def _make_output_fn(output):
    """output(文字列 or callable)を (関数, ラベル) に解決する。"""
    if callable(output):
        return output, getattr(output, "__name__", "出力")
    if output not in _OUTPUT_FNS:
        raise ValueError(f"output は {list(_OUTPUT_FNS)} か callable を指定してください")
    return _OUTPUT_FNS[output]


def _eval_param_point(base_factory, names, values, strategy, output_fn) -> float:
    """パラメータ名→値の組を基準シナリオに適用し、出力スカラを返す。"""
    scn = base_factory()
    for name, v in zip(names, values):
        _apply_param(scn, name, float(v))
    return float(output_fn(simulate(scn, strategy)))


@dataclass
class SensitivityResult(ResultBase):
    """sensitivity() の結果。table は重要度で降順ソートしたランキング。"""

    table: pd.DataFrame
    method: str
    output_label: str
    baseline: float | None = None

    def ranking(self) -> pd.DataFrame:
        return self.table

    def summary(self) -> pd.DataFrame:
        """手法・出力指標・最重要パラメータを「項目/値/単位」形式で返す。"""
        rows = [
            {"項目": "手法", "値": self.method, "単位": "-"},
            {"項目": "出力指標", "値": self.output_label, "単位": "-"},
            {"項目": "最重要パラメータ", "値": self.top, "単位": "-"},
            {"項目": "評価パラメータ数", "値": len(self.table), "単位": "個"},
        ]
        if self.baseline is not None:
            rows.append({"項目": "基準出力(全パラメータ中央値)",
                         "値": round(self.baseline, 3), "単位": "-"})
        return pd.DataFrame(rows)

    @property
    def top(self) -> str:
        """最重要パラメータ名。"""
        return str(self.table.iloc[0]["パラメータ"])


def _sens_oat(base_factory, parameters, strategy, output_fn):
    """OAT(one-at-a-time)/トルネード。各パラメータを基準中央から低↔高へ。"""
    names = list(parameters)
    base_vals = [(lo + hi) / 2 for lo, hi in parameters.values()]
    y0 = _eval_param_point(base_factory, names, base_vals, strategy, output_fn)
    rows = []
    for i, name in enumerate(names):
        lo, hi = parameters[name]
        v_lo = list(base_vals)
        v_lo[i] = lo
        v_hi = list(base_vals)
        v_hi[i] = hi
        y_lo = _eval_param_point(base_factory, names, v_lo, strategy, output_fn)
        y_hi = _eval_param_point(base_factory, names, v_hi, strategy, output_fn)
        rows.append({"パラメータ": name,
                     "低水準出力": round(y_lo, 3),
                     "高水準出力": round(y_hi, 3),
                     "基準出力": round(y0, 3),
                     "振れ幅": round(abs(y_hi - y_lo), 3)})
    df = pd.DataFrame(rows).sort_values("振れ幅", ascending=False).reset_index(drop=True)
    return df, y0


def _sens_morris(base_factory, parameters, strategy, output_fn,
                 r: int = 10, levels: int = 4, seed: int = 0):
    """Morris法。r本の軌跡から elementary effect の μ*(効き)・σ(非線形)。"""
    names = list(parameters)
    k = len(names)
    lows = np.array([parameters[n][0] for n in names], float)
    highs = np.array([parameters[n][1] for n in names], float)
    span = highs - lows
    rng = np.random.default_rng(seed)
    delta = levels / (2.0 * (levels - 1))
    grid = np.linspace(0.0, 1.0, levels)

    def eval_unit(x):  # x: 単位立方体座標
        return _eval_param_point(base_factory, names, lows + x * span, strategy, output_fn)

    ee = {n: [] for n in names}
    for _ in range(r):
        base = rng.choice(grid, size=k)
        signs = np.where(base + delta <= 1.0, 1.0, -1.0)
        order = rng.permutation(k)
        x = base.copy()
        y_prev = eval_unit(x)
        for idx in order:
            x2 = x.copy()
            x2[idx] = x[idx] + signs[idx] * delta
            y = eval_unit(x2)
            ee[names[idx]].append((y - y_prev) / (signs[idx] * delta))
            x, y_prev = x2, y
    rows = []
    for n in names:
        e = np.array(ee[n], float)
        rows.append({"パラメータ": n,
                     "μ*(効き)": round(float(np.abs(e).mean()), 4),
                     "σ(非線形/交互作用)": round(float(e.std()), 4)})
    df = pd.DataFrame(rows).sort_values("μ*(効き)", ascending=False).reset_index(drop=True)
    return df, None


def _sens_sobol(base_factory, parameters, strategy, output_fn,
                n: int = 64, seed: int = 0):
    """Sobol指数(Saltelli)。1次 Si と全次 ST を分散分解で推定。"""
    names = list(parameters)
    k = len(names)
    lows = np.array([parameters[n][0] for n in names], float)
    highs = np.array([parameters[n][1] for n in names], float)
    span = highs - lows
    rng = np.random.default_rng(seed)
    A = rng.random((n, k))
    B = rng.random((n, k))

    def run(matrix):
        return np.array([
            _eval_param_point(base_factory, names, lows + row * span, strategy, output_fn)
            for row in matrix
        ])

    yA = run(A)
    yB = run(B)
    var = np.var(np.concatenate([yA, yB]))
    rows = []
    if var <= 1e-12:
        for n_ in names:
            rows.append({"パラメータ": n_, "Si(1次)": 0.0, "ST(全次)": 0.0})
    else:
        for i, name in enumerate(names):
            AB = A.copy()
            AB[:, i] = B[:, i]
            yAB = run(AB)
            # Jansen 推定量
            si = (var - 0.5 * np.mean((yB - yAB) ** 2)) / var
            st = 0.5 * np.mean((yA - yAB) ** 2) / var
            rows.append({"パラメータ": name,
                         "Si(1次)": round(float(np.clip(si, 0.0, 1.0)), 3),
                         "ST(全次)": round(float(np.clip(st, 0.0, 1.0)), 3)})
    df = pd.DataFrame(rows).sort_values("ST(全次)", ascending=False).reset_index(drop=True)
    return df, None


def sensitivity(base_factory, parameters: dict, strategy,
                method: str = "oat", output="energy", **kwargs) -> SensitivityResult:
    """機器/制御パラメータの感度を分析し、重要度ランキングを返す。

    Parameters
    ----------
    base_factory : callable
        基準シナリオの生成関数(例 zs.summer_office_scenario)。
    parameters : dict
        {パラメータ名: (低, 高)}。名は Scenario の属性、または 'unit.<field>'
        で全室内機の属性(例 {'unit.eta_sys': (0.35, 0.55), 'ua_kw_k': (0.25, 0.5)})。
    strategy : callable
        評価に用いる制御戦略。
    method : {'oat', 'morris', 'sobol'}
        oat=トルネード(頑健・少評価)、morris=スクリーニング、sobol=定量分散分解。
    output : {'energy','comfort','cost','pmv','humid'} または callable
        目的の出力指標(SimResult → スカラ)。
    **kwargs
        method 依存: morris は r/levels/seed、sobol は n/seed。

    Returns
    -------
    SensitivityResult
    """
    output_fn, label = _make_output_fn(output)
    if method == "oat":
        table, baseline = _sens_oat(base_factory, parameters, strategy, output_fn)
    elif method == "morris":
        table, baseline = _sens_morris(base_factory, parameters, strategy, output_fn, **kwargs)
    elif method == "sobol":
        table, baseline = _sens_sobol(base_factory, parameters, strategy, output_fn, **kwargs)
    else:
        raise ValueError("method は 'oat' / 'morris' / 'sobol' のいずれか")
    return SensitivityResult(table=table, method=method, output_label=label,
                             baseline=baseline)


def sizing_sweep(capacities, scenario_factory=lowmass_scenario,
                 strategy=strat_target_26, unit_name: str = "A") -> pd.DataFrame:
    """機器容量を振って発停回数・運転率・平均COP・電力・快適を集計する。

    「過大能力の短サイクル」を定量で示すための掃引。`scenario_factory` は
    ``rated_capacity_kw`` を受け取り Scenario を返す関数(既定 lowmass_scenario)。
    """
    rows = []
    for cap in capacities:
        res = simulate(scenario_factory(rated_capacity_kw=cap), strategy)
        rows.append({
            "定格能力 [kW]": round(float(cap), 2),
            "発停回数": res.cycle_count(unit_name),
            "運転時間率 [%]": round(res.runtime_fraction(unit_name) * 100, 1),
            "平均COP": round(res.mean_cop, 2),
            "電力量 [kWh]": round(res.energy_kwh, 3),
            "快適時間率 [%]": round(res.comfort_fraction * 100, 1),
            "室温振れ [K]": round(res.history["室温 [°C]"].max()
                              - res.history["室温 [°C]"].min(), 2),
        })
    return pd.DataFrame(rows)


@dataclass
class AnnualResult(ResultBase):
    """annual_simulate() の結果。history は8760行(1時間刻み)。"""

    history: pd.DataFrame
    months: object            # 各行の月(1〜12)
    strategy_name: str = ""

    @property
    def annual_energy_kwh(self) -> float:
        return float(self.history["総電力 [kW]"].sum())   # dt=1h なのでkWの和=kWh

    @property
    def comfort_fraction(self) -> float:
        return float((self.history["PMV"].abs() <= 0.5).mean())

    def summary(self) -> pd.DataFrame:
        h = self.history
        cool = h["顕熱処理 [kW]"].sum() + h["潜熱処理 [kW]"].sum()
        heat = h["加熱 [kW]"].sum()
        return pd.DataFrame([
            {"指標": "年間消費電力量", "値": round(self.annual_energy_kwh, 0), "単位": "kWh/年"},
            {"指標": "年間電気代", "値": round(self.history["料金 [円]"].sum(), 0), "単位": "円/年"},
            {"指標": "冷房処理熱量", "値": round(cool, 0), "単位": "kWh相当"},
            {"指標": "暖房処理熱量", "値": round(heat, 0), "単位": "kWh相当"},
            {"指標": "年間快適時間率(|PMV|≤0.5)", "値": round(self.comfort_fraction * 100, 1), "単位": "%"},
            {"指標": "快適時間", "値": round(self.comfort_fraction * len(h), 0), "単位": "h/年"},
        ])

    def monthly(self) -> pd.DataFrame:
        """月別の電力量・快適時間率・平均室温。"""
        h = self.history.copy()
        h["月"] = np.asarray(self.months)
        rows = []
        for m in range(1, 13):
            g = h[h["月"] == m]
            if len(g) == 0:
                continue
            rows.append({
                "月": m,
                "電力量 [kWh]": round(g["総電力 [kW]"].sum(), 0),
                "快適時間率 [%]": round((g["PMV"].abs() <= 0.5).mean() * 100, 1),
                "平均室温 [°C]": round(g["室温 [°C]"].mean(), 1),
            })
        return pd.DataFrame(rows)


def annual_simulate(scenario: Scenario, strategy, weather_df: pd.DataFrame,
                    strategy_name: str = "") -> AnnualResult:
    """年間 Scenario を1回 simulate し、月別集計つきの AnnualResult を返す。"""
    res = simulate(scenario, strategy, strategy_name)
    months = pd.to_datetime(weather_df["datetime"]).dt.month.to_numpy()
    return AnnualResult(history=res.history, months=months,
                        strategy_name=strategy_name)


def office_year(weather_df: pd.DataFrame | None = None, strategy=None,
                strategy_name: str = "通年快適") -> AnnualResult:
    """標準的なオフィスの通年運転を一発で回す便利関数(デモ・雛形)。

    weather_df 省略時は `weather.synthetic_year()`(合成標準年)。strategy 省略時は
    通年快適(`strat_year_round`: 狭い不感帯で冷暖房し夏は気流も併用)。実務では
    EPW を `weather.load_epw` で読んで渡すこと。
    """
    from .. import weather as _weather
    if weather_df is None:
        weather_df = _weather.synthetic_year()
    if strategy is None:
        strategy = strat_year_round
    q_int, moist = annual_internal_schedule(weather_df)
    scn = build_annual_scenario(weather_df, q_int, moist)
    return annual_simulate(scn, strategy, weather_df, strategy_name)


def synthetic_bems_log(scenario=None, strategy=None) -> pd.DataFrame:
    """デモ用の合成 BEMS ログを生成する(実データが無くても雛形を試せる)。

    既知の内部発熱プロファイルを持つシナリオを実際に運転し、BEMS が測るであろう
    列(外気温・外気湿度・室温・室内湿度・空調顕熱・空調除湿量)を返す。真の
    内部発熱・発生水分・UA・C・t_init・w_init は ``df.attrs["truth"]`` に格納する
    (scenario_from_bems での復元と突き合わせるため)。
    """
    if scenario is None:
        scenario = summer_office_scenario(dt_min=5.0, duration_h=12.0)
        n = int(scenario.duration_h * 60 / scenario.dt_min)
        hours = np.arange(n) * scenario.dt_min / 60.0 + 8.0
        # 在室スケジュール由来の内部発熱(9-18時=6kW, 他=1.5kW)
        scenario.q_internal_sensible_kw = np.where((hours >= 9) & (hours < 18), 6.0, 1.5)
        scenario.moisture_gen_kg_h = np.where((hours >= 9) & (hours < 18), 2.5, 0.5)
        scenario.q_solar_kw = 0.0
    if strategy is None:
        strategy = strat_uniform_26

    scn = scenario
    n = int(scn.duration_h * 60 / scn.dt_min)
    res = simulate(scn, strategy)
    h = res.history
    t_out = _series(scn.t_out, n)
    w_out = _series(scn.w_out_g, n) / 1000.0
    # 外気相対湿度(BEMSが測る形に戻す)
    out_rh = [MoistAirState.from_w(t_out[i], w_out[i]).rh for i in range(n)]

    df = pd.DataFrame({
        "外気温[℃]": np.round(t_out, 1),
        "外気湿度[%]": np.round(out_rh, 1),
        "室温[℃]": h["室温 [°C]"].to_numpy(),
        "室内湿度[%]": h["相対湿度 [%]"].to_numpy(),
        "空調顕熱[kW]": h["顕熱処理 [kW]"].to_numpy(),
        "空調除湿量[kg/h]": h["除湿量 [kg/h]"].to_numpy(),
    })
    df.attrs["truth"] = {
        "q_internal_sensible_kw": np.asarray(_series(scn.q_internal_sensible_kw, n)),
        "moisture_gen_kg_h": np.asarray(_series(scn.moisture_gen_kg_h, n)),
        "ua_kw_k": scn.ua_kw_k, "c_kj_k": scn.c_kj_k,
        "t_init": scn.t_init, "dt_min": scn.dt_min,
        "floor_area": scn.floor_area, "ceiling_height": scn.ceiling_height,
        "ventilation_m3h": scn.ventilation_m3h,
    }
    return df
