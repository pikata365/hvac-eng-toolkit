"""
heat_exchanger — ε-NTU法による熱交換器の性能計算
==================================================

熱交換器の UA(熱通過率×伝熱面積)と流体条件から交換熱量・出口温度を
求める(またはその逆算をする)モジュールです。コイル・水熱交換器の
仕様検討、「列数を増やす/風量を落とすと能力はどうなるか」の試算に使います。

ε-NTU法の要点(1年後の自分へ)
--------------------------------
    C = m·cp                        : 熱容量流量 [kW/K](流体ごと)
    Cmin, Cmax, Cr = Cmin/Cmax      : 小さい方が能力を律速する
    NTU = UA / Cmin                 : 伝熱面積の無次元量(大きさの指標)
    ε = Q / Qmax                    : 温度効率(0〜1)
    Qmax = Cmin·(Th_in − Tc_in)     : 理論最大交換熱量

ε は流れ方式(向流/並流/直交流)と NTU・Cr だけで決まる。
凝縮・蒸発のように片側が相変化する場合は Cr = 0 として扱える
(温度一定 = 熱容量流量無限大とみなす)。

対応する流れ方式
----------------
    "counter"  : 向流(最も効率が良い。プレート熱交・多列コイルの近似)
    "parallel" : 並流
    "cross"    : 直交流・両流体非混合(フィンコイルの標準近似式)

制約
----
- UA は一定とみなす(風量・水量を大きく変えると実際は UA も変わる。
  変化則の目安: 空気側支配のコイルで UA ∝ 風量^0.5〜0.8)
- 顕熱のみ(湿りコイルの潜熱は扱わない。全熱は moist_air.coil_load で)

使い方
------
>>> from hvactools import heat_exchanger as hx
>>> # 温水コイル: UA=2 kW/K, 風量5000 m³/h, 温水 60 L/min
>>> res = hx.solve_hx(ua_kw_k=2.0,
...                   c_hot_kw_k=hx.capacity_rate_water(60),
...                   c_cold_kw_k=hx.capacity_rate_air(5000),
...                   t_hot_in=50, t_cold_in=20, flow="cross")
>>> res.summary()
>>> hx.plot_temperature_profile(res)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

from .constants import AIR_DENSITY, CP_DRY_AIR, WATER_CP as _WATER_CP
from .results import ResultBase
from .validation import require_in, require_nonnegative, require_range

#: 空気の体積比熱の慣用値 [kJ/(m³·K)](密度 × 比熱)
_AIR_VOL_CP = AIR_DENSITY * CP_DRY_AIR


def capacity_rate_air(airflow_m3h: float) -> float:
    """空気の熱容量流量 C = m·cp [kW/K] を風量 [m³/h] から求める。"""
    return airflow_m3h / 3600.0 * _AIR_VOL_CP


def capacity_rate_water(flow_l_min: float) -> float:
    """水の熱容量流量 C = m·cp [kW/K] を水量 [L/min] から求める。"""
    return flow_l_min / 60.0 * _WATER_CP


def effectiveness(ntu: float, cr: float, flow: str = "counter") -> float:
    """温度効率 ε を NTU と熱容量流量比 Cr から計算する。

    Parameters
    ----------
    ntu : float
        NTU = UA/Cmin [-]
    cr : float
        Cr = Cmin/Cmax [-](0〜1。相変化側がある場合は 0)
    flow : {"counter", "parallel", "cross"}
        流れ方式。"cross" は両流体非混合の近似式。
    """
    require_nonnegative(ntu, "NTU")
    require_range(cr, "Cr", 0, 1)
    require_in(flow, "flow", ("counter", "parallel", "cross"))
    if cr < 1e-9:  # 片側相変化(温度一定)はどの方式でも同じ
        return 1.0 - np.exp(-ntu)
    if flow == "counter":
        if abs(cr - 1.0) < 1e-9:
            return ntu / (1.0 + ntu)
        e = np.exp(-ntu * (1.0 - cr))
        return (1.0 - e) / (1.0 - cr * e)
    if flow == "parallel":
        return (1.0 - np.exp(-ntu * (1.0 + cr))) / (1.0 + cr)
    # flow == "cross": 両流体非混合(Incropera の近似式)
    n022 = ntu ** 0.22
    return 1.0 - np.exp(n022 / cr * (np.exp(-cr * ntu ** 0.78) - 1.0))


@dataclass
class HXResult(ResultBase):
    """solve_hx() の計算結果。

    熱交換器の性能計算は物理量の算出であり、要求熱量への適否は用途側で
    決まる(合否が自然に定義できない)ため verdict は持たない。
    """

    q_kw: float          # 交換熱量 [kW]
    eps: float           # 温度効率 ε [-]
    ntu: float           # NTU [-]
    cr: float            # 熱容量流量比 [-]
    ua_kw_k: float       # UA [kW/K]
    flow: str            # 流れ方式
    c_hot: float         # 高温側熱容量流量 [kW/K]
    c_cold: float        # 低温側熱容量流量 [kW/K]
    t_hot_in: float
    t_hot_out: float
    t_cold_in: float
    t_cold_out: float

    def summary(self) -> pd.DataFrame:
        """主要結果の一覧表。"""
        rows = [
            ("交換熱量", round(self.q_kw, 2), "kW"),
            ("温度効率 ε", round(self.eps, 3), "-"),
            ("NTU", round(self.ntu, 3), "-"),
            ("Cr(Cmin/Cmax)", round(self.cr, 3), "-"),
            ("UA", round(self.ua_kw_k, 3), "kW/K"),
            ("高温側", f"{self.t_hot_in:.1f} → {self.t_hot_out:.1f}", "°C"),
            ("低温側", f"{self.t_cold_in:.1f} → {self.t_cold_out:.1f}", "°C"),
        ]
        return pd.DataFrame(rows, columns=["項目", "値", "単位"])


def solve_hx(ua_kw_k: float, c_hot_kw_k: float, c_cold_kw_k: float,
             t_hot_in: float, t_cold_in: float, flow: str = "counter") -> HXResult:
    """UA と入口条件から交換熱量・出口温度を求める(順問題)。

    Parameters
    ----------
    ua_kw_k : float
        UA [kW/K]。片側相変化の場合は相変化側の C を大きな値
        (例 1e9)にすれば Cr≈0 として扱われる。
    c_hot_kw_k, c_cold_kw_k : float
        高温側・低温側の熱容量流量 [kW/K]
        (capacity_rate_air / capacity_rate_water で作れる)。
    t_hot_in, t_cold_in : float
        高温側・低温側の入口温度 [°C]。
    flow : str
        流れ方式(effectiveness と同じ)。
    """
    if t_hot_in <= t_cold_in:
        raise ValueError("高温側入口は低温側入口より高くしてください。")
    cmin, cmax = min(c_hot_kw_k, c_cold_kw_k), max(c_hot_kw_k, c_cold_kw_k)
    cr = cmin / cmax
    ntu = ua_kw_k / cmin
    eps = effectiveness(ntu, cr, flow)
    q = eps * cmin * (t_hot_in - t_cold_in)
    return HXResult(
        q_kw=q, eps=eps, ntu=ntu, cr=cr, ua_kw_k=ua_kw_k, flow=flow,
        c_hot=c_hot_kw_k, c_cold=c_cold_kw_k,
        t_hot_in=t_hot_in, t_hot_out=t_hot_in - q / c_hot_kw_k,
        t_cold_in=t_cold_in, t_cold_out=t_cold_in + q / c_cold_kw_k,
    )


def _eps_max_limit(cr: float, flow: str) -> float:
    """流れ方式ごとの温度効率 ε の上限(NTU→∞ の極限)。

    向流・直交流(非混合)は NTU→∞ で ε→1 に漸近するが、並流は
    ε→1/(1+Cr) で頭打ちになる(Cr=1 なら 0.5)。この上限を超える
    目標は UA をいくら大きくしても達成できない。
    """
    if flow == "parallel":
        return 1.0 / (1.0 + cr)
    return 1.0  # counter / cross は NTU→∞ で ε→1


def required_ua(q_kw: float, c_hot_kw_k: float, c_cold_kw_k: float,
                t_hot_in: float, t_cold_in: float, flow: str = "counter") -> HXResult:
    """目標熱量から必要な UA を求める(逆問題。二分法)。

    Raises
    ------
    ValueError
        目標熱量が、その流れ方式・Cr で到達可能な最大熱量(ε上限×Qmax)
        以上で達成不能な場合。並流や Cr>0 の直交流では ε<1 で頭打ちに
        なるため、理論最大 Qmax=Cmin·ΔT より手前で達成不能になる。
    """
    cmin = min(c_hot_kw_k, c_cold_kw_k)
    cmax = max(c_hot_kw_k, c_cold_kw_k)
    cr = cmin / cmax
    q_max = cmin * (t_hot_in - t_cold_in)
    eps_target = q_kw / q_max if q_max > 0 else float("inf")
    eps_limit = _eps_max_limit(cr, flow)
    if eps_target >= eps_limit:
        raise ValueError(
            f"目標熱量 {q_kw} kW(ε={eps_target:.2f})は流れ方式 '{flow}'・"
            f"Cr={cr:.2f} の ε上限 {eps_limit:.2f}"
            f"(到達可能な最大 {eps_limit * q_max:.1f} kW)以上で達成不能です。"
            "流量を増やす・入口温度差を広げる・向流化するなどを検討してください。"
        )
    lo, hi = 1e-6, 1e4
    for _ in range(100):  # 二分法(εはNTUに対して単調増加)
        mid = 0.5 * (lo + hi)
        res = solve_hx(mid, c_hot_kw_k, c_cold_kw_k, t_hot_in, t_cold_in, flow)
        if res.q_kw < q_kw:
            lo = mid
        else:
            hi = mid
    res = solve_hx(hi, c_hot_kw_k, c_cold_kw_k, t_hot_in, t_cold_in, flow)
    # 上限 UA でも目標に届かない(数値的な未達)場合も安全側に弾く
    if res.q_kw < q_kw - 1e-6:
        raise ValueError(
            f"目標熱量 {q_kw} kW は UA上限({hi:.0f} kW/K)でも {res.q_kw:.1f} kW "
            "どまりで達成不能です。流量・入口温度差・流れ方式を見直してください。"
        )
    return res


# ---------------------------------------------------------------------------
# 可視化
# ---------------------------------------------------------------------------
def plot_effectiveness_curves(flow: str = "counter",
                              cr_list=(0.0, 0.25, 0.5, 0.75, 1.0)) -> go.Figure:
    """ε-NTU 曲線群を描く(設計の勘所: NTU>3 では頭打ち)。"""
    ntu = np.linspace(0.01, 6, 120)
    fig = go.Figure()
    for i, cr in enumerate(cr_list):
        eps = [effectiveness(n, cr, flow) for n in ntu]
        fig.add_trace(go.Scatter(
            x=ntu, y=eps, mode="lines", name=f"Cr={cr}",
            line=dict(color=COLORS["series"][i % len(COLORS["series"])], width=2),
            hovertemplate=f"Cr={cr}<br>NTU=%{{x:.2f}}<br>ε=%{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"ε-NTU曲線({flow})— NTUを増やしても ε は頭打ちになる",
        xaxis_title="NTU = UA/Cmin [-]", yaxis_title="温度効率 ε [-]",
        yaxis=dict(range=[0, 1.02]),
        legend=LEGEND_TOP,
    )
    return fig


def plot_temperature_profile(result: HXResult, n: int = 100) -> go.Figure:
    """熱交換器内の温度プロファイルを描く(向流・並流のみ)。

    数値積分(区間分割)で局所温度を求める。直交流は一次元の
    プロファイルが定義できないため対象外(入口出口のみの表示を推奨)。
    """
    if result.flow == "cross":
        raise ValueError("直交流のプロファイルは描けません(counter/parallelのみ)。")
    ua_step = result.ua_kw_k / n
    th, tc = [result.t_hot_in], []
    if result.flow == "parallel":
        tc.append(result.t_cold_in)
        for _ in range(n):  # 同方向に進みながら熱交換
            dq = ua_step * (th[-1] - tc[-1])
            th.append(th[-1] - dq / result.c_hot)
            tc.append(tc[-1] + dq / result.c_cold)
    else:  # counter: 高温側入口の端では低温側は「出口」温度になっている
        tc.append(result.t_cold_out)
        for _ in range(n):
            dq = ua_step * (th[-1] - tc[-1])
            th.append(th[-1] - dq / result.c_hot)
            tc.append(tc[-1] - dq / result.c_cold)  # 低温側は逆方向に流れる
    x = np.linspace(0, 1, n + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=th, mode="lines", name="高温側",
                             line=dict(color=COLORS["point"], width=2.5),
                             hovertemplate="位置 %{x:.2f}<br>%{y:.1f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=tc, mode="lines", name="低温側",
                             line=dict(color=COLORS["cycle"], width=2.5),
                             hovertemplate="位置 %{x:.2f}<br>%{y:.1f} °C<extra></extra>"))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"温度プロファイル({result.flow})  Q={result.q_kw:.1f} kW, "
               f"ε={result.eps:.2f}"),
        xaxis_title="無次元位置(高温側入口 → 出口)",
        yaxis_title="温度 [°C]",
        legend=LEGEND_TOP,
    )
    return fig
