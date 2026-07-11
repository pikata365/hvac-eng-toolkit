"""
demand — 電力デマンド(最大需要電力)分析
===========================================

30分デマンドデータから、契約電力の最適化余地とデマンド超過リスクを
分析するモジュールです。蓄熱ピークシフト(:mod:`hvactools.thermal_storage`)
の効果検証や、デマンド監視の目標値設定に使います。

デマンドの基礎(1年後の自分へ)
--------------------------------
- 契約電力(高圧)は、原則その月を含む過去1年間の「30分デマンド値」の
  最大値で決まる(実量制)。一度大きな山を作ると1年間その契約電力を払う。
- 30分デマンド値 = 各30分間の平均電力 [kW]。瞬時のピークではなく30分平均。
- 基本料金 = 契約電力 [kW] × 基本料金単価 [円/kW]。デマンドを下げるほど安い。

デマンド監視:
    30分の途中でも「このペースだと30分平均が目標を超える」を予測できる。
    経過時間 e 分での積算電力量 W [kWh] から、30分終了時の予測デマンドは
        予測 = W / (e/60)      (現在の平均電力 [kW]。現在のペースが続く前提)
    (W は kWh・e は分なので、時間 [h] に直すには e/60 で割る)
    これが目標を超えそうなら警報を出し、負荷を抑制する(デマンドコントロール)。

使い方
------
>>> from hvactools import demand
>>> res = demand.analyze(power_30min_series)      # 最大デマンド・負荷率・削減余地
>>> demand.contract_optimization(res, unit_charge=1700)
>>> demand.predict_demand(elapsed_min=20, energy_kwh=180)

制約
----
実量制(高圧)の一般的な考え方に基づく概算です。料金メニュー・力率割引・
季節時間帯別契約などの詳細は電力会社の約款によります。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT
from .results import ResultBase, Verdict
from .validation import require_positive


@dataclass
class DemandResult(ResultBase):
    """analyze() の結果。

    デマンドの集計は統計量の叙述であり合否ではないため verdict は持たない
    (目標に対する判定は :func:`demand_alarm` が Verdict で返す)。
    """

    peak_kw: float
    mean_kw: float
    load_factor: float        # 負荷率 = 平均/最大
    percentile_95_kw: float
    series: np.ndarray
    interval_min: float

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"項目": "最大デマンド", "値": round(self.peak_kw, 1), "単位": "kW"},
            {"項目": "平均電力", "値": round(self.mean_kw, 1), "単位": "kW"},
            {"項目": "95パーセンタイル", "値": round(self.percentile_95_kw, 1), "単位": "kW"},
            {"項目": "負荷率(平均/最大)", "値": round(self.load_factor, 3), "単位": "-"},
            {"項目": "ピーク超過幅(最大−95%)", "値": round(self.peak_kw - self.percentile_95_kw, 1), "単位": "kW"},
        ])


def analyze(power_series, interval_min: float = 30.0) -> DemandResult:
    """デマンド時系列から最大・平均・負荷率・分位を集計する。

    Parameters
    ----------
    power_series : array-like
        30分デマンド値 [kW] の時系列。
    interval_min : float
        データの時間間隔 [分](通常30)。

    Returns
    -------
    DemandResult
    """
    p = np.asarray(power_series, float)
    p = p[~np.isnan(p)]
    if len(p) == 0:
        raise ValueError("有効なデータがありません。")
    peak = float(np.max(p))
    mean = float(np.mean(p))
    return DemandResult(
        peak_kw=peak, mean_kw=mean, load_factor=mean / peak if peak else 0.0,
        percentile_95_kw=float(np.percentile(p, 95)), series=p,
        interval_min=interval_min)


def contract_optimization(result: DemandResult, unit_charge: float = 1700.0,
                          target_kw: float | None = None,
                          exceed_months: int = 1) -> dict:
    """契約電力の最適化余地を試算する。

    Parameters
    ----------
    unit_charge : float
        基本料金単価 [円/kW/月]。
    target_kw : float, optional
        目標契約電力 [kW]。省略時は 95 パーセンタイルを目標候補にする
        (=数回の突出ピークを抑制できれば下げられる水準)。
    exceed_months : int
        年間で超過を許容/発生する月数(参考表示用)。

    Returns
    -------
    dict : 現状・目標契約電力と年間削減額。
    """
    current = result.peak_kw
    target = target_kw if target_kw is not None else result.percentile_95_kw
    reduction_kw = max(0.0, current - target)
    annual_saving = reduction_kw * unit_charge * 12
    return {
        "現状の契約電力(最大デマンド)[kW]": round(current, 1),
        "目標契約電力 [kW]": round(target, 1),
        "削減幅 [kW]": round(reduction_kw, 1),
        "年間基本料金削減 [円]": round(annual_saving, 0),
        "コメント": ("突出ピークの抑制(蓄熱・デマンド制御)で "
                    f"{reduction_kw:.0f}kW 下げられれば年 {annual_saving/1e4:.0f}万円"),
    }


def predict_demand(elapsed_min: float, energy_kwh: float,
                   demand_interval_min: float = 30.0) -> float:
    """デマンド時限の途中経過から、終了時の予測デマンド [kW] を返す。

    現在の平均電力(=これまでのペース)がそのまま時限末まで続くと仮定すると、
    30分平均電力(=デマンド)は現在の平均電力に等しい:

        予測デマンド = 積算電力量 [kWh] / (経過時間 [min] / 60)
    """
    require_positive(elapsed_min, "経過時間 elapsed_min", "分")
    return energy_kwh / (elapsed_min / 60.0)


def demand_alarm(elapsed_min: float, energy_kwh: float, target_kw: float,
                 demand_interval_min: float = 30.0,
                 warning_ratio: float = 0.9) -> dict:
    """デマンド監視: 現在のペースでの予測デマンドと警報判定。

    "判定" はデマンド制御の段階操作(抑制準備→即時抑制)に対応する
    3段階表現のまま維持し、機械判読用の合否は "verdict"
    (:class:`~hvactools.results.Verdict`。正常のみ ok=True)で併記する。
    """
    require_positive(elapsed_min, "経過時間 elapsed_min", "分")
    require_positive(target_kw, "目標 target_kw", "kW")
    predicted = energy_kwh / (elapsed_min / 60.0)   # 経過分の平均電力 [kW]
    # 現ペースがそのまま時限末まで続く前提では、時限終了時の予測平均は
    # 現在の平均電力に等しい(以前の projected 計算は展開すると predicted と
    # 恒等的に等しく冗長だったため整理)。
    projected = predicted
    ratio = projected / target_kw
    if ratio >= 1.0:
        level = "超過見込み(即時抑制)"
    elif ratio >= warning_ratio:
        level = "警告(抑制準備)"
    else:
        level = "正常"
    verdict = Verdict(
        ok=(level == "正常"), label=level,
        reasons=(f"予測デマンド {projected:.1f} kW / 目標 {target_kw} kW"
                 f"(対目標比 {ratio:.2f})",),
        basis=("実量制契約の30分デマンド管理(電気供給約款)。"
               f"警告レベルは目標比 {warning_ratio} の運用慣行"))
    return {
        "経過 [min]": elapsed_min,
        "現在の平均電力 [kW]": round(predicted, 1),
        "予測デマンド [kW]": round(projected, 1),
        "目標 [kW]": target_kw,
        "対目標比": round(ratio, 3),
        "判定": level,
        "verdict": verdict,
    }


def synthetic_demand(seed: int = 7, days: int = 7) -> pd.DataFrame:
    """デモ用の30分デマンドデータ(平日昼ピーク+数回の突出)を生成する。"""
    rng = np.random.default_rng(seed)
    n = days * 48
    rows = []
    for i in range(n):
        hour = (i % 48) / 2.0
        day = i // 48
        weekday = day % 7 < 5
        # 昼にピークを持つベース
        base = 120 + (80 * np.exp(-((hour - 14) ** 2) / 18) if weekday else 20)
        val = base + rng.normal(0, 5)
        rows.append({"index": i, "hour": hour, "day": day, "power_kw": max(30, val)})
    df = pd.DataFrame(rows)
    # 数回の突出ピーク(契約電力を押し上げる山)
    spikes = rng.choice(df.index[df["hour"].between(13, 15)], size=3, replace=False)
    df.loc[spikes, "power_kw"] += 60
    return df


def plot_demand(power_series, target_kw: float | None = None,
                interval_min: float = 30.0) -> go.Figure:
    """デマンドの時系列と契約電力・目標線を描く。"""
    p = np.asarray(power_series, float)
    x = np.arange(len(p)) * interval_min / 60.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=p, mode="lines", name="デマンド",
                             line=dict(color=COLORS["cycle"], width=1.5)))
    fig.add_hline(y=float(np.max(p)), line_color=COLORS["point"], line_dash="dash",
                  annotation_text=f"最大 {np.max(p):.0f} kW",
                  annotation_font_color=COLORS["point"])
    if target_kw is not None:
        fig.add_hline(y=target_kw, line_color=COLORS["series"][2], line_dash="dot",
                      annotation_text=f"目標 {target_kw:.0f} kW",
                      annotation_font_color=COLORS["series"][2])
    fig.update_layout(
        **PLOTLY_LAYOUT, title="電力デマンドの推移",
        xaxis_title="経過時間 [h]", yaxis_title="30分デマンド [kW]",
        showlegend=False)
    return fig
