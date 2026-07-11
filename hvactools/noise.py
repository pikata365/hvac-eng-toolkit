"""
noise — 騒音の基本計算とNC曲線評価
====================================

複数音源のdB合成・距離減衰・NC(Noise Criteria)曲線による室内騒音
評価を行うモジュールです。室外機の近隣騒音検討や、室内騒音の
「どの帯域がネックか」の把握に使います。

基本式(1年後の自分へ)
------------------------
    dB合成      : L = 10·log10(Σ 10^(Li/10))
    点音源の距離減衰(自由空間):
        Lp = Lw − 20·log10(r) − 11 + 10·log10(Q)
        Q: 指向係数(自由空間1, 壁際2, 二面隅4, 三面隅8)
        ※ 距離2倍で −6 dB
    NC評価: オクターブバンド(63〜8000 Hz)の実測値を NC 曲線と比較し、
        すべての帯域で下回る最小の曲線が NC 値(タンジェント法)。

制約
----
- 自由空間伝搬のみ(反射・回折・障壁・空気吸収は含まない)。
  室内の残響音場、遮音・吸音設計は音響専門計算へ。
- NC曲線の数表は Beranek の標準値(63Hz〜8kHz の 8 バンド)。

使い方
------
>>> from hvactools import noise
>>> noise.db_sum([60, 60])                    # → 63.0 dB(同レベル2台で+3dB)
>>> noise.distance_attenuation(lw=80, r=10)   # 音響パワー80dBの10m点の音圧
>>> levels = {63: 55, 125: 50, 250: 45, 500: 40,
...           1000: 38, 2000: 35, 4000: 30, 8000: 25}
>>> noise.nc_rating(levels)                   # NC値
>>> noise.plot_nc(levels)                     # NC曲線に重ねる
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import Verdict

#: オクターブバンド中心周波数 [Hz]
OCTAVE_BANDS = (63, 125, 250, 500, 1000, 2000, 4000, 8000)

#: NC曲線の数表(Beranek)。{NC値: 各バンドの音圧レベル [dB]}
NC_CURVES = {
    15: (47, 36, 29, 22, 17, 14, 12, 11),
    20: (51, 40, 33, 26, 22, 19, 17, 16),
    25: (54, 44, 37, 31, 27, 24, 22, 21),
    30: (57, 48, 41, 35, 31, 29, 28, 27),
    35: (60, 52, 45, 40, 36, 34, 33, 32),
    40: (64, 56, 50, 45, 41, 39, 38, 37),
    45: (67, 60, 54, 49, 46, 44, 43, 42),
    50: (71, 64, 58, 54, 51, 49, 48, 47),
    55: (74, 67, 62, 58, 56, 54, 53, 52),
    60: (77, 71, 67, 63, 61, 59, 58, 57),
    65: (80, 75, 71, 68, 66, 64, 63, 62),
}

#: 用途別のNC推奨値の目安(設計目標の参考)
NC_GUIDELINE = {
    "放送スタジオ": "NC-15〜20", "コンサートホール": "NC-15〜20",
    "ホテル客室・住宅寝室": "NC-25〜30", "会議室・役員室": "NC-25〜30",
    "一般事務室": "NC-35〜40", "ロビー・廊下": "NC-40〜45",
    "工場(軽作業)": "NC-50〜55",
}


def db_sum(levels) -> float:
    """複数音源のエネルギー合成レベル [dB]。同レベル2台で +3 dB。"""
    arr = np.asarray(levels, float)
    return float(10.0 * np.log10(np.sum(10.0 ** (arr / 10.0))))


def db_subtract(total: float, background: float) -> float:
    """暗騒音補正: 合成値から暗騒音を引いた対象音源のレベル [dB]。

    差が 3 dB 未満のときは補正の信頼性が低い(測定し直しを推奨)。
    """
    if total <= background:
        raise ValueError("合成値が暗騒音以下です。測定値を確認してください。")
    if total - background < 3:
        print("警告: 合成値と暗騒音の差が3dB未満のため、補正結果の信頼性が低いです。")
    return float(10.0 * np.log10(10.0 ** (total / 10.0) - 10.0 ** (background / 10.0)))


def distance_attenuation(lw: float, r: float, q: int = 2) -> float:
    """点音源の距離減衰(自由空間・半自由空間)。

    Parameters
    ----------
    lw : float
        音響パワーレベル Lw [dB]。
    r : float
        距離 [m]。
    q : int
        指向係数(1: 自由空間, 2: 地面/壁際【既定・室外機の標準】,
        4: 二面隅, 8: 三面隅)。

    Returns
    -------
    float
        距離 r での音圧レベル Lp [dB]。距離2倍ごとに −6 dB。
    """
    if r <= 0:
        raise ValueError("距離は正の値を指定してください。")
    return lw - 20.0 * np.log10(r) - 11.0 + 10.0 * np.log10(q)


def nc_rating(octave_levels: dict) -> int:
    """オクターブバンド実測値の NC 値を求める(タンジェント法)。

    Parameters
    ----------
    octave_levels : dict
        {中心周波数 [Hz]: 音圧レベル [dB]}。63〜8000 Hz のうち
        測定できた帯域だけでもよい。

    Returns
    -------
    int
        すべての帯域で NC 曲線を下回る最小の NC 値(5刻み)。
        NC-65 も超える場合は 70 を返す(範囲外の意)。
    """
    for nc in sorted(NC_CURVES):
        curve = dict(zip(OCTAVE_BANDS, NC_CURVES[nc]))
        if all(lv <= curve[f] for f, lv in octave_levels.items() if f in curve):
            return nc
    return 70


def judge_nc(octave_levels: dict, target_nc: int) -> Verdict:
    """実測オクターブバンド値を設計目標 NC 値に対して合否判定する(判定層)。

    Parameters
    ----------
    octave_levels : dict
        {中心周波数 [Hz]: 音圧レベル [dB]}(:func:`nc_rating` と同じ)。
    target_nc : int
        設計目標の NC 値(:data:`NC_CURVES` のキー。用途別目安は
        :data:`NC_GUIDELINE`)。

    Returns
    -------
    Verdict
        合否と、支配バンド(目標曲線に対し最も厳しい帯域)・超過/余裕 dB。
    """
    if target_nc not in NC_CURVES:
        raise ValueError(f"target_nc は {sorted(NC_CURVES)} のいずれかを指定してください。")
    curve = dict(zip(OCTAVE_BANDS, NC_CURVES[target_nc]))
    excess = {f: lv - curve[f] for f, lv in octave_levels.items() if f in curve}
    if not excess:
        raise ValueError("octave_levels に 63〜8000 Hz の帯域が含まれていません。")
    actual = nc_rating(octave_levels)
    dom_f = max(excess, key=excess.get)   # 支配バンド(超過 or 余裕最小)
    basis = "NC曲線(Beranek)への接線判定(全バンドで目標曲線以下なら合格)"
    if actual <= target_nc:
        return Verdict(
            True, f"合格(NC-{actual} ≤ 目標 NC-{target_nc})",
            reasons=(f"支配バンド {dom_f} Hz(目標曲線まで余裕 "
                     f"{-excess[dom_f]:.0f} dB)",),
            basis=basis)
    return Verdict(
        False, f"不合格(NC-{actual} > 目標 NC-{target_nc})",
        reasons=(f"支配バンド {dom_f} Hz で目標曲線を {excess[dom_f]:.0f} dB 超過",),
        basis=basis)


def plot_nc(octave_levels: dict, target_nc: int | None = None) -> go.Figure:
    """実測オクターブバンド値を NC 曲線ファミリに重ねて描く。

    Parameters
    ----------
    octave_levels : dict
        {中心周波数: dB}。
    target_nc : int, optional
        設計目標の NC 値。指定するとその曲線を強調表示する。
    """
    fig = go.Figure()
    for nc, vals in NC_CURVES.items():
        is_target = nc == target_nc
        fig.add_trace(go.Scatter(
            x=list(range(len(OCTAVE_BANDS))), y=vals, mode="lines+text",
            text=[f"NC-{nc}"] + [""] * (len(vals) - 1),
            textposition="middle left", textfont=dict(size=9),
            line=dict(color=COLORS["point"] if is_target else COLORS["isotherm"],
                      width=2 if is_target else 1),
            showlegend=False, hoverinfo="skip",
        ))
    freqs = [f for f in OCTAVE_BANDS if f in octave_levels]
    idx = [OCTAVE_BANDS.index(f) for f in freqs]
    lv = [octave_levels[f] for f in freqs]
    rating = nc_rating(octave_levels)
    fig.add_trace(go.Scatter(
        x=idx, y=lv, mode="lines+markers", name="実測値",
        line=dict(color=COLORS["cycle"], width=2.5), marker=dict(size=9),
        hovertemplate="%{customdata} Hz: %{y:.0f} dB<extra></extra>",
        customdata=freqs,
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"NC曲線評価: NC-{rating}"
              + (f"(目標 NC-{target_nc})" if target_nc else ""),
        xaxis=dict(title="オクターブバンド中心周波数 [Hz]",
                   tickvals=list(range(len(OCTAVE_BANDS))),
                   ticktext=[str(f) for f in OCTAVE_BANDS]),
        yaxis_title="音圧レベル [dB]",
        legend=LEGEND_TOP,
    )
    return fig


def guideline_table() -> pd.DataFrame:
    """用途別の NC 推奨値の目安を表で返す。"""
    return pd.DataFrame(
        [(k, v) for k, v in NC_GUIDELINE.items()], columns=["室用途", "推奨NC値"]
    )
