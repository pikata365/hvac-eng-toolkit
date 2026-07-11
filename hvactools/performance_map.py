"""
performance_map — 試験・実測データからの性能マップ回帰
========================================================

試験室データやフィールド実測から、能力・COP を運転条件の関数として
回帰(フィッティング)し、等高線マップで可視化するモジュールです。

    y = a0 + a1·x1 + a2·x1² + a3·x2 + a4·x2² + a5·x1·x2   (双二次式)

この「双二次(biquadratic)式」は EnergyPlus・DOE-2 などの機器モデルで
標準的に使われる形式で、x1・x2 には通常
    冷房: 外気乾球温度 × 室内湿球温度
    暖房: 外気湿球温度 × 室内乾球温度
を取ります(何を取るかはデータに合わせて自由)。

用途
----
- 開発時の性能まとめ(試験点から任意条件の性能を内挿)
- カタログ値の検証、エネルギーシミュレーションの入力データ作成
- energy.bin_method の機器モデルを「理論サイクル」から「実測マップ」に
  置き換える(predict() を部分負荷曲線と組み合わせる)

注意
----
- 多項式回帰は **外挿に弱い**。predict() は学習データの範囲外を
  警告つきで返し、plot_map() は試験点の範囲を枠で示す。
- 試験点は各軸 3 水準以上・格子状に取るのが理想(2 水準だと二次項が
  決まらず、rank 警告が出る)。

使い方
------
>>> from hvactools import performance_map as pm
>>> df = pm.synthetic_test_data()          # デモ用(実務では試験CSVを読む)
>>> fit = pm.fit_map(df, x1="外気温度", x2="室内湿球", y="冷房能力")
>>> fit.summary()                          # 係数と適合度
>>> fit.predict(35, 19)                    # 任意条件の予測
>>> pm.plot_map(fit)                       # 等高線マップ + 試験点
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP


def _design_matrix(x1, x2) -> np.ndarray:
    """双二次式の計画行列 [1, x1, x1², x2, x2², x1·x2] を作る。"""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    return np.column_stack([np.ones_like(x1), x1, x1**2, x2, x2**2, x1 * x2])


@dataclass
class MapFit:
    """fit_map() の結果(係数・適合度・データ範囲を保持)。"""

    coef: np.ndarray          # 係数 [a0..a5]
    r2: float                 # 決定係数
    rmse: float               # 二乗平均平方根誤差(y と同じ単位)
    x1_name: str
    x2_name: str
    y_name: str
    x1_range: tuple           # 学習データの範囲(外挿警告に使用)
    x2_range: tuple
    data: pd.DataFrame        # 学習データ(プロット用)

    def predict(self, x1, x2, warn_extrapolation: bool = True):
        """任意条件の予測値を返す(スカラー・配列どちらも可)。

        x1・x2 はスカラー/配列を混在させてもよい(np.broadcast_arrays で
        共通形状にそろえる)。両方スカラーなら float を、いずれかが配列なら
        ブロードキャスト後の形状の配列を返す。
        """
        x1a, x2a = np.asarray(x1, float), np.asarray(x2, float)
        # スカラー2つのときだけスカラーを返す(片方でも配列なら配列)
        both_scalar = x1a.ndim == 0 and x2a.ndim == 0
        x1b, x2b = np.broadcast_arrays(x1a, x2a)
        if warn_extrapolation:
            out = ((x1b < self.x1_range[0]) | (x1b > self.x1_range[1])
                   | (x2b < self.x2_range[0]) | (x2b > self.x2_range[1]))
            if np.any(out):
                print(f"警告: 学習データの範囲外({self.x1_name} "
                      f"{self.x1_range[0]}〜{self.x1_range[1]}, {self.x2_name} "
                      f"{self.x2_range[0]}〜{self.x2_range[1]})の予測を含みます。"
                      "多項式の外挿は信頼できません。")
        y = _design_matrix(x1b.ravel(), x2b.ravel()) @ self.coef
        return float(y[0]) if both_scalar else y.reshape(x1b.shape)

    def summary(self) -> pd.DataFrame:
        """係数と適合度の一覧表。"""
        terms = ["定数", self.x1_name, f"{self.x1_name}²",
                 self.x2_name, f"{self.x2_name}²",
                 f"{self.x1_name}×{self.x2_name}"]
        rows = [(t, f"{c:.6g}") for t, c in zip(terms, self.coef)]
        rows += [("決定係数 R²", f"{self.r2:.4f}"),
                 ("RMSE", f"{self.rmse:.3f}"),
                 ("データ点数", str(len(self.data)))]
        return pd.DataFrame(rows, columns=["項", "値"])


def fit_map(df: pd.DataFrame, x1: str, x2: str, y: str) -> MapFit:
    """試験データに双二次式をフィッティングする。

    Parameters
    ----------
    df : pandas.DataFrame
        試験データ(欠損行は除外される)。
    x1, x2, y : str
        説明変数2つと目的変数の列名。

    Raises
    ------
    ValueError
        データ点が 6 点未満(係数が決まらない)の場合。
    """
    d = df[[x1, x2, y]].dropna()
    if len(d) < 6:
        raise ValueError("双二次式には最低6点(推奨は3×3=9点以上)必要です。")
    A = _design_matrix(d[x1], d[x2])
    coef, _, rank, _ = np.linalg.lstsq(A, d[y].values, rcond=None)
    if rank < 6:
        print("警告: 試験点の配置が偏っており係数が一意に決まりません"
              "(各軸3水準以上の格子状の試験点を推奨)。")
    pred = A @ coef
    resid = d[y].values - pred
    ss_tot = np.sum((d[y].values - d[y].mean()) ** 2)
    r2 = 1.0 - np.sum(resid**2) / ss_tot if ss_tot > 0 else float("nan")
    return MapFit(
        coef=coef, r2=r2, rmse=float(np.sqrt(np.mean(resid**2))),
        x1_name=x1, x2_name=x2, y_name=y,
        x1_range=(float(d[x1].min()), float(d[x1].max())),
        x2_range=(float(d[x2].min()), float(d[x2].max())),
        data=d.reset_index(drop=True),
    )


def plot_map(fit: MapFit, n: int = 60) -> go.Figure:
    """回帰結果の等高線マップと試験点を描く。

    白枠の内側が試験点の範囲(内挿域)。枠の外は外挿なので参考値。
    """
    pad1 = (fit.x1_range[1] - fit.x1_range[0]) * 0.15
    pad2 = (fit.x2_range[1] - fit.x2_range[0]) * 0.15
    x1 = np.linspace(fit.x1_range[0] - pad1, fit.x1_range[1] + pad1, n)
    x2 = np.linspace(fit.x2_range[0] - pad2, fit.x2_range[1] + pad2, n)
    X1, X2 = np.meshgrid(x1, x2)
    Y = fit.predict(X1, X2, warn_extrapolation=False)

    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=x1, y=x2, z=Y, colorscale="Blues",
        colorbar=dict(title=fit.y_name),
        contours=dict(showlabels=True, labelfont=dict(size=10)),
        hovertemplate=(f"{fit.x1_name}: %{{x:.1f}}<br>{fit.x2_name}: %{{y:.1f}}"
                       f"<br>{fit.y_name}: %{{z:.2f}}<extra></extra>"),
    ))
    # 内挿域(試験点の範囲)を枠で示す
    fig.add_shape(type="rect",
                  x0=fit.x1_range[0], x1=fit.x1_range[1],
                  y0=fit.x2_range[0], y1=fit.x2_range[1],
                  line=dict(color="white", width=2, dash="dash"))
    fig.add_trace(go.Scatter(
        x=fit.data[fit.x1_name], y=fit.data[fit.x2_name],
        mode="markers", name="試験点",
        marker=dict(color=COLORS["point"], size=9,
                    line=dict(color="white", width=1)),
        customdata=fit.data[fit.y_name],
        hovertemplate=(f"試験点<br>{fit.x1_name}: %{{x:.1f}}<br>"
                       f"{fit.x2_name}: %{{y:.1f}}<br>"
                       f"{fit.y_name}(実測): %{{customdata:.2f}}<extra></extra>"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"{fit.y_name} の性能マップ(R²={fit.r2:.3f}, RMSE={fit.rmse:.2f})"
               " — 白破線の内側が内挿域"),
        xaxis_title=fit.x1_name, yaxis_title=fit.x2_name,
        legend=LEGEND_TOP,
    )
    return fig


def synthetic_test_data(refrigerant: str = "R410A", noise: float = 0.01,
                        seed: int = 3) -> pd.DataFrame:
    """性能試験を模した合成データを生成する(デモ・練習用)。

    理論サイクル(蒸発温度=室内湿球−11K、凝縮温度=外気+12K)に
    測定ノイズを加えた、外気温度5水準×室内湿球3水準の15点。
    実務では試験室の CSV を pandas で読み込んで使うこと。
    """
    from .cycle import RefrigerationCycle

    rng = np.random.default_rng(seed)
    rows = []
    for t_oa in (25, 30, 35, 40, 43):
        for twb_room in (16, 19, 22):
            cyc = RefrigerationCycle(
                refrigerant,
                t_evap=twb_room - 11.0,      # 蒸発温度 ≈ 室内湿球 − 11K
                t_cond=t_oa + 12.0,          # 凝縮温度 ≈ 外気 + 12K
                eta_isentropic=0.72, capacity_kw=10.0,
            )
            # 定格(外気35/湿球19)を基準に能力比を作り、測定ノイズを加える
            rows.append({
                "外気温度": t_oa,
                "室内湿球": twb_room,
                "冷房能力": round(cyc.refrigeration_effect / 1e3
                                  * (1 + rng.normal(0, noise)), 3),
                "COP": round(cyc.cop_cooling * (1 + rng.normal(0, noise)), 3),
            })
    df = pd.DataFrame(rows)
    # 能力は「定格条件の値=10kW」になるよう正規化(見た目を実機らしく)
    ref_val = df[(df["外気温度"] == 35) & (df["室内湿球"] == 19)]["冷房能力"].iloc[0]
    df["冷房能力"] = (df["冷房能力"] / ref_val * 10.0).round(3)
    return df
