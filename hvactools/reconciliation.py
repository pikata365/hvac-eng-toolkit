"""
reconciliation — 計測の整合性診断(データ・リコンシリエーション)
==================================================================

BEMS の複数の計測点を物理法則(熱収支・質量収支)で突き合わせ、
「どのセンサが怪しいか」を推定するモジュールです。FDD が「設備の異常」を
見つけるのに対し、こちらは「計測そのものの信頼性」をチェックします。
補正後の最尤な値は :mod:`hvactools.uncertainty` の考え方と地続きです。

考え方(1年後の自分へ)
----------------------
熱収支のような拘束条件(例: 熱源が出した熱 = 各系統が受けた熱の和)は、
本来ぴったり閉じるはずが、計測誤差で残差(不整合)が出る。各計測値 y_i を
その不確かさ σ_i の範囲で少しずつ動かし、拘束を満たしつつ

    最小化  Σ ((x_i − y_i)/σ_i)²      s.t. 拘束 A·x = b

を解くと、最尤な補正値 x が得られる(重み付き最小二乗+線形拘束)。
各計測点の補正量 (x_i − y_i) を「その補正量自身の標準偏差」で正規化した
**標準化補正量**が大きい計測点が「怪しい」候補。単一の粗大誤差なら、この
標準化補正量が最大の点を疑うことで粗大誤差を検出する(グロスエラー検出)。
正規化に補正量の標準偏差 sqrt(diag(W⁻¹Aᵀ(AW⁻¹Aᵀ)⁻¹AW⁻¹))(W=diag(1/σ²))
を使うのが要点で、単純に σ_i で割ると検定量が過小になり見逃す。

熱収支の閉じ方チェック(単純版):
    エネルギーバランス残差 = 入力 − 出力 − 損失。相対残差が許容を超えたら
    どこかの計測がおかしい、というスクリーニング。

使い方
------
>>> from hvactools import reconciliation as rec
>>> rec.energy_balance_check(inputs={"熱源":1000}, outputs={"AHU1":420,"AHU2":410})
>>> res = rec.reconcile(measurements, sigmas, constraint_matrix, constraint_rhs)
>>> res.summary()

制約
----
線形拘束・正規誤差を仮定した基本形です。非線形の熱収支(流量×温度差)は
運転点まわりで線形化して使うか、計測値を熱量に変換してから拘束をかけます。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT
from .results import ResultBase, Verdict


def energy_balance_check(inputs: dict, outputs: dict, loss: float = 0.0,
                         tolerance: float = 0.05) -> dict:
    """エネルギー(熱)収支の閉じ方をチェックする。

    残差 = Σ入力 − Σ出力 − 損失。相対残差が tolerance を超えたら警告。

    Parameters
    ----------
    inputs, outputs : dict
        {系統名: 熱量[kW]} の dict。
    loss : float
        既知の損失 [kW]。
    tolerance : float
        許容相対残差 [-](既定 5%)。

    Returns
    -------
    dict : 残差・相対残差・判定。
    """
    total_in = sum(inputs.values())
    total_out = sum(outputs.values())
    residual = total_in - total_out - loss
    rel = residual / total_in if total_in else float("nan")
    ok = abs(rel) <= tolerance
    return {
        "入力合計 [kW]": round(total_in, 2),
        "出力合計 [kW]": round(total_out, 2),
        "残差 [kW]": round(residual, 2),
        "相対残差 [%]": round(rel * 100, 2),
        "判定": "整合(許容内)" if ok else "不整合(計測を点検)",
        "許容 [%]": tolerance * 100,
    }


@dataclass
class ReconcileResult(ResultBase):
    """reconcile() の結果。判定は ``verdict``(Verdict)で表す。"""

    measured: np.ndarray
    reconciled: np.ndarray
    sigmas: np.ndarray
    corr_std: np.ndarray      # 補正量自身の標準偏差(標準化検定量の分母)
    names: list
    suspect_index: int | None

    @property
    def verdict(self) -> Verdict:
        """計測整合性の判定(粗大誤差検出の結果)。"""
        basis = "標準化補正量 > 2(約95%信頼)"
        if self.suspect_index is None:
            return Verdict(True, "整合",
                           reasons=("全計測点の標準化補正量 ≤ 2",), basis=basis)
        i = self.suspect_index
        std = (self.reconciled[i] - self.measured[i]) / self.corr_std[i]
        return Verdict(False, f"粗大誤差の疑い({self.names[i]})",
                       reasons=(f"標準化補正量 {std:.2f}(|値| > 2)",),
                       basis=basis)

    def summary(self) -> pd.DataFrame:
        """計測値・補正値・標準化補正量(怪しさ)の一覧+判定行。"""
        corr = self.reconciled - self.measured
        # 標準化補正量 = 補正量 / 補正量の標準偏差。σ=0(既知量)で分母0の
        # 成分は検定対象外として NaN にする。
        with np.errstate(divide="ignore", invalid="ignore"):
            std_corr = np.where(self.corr_std > 1e-12, corr / self.corr_std,
                                np.nan)
        df = pd.DataFrame({
            "計測点": self.names,
            "計測値": np.round(self.measured, 3),
            "補正値": np.round(self.reconciled, 3),
            "補正量": np.round(corr, 3),
            "標準化補正量(怪しさ)": np.round(std_corr, 2),
        })
        df = df.reindex(df["標準化補正量(怪しさ)"].abs()
                        .sort_values(ascending=False).index).reset_index(drop=True)
        # 判定行を末尾に付ける(verdict_rows の 項目/値 を 計測点/計測値 に写像。
        # この表は計測点ごとのスキーマなので、判定は独立行として追記する)
        verdict_df = pd.DataFrame(
            [{"計測点": row["項目"], "計測値": row["値"]}
             for row in self.verdict_rows()])
        return pd.concat([df, verdict_df], ignore_index=True)


def reconcile(measurements, sigmas, constraint_matrix, constraint_rhs,
              names=None) -> ReconcileResult:
    """線形拘束つき重み付き最小二乗でデータを整合させる。

    最小化 Σ((x−y)/σ)²  s.t. A·x = b の解析解:
        x = y + W⁻¹Aᵀ(A W⁻¹Aᵀ)⁻¹(b − A·y),   W = diag(1/σ²)

    Parameters
    ----------
    measurements : array-like
        計測値 y。
    sigmas : array-like
        各計測の標準不確かさ σ。
    constraint_matrix : 2D array-like
        拘束行列 A(各行が1つの収支式)。
    constraint_rhs : array-like
        拘束の右辺 b。
    names : list, optional
        計測点の名前。

    Returns
    -------
    ReconcileResult
    """
    y = np.asarray(measurements, float)
    sig = np.asarray(sigmas, float)
    A = np.atleast_2d(np.asarray(constraint_matrix, float))
    b = np.atleast_1d(np.asarray(constraint_rhs, float))
    if names is None:
        names = [f"y{i+1}" for i in range(len(y))]

    Winv = np.diag(sig ** 2)             # W⁻¹ = diag(σ²)
    M = A @ Winv @ A.T
    Minv = np.linalg.inv(M)
    correction = Winv @ A.T @ Minv @ (b - A @ y)
    x = y + correction

    # 補正量の共分散 cov(a) = W⁻¹Aᵀ(AW⁻¹Aᵀ)⁻¹AW⁻¹。その対角の平方根が
    # 標準化補正量の正しい分母(σ_i で割るのは誤り)。
    cov_corr = Winv @ A.T @ Minv @ A @ Winv
    corr_std = np.sqrt(np.clip(np.diag(cov_corr), 0.0, None))

    # グロスエラー候補: 標準化補正量が最大の点(有意=|検定量|>2 のときのみ)。
    # σ=0(既知量)は分母0で検定対象外(NaN)なので候補から除外する。
    with np.errstate(divide="ignore", invalid="ignore"):
        std_corr = np.where(corr_std > 1e-12, correction / corr_std, np.nan)
    if np.any(np.isfinite(std_corr)) and np.nanmax(np.abs(std_corr)) > 2:
        suspect = int(np.nanargmax(np.abs(std_corr)))
    else:
        suspect = None
    return ReconcileResult(measured=y, reconciled=x, sigmas=sig,
                           corr_std=corr_std, names=list(names),
                           suspect_index=suspect)


def plot_reconciliation(result: ReconcileResult) -> go.Figure:
    """各計測点の標準化補正量を棒グラフで表示する(±2σ 超が要注意)。"""
    df = result.summary()
    df = df[df["計測点"] != "判定"]   # 図は計測点のみ(判定行は棒にしない)
    colors = [COLORS["point"] if abs(v) > 2 else COLORS["cycle"]
              for v in df["標準化補正量(怪しさ)"]]
    fig = go.Figure(go.Bar(x=df["計測点"], y=df["標準化補正量(怪しさ)"],
                           marker_color=colors))
    for y in (2, -2):
        fig.add_hline(y=y, line_color=COLORS["saturation"], line_dash="dash")
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="計測整合性の診断(標準化補正量。±2σ 超=粗大誤差の疑い)",
        xaxis_title="計測点", yaxis_title="標準化補正量 [σ]",
        showlegend=False)
    return fig
