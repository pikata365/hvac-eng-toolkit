"""
mv — 省エネ効果の計測・検証(M&V):チェンジポイント回帰
==========================================================

改善(省エネ施策)の前後で電力量データを比較し、**削減効果を統計的に
検証**するモジュールです。IPMVP / ASHRAE Guideline 14 で標準的な
「ベースラインモデル比較法(Option C 相当)」の考え方を実装しています。

チェンジポイント回帰とは
--------------------------
月別・日別の電力量は外気温度に対して「く」の字型の関係になります
(暖房も冷房も外気がマイルドなら減る)。これを区分線形で表すのが
チェンジポイントモデル:

    2P  : E = β0 + β1·T                        (単純線形)
    3PC : E = β0 + βc·max(T − Tc, 0)           (冷房のみ: 基底+冷房勾配)
    3PH : E = β0 + βh·max(Th − T, 0)           (暖房のみ)
    5P  : E = β0 + βh·max(Th − T, 0) + βc·max(T − Tc, 0)(冷暖房)

    β0: ベース消費(空調によらない分)、Th/Tc: チェンジポイント温度

検証の流れ
----------
1. **改善前**のデータで fit_baseline() → ベースラインモデル
   (適合度の目安: 月次データで CV(RMSE) ≤ 15%・|NMBE| ≤ 5%〔G14〕)
2. **改善後**のデータに verify_savings() → 「もし改善しなかったら」の
   予測と実績の差 = 削減実績(不確かさの目安つき)

制約
----
- 気温だけで説明するモデルなので、稼働状況の変化(増床・稼働時間変更・
  生産量変動)があると削減量に混ざる。その場合は説明変数の追加や
  期間の選び方で対処が必要(本モジュールは気温1変数のみ)。
- 不確かさ幅は残差の独立性を仮定した簡易推定(docstring 参照)。

使い方
------
>>> from hvactools import mv
>>> df = mv.synthetic_billing()                 # デモ(実務は検針/BEMSデータ)
>>> pre, post = df[df["期間"]=="改善前"], df[df["期間"]=="改善後"]
>>> model = mv.fit_baseline(pre, temp_col="平均気温", energy_col="電力量")
>>> model.summary()
>>> result = mv.verify_savings(model, post, "平均気温", "電力量")
>>> mv.plot_baseline(model, post_df=post)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import Verdict


# ---------------------------------------------------------------------------
# モデル定義とフィッティング
# ---------------------------------------------------------------------------
def _design(model: str, t: np.ndarray, th: float | None, tc: float | None):
    """各モデルの計画行列(チェンジポイントを固定すれば線形回帰になる)。"""
    cols = [np.ones_like(t)]
    if model in ("3PH", "5P"):
        cols.append(np.maximum(th - t, 0.0))
    if model in ("3PC", "5P"):
        cols.append(np.maximum(t - tc, 0.0))
    if model == "2P":
        cols.append(t)
    return np.column_stack(cols)


@dataclass
class BaselineModel:
    """fit_baseline() の結果(ベースラインモデル)。"""

    model_type: str            # "2P" / "3PC" / "3PH" / "5P"
    beta: np.ndarray           # 回帰係数(β0, [βh], [βc] / 2Pは β0, β1)
    th: float | None           # 暖房チェンジポイント [°C](ないモデルは None)
    tc: float | None           # 冷房チェンジポイント [°C]
    r2: float
    cvrmse: float              # CV(RMSE) [%](平均値に対するRMSEの割合)
    nmbe: float                # 正規化平均バイアス誤差 [%]
    rmse: float
    n: int
    data: pd.DataFrame = field(repr=False)
    temp_col: str = ""
    energy_col: str = ""

    def predict(self, t):
        """外気温度からベースライン電力量を予測する。"""
        t = np.asarray(t, float)
        return _design(self.model_type, t, self.th, self.tc) @ self.beta

    def summary(self) -> pd.DataFrame:
        rows = [("モデル", self.model_type, ""),
                ("ベース消費 β0", round(float(self.beta[0]), 1), "同データ単位"),
                ("決定係数 R²", round(self.r2, 3), "-"),
                ("CV(RMSE)", round(self.cvrmse, 1), "%(月次の目安 ≤15%)"),
                ("NMBE", round(self.nmbe, 2), "%(目安 |NMBE|≤5%)"),
                ("データ点数", self.n, "点")]
        if self.th is not None:
            rows.insert(2, ("暖房チェンジポイント Th", round(self.th, 1), "°C"))
        if self.tc is not None:
            rows.insert(2, ("冷房チェンジポイント Tc", round(self.tc, 1), "°C"))
        return pd.DataFrame(rows, columns=["項目", "値", "備考"])


def fit_baseline(df: pd.DataFrame, temp_col: str, energy_col: str,
                 model: str = "auto") -> BaselineModel:
    """改善前データにチェンジポイントモデルをフィッティングする。

    チェンジポイントは温度範囲(10〜90パーセンタイル)の 0.5K 格子で
    グリッドサーチし、各候補で線形最小二乗 → RMSE 最小を採用する。

    Parameters
    ----------
    df : pandas.DataFrame
        改善前(ベースライン期間)のデータ。月別検針でも日別でもよい。
    temp_col, energy_col : str
        平均外気温度 [°C]・電力量の列名。
    model : {"auto", "2P", "3PC", "3PH", "5P"}
        "auto" は 4 モデルを試し、自由度調整済み R² が最良のものを選ぶ。
    """
    d = df[[temp_col, energy_col]].dropna()
    t, y = d[temp_col].values.astype(float), d[energy_col].values.astype(float)
    n = len(d)
    if n < 6:
        raise ValueError("ベースラインには最低6点(推奨12点以上)必要です。")
    grid = np.arange(np.percentile(t, 10), np.percentile(t, 90) + 0.25, 0.5)

    def fit_one(mtype):
        best = None
        cps = [(None, None)]
        if mtype == "3PH":
            cps = [(cp, None) for cp in grid]
        elif mtype == "3PC":
            cps = [(None, cp) for cp in grid]
        elif mtype == "5P":
            cps = [(th, tc) for th in grid for tc in grid if th < tc]
        for th, tc in cps:
            A = _design(mtype, t, th, tc)
            beta, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ beta
            rmse = float(np.sqrt(np.mean(resid**2)))
            if best is None or rmse < best[0]:
                best = (rmse, beta, th, tc)
        if best is None:
            # 5P で th<tc を満たすチェンジポイント格子の組が構成できない
            # (気温レンジが狭い)場合。このモデルはスキップする。
            return None
        rmse, beta, th, tc = best
        k = len(beta) + (th is not None) + (tc is not None)  # 実効パラメータ数
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - _design(mtype, t, th, tc) @ beta) ** 2) / ss_tot
        adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - k - 1, 1)
        return dict(mtype=mtype, beta=beta, th=th, tc=tc, rmse=rmse,
                    r2=r2, adj_r2=adj_r2)

    candidates = ["2P", "3PC", "3PH", "5P"] if model == "auto" else [model]
    results = [r for r in (fit_one(m) for m in candidates) if r is not None]
    if not results:
        raise ValueError(
            "どのチェンジポイントモデルも構成できませんでした"
            "(気温レンジが狭すぎてチェンジポイント格子が作れない可能性)。"
            "気温の分布が広い期間のデータを使うか、model を明示指定してください。")
    best = max(results, key=lambda r: r["adj_r2"])

    pred = _design(best["mtype"], t, best["th"], best["tc"]) @ best["beta"]
    return BaselineModel(
        model_type=best["mtype"], beta=best["beta"],
        th=best["th"], tc=best["tc"],
        r2=best["r2"], rmse=best["rmse"],
        cvrmse=best["rmse"] / y.mean() * 100,
        nmbe=float(np.sum(y - pred) / (n * y.mean()) * 100),
        n=n, data=d.reset_index(drop=True),
        temp_col=temp_col, energy_col=energy_col,
    )


# ---------------------------------------------------------------------------
# 削減効果の検証
# ---------------------------------------------------------------------------
def verify_savings(model: BaselineModel, post_df: pd.DataFrame,
                   temp_col: str | None = None,
                   energy_col: str | None = None) -> dict:
    """改善後データとベースライン予測を比較し、削減実績を算定する。

    削減量 = Σ[ベースライン予測(改善後の気温) − 改善後実績]

    不確かさ幅(95%)は ±1.96 × RMSE × √m(m: 改善後の点数)の簡易推定
    (残差の独立性を仮定。自己相関があると過小評価になるため、
    削減量が幅と同程度のときは「有意な削減とは言えない」と判断する)。

    判定は ``"判定"`` キーの :class:`~hvactools.results.Verdict` で返す
    (合否は ``res["判定"].ok``、根拠は ``res["判定"].basis``)。
    """
    temp_col = temp_col or model.temp_col
    energy_col = energy_col or model.energy_col
    d = post_df[[temp_col, energy_col]].dropna()
    pred = model.predict(d[temp_col].values)
    actual = d[energy_col].values.astype(float)
    savings = float(np.sum(pred - actual))
    baseline_total = float(np.sum(pred))
    m = len(d)
    unc = 1.96 * model.rmse * np.sqrt(m)
    significant = bool(savings > unc)
    verdict = Verdict(
        ok=significant,
        label="有意な削減" if significant else "有意な削減とは言えない",
        reasons=() if significant else (
            f"削減量 {savings:.0f} ≤ 不確かさ ±{unc:.0f}(95%)",
        ),
        basis="削減量 > 拡張不確かさ ±1.96·RMSE·√m(独立残差仮定)",
    )
    return {
        "ベースライン予測合計": round(baseline_total, 0),
        "改善後実績合計": round(float(np.sum(actual)), 0),
        "削減量": round(savings, 0),
        "削減率 [%]": round(savings / baseline_total * 100, 1),
        "不確かさ(±95%)": round(unc, 0),
        "判定": verdict,
        "点数": m,
    }


# ---------------------------------------------------------------------------
# デモデータと可視化
# ---------------------------------------------------------------------------
def synthetic_billing(seed: int = 11) -> pd.DataFrame:
    """月別検針を模した合成データ(改善前24ヶ月+改善後12ヶ月)。

    真のモデルは 5P(ベース40 MWh、暖房CP 14°C、冷房CP 22°C)で、
    改善後は冷房勾配が 40% 減る(高効率熱源への更新を模擬)。
    実務では検針データ・BEMS集計値を DataFrame で渡すこと。
    """
    rng = np.random.default_rng(seed)
    tokyo_monthly = [5.2, 5.7, 8.7, 13.9, 18.2, 21.4,
                     25.0, 26.4, 22.8, 17.5, 12.1, 7.6]
    rows = []
    for year in range(3):
        post = year == 2
        for month, t_base in enumerate(tokyo_monthly, start=1):
            t = t_base + rng.normal(0, 0.8)
            cool_slope = 3.0 * (0.6 if post else 1.0)    # 改善で冷房勾配40%減
            e = (40.0 + 2.0 * max(14.0 - t, 0) + cool_slope * max(t - 22.0, 0)
                 + rng.normal(0, 1.0))
            rows.append({"年月": f"{2023 + year}-{month:02d}",
                         "平均気温": round(t, 1), "電力量": round(e, 1),
                         "期間": "改善後" if post else "改善前"})
    return pd.DataFrame(rows)


def plot_baseline(model: BaselineModel, post_df: pd.DataFrame | None = None):
    """ベースラインの散布図+回帰線(改善後データがあれば重ねる)。"""
    import plotly.graph_objects as go

    fig = go.Figure()
    d = model.data
    fig.add_trace(go.Scatter(
        x=d[model.temp_col], y=d[model.energy_col], mode="markers",
        name="改善前(ベースライン)",
        marker=dict(color=COLORS["cycle"], size=9),
        hovertemplate="%{x:.1f}°C: %{y:.1f}<extra>改善前</extra>"))
    ts = np.linspace(d[model.temp_col].min() - 1, d[model.temp_col].max() + 1, 100)
    fig.add_trace(go.Scatter(
        x=ts, y=model.predict(ts), mode="lines",
        name=f"ベースラインモデル({model.model_type})",
        line=dict(color=COLORS["cycle"], width=2),
        hovertemplate="%{x:.1f}°C: %{y:.1f}<extra>モデル</extra>"))
    if post_df is not None:
        fig.add_trace(go.Scatter(
            x=post_df[model.temp_col], y=post_df[model.energy_col],
            mode="markers", name="改善後(実績)",
            marker=dict(color=COLORS["point"], size=9, symbol="diamond"),
            hovertemplate="%{x:.1f}°C: %{y:.1f}<extra>改善後</extra>"))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=(f"チェンジポイント回帰({model.model_type})  "
               f"R²={model.r2:.3f}, CV(RMSE)={model.cvrmse:.1f}%"
               " — モデル線より下に来た分が削減"),
        xaxis_title="平均外気温度 [°C]",
        yaxis_title="電力量(データと同じ単位)",
        legend=LEGEND_TOP,
    )
    return fig
