"""
opportunity — 製品企画のための機会分析(トレードオフ・機会マップ・意思決定支援)
==================================================================================

zonesim の戦略比較を「次の開発・企画アクション」に変換するモジュールです。
既存の :func:`zonesim.evaluate_strategies` / :func:`zonesim.plot_pareto` が
数値表と散布図を出して解釈を読み手に委ねるのに対し、ここでは

1. **受入基準**(:class:`AcceptanceCriteria`)— 根拠を明記した閾値で合否を判定
2. **クロス評価**(:func:`cross_evaluate`)— 気候・用途セグメント × 制御戦略の直積
3. **機会マップ**(:func:`opportunity_map`)— どの戦略でも基準を満たせない
   「未充足セグメント」=開発機会の炙り出しと、制御ソフトで刈り取れる省エネ余地の分離
4. **示唆の自動生成**(:func:`find_insights` / :func:`summarize_for_planner`)—
   技術者向けの定量根拠(式・閾値)と企画者向けの自然文サマリーを両立

までを自動で行います。インタラクティブ版(スライダー操作)はノートブック用の
:func:`hvactools.interactive.opportunity_explorer` を使ってください。

使い方(最小)
--------------
>>> from hvactools import opportunity as opp
>>> study = opp.tradeoff_study("蒸し暑いオフィス")     # 1セグメント詳細
>>> print(opp.summarize_for_planner(study))            # 企画者向けサマリー
>>> om = opp.opportunity_map()                         # 全セグメント俯瞰
>>> opp.plot_opportunity_map(om)                       # 機会マップ(4象限)

設計メモ(なぜこの形か)
------------------------
- 判定の閾値は「変更されること」を前提に dataclass(受入基準)へ集約し、
  既定値の根拠を docstring に明記した。自社目標がある場合はそれで上書きする。
- 示唆(Insight)はルールベースで生成する。ルールは「指標→閾値→課題→有効な
  機器仕様」の4点セットを必ず持ち、根拠のない断定を出さない。
- スコアの合成重みは判断の出発点にすぎないため、引数で変更可能にし、
  既定値の考え方を docstring に書いた(ブラックボックス化しない)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import zonesim
from .plot_style import COLORS, PLOTLY_LAYOUT
from .results import ResultBase, Verdict

# ---------------------------------------------------------------------------
# 受入基準(合否判定の閾値。根拠は docstring 参照)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcceptanceCriteria:
    """戦略・機器構成の合否を判定する受入基準。

    既定値の根拠
    ------------
    comfort_min_pct : 80.0
        zonesim の「快適時間率」は |PMV| ≤ 0.5(ISO 7730 カテゴリB)を満たす
        時間の割合。ASHRAE 55 が居住域の目標とする「在室者の80%が受容」に
        ならい、その時間率 80% を既定の合格ラインとする。
    humid_max_pct : 10.0
        RH > 60% はカビ・ダニの増殖リスクが上がる領域(ASHRAE 62.1 は結露・
        微生物対策として RH 65% 以下を推奨)。梅雨時の一時的な超過を許容しつつ
        常態化を弾く値として、在室時間の 10% を既定の許容上限とする。
    energy_budget_kwh : None
        省エネ目標がある場合のみ設定(例: 前年比 −10% の kWh)。None は不問。
    peak_kw_max : None
        契約電力・デマンド上限がある場合のみ設定。None は不問。

    自社の設計目標がある場合は、この既定値ではなくそれを渡すこと(この基準は
    あくまで公開規格ベースの出発点)。
    """

    comfort_min_pct: float = 80.0
    humid_max_pct: float = 10.0
    energy_budget_kwh: float | None = None
    peak_kw_max: float | None = None

    @property
    def basis(self) -> str:
        """判定基準の根拠を1文で(:class:`~hvactools.results.Verdict` の basis 用)。"""
        parts = [
            f"快適時間率 ≥ {self.comfort_min_pct:.0f}%(ASHRAE 55 の80%受容)",
            f"RH>60% 時間率 ≤ {self.humid_max_pct:.0f}%(ASHRAE 62.1 の微生物対策)",
        ]
        if self.energy_budget_kwh is not None:
            parts.append(f"電力量 ≤ {self.energy_budget_kwh:.1f} kWh(省エネ目標)")
        if self.peak_kw_max is not None:
            parts.append(f"ピーク電力 ≤ {self.peak_kw_max:.1f} kW(契約デマンド)")
        return " かつ ".join(parts)

    def judge(self, metrics: dict) -> Verdict:
        """指標 dict(:func:`_metrics` の出力)を判定し :class:`Verdict` を返す。

        返り値は :class:`~hvactools.results.Verdict`(合否・ラベル・理由・
        根拠の4点セット)。合否は ``v.ok``、理由は ``v.reasons`` で参照する。
        """
        reasons = []
        if metrics["快適時間率 [%]"] < self.comfort_min_pct:
            reasons.append(
                f"快適時間率 {metrics['快適時間率 [%]']:.0f}% < 目標 {self.comfort_min_pct:.0f}%"
            )
        if metrics["湿度過多率 [%]"] > self.humid_max_pct:
            reasons.append(
                f"湿度過多率 {metrics['湿度過多率 [%]']:.0f}% > 許容 {self.humid_max_pct:.0f}%"
            )
        if self.energy_budget_kwh is not None and metrics["電力量 [kWh]"] > self.energy_budget_kwh:
            reasons.append(
                f"電力量 {metrics['電力量 [kWh]']:.1f} kWh > 予算 {self.energy_budget_kwh:.1f} kWh"
            )
        if self.peak_kw_max is not None and metrics["ピーク電力 [kW]"] > self.peak_kw_max:
            reasons.append(
                f"ピーク電力 {metrics['ピーク電力 [kW]']:.1f} kW > 上限 {self.peak_kw_max:.1f} kW"
            )
        ok = len(reasons) == 0
        return Verdict(ok=ok, label="合格" if ok else "不合格",
                       reasons=tuple(reasons), basis=self.basis)


# ---------------------------------------------------------------------------
# 指標の抽出とトレードオフ比較
# ---------------------------------------------------------------------------


def _metrics(res: "zonesim.SimResult") -> dict:
    """SimResult から意思決定に使う指標を抽出する。

    追加指標の定義
    --------------
    - ピーク電力 [kW]: 総電力の時系列最大値(30分デマンドの近似)。
    - 負荷率 [-]: 平均電力 / ピーク電力。低いほど蓄熱・シフトの経済価値が大きい。
    - 潜熱比率 [-]: 潜熱処理量 / 総冷房量。SHF = 1 − 潜熱比率 に相当し、
      一般的な直膨空調機の設計 SHF ≈ 0.7 を下回る(潜熱比率 > 0.3)現場は
      標準機の設計点の外にある。
    """
    h = res.history
    power = h["総電力 [kW]"]
    peak = float(power.max())
    cool = float(h["総冷房 [kW]"].sum())
    latent = float(h["潜熱処理 [kW]"].sum()) if "潜熱処理 [kW]" in h else 0.0
    return {
        "電力量 [kWh]": round(res.energy_kwh, 2),
        "電気代 [円]": round(res.cost_jpy, 0),
        "平均COP": round(res.mean_cop, 2),
        "快適時間率 [%]": round(res.comfort_fraction * 100, 1),
        "湿度過多率 [%]": round(res.humid_fraction * 100, 1),
        "ピーク電力 [kW]": round(peak, 2),
        "負荷率 [-]": round(float(power.mean()) / peak, 2) if peak > 1e-9 else 1.0,
        "潜熱比率 [-]": round(latent / cool, 3) if cool > 1e-9 else 0.0,
    }


def _pareto_flags(energy: np.ndarray, comfort: np.ndarray) -> np.ndarray:
    """(電力最小・快適最大)の意味でパレート最適な点を True にする。"""
    n = len(energy)
    flags = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j が i を支配: 電力が同等以下かつ快適が同等以上で、どちらかが厳密に良い
            if (
                energy[j] <= energy[i]
                and comfort[j] >= comfort[i]
                and (energy[j] < energy[i] or comfort[j] > comfort[i])
            ):
                flags[i] = False
                break
    return flags


@dataclass
class TradeoffResult(ResultBase):
    """:func:`tradeoff_study` の結果。

    Attributes
    ----------
    scenario_name : str
        セグメント名(表示用)。
    comparison : pandas.DataFrame
        戦略ごとの指標+「パレート最適」「判定」「不合格理由」列。
    results : dict[str, zonesim.SimResult]
        戦略名 → シミュレーション結果(深掘り用)。
    criteria : AcceptanceCriteria
        判定に使った受入基準。
    baseline : str
        省エネ余地の分母にする基準戦略名。
    """

    scenario_name: str
    comparison: pd.DataFrame
    results: dict = field(repr=False)
    criteria: AcceptanceCriteria = field(default_factory=AcceptanceCriteria)
    baseline: str = ""

    @property
    def recommended(self) -> str | None:
        """推奨戦略名 = 合格した中で電力量最小。全滅なら None(未充足)。"""
        ok = self.comparison[self.comparison["判定"] == "合格"]
        if ok.empty:
            return None
        return str(ok.sort_values("電力量 [kWh]").iloc[0]["戦略"])

    @property
    def best_comfort(self) -> str:
        """快適時間率が最大の戦略名(合否を問わない)。"""
        return str(self.comparison.sort_values("快適時間率 [%]", ascending=False).iloc[0]["戦略"])

    @property
    def savings_potential_pct(self) -> float:
        """省エネ余地 [%] = (基準戦略 − 推奨戦略) / 基準戦略。

        推奨が無い(全滅)場合は、快適最大の戦略を代わりに使う。
        制御ソフトの高度化だけで刈り取れる削減量の目安。
        """
        df = self.comparison.set_index("戦略")
        base = float(df.loc[self.baseline, "電力量 [kWh]"])
        pick = self.recommended or self.best_comfort
        best = float(df.loc[pick, "電力量 [kWh]"])
        return round((base - best) / base * 100, 1) if base > 1e-9 else 0.0

    @property
    def verdict(self) -> Verdict:
        """セグメント総合の判定(受入基準に合格する戦略が存在するか)。

        個々の戦略の合否は comparison の「判定」列にある。ここでは
        「このセグメントは既存構成+制御で充足できるか」を1件の Verdict に
        まとめる(不合格なら最良戦略でも残る理由を提示)。
        """
        if self.recommended is not None:
            return Verdict(True, "合格(推奨あり)", basis=self.criteria.basis)
        best = self.comparison.set_index("戦略").loc[self.best_comfort]
        reason_text = str(best["不合格理由"])
        reasons = tuple(f"最良戦略({self.best_comfort})でも {r}"
                        for r in reason_text.split(" / ") if r)
        return Verdict(False, "不合格(全戦略が基準未達)", reasons=reasons,
                       basis=self.criteria.basis)

    def summary(self) -> pd.DataFrame:
        """推奨戦略・省エネ余地・判定を「項目/値/単位」形式で返す。"""
        df = self.comparison
        n_ok = int((df["判定"] == "合格").sum())
        rec = self.recommended
        rows = [
            {"項目": "セグメント", "値": self.scenario_name, "単位": "-"},
            {"項目": "推奨戦略(合格中の電力最小)",
             "値": rec if rec is not None else f"なし(快適最大: {self.best_comfort})",
             "単位": "-"},
            {"項目": "合格戦略数", "値": f"{n_ok} / {len(df)}", "単位": "戦略"},
            {"項目": f"省エネ余地(基準: {self.baseline})",
             "値": self.savings_potential_pct, "単位": "%"},
        ]
        rows += self.verdict_rows()
        return pd.DataFrame(rows)


def _resolve_scenario(scenario) -> tuple[str, "zonesim.Scenario"]:
    """シナリオ指定(名前 / ファクトリ / Scenario)を (名前, Scenario) に解決する。"""
    if isinstance(scenario, str):
        catalog = zonesim.all_scenarios()
        if scenario not in catalog:
            raise ValueError(
                f"未知のシナリオ名です: {scenario!r}(有効: {list(catalog)})"
            )
        return scenario, catalog[scenario]()
    if callable(scenario):
        return getattr(scenario, "__name__", "シナリオ"), scenario()
    return "シナリオ", scenario


def tradeoff_study(
    scenario,
    strategies: dict | None = None,
    criteria: AcceptanceCriteria | None = None,
    baseline: str | None = None,
) -> TradeoffResult:
    """1セグメントを複数戦略で評価し、判定付きのトレードオフ比較を返す。

    Parameters
    ----------
    scenario : str | callable | zonesim.Scenario
        セグメント。文字列なら :func:`zonesim.all_scenarios` のキー。
    strategies : dict, optional
        {戦略名: 戦略関数}。省略時は :func:`zonesim.library`。
    criteria : AcceptanceCriteria, optional
        受入基準。省略時は既定値(根拠は AcceptanceCriteria 参照)。
    baseline : str, optional
        省エネ余地の分母にする戦略名。省略時は strategies の先頭
        (zonesim.library の先頭は「基準:全機一律26℃」)。

    Returns
    -------
    TradeoffResult
    """
    name, scn = _resolve_scenario(scenario)
    strategies = strategies or zonesim.library()
    criteria = criteria or AcceptanceCriteria()
    baseline = baseline or next(iter(strategies))
    if baseline not in strategies:
        raise ValueError(f"baseline {baseline!r} が strategies にありません")

    results = {sname: zonesim.simulate(scn, fn) for sname, fn in strategies.items()}
    rows = []
    for sname, res in results.items():
        m = _metrics(res)
        v = criteria.judge(m)
        # 列名・値は interactive.py / notebook 24 が参照するため現状維持
        # ("判定"="合格"/"不合格" 文字列、"不合格理由"=" / " 連結)
        rows.append(
            {"戦略": sname, **m, "判定": v.label,
             "不合格理由": " / ".join(v.reasons)}
        )
    df = pd.DataFrame(rows)
    df["パレート最適"] = _pareto_flags(
        df["電力量 [kWh]"].to_numpy(float), df["快適時間率 [%]"].to_numpy(float)
    )
    # 合格を上に、同着は電力量の昇順(受入基準を満たすことが先、電力はその次)
    df = (
        df.assign(_ok=(df["判定"] != "合格"))
        .sort_values(["_ok", "電力量 [kWh]"], kind="stable")
        .drop(columns="_ok")
        .reset_index(drop=True)
    )
    return TradeoffResult(name, df, results, criteria, baseline)


# ---------------------------------------------------------------------------
# 示唆(Insight)の自動生成 — 指標→閾値→課題→有効な機器仕様
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Insight:
    """1件の示唆。技術者向けの定量根拠と企画者向けの一文を必ず持つ。

    Attributes
    ----------
    title : str            課題の見出し
    opportunity : str      機会の大きさ(大 / 中 / 小)
    metric : str           判定に使った指標名
    value : float          実測値
    threshold : float      発火閾値
    rationale : str        閾値の根拠(式・規格・慣行)— 技術者向け
    solution : str         有効な機器仕様・ソリューションの方向性
    planner_note : str     企画者向けの一文(専門用語を避ける)
    """

    title: str
    opportunity: str
    metric: str
    value: float
    threshold: float
    rationale: str
    solution: str
    planner_note: str


def find_insights(study: TradeoffResult) -> list[Insight]:
    """トレードオフ比較から示唆をルールベースで生成する。

    5つのルール(いずれも指標・閾値・根拠・打ち手の4点セット):

    R1 未充足セグメント — 全戦略が快適目標未達なら、制御では埋まらない。
    R2 潜熱ボトルネック — 潜熱比率 > 0.30(設計SHF 0.7 相当)または湿度過多率が
       許容超なら、温度制御と独立した調湿(低ADP・デシカント・再熱レス)が必要。
    R3 体感補助の機会 — 快適最大戦略が電力最小戦略より +15pt 以上快適で
       +20% 以上電力を使うなら、気流・放射で「体感」を稼ぐデバイスの出番。
       (ISO 7730: 気流 0.1 m/s 増は体感約 0.3 K の冷却効果に相当)
    R4 デマンド機会 — 負荷率 < 0.5(ピークが平均の2倍超)なら、蓄熱・
       プレクール・デマンドレスポンス対応仕様の経済価値が大きい。
    R5 制御ソフト機会 — 基準戦略比で 15% 以上の省エネ余地があるなら、
       ハード変更なしに制御高度化(ソフト・クラウド)で刈り取れる。
    """
    df = study.comparison.set_index("戦略")
    insights: list[Insight] = []
    c = study.criteria

    best_comfort_row = df.loc[study.best_comfort]
    best_comfort = float(best_comfort_row["快適時間率 [%]"])

    # R1: 未充足セグメント(どの戦略でも目標未達)
    if best_comfort < c.comfort_min_pct:
        insights.append(Insight(
            title="制御だけでは快適目標に届かない(未充足セグメント)",
            opportunity="大",
            metric="最良戦略の快適時間率 [%]",
            value=best_comfort,
            threshold=c.comfort_min_pct,
            rationale=(
                f"全{len(df)}戦略の最大値が {best_comfort:.0f}% で目標 "
                f"{c.comfort_min_pct:.0f}%(ASHRAE 55 の80%受容に対応)未達。"
                "制御変数(設定温度・風量・外気量)の探索範囲内に解が無い。"
            ),
            solution=(
                "機器・建築側の開発テーマ: 能力増強(または適正選定)、放射冷暖房の併用、"
                "除湿の分離(顕熱・潜熱を別機器で処理)、断熱・日射遮蔽の改善。"
            ),
            planner_note=(
                "この市場は今の製品ラインの設定変更では満足させられません。"
                "新しい機器構成の開発余地(=競合も埋めていない空白)です。"
            ),
        ))

    # R2: 潜熱ボトルネック
    pick = study.recommended or study.best_comfort
    latent = float(df.loc[pick, "潜熱比率 [-]"])
    humid = float(df.loc[pick, "湿度過多率 [%]"])
    if latent > 0.30 or humid > c.humid_max_pct:
        insights.append(Insight(
            title="潜熱(除湿)がボトルネック",
            opportunity="大" if humid > c.humid_max_pct else "中",
            metric="潜熱比率 [-]",
            value=latent,
            threshold=0.30,
            rationale=(
                f"潜熱比率 {latent:.2f}(SHF = 1 − 潜熱比率 = {1-latent:.2f})。"
                "一般的な直膨空調機の設計 SHF ≈ 0.7 なので、0.30 超は標準機の"
                f"設計点の外。湿度過多率(RH>60%)も {humid:.0f}%"
                f"(許容 {c.humid_max_pct:.0f}%)。"
            ),
            solution=(
                "温度と独立に湿度を制御できる仕様: 低ADP設計(低い蒸発温度で除湿量を確保)、"
                "デシカント併用、再熱レス調湿(過冷却+顕熱回収)、換気系での除湿(DOAS)。"
            ),
            planner_note=(
                "「温度は下がるのにジメジメする」という不満が残る市場です。"
                "除湿性能を訴求軸にした機種・オプションが刺さります。"
            ),
        ))

    # R3: 体感補助の機会(快適と省エネの乖離が大きい)
    min_e_row = df.sort_values("電力量 [kWh]").iloc[0]
    d_comfort = best_comfort - float(min_e_row["快適時間率 [%]"])
    e_ratio = float(best_comfort_row["電力量 [kWh]"]) / max(float(min_e_row["電力量 [kWh]"]), 1e-9)
    if d_comfort >= 15.0 and e_ratio >= 1.2:
        insights.append(Insight(
            title="快適と省エネの乖離が大きい(体感で稼ぐ余地)",
            opportunity="中",
            metric="快適最大と電力最小の快適差 [pt]",
            value=round(d_comfort, 1),
            threshold=15.0,
            rationale=(
                f"快適最大戦略は電力最小戦略より快適 +{d_comfort:.0f}pt だが電力 "
                f"{(e_ratio-1)*100:.0f}% 増。PMV は空気温度以外に気流・放射でも"
                "改善でき、気流 0.1 m/s 増は体感約 0.3 K の冷却に相当(ISO 7730)。"
                "温度を下げずに体感を改善できれば両立域が広がる。"
            ),
            solution=(
                "気流制御(サーキュレータ連動・気流到達性の高い室内機)、"
                "放射パネル併用、在席検知による局所空調(タスク・アンビエント)。"
            ),
            planner_note=(
                "「涼しさをつくる=温度を下げる」以外の手段(風・放射)を持つ製品が、"
                "電気代と快適の二択を解消できます。"
            ),
        ))

    # R4: デマンド機会(負荷率が低い=ピークが尖っている)
    lf = float(df.loc[pick, "負荷率 [-]"])
    if lf < 0.5:
        insights.append(Insight(
            title="ピークが尖っている(デマンド対策の経済価値が大)",
            opportunity="中",
            metric="負荷率(平均電力/ピーク電力)[-]",
            value=lf,
            threshold=0.5,
            rationale=(
                f"負荷率 {lf:.2f}(ピーク {df.loc[pick, 'ピーク電力 [kW]']:.1f} kW が"
                "平均の2倍超)。日本の高圧契約は30分デマンドの年間最大で基本料金が"
                "決まるため、ピークの平準化は kWh 削減と独立の経済価値を持つ。"
            ),
            solution=(
                "蓄熱(躯体プレクール・水/氷蓄熱)、立ち上げ分散制御、"
                "デマンドレスポンス対応(上限指令で能力を絞る制御と、その間の"
                "体感維持=気流併用)。"
            ),
            planner_note=(
                "電気代の「基本料金」側を下げられる提案です。kWh の省エネと"
                "別枠の訴求ができます。"
            ),
        ))

    # R5: 制御ソフト機会(既存ハードで刈り取れる省エネ)
    sav = study.savings_potential_pct
    if sav >= 15.0:
        insights.append(Insight(
            title="制御の高度化だけで刈り取れる省エネ余地",
            opportunity="中",
            metric="基準戦略比の省エネ余地 [%]",
            value=sav,
            threshold=15.0,
            rationale=(
                f"基準戦略({study.baseline})に対し、受入基準を満たす最良戦略"
                f"({study.recommended or study.best_comfort})で {sav:.0f}% の削減。"
                "ハードウェア変更なし・制御ロジックの差のみで生じる差分。"
            ),
            solution=(
                "制御ソフト・クラウドサービスの機能強化(設定温度緩和+気流の自動併用、"
                "DCV、スケジュール最適化)。既設機のファーム更新・後付けコントローラも候補。"
            ),
            planner_note=(
                "新しいハードを作らなくても、ソフトのアップデートや後付け商材で"
                f"約{sav:.0f}%の省エネを商品化できます(開発費が小さく早い)。"
            ),
        ))

    return insights


def summarize_for_planner(study: TradeoffResult, insights: list[Insight] | None = None) -> str:
    """企画者向けの自然文サマリーを生成する(専門用語を最小限に)。"""
    insights = find_insights(study) if insights is None else insights
    df = study.comparison.set_index("戦略")
    lines = [f"■ セグメント: {study.scenario_name}"]

    rec = study.recommended
    if rec is not None:
        r = df.loc[rec]
        lines.append(
            f"【推奨】{rec} — 快適時間率 {r['快適時間率 [%]']:.0f}% を確保しつつ "
            f"電力 {r['電力量 [kWh]']:.1f} kWh(基準比 −{study.savings_potential_pct:.0f}%)。"
        )
    else:
        b = df.loc[study.best_comfort]
        lines.append(
            f"【推奨なし】どの戦略も基準未達(最良: {study.best_comfort} で "
            f"快適 {b['快適時間率 [%]']:.0f}%)。既存構成の設定変更では解決しません。"
        )

    if insights:
        lines.append("【課題 → 機会】")
        for ins in insights:
            lines.append(f"・({ins.opportunity}) {ins.title}: {ins.planner_note}")
    else:
        lines.append("【課題 → 機会】特筆すべき未充足はありません(充足済みセグメント)。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# クロス評価と機会マップ(セグメント俯瞰)
# ---------------------------------------------------------------------------


def cross_evaluate(
    scenarios: dict | None = None,
    strategies: dict | None = None,
    criteria: AcceptanceCriteria | None = None,
) -> pd.DataFrame:
    """セグメント(シナリオ)× 戦略の直積を評価した縦持ち表を返す。

    Parameters
    ----------
    scenarios : dict, optional
        {セグメント名: Scenario または ファクトリ関数}。
        省略時は :func:`zonesim.all_scenarios`(冷房系10セグメント)。
    strategies : dict, optional
        {戦略名: 戦略関数}。省略時は :func:`zonesim.library`。
    criteria : AcceptanceCriteria, optional

    Returns
    -------
    pandas.DataFrame
        列: セグメント, 戦略, 各指標, 判定。
    """
    scenarios = scenarios or zonesim.all_scenarios()
    strategies = strategies or zonesim.library()
    criteria = criteria or AcceptanceCriteria()

    rows = []
    for seg_name, seg in scenarios.items():
        scn = seg() if callable(seg) else seg
        for strat_name, fn in strategies.items():
            m = _metrics(zonesim.simulate(scn, fn))
            rows.append({"セグメント": seg_name, "戦略": strat_name, **m,
                         "判定": criteria.judge(m).label})
    return pd.DataFrame(rows)


def opportunity_map(
    scenarios: dict | None = None,
    strategies: dict | None = None,
    criteria: AcceptanceCriteria | None = None,
    baseline: str | None = None,
    weights: dict | None = None,
) -> pd.DataFrame:
    """セグメントごとの未充足ニーズを集約した「機会マップ」表を返す。

    2軸のスコア(いずれも大きいほど機会が大きい):

    - **制御機会スコア** = 省エネ余地 [%](基準戦略比)。既存ハードのまま
      制御ソフトで刈り取れる=開発費が小さく速い機会。
    - **製品機会スコア** = w1×快適ギャップ [pt] + w2×湿度超過 [pt]
      + w3×潜熱超過。どの戦略でも埋まらない=新デバイス・新構成の機会。

    既定の重み(weights)は {"comfort": 1.0, "humid": 1.0, "latent": 50.0}。
    快適1ptの未達と湿度1ptの超過を等価に扱い、潜熱比率は 0.30 からの超過
    (無次元・高々0.4程度)を pt スケールへ換算するため 50 を掛ける。
    重みは判断の出発点にすぎない — 自社の事業性評価に合わせて変更すること。

    Returns
    -------
    pandas.DataFrame
        1行=1セグメント。最良戦略・各ギャップ・2軸スコア・示唆の要約列を含む。
    """
    scenarios = scenarios or zonesim.all_scenarios()
    strategies = strategies or zonesim.library()
    criteria = criteria or AcceptanceCriteria()
    w = {"comfort": 1.0, "humid": 1.0, "latent": 50.0, **(weights or {})}

    rows = []
    for seg_name, seg in scenarios.items():
        scn = seg() if callable(seg) else seg
        study = tradeoff_study(scn, strategies, criteria, baseline)
        study.scenario_name = seg_name
        df = study.comparison.set_index("戦略")
        pick = study.recommended or study.best_comfort
        best_comfort = float(df["快適時間率 [%]"].max())
        humid = float(df.loc[pick, "湿度過多率 [%]"])
        latent = float(df.loc[pick, "潜熱比率 [-]"])

        comfort_gap = max(0.0, criteria.comfort_min_pct - best_comfort)
        humid_over = max(0.0, humid - criteria.humid_max_pct)
        latent_over = max(0.0, latent - 0.30)
        product_score = (
            w["comfort"] * comfort_gap + w["humid"] * humid_over + w["latent"] * latent_over
        )
        # 基準戦略が最良の場合は余地なし(負値=悪化はスコア0に切り上げ)
        control_score = max(0.0, study.savings_potential_pct)

        insights = find_insights(study)
        rows.append({
            "セグメント": seg_name,
            "最良戦略": pick,
            "推奨あり": study.recommended is not None,
            "快適時間率(最良)[%]": round(best_comfort, 1),
            "快適ギャップ [pt]": round(comfort_gap, 1),
            "湿度超過 [pt]": round(humid_over, 1),
            "潜熱比率 [-]": round(latent, 3),
            "電力量(最良)[kWh]": float(df.loc[pick, "電力量 [kWh]"]),
            "制御機会スコア": round(control_score, 1),
            "製品機会スコア": round(product_score, 1),
            "主な機会": "、".join(i.title for i in insights) or "(充足済み)",
        })
    om = pd.DataFrame(rows)
    return om.sort_values("製品機会スコア", ascending=False).reset_index(drop=True)


def unmet_needs(om: pd.DataFrame, top: int = 5) -> str:
    """機会マップから企画者向けの「未充足ニーズ」上位リストを自然文で返す。"""
    lines = ["■ 未充足ニーズ(製品機会スコア順)"]
    for _, r in om.head(top).iterrows():
        if r["製品機会スコア"] <= 0 and r["制御機会スコア"] < 15:
            lines.append(f"・{r['セグメント']}: 充足済み(既存製品+制御で対応可能)")
            continue
        need = []
        if r["快適ギャップ [pt]"] > 0:
            need.append(f"快適が最良でも {r['快適時間率(最良)[%]']:.0f}% 止まり")
        if r["湿度超過 [pt]"] > 0:
            need.append("湿度が許容を超過")
        if r["潜熱比率 [-]"] > 0.30:
            need.append(f"潜熱比率 {r['潜熱比率 [-]']:.2f} で標準機の設計点外")
        if r["制御機会スコア"] >= 15:
            need.append(f"制御だけで {r['制御機会スコア']:.0f}% の省エネ余地")
        lines.append(f"・{r['セグメント']}: " + " / ".join(need) + f" → {r['主な機会']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 可視化(plotly。判定・推奨のラベルを図に載せる)
# ---------------------------------------------------------------------------


def plot_tradeoff(study: TradeoffResult) -> go.Figure:
    """判定ラベル付きのトレードオフ散布図(電力 × 快適)。

    - 緑=合格 / 赤=不合格、★=推奨戦略。
    - 破線: 快適目標(受入基準)。点線: パレートフロント。
    """
    df = study.comparison
    fig = go.Figure()

    front = df[df["パレート最適"]].sort_values("電力量 [kWh]")
    fig.add_trace(go.Scatter(
        x=front["電力量 [kWh]"], y=front["快適時間率 [%]"],
        mode="lines", line=dict(color=COLORS["isotherm"], dash="dot"),
        name="パレートフロント", hoverinfo="skip",
    ))
    for ok, color, label in [("合格", "#2da44e", "合格"), ("不合格", "#cf222e", "不合格")]:
        sub = df[df["判定"] == ok]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["電力量 [kWh]"], y=sub["快適時間率 [%]"],
            mode="markers+text", text=sub["戦略"], textposition="top center",
            marker=dict(size=11, color=color), name=label,
            customdata=sub[["湿度過多率 [%]", "ピーク電力 [kW]", "不合格理由"]],
            hovertemplate=("%{text}<br>電力 %{x:.1f} kWh / 快適 %{y:.0f}%"
                           "<br>湿度過多 %{customdata[0]:.0f}% / ピーク %{customdata[1]:.1f} kW"
                           "<br>%{customdata[2]}<extra></extra>"),
        ))
    rec = study.recommended
    if rec is not None:
        r = df.set_index("戦略").loc[rec]
        fig.add_trace(go.Scatter(
            x=[r["電力量 [kWh]"]], y=[r["快適時間率 [%]"]],
            mode="markers", marker=dict(symbol="star", size=20, color="#bf8700"),
            name=f"推奨: {rec}", hoverinfo="skip",
        ))
    fig.add_hline(
        y=study.criteria.comfort_min_pct, line_dash="dash", line_color="#57606a",
        annotation_text=f"快適目標 {study.criteria.comfort_min_pct:.0f}%",
        annotation_position="bottom right",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"省エネ×快適トレードオフ — {study.scenario_name}"
              f"(★=推奨、緑=受入基準に合格)",
        xaxis_title="電力量 [kWh](左ほど省エネ)",
        yaxis_title="快適時間率 [%](上ほど快適)",
    )
    return fig


def plot_cross_matrix(cross: pd.DataFrame, value: str = "快適時間率 [%]") -> go.Figure:
    """セグメント×戦略のヒートマップ。不合格セルは値の後に「✗」を付す。"""
    pivot = cross.pivot(index="戦略", columns="セグメント", values=value)
    verdict = cross.pivot(index="戦略", columns="セグメント", values="判定")
    text = pivot.round(0).astype(int).astype(str) + np.where(verdict == "不合格", " ✗", "")
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns, y=pivot.index,
        text=text.values, texttemplate="%{text}",
        colorscale="RdYlGn", colorbar=dict(title=value),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"クロス評価: {value}(✗=受入基準に不合格)",
        xaxis_title="セグメント(気候・用途)", yaxis_title="制御戦略",
    )
    return fig


def plot_opportunity_map(om: pd.DataFrame) -> go.Figure:
    """機会マップ(4象限)。x=制御機会、y=製品機会、点サイズ=電力量。

    象限の読み方(閾値: 制御 15%、製品 5pt — R5 と受入基準の余裕から):
    - 右下: 制御ソフト強化で刈り取り(開発費小・短期)
    - 左上: 新デバイス・新構成の開発機会(制御では埋まらない)
    - 右上: システム提案(制御+機器の複合)
    - 左下: 充足済み(維持・コスト競争)
    """
    x_th, y_th = 15.0, 5.0
    fig = go.Figure(go.Scatter(
        x=om["制御機会スコア"], y=om["製品機会スコア"],
        mode="markers+text", text=om["セグメント"], textposition="top center",
        marker=dict(
            size=np.sqrt(om["電力量(最良)[kWh]"].clip(lower=1)) * 4 + 8,
            color=np.where(om["推奨あり"], COLORS["cycle"], COLORS["point"]),
        ),
        customdata=om[["主な機会", "最良戦略"]],
        hovertemplate=("%{text}<br>制御機会 %{x:.0f} / 製品機会 %{y:.0f}"
                       "<br>最良戦略: %{customdata[1]}"
                       "<br>%{customdata[0]}<extra></extra>"),
    ))
    fig.add_vline(x=x_th, line_dash="dash", line_color="#8c959f")
    fig.add_hline(y=y_th, line_dash="dash", line_color="#8c959f")
    ymax = max(float(om["製品機会スコア"].max()) * 1.15, y_th * 2)
    xmax = max(float(om["制御機会スコア"].max()) * 1.15, x_th * 2)
    for x, y, label in [
        (xmax * 0.98, y_th * 0.4, "制御ソフト強化で刈り取り →"),
        (x_th * 0.15, ymax * 0.97, "↑ 新デバイス・新構成の開発機会"),
        (xmax * 0.98, ymax * 0.97, "システム提案(制御+機器)"),
        (x_th * 0.15, y_th * 0.4, "充足済み(維持)"),
    ]:
        fig.add_annotation(x=x, y=y, text=label, showarrow=False,
                           font=dict(color="#57606a", size=12))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="機会マップ — 赤点=推奨戦略なし(未充足)、点の大きさ=電力量",
        xaxis_title="制御機会スコア(省エネ余地 [%] — ソフトで取れる)",
        yaxis_title="製品機会スコア(快適・湿度・潜熱の未充足)",
        xaxis_range=[-2, xmax], yaxis_range=[-2, ymax],
        showlegend=False,
    )
    return fig
