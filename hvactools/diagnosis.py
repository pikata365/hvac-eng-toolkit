"""
diagnosis — 実測値からの冷凍サイクル診断
==========================================

現場で測定できる値(サービスポートの圧力、配管温度)から実運転サイクルを
逆算し、p-h線図への描画と、ルールベースの健全性診断を行うモジュールです。

「理論(設計)サイクルを描く」cycle.py の逆問題にあたります。

必要な測定値
------------
    吸入圧力   p_suction   [MPaG]  低圧サービスポート(ゲージ圧)
    吸入温度   t_suction   [°C]    圧縮機吸入管の表面温度
    吐出圧力   p_discharge [MPaG]  高圧サービスポート(ゲージ圧)
    吐出温度   t_discharge [°C]    圧縮機吐出管の表面温度
    液管温度   t_liquid    [°C]    凝縮器出口〜膨張弁入口の液管表面温度(任意)
    ※ 温度は配管表面の実測で代用可(断熱すれば冷媒温度に十分近い)

任意の補助情報(あると診断項目が増える)
----------------------------------------
    外気温度(空冷凝縮器の場合)     → 凝縮器アプローチ温度差の評価
    熱源水/冷水・室内温度            → 蒸発器アプローチ温度差の評価
    設計サイクル(RefrigerationCycle)→ COP・断熱効率の劣化率の評価

診断ロジックの考え方(1年後の自分へ)
--------------------------------------
測定値から 過熱度・過冷却度・断熱効率 を逆算し、経験的なしきい値と
比較して「所見(どの値が異常か)」「考えられる原因」「推奨アクション」を
列挙する。しきい値は DEFAULT_THRESHOLDS にまとめてあり、機種に合わせて
引数で上書きできる。**診断はあくまで仮説の提示**であり、複数の所見を
突き合わせて原因を絞り込む使い方を想定(例: 過熱度過大 + 過冷却度過小
+ 低圧低下 がそろえば冷媒不足の確度が高い)。

使い方
------
>>> from hvactools.diagnosis import CycleDiagnosis
>>> diag = CycleDiagnosis(
...     refrigerant="R410A",
...     p_suction=0.75, t_suction=12.0,      # 低圧 0.75 MPaG, 吸入 12°C
...     p_discharge=2.65, t_discharge=85.0,  # 高圧 2.65 MPaG, 吐出 85°C
...     t_liquid=42.0,                        # 液管 42°C
...     t_ambient=35.0,                       # 外気 35°C(空冷)
... )
>>> diag.summary()      # 逆算した運転状態の一覧
>>> diag.findings()     # 所見・原因仮説・推奨アクションの表
>>> diag.plot_ph()      # p-h線図(設計サイクルを渡せば重ね描き)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from CoolProp.CoolProp import PropsSI

from .cycle import RefrigerationCycle, _T0
from .props import gauge_to_abs_mpa, t_sat
from .results import ResultBase, Verdict
from .validation import require_in

#: 診断しきい値のデフォルト。機種・用途に応じて CycleDiagnosis(thresholds=...) で上書き可。
DEFAULT_THRESHOLDS = {
    "superheat_high": 10.0,     # [K] これ以上の過熱度は「過大」
    "superheat_low": 2.0,       # [K] これ未満は「液バックリスク」
    "subcool_high": 10.0,       # [K] これ以上の過冷却度は「過大」
    "subcool_low": 2.0,         # [K] これ未満は「不足(フラッシュガス懸念)」
    "discharge_temp_high": 105.0,   # [°C] 吐出温度の警告値(冷凍機油の劣化目安)
    "eta_low": 0.60,            # [-] 断熱効率がこれ未満なら「圧縮機効率低下」
    "approach_cond_high": 15.0,  # [K] 凝縮温度 − 外気温度 がこれ以上なら凝縮器異常
    "approach_evap_high": 12.0,  # [K] 熱源温度 − 蒸発温度 がこれ以上なら蒸発器異常
    "pressure_ratio_high": 8.0,  # [-] 圧力比の警告値
}


@dataclass
class CycleDiagnosis(ResultBase):
    """実測値から冷凍サイクルを逆算し、健全性を診断する。

    Parameters
    ----------
    refrigerant : str
        冷媒名(CoolProp 名)。
    p_suction, p_discharge : float
        吸入・吐出圧力。単位は ``pressure_unit`` に従う(既定はゲージ圧 MPaG)。
    t_suction, t_discharge : float
        吸入・吐出温度 [°C]。
    t_liquid : float, optional
        液管温度 [°C]。省略時は過冷却度 0(飽和液)とみなす。
    t_ambient : float, optional
        凝縮器の熱源温度 [°C](空冷: 外気乾球、水冷: 冷却水入口)。
        指定すると凝縮器アプローチ温度差を診断する。
    t_source : float, optional
        蒸発器の熱源温度 [°C](直膨: 室内温度、チラー: 冷水出口)。
        指定すると蒸発器アプローチ温度差を診断する。
    design : RefrigerationCycle, optional
        設計(基準)サイクル。指定すると COP・断熱効率の劣化率を診断する。
    capacity_kw : float, default 10.0
        冷凍能力の推定値 [kW](動力の絶対値表示に使用。不明ならそのまま)。
    pressure_unit : {"MPaG", "MPaA"}, default "MPaG"
        入力圧力の単位。現場ゲージはふつう MPaG(ゲージ圧)。
    thresholds : dict, optional
        DEFAULT_THRESHOLDS を部分的に上書きする辞書。
    """

    refrigerant: str
    p_suction: float
    t_suction: float
    p_discharge: float
    t_discharge: float
    t_liquid: float | None = None
    t_ambient: float | None = None
    t_source: float | None = None
    design: RefrigerationCycle | None = None
    capacity_kw: float = 10.0
    pressure_unit: str = "MPaG"
    thresholds: dict = field(default_factory=dict)

    # 逆算結果(__post_init__ で設定)
    superheat: float = field(init=False)
    subcool: float = field(init=False)
    eta_isentropic: float = field(init=False)
    cycle: RefrigerationCycle = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ref = self.refrigerant
        th = {**DEFAULT_THRESHOLDS, **self.thresholds}
        self._th = th

        # --- 圧力を絶対圧 [Pa] に変換 ---
        require_in(self.pressure_unit, "pressure_unit", ("MPaG", "MPaA"))
        if self.pressure_unit == "MPaG":
            p_suc = gauge_to_abs_mpa(self.p_suction) * 1e6
            p_dis = gauge_to_abs_mpa(self.p_discharge) * 1e6
        else:  # "MPaA"
            p_suc = self.p_suction * 1e6
            p_dis = self.p_discharge * 1e6
        if p_suc >= p_dis:
            raise ValueError("吸入圧力が吐出圧力以上です。入力値を確認してください。")

        # --- 飽和温度(圧力からの換算)と 過熱度・過冷却度 の逆算 ---
        t_dew_e = t_sat(p_suc, ref, line="dew")      # 蒸発側露点 [°C]
        t_bub_c = t_sat(p_dis, ref, line="bubble")   # 凝縮側沸点 [°C]
        self.t_evap_sat = t_dew_e
        self.t_cond_sat = t_bub_c
        self.superheat = self.t_suction - t_dew_e
        self.subcool = (t_bub_c - self.t_liquid) if self.t_liquid is not None else 0.0

        if self.superheat < 0:
            raise ValueError(
                f"吸入温度({self.t_suction}°C)が吸入圧力の飽和温度({t_dew_e:.1f}°C)"
                "より低く、過熱度が負です。圧力・温度の測定値や冷媒種別を確認してください。"
            )

        # --- 断熱効率の逆算 ---
        # h1: 吸入状態、h2s: 等エントロピー圧縮、h2: 実測吐出状態
        if self.superheat > 0.3:
            h1 = PropsSI("H", "P", p_suc, "T", self.t_suction + _T0, ref)
            s1 = PropsSI("S", "P", p_suc, "T", self.t_suction + _T0, ref)
        else:  # ほぼ飽和(P,T 指定だと二相域で解けないため Q=1 で扱う)
            h1 = PropsSI("H", "P", p_suc, "Q", 1, ref)
            s1 = PropsSI("S", "P", p_suc, "Q", 1, ref)
        h2s = PropsSI("H", "P", p_dis, "S", s1, ref)
        h2 = PropsSI("H", "P", p_dis, "T", self.t_discharge + _T0, ref)
        if h2 <= h1:
            raise ValueError(
                "吐出温度から求めたエンタルピーが吸入以下です。"
                "吐出温度の測定値(表面温度の放熱による低下など)を確認してください。"
            )
        self.eta_isentropic = min((h2s - h1) / (h2 - h1), 1.0)

        # --- 逆算パラメータで RefrigerationCycle を構築(計算・描画を再利用) ---
        self.cycle = RefrigerationCycle(
            ref, t_evap=t_dew_e, t_cond=t_bub_c,
            superheat=max(self.superheat, 0.0), subcool=max(self.subcool, 0.0),
            eta_isentropic=self.eta_isentropic, capacity_kw=self.capacity_kw,
        )

    # ------------------------------------------------------------------
    # 出力
    # ------------------------------------------------------------------
    @property
    def verdict(self) -> Verdict:
        """総合判定(所見ゼロ → 正常範囲、所見あり → 異常の疑い)。

        個々の所見(注意/警告)は :meth:`findings` にある。ここでは
        「この測定値のサイクルは健全か」を1件の :class:`Verdict` にまとめる。
        診断はあくまで仮説の提示(モジュール docstring 参照)。
        """
        th = self._th
        basis = (
            f"経験的しきい値(過熱度 {th['superheat_low']:g}〜{th['superheat_high']:g} K・"
            f"過冷却度 {th['subcool_low']:g}〜{th['subcool_high']:g} K・"
            f"吐出温度 ≤ {th['discharge_temp_high']:g}°C・断熱効率 ≥ {th['eta_low']:g}・"
            f"圧力比 ≤ {th['pressure_ratio_high']:g} 等。DEFAULT_THRESHOLDS 参照)"
        )
        f = self.findings()
        bad = f[f["判定"] != "良好"]
        if bad.empty:
            return Verdict(True, "正常範囲", basis=basis)
        return Verdict(False, "異常の疑い", reasons=tuple(bad["所見"]), basis=basis)

    def summary(self) -> pd.DataFrame:
        """逆算した運転状態と性能値の一覧表を返す(末尾に総合判定の行)。"""
        c = self.cycle
        rows = [
            ("冷媒", self.refrigerant, ""),
            ("蒸発温度(低圧の飽和温度換算)", round(self.t_evap_sat, 1), "°C"),
            ("凝縮温度(高圧の飽和温度換算)", round(self.t_cond_sat, 1), "°C"),
            ("過熱度(実測)", round(self.superheat, 1), "K"),
            ("過冷却度(実測)", round(self.subcool, 1) if self.t_liquid is not None else "未測定", "K"),
            ("断熱効率(逆算)", round(self.eta_isentropic, 3), "-"),
            ("冷房COP(推定)", round(c.cop_cooling, 2), "-"),
            ("圧力比", round(c.pressure_ratio, 2), "-"),
            ("吐出温度(実測)", round(self.t_discharge, 1), "°C"),
        ]
        if self.t_ambient is not None:
            rows.append(("凝縮器アプローチ(凝縮温度−熱源)",
                         round(self.t_cond_sat - self.t_ambient, 1), "K"))
        if self.t_source is not None:
            rows.append(("蒸発器アプローチ(熱源−蒸発温度)",
                         round(self.t_source - self.t_evap_sat, 1), "K"))
        if self.design is not None:
            rows.append(("COP劣化率(対設計)",
                         round((1 - c.cop_cooling / self.design.cop_cooling) * 100, 1), "%"))
        df = pd.DataFrame(rows, columns=["項目", "値", "単位"])
        # 総合判定(verdict)を末尾に1行追加(項目/値/単位 スキーマのまま)
        return pd.concat([df, pd.DataFrame(self.verdict_rows())], ignore_index=True)

    def findings(self) -> pd.DataFrame:
        """ルールベース診断の所見一覧を返す。

        Returns
        -------
        pandas.DataFrame
            列: 判定(注意/警告)、所見、考えられる原因、推奨アクション。
            異常がなければ「良好」の1行のみ。
        """
        th = self._th
        f: list[tuple[str, str, str, str]] = []  # (判定, 所見, 原因, アクション)

        # --- 過熱度 ---
        if self.superheat > th["superheat_high"]:
            f.append((
                "警告",
                f"過熱度が過大({self.superheat:.1f} K > {th['superheat_high']} K)",
                "冷媒不足 / 膨張弁の絞りすぎ・詰まり / 蒸発器への液供給不足",
                "サイトグラスの気泡・過冷却度と合わせて確認。冷媒量点検、膨張弁開度・感温筒の点検",
            ))
        elif self.superheat < th["superheat_low"]:
            f.append((
                "警告",
                f"過熱度が過小({self.superheat:.1f} K < {th['superheat_low']} K)",
                "膨張弁の開きすぎ / 感温筒の外れ・断熱不良 / 蒸発器負荷の急減",
                "液バック(液圧縮)による圧縮機損傷リスク。膨張弁と感温筒の点検を優先",
            ))

        # --- 過冷却度(液管温度がある場合のみ) ---
        if self.t_liquid is not None:
            if self.subcool > th["subcool_high"]:
                f.append((
                    "注意",
                    f"過冷却度が過大({self.subcool:.1f} K > {th['subcool_high']} K)",
                    "冷媒過充填 / 不凝縮ガス(空気)混入 / 凝縮器内の液貯まり",
                    "高圧の異常上昇と合わせて確認。冷媒量・真空引き履歴の確認",
                ))
            elif self.subcool < th["subcool_low"]:
                f.append((
                    "注意",
                    f"過冷却度が過小({self.subcool:.1f} K < {th['subcool_low']} K)",
                    "冷媒不足気味 / 凝縮器能力不足(液化しきれていない)",
                    "液管でのフラッシュガス発生により膨張弁能力が低下する。冷媒量点検",
                ))

        # --- 断熱効率 ---
        eta_ref = self.design.eta_isentropic if self.design is not None else th["eta_low"]
        if self.eta_isentropic < min(th["eta_low"], eta_ref - 0.10):
            f.append((
                "警告",
                f"断熱効率が低い(逆算値 {self.eta_isentropic:.2f})",
                "圧縮機の弁漏れ・摩耗 / 内部バイパス / 極端な低負荷運転",
                "電流値・振動・音と合わせて圧縮機の健全性を確認。部分負荷なら定格付近で再測定",
            ))

        # --- 吐出温度 ---
        if self.t_discharge > th["discharge_temp_high"]:
            f.append((
                "警告",
                f"吐出温度が高い({self.t_discharge:.0f}°C > {th['discharge_temp_high']:.0f}°C)",
                "過熱度過大 / 圧力比過大 / 圧縮機効率低下 の複合要因",
                "冷凍機油の劣化・炭化リスク。上記所見の原因除去を優先",
            ))

        # --- 圧力比 ---
        if self.cycle.pressure_ratio > th["pressure_ratio_high"]:
            f.append((
                "注意",
                f"圧力比が大きい({self.cycle.pressure_ratio:.1f} > {th['pressure_ratio_high']})",
                "凝縮温度過高と蒸発温度過低の複合(単段の適用限界に近い)",
                "運転条件の見直し。恒常的なら二段圧縮・カスケードの検討",
            ))

        # --- アプローチ温度差(熱源温度がある場合のみ) ---
        if self.t_ambient is not None:
            appr = self.t_cond_sat - self.t_ambient
            if appr > th["approach_cond_high"]:
                f.append((
                    "警告",
                    f"凝縮器アプローチが過大({appr:.1f} K > {th['approach_cond_high']} K)",
                    "凝縮器の汚れ(フィン詰まり・スケール)/ ファン・冷却水量の不足 / 過充填",
                    "凝縮器の洗浄、ファン・ポンプの点検。改善すれば凝縮温度が下がり動力減",
                ))
        if self.t_source is not None:
            appr = self.t_source - self.t_evap_sat
            if appr > th["approach_evap_high"]:
                f.append((
                    "警告",
                    f"蒸発器アプローチが過大({appr:.1f} K > {th['approach_evap_high']} K)",
                    "蒸発器の汚れ / フィルタ詰まり・風量不足 / ブライン流量不足",
                    "フィルタ・熱交換器の清掃、送風機・ポンプの点検。改善すれば蒸発温度が上がり能力・COP増",
                ))

        # --- 設計比較 ---
        if self.design is not None:
            deg = 1 - self.cycle.cop_cooling / self.design.cop_cooling
            if deg > 0.15:
                f.append((
                    "注意",
                    f"COPが設計比 {deg*100:.0f}% 低下",
                    "上記所見の複合影響(運転条件の悪化 + 機器劣化)",
                    "所見の多い系統から対策。対策ごとの効果は cop_sensitivity() で試算可",
                ))

        if not f:
            f.append(("良好", "測定値に明確な異常は見られません", "-",
                      "定期的に同条件で記録し、経年変化(トレンド)を追うことを推奨"))
        return pd.DataFrame(f, columns=["判定", "所見", "考えられる原因", "推奨アクション"])

    def plot_ph(self, **kwargs):
        """実測サイクルの p-h 線図を描く。design があれば重ね描きする。"""
        from . import cycle_plot

        if self.design is not None:
            return cycle_plot.plot_ph_compare(
                [self.design, self.cycle], labels=["設計", "実測(逆算)"], **kwargs
            )
        return cycle_plot.plot_ph(self.cycle, **kwargs)

    def plot_ph_plotly(self, **kwargs):
        """実測サイクルのインタラクティブ p-h 線図(plotly)。"""
        from . import cycle_plot

        return cycle_plot.plot_ph_plotly(self.cycle, **kwargs)
