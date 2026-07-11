"""
interactive — スライダー付きインタラクティブ可視化(ipywidgets)
=================================================================

ipywidgets のスライダー・ドロップダウンで条件を変えると、
図と性能値がその場で再計算・再描画されるダッシュボードです。
「条件を少し変えたらどうなるか」を試行錯誤する検討作業に向きます。

提供する関数
------------
1. :func:`cycle_explorer`       — 冷凍サイクル(p-h線図 + 主要性能値)
   冷媒・蒸発/凝縮温度・過熱/過冷却度・断熱効率・能力をスライダーで操作。
2. :func:`psychro_explorer`     — 空調プロセス(湿り空気線図 + コイル負荷)
   外気/還気条件・外気導入率・装置露点・バイパスファクタ・風量を操作。
3. :func:`ventilation_explorer` — CO2濃度(時系列グラフ + 必要換気量)
   室の大きさ・在室人数・換気量を操作。
4. :func:`opportunity_explorer` — 省エネ×快適トレードオフと開発機会の探索
   セグメント・外気条件・受入基準を操作すると、判定付きトレードオフ図と
   技術者向け根拠・企画者向けサマリーが更新される(opportunity モジュールのUI)。

使い方(ノートブックのセルで)
------------------------------
>>> from hvactools.interactive import cycle_explorer, psychro_explorer
>>> cycle_explorer()      # セルの最終行に置くとダッシュボードが表示される
>>> psychro_explorer()

実装方針のメモ(1年後の自分へ)
--------------------------------
- スライダーは ``continuous_update=False``(マウスを離した時に更新)。
  ドラッグ中に毎回 CoolProp 計算+plotly 再描画すると重いため。
- 図の更新は「Output ウィジェットに図を出し直す」方式。
  plotly の FigureWidget(トレース差し替え)の方が滑らかだが、
  plotly 6 系では追加パッケージ(anywidget)が必要になるため、
  Jupyter Lab / VS Code のどちらでも確実に動くこちらを採用した。
- 性能値の表は Output とは別の HTML ウィジェットに書く
  (図と一緒に消えてチラつくのを避けるため)。
"""

from __future__ import annotations

import ipywidgets as widgets
from IPython.display import display

from . import psychro_chart, ventilation
from .cycle import RefrigerationCycle
from .moist_air import MoistAirProcess, MoistAirState

# スライダーの見た目の共通設定(ラベルが切れないように幅を確保)
_STYLE = {"description_width": "130px"}
_LAYOUT = widgets.Layout(width="360px")


def _metrics_html(title: str, rows: list[tuple[str, str]]) -> str:
    """性能値の小さな表を HTML で組み立てる(HTML ウィジェット用)。"""
    tr = "".join(
        f"<tr><td style='padding:2px 14px 2px 0;color:#57606a'>{k}</td>"
        f"<td style='padding:2px 0;font-weight:600'>{v}</td></tr>"
        for k, v in rows
    )
    return (
        f"<div style='font-size:13px;line-height:1.5'>"
        f"<b>{title}</b>"
        f"<table style='border-collapse:collapse;margin-top:4px'>{tr}</table></div>"
    )


def _error_html(message: str) -> str:
    return f"<div style='color:#cf222e;font-weight:600'>入力エラー: {message}</div>"


# ---------------------------------------------------------------------------
# 1. 冷凍サイクルのインタラクティブ検討
# ---------------------------------------------------------------------------
def cycle_explorer(
    refrigerants=("R410A", "R32", "R134a", "R290", "R1234yf", "R717"),
    t_evap: float = 5.0,
    t_cond: float = 45.0,
    superheat: float = 5.0,
    subcool: float = 5.0,
    eta_isentropic: float = 0.75,
    capacity_kw: float = 10.0,
    show_isotherms: bool = True,
):
    """冷凍サイクルのインタラクティブダッシュボードを返す。

    スライダーで条件を変えると p-h 線図と性能値(COP・圧縮動力・
    吐出温度など)が再計算されます。「凝縮温度を 3 K 下げたら
    圧縮動力は何 kW 減るか」のような検討をその場で行えます。

    Parameters
    ----------
    refrigerants : tuple of str
        ドロップダウンに並べる冷媒の候補(CoolProp 名)。
    t_evap, t_cond, superheat, subcool, eta_isentropic, capacity_kw
        各スライダーの初期値(意味は RefrigerationCycle と同じ)。
    show_isotherms : bool
        p-h 線図に等温線を描くか(False にすると更新が少し速い)。

    Returns
    -------
    ipywidgets.VBox
        セルの最終行に置く(または display() する)と表示される。
    """
    ref_dd = widgets.Dropdown(options=list(refrigerants), value=refrigerants[0],
                              description="冷媒", style=_STYLE, layout=_LAYOUT)
    te_sl = widgets.FloatSlider(value=t_evap, min=-25, max=20, step=0.5,
                                description="蒸発温度 [°C]", continuous_update=False,
                                style=_STYLE, layout=_LAYOUT)
    tc_sl = widgets.FloatSlider(value=t_cond, min=25, max=65, step=0.5,
                                description="凝縮温度 [°C]", continuous_update=False,
                                style=_STYLE, layout=_LAYOUT)
    sh_sl = widgets.FloatSlider(value=superheat, min=0, max=20, step=0.5,
                                description="過熱度 [K]", continuous_update=False,
                                style=_STYLE, layout=_LAYOUT)
    sc_sl = widgets.FloatSlider(value=subcool, min=0, max=20, step=0.5,
                                description="過冷却度 [K]", continuous_update=False,
                                style=_STYLE, layout=_LAYOUT)
    eta_sl = widgets.FloatSlider(value=eta_isentropic, min=0.40, max=0.95, step=0.01,
                                 description="断熱効率 [-]", continuous_update=False,
                                 readout_format=".2f", style=_STYLE, layout=_LAYOUT)
    cap_sl = widgets.FloatSlider(value=capacity_kw, min=1, max=200, step=1,
                                 description="冷凍能力 [kW]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)

    metrics = widgets.HTML()
    fig_out = widgets.Output()
    controls = [ref_dd, te_sl, tc_sl, sh_sl, sc_sl, eta_sl, cap_sl]

    def update(*_):
        try:
            cyc = RefrigerationCycle(
                ref_dd.value, te_sl.value, tc_sl.value,
                superheat=sh_sl.value, subcool=sc_sl.value,
                eta_isentropic=eta_sl.value, capacity_kw=cap_sl.value,
            )
        except ValueError as e:
            metrics.value = _error_html(str(e))
            return

        metrics.value = _metrics_html(
            "主要性能値",
            [
                ("冷房COP", f"{cyc.cop_cooling:.2f}"
                            f"(カルノー比 {cyc.cop_cooling / cyc.cop_carnot:.0%})"),
                ("暖房COP", f"{cyc.cop_heating:.2f}"),
                ("圧縮動力", f"{cyc.compressor_power_kw:.2f} kW"),
                ("凝縮器放熱量", f"{cyc.condenser_heat_kw:.2f} kW"),
                ("吐出温度", f"{cyc.discharge_temp:.1f} °C"),
                ("圧力比", f"{cyc.pressure_ratio:.2f}"
                          f"({cyc.pt1.P_mpa:.2f} → {cyc.pt2.P_mpa:.2f} MPa)"),
                ("冷媒循環量", f"{cyc.mass_flow * 3600:.0f} kg/h"),
            ],
        )
        with fig_out:
            fig_out.clear_output(wait=True)  # wait=True でチラつきを抑える
            display(cyc.plot_ph_plotly(show_isotherms=show_isotherms))

    for w in controls:
        w.observe(update, names="value")
    update()  # 初期表示

    return widgets.VBox(
        [
            widgets.HTML("<b>冷凍サイクル検討(スライダーを離すと再計算)</b>"),
            widgets.HBox(
                [widgets.VBox(controls),
                 widgets.VBox([metrics], layout=widgets.Layout(margin="0 0 0 24px"))]
            ),
            fig_out,
        ]
    )


# ---------------------------------------------------------------------------
# 2. 空調プロセス(混合 → 冷却コイル)のインタラクティブ検討
# ---------------------------------------------------------------------------
def psychro_explorer(
    oa_tdb: float = 34.0,
    oa_rh: float = 60.0,
    ra_tdb: float = 26.0,
    ra_rh: float = 50.0,
    oa_ratio: float = 0.30,
    t_adp: float = 9.0,
    bypass_factor: float = 0.15,
    airflow_m3h: float = 6000.0,
):
    """空調プロセスのインタラクティブダッシュボードを返す。

    還気と外気の混合 → 冷却コイルのプロセスを湿り空気線図上に描き、
    コイル負荷(全熱・顕熱・潜熱・SHF・除湿量)をその場で再計算します。
    「外気導入率を絞ったら」「装置露点を上げたら(冷水温度緩和)」の
    効果をスライダーで確認できます。

    Parameters
    ----------
    oa_tdb, oa_rh : float
        外気の乾球温度 [°C]・相対湿度 [%] の初期値。
    ra_tdb, ra_rh : float
        還気(室内)の乾球温度 [°C]・相対湿度 [%] の初期値。
    oa_ratio : float
        外気導入率(質量割合)[-] の初期値。
    t_adp : float
        冷却コイルの装置露点 ADP [°C] の初期値。
    bypass_factor : float
        バイパスファクタ [-] の初期値。
    airflow_m3h : float
        風量 [m³/h] の初期値。

    Returns
    -------
    ipywidgets.VBox
    """
    oat_sl = widgets.FloatSlider(value=oa_tdb, min=20, max=40, step=0.5,
                                 description="外気 乾球 [°C]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)
    oar_sl = widgets.FloatSlider(value=oa_rh, min=20, max=95, step=1,
                                 description="外気 RH [%]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)
    rat_sl = widgets.FloatSlider(value=ra_tdb, min=20, max=30, step=0.5,
                                 description="還気 乾球 [°C]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)
    rar_sl = widgets.FloatSlider(value=ra_rh, min=30, max=70, step=1,
                                 description="還気 RH [%]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)
    oar_ratio_sl = widgets.FloatSlider(value=oa_ratio, min=0.0, max=1.0, step=0.05,
                                       description="外気導入率 [-]", continuous_update=False,
                                       readout_format=".0%", style=_STYLE, layout=_LAYOUT)
    adp_sl = widgets.FloatSlider(value=t_adp, min=4, max=18, step=0.5,
                                 description="装置露点 ADP [°C]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)
    bf_sl = widgets.FloatSlider(value=bypass_factor, min=0.0, max=0.4, step=0.01,
                                description="バイパスファクタ [-]", continuous_update=False,
                                readout_format=".2f", style=_STYLE, layout=_LAYOUT)
    flow_sl = widgets.FloatSlider(value=airflow_m3h, min=500, max=30000, step=500,
                                  description="風量 [m³/h]", continuous_update=False,
                                  style=_STYLE, layout=_LAYOUT)

    metrics = widgets.HTML()
    fig_out = widgets.Output()
    controls = [oat_sl, oar_sl, rat_sl, rar_sl, oar_ratio_sl, adp_sl, bf_sl, flow_sl]

    def update(*_):
        oa = MoistAirState.from_rh(oat_sl.value, oar_sl.value, name="外気")
        ra = MoistAirState.from_rh(rat_sl.value, rar_sl.value, name="還気")
        mx = MoistAirProcess.mix(ra, oa, ratio=1 - oar_ratio_sl.value, name="混合")

        if adp_sl.value >= mx.tdb:
            metrics.value = _error_html(
                f"装置露点 ADP({adp_sl.value}°C)が混合空気の乾球温度"
                f"({mx.tdb:.1f}°C)以上のため冷却になりません。"
                "ADP を下げてください。"
            )
            return

        sa = MoistAirProcess.cooling_coil(
            mx, t_adp=adp_sl.value, bypass_factor=bf_sl.value, name="給気"
        )
        load = MoistAirProcess.coil_load(mx, sa, airflow_m3h=flow_sl.value)

        metrics.value = _metrics_html(
            "コイル負荷と状態点",
            [
                ("全熱負荷", f"{load['全熱負荷 [kW]']:.1f} kW"),
                ("顕熱 / 潜熱", f"{load['顕熱負荷 [kW]']:.1f} / "
                               f"{load['潜熱負荷 [kW]']:.1f} kW"),
                ("顕熱比 SHF", f"{load['顕熱比 SHF [-]']:.2f}"),
                ("除湿量", f"{load['除湿量 [kg/h]']:.1f} kg/h"),
                ("混合", f"{mx.tdb:.1f} °C / {mx.rh:.0f} % / {mx.w_g:.1f} g/kg"),
                ("給気", f"{sa.tdb:.1f} °C / {sa.rh:.0f} % / {sa.w_g:.1f} g/kg"),
            ],
        )
        with fig_out:
            fig_out.clear_output(wait=True)
            display(
                psychro_chart.plot_chart_plotly(
                    states=[oa, ra, mx, sa],
                    processes=[(ra, mx), (oa, mx), (mx, sa)],
                )
            )

    for w in controls:
        w.observe(update, names="value")
    update()  # 初期表示

    return widgets.VBox(
        [
            widgets.HTML("<b>空調プロセス検討(スライダーを離すと再計算)</b>"),
            widgets.HBox(
                [widgets.VBox(controls),
                 widgets.VBox([metrics], layout=widgets.Layout(margin="0 0 0 24px"))]
            ),
            fig_out,
        ]
    )


# ---------------------------------------------------------------------------
# 3. CO2濃度・換気のインタラクティブ検討
# ---------------------------------------------------------------------------
def ventilation_explorer(
    floor_area_m2: float = 50.0,
    ceiling_h_m: float = 2.7,
    occupants: int = 10,
    vent_m3h: float = 300.0,
    duration_h: float = 8.0,
):
    """CO2濃度検討のインタラクティブダッシュボードを返す。

    室の大きさ・在室人数・換気量をスライダーで変えると、
    CO2 濃度の時間変化(在室開始からの立ち上がり)と、
    定常濃度・必要換気量・換気回数が再計算されます。
    会議室の定員妥当性チェックや、デマンド換気で外気量を
    どこまで絞れるかの検討に使えます。

    Parameters
    ----------
    floor_area_m2, ceiling_h_m : float
        床面積 [m²]・天井高 [m] の初期値(室容積 = 面積 × 高さ)。
    occupants : int
        在室人数の初期値。
    vent_m3h : float
        換気量(外気導入量)[m³/h] の初期値。
    duration_h : float
        シミュレーション時間 [h]。

    Returns
    -------
    ipywidgets.VBox
    """
    area_sl = widgets.FloatSlider(value=floor_area_m2, min=5, max=500, step=5,
                                  description="床面積 [m²]", continuous_update=False,
                                  style=_STYLE, layout=_LAYOUT)
    ch_sl = widgets.FloatSlider(value=ceiling_h_m, min=2.2, max=5.0, step=0.1,
                                description="天井高 [m]", continuous_update=False,
                                readout_format=".1f", style=_STYLE, layout=_LAYOUT)
    occ_sl = widgets.IntSlider(value=occupants, min=0, max=100, step=1,
                               description="在室人数 [人]", continuous_update=False,
                               style=_STYLE, layout=_LAYOUT)
    vent_sl = widgets.FloatSlider(value=vent_m3h, min=25, max=5000, step=25,
                                  description="換気量 [m³/h]", continuous_update=False,
                                  style=_STYLE, layout=_LAYOUT)

    metrics = widgets.HTML()
    fig_out = widgets.Output()
    controls = [area_sl, ch_sl, occ_sl, vent_sl]

    def update(*_):
        volume = area_sl.value * ch_sl.value
        n_steps = int(duration_h * 6)  # 10分刻み
        df = ventilation.co2_timeseries(
            volume_m3=volume, vent_m3h=vent_sl.value,
            occupants_series=[occ_sl.value] * n_steps,
        )
        c_ss = ventilation.steady_state_ppm(vent_sl.value, occ_sl.value)
        req = (ventilation.required_ventilation_m3h(occ_sl.value)
               if occ_sl.value > 0 else 0.0)
        judge = ("<span style='color:#cf222e'>基準超過</span>"
                 if c_ss > ventilation.LIMIT_PPM else
                 "<span style='color:#2da44e'>基準内</span>")
        metrics.value = _metrics_html(
            "換気の評価",
            [
                ("室容積", f"{volume:.0f} m³"),
                ("換気回数 ACH", f"{vent_sl.value / volume:.1f} 回/h"),
                ("定常CO2濃度", f"{c_ss:.0f} ppm({judge})"),
                ("必要換気量(1000ppm維持)", f"{req:.0f} m³/h"
                                             f"(1人あたり約34 m³/h)"),
                ("一人あたり換気量", f"{vent_sl.value / max(occ_sl.value, 1):.0f} m³/h/人"),
            ],
        )
        with fig_out:
            fig_out.clear_output(wait=True)
            display(ventilation.plot_co2_timeseries(df))

    for w in controls:
        w.observe(update, names="value")
    update()

    return widgets.VBox(
        [
            widgets.HTML("<b>CO2濃度・換気検討(スライダーを離すと再計算)</b>"),
            widgets.HBox(
                [widgets.VBox(controls),
                 widgets.VBox([metrics], layout=widgets.Layout(margin="0 0 0 24px"))]
            ),
            fig_out,
        ]
    )


# ---------------------------------------------------------------------------
# 4. 省エネ×快適トレードオフと開発機会のインタラクティブ検討
# ---------------------------------------------------------------------------
def opportunity_explorer(
    segment: str = "蒸し暑いオフィス",
    comfort_min_pct: float = 80.0,
    humid_max_pct: float = 10.0,
):
    """開発・企画アクション検討のインタラクティブダッシュボードを返す。

    セグメント(気候・用途)と外気・負荷条件、受入基準をスライダーで変えると、

    - 判定ラベル付きのトレードオフ散布図(★=推奨戦略、破線=快適目標)
    - 技術者向け: 戦略×指標の比較表と、示唆ごとの定量根拠(指標・閾値・出典)
    - 企画者向け: 「課題 → 有効な機器仕様」の自然文サマリー

    が再計算されます。中身は :mod:`hvactools.opportunity` の
    :func:`~hvactools.opportunity.tradeoff_study` /
    :func:`~hvactools.opportunity.find_insights` /
    :func:`~hvactools.opportunity.summarize_for_planner` です。

    Parameters
    ----------
    segment : str
        初期表示のセグメント名(:func:`zonesim.all_scenarios` のキー)。
    comfort_min_pct, humid_max_pct : float
        受入基準スライダーの初期値(根拠は
        :class:`~hvactools.opportunity.AcceptanceCriteria` 参照)。

    Returns
    -------
    ipywidgets.VBox
    """
    import dataclasses

    import numpy as np

    from . import opportunity, zonesim

    catalog = zonesim.all_scenarios()
    seg_dd = widgets.Dropdown(options=list(catalog), value=segment,
                              description="セグメント", style=_STYLE, layout=_LAYOUT)
    dt_sl = widgets.FloatSlider(value=0.0, min=-5, max=5, step=0.5,
                                description="外気温補正 [K]", continuous_update=False,
                                readout_format="+.1f", style=_STYLE, layout=_LAYOUT)
    dw_sl = widgets.FloatSlider(value=0.0, min=-5, max=5, step=0.5,
                                description="外気湿度補正 [g/kg]", continuous_update=False,
                                readout_format="+.1f", style=_STYLE, layout=_LAYOUT)
    qi_sl = widgets.FloatSlider(value=1.0, min=0.5, max=2.0, step=0.1,
                                description="内部発熱 倍率", continuous_update=False,
                                readout_format=".1f", style=_STYLE, layout=_LAYOUT)
    vent_sl = widgets.FloatSlider(value=1.0, min=0.5, max=2.0, step=0.1,
                                  description="換気量 倍率", continuous_update=False,
                                  readout_format=".1f", style=_STYLE, layout=_LAYOUT)
    cmf_sl = widgets.FloatSlider(value=comfort_min_pct, min=60, max=95, step=5,
                                 description="快適目標 [%]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)
    hum_sl = widgets.FloatSlider(value=humid_max_pct, min=0, max=30, step=5,
                                 description="RH過多 許容 [%]", continuous_update=False,
                                 style=_STYLE, layout=_LAYOUT)

    planner = widgets.HTML()
    tech = widgets.HTML()
    fig_out = widgets.Output()
    controls = [seg_dd, dt_sl, dw_sl, qi_sl, vent_sl, cmf_sl, hum_sl]

    def _shift(x, d):
        """スカラー/配列プロファイルの両対応で一様にオフセットする。"""
        return x + d if np.isscalar(x) else np.asarray(x, dtype=float) + d

    def _scale(x, k):
        return x * k if np.isscalar(x) else np.asarray(x, dtype=float) * k

    def update(*_):
        scn = catalog[seg_dd.value]()
        scn = dataclasses.replace(
            scn,
            t_out=_shift(scn.t_out, dt_sl.value),
            w_out_g=np.maximum(_shift(scn.w_out_g, dw_sl.value), 0.5),
            q_internal_sensible_kw=_scale(scn.q_internal_sensible_kw, qi_sl.value),
            ventilation_m3h=_scale(scn.ventilation_m3h, vent_sl.value),
        )
        criteria = opportunity.AcceptanceCriteria(
            comfort_min_pct=cmf_sl.value, humid_max_pct=hum_sl.value
        )
        study = opportunity.tradeoff_study(scn, criteria=criteria)
        study.scenario_name = seg_dd.value
        insights = opportunity.find_insights(study)

        # --- 企画者向けサマリー(自然文) ---
        planner.value = (
            "<div style='font-size:13px;line-height:1.7;background:#f6f8fa;"
            "border-radius:6px;padding:10px 14px;white-space:pre-wrap'>"
            f"{opportunity.summarize_for_planner(study, insights)}</div>"
        )

        # --- 技術者向け: 比較表 + 示唆の定量根拠 ---
        cols = ["戦略", "電力量 [kWh]", "快適時間率 [%]", "湿度過多率 [%]",
                "潜熱比率 [-]", "負荷率 [-]", "判定", "不合格理由"]
        table = study.comparison[cols].to_html(index=False, border=0)
        detail = "".join(
            f"<li><b>{i.title}</b>(機会: {i.opportunity})<br>"
            f"<span style='color:#57606a'>根拠: {i.metric} = {i.value}"
            f"(閾値 {i.threshold})。{i.rationale}</span><br>"
            f"→ {i.solution}</li>"
            for i in insights
        ) or "<li>発火した示唆なし(充足済みセグメント)</li>"
        tech.value = (
            "<div style='font-size:12px;line-height:1.6'>"
            f"{table}<b>示唆の定量根拠(技術者向け)</b><ul>{detail}</ul></div>"
        )

        with fig_out:
            fig_out.clear_output(wait=True)
            display(opportunity.plot_tradeoff(study))

    for w in controls:
        w.observe(update, names="value")
    update()  # 初期表示

    return widgets.VBox(
        [
            widgets.HTML("<b>開発・企画アクション検討(スライダーを離すと再計算)</b>"),
            widgets.HBox(
                [widgets.VBox(controls),
                 widgets.VBox([planner], layout=widgets.Layout(margin="0 0 0 24px",
                                                               max_width="560px"))]
            ),
            fig_out,
            tech,
        ]
    )
