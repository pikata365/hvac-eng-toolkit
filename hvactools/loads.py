"""
loads — 設計熱負荷の概算と壁体熱貫流率(U値)
================================================

材料構成から壁体の熱貫流率 U を計算し、方位別のガラス日射・外皮貫流・
内部発熱・換気/隙間風を積み上げて、冷房・暖房の**最大熱負荷**を概算する
モジュールです。機器選定の出発点、および「どの負荷を削れば機器が
1サイズ下がるか」の検討に使います。

このツールキットで最大の空白だった「負荷計算」の入口を埋めるものですが、
あくまで**ピーク負荷の概算**です(下記「制約」参照)。

計算の考え方(1年後の自分へ)
------------------------------
熱貫流率(層の直列合成):
    U = 1 / (Rsi + Σ(d_i/λ_i) + Rso)    [W/(m²·K)]
    Rsi=0.11(室内表面), Rso=0.04(屋外表面) が標準値。

冷房ピーク負荷 [W]:
    外壁・屋根貫流 = U·A·ETD      (ETD=実効温度差。日射蓄熱を含む方位別の値)
    ガラス貫流     = U_g·A·(t_out − t_in)
    ガラス日射     = A·SC·I_peak  (SC=遮蔽係数, I_peak=方位別ピーク日射熱取得)
    隙間風・換気(顕熱) = 0.34·Q·(t_out − t_in)
    隙間風・換気(潜熱) = 0.83·Q·(x_out − x_in)   (x: 絶対湿度 [g/kg])
    内部発熱       = 人体 + 照明 + 機器

暖房ピーク負荷 [W](安全側に日射・内部発熱を見込まない):
    外皮貫流 = ΣU·A·(t_in − t_out) + 換気顕熱

使い方
------
>>> from hvactools import loads
>>> wall = loads.u_value([("コンクリート", 0.15), ("押出ポリスチレン", 0.03)])
>>> res = loads.cooling_load(room, envelope, internal, ventilation)
>>> res.summary(); loads.plot_breakdown(res)

制約
----
- ETD・ピーク日射は標準テーブルの代表値による**定常近似**で、躯体の蓄熱
  遅れ(タイムラグ)を厳密には解かない。年間・非定常の負荷計算は HASP /
  BEST 等の専用ツールの領域。
- 本モジュールは「機器容量の当たりをつける」「削減の効きどころを見る」用途。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP
from .results import ResultBase
from .validation import require_in

# 代表的な建材の熱伝導率 λ [W/(m·K)](設計目安。正式値は材料規格を参照)
LAMBDA = {
    "コンクリート": 1.6, "モルタル": 1.5, "せっこうボード": 0.22,
    "合板": 0.16, "木材": 0.12, "タイル": 1.3, "土壁": 0.69,
    "ALC": 0.17, "れんが": 0.64,
    "グラスウール": 0.04, "ロックウール": 0.038, "押出ポリスチレン": 0.028,
    "ビーズ法ポリスチレン": 0.034, "硬質ウレタン": 0.024, "フェノールフォーム": 0.020,
    "空気層": None,  # 空気層は熱抵抗で扱う(下記 R_AIRGAP)
}
R_SI = 0.11   # 室内側表面熱伝達抵抗 [m²K/W]
R_SO = 0.04   # 屋外側表面熱伝達抵抗 [m²K/W]
R_AIRGAP = 0.09  # 中空層(非密閉)の熱抵抗の目安 [m²K/W]

# 方位別の実効温度差 ETD [K](東京・夏期の外壁の代表値。設計用の目安)
ETD_WALL = {
    "S": 8, "SE": 9, "E": 11, "NE": 8, "N": 5, "NW": 9, "W": 12, "SW": 12,
    "roof": 25, "horizontal": 25,
}
# 方位別のピーク日射熱取得 I_peak [W/m²](標準ガラス・夏期の代表値)
SOLAR_PEAK = {
    "S": 130, "SE": 250, "E": 400, "NE": 250, "N": 60,
    "NW": 250, "W": 400, "SW": 250, "horizontal": 550, "roof": 550,
}


def u_value(layers: list[tuple], r_si: float = R_SI, r_so: float = R_SO,
            include_airgap: bool = False) -> float:
    """材料層のリストから熱貫流率 U [W/(m²·K)] を計算する。

    Parameters
    ----------
    layers : list of (材料名, 厚さ[m])
        室内→屋外の順の層。材料名は :data:`LAMBDA` のキー、または
        ("_R", 熱抵抗値) の形で熱抵抗を直接指定してもよい。
        "空気層" を指定すると中空層の熱抵抗 R_AIRGAP を加える。
    r_si, r_so : float
        室内・屋外の表面熱伝達抵抗 [m²K/W]。
    include_airgap : bool
        後方互換用(未使用)。空気層は layers に "空気層" を入れて表現する。

    Returns
    -------
    float : U値 [W/(m²·K)]
    """
    r_total = r_si + r_so
    for name, val in layers:
        if name == "空気層":
            r_total += R_AIRGAP
        elif name == "_R":
            r_total += val   # 熱抵抗を直接指定
        else:
            lam = LAMBDA.get(name)
            if lam is None:
                raise ValueError(
                    f"材料 '{name}' の熱伝導率が未登録です。"
                    f"登録済み: {[k for k, v in LAMBDA.items() if v]} "
                    "または ('_R', 抵抗値) で指定してください。")
            r_total += val / lam
    return 1.0 / r_total


# 内部発熱の原単位(代表値)
PERSON_SENSIBLE_W = 65    # 事務所在室者の顕熱 [W/人]
PERSON_LATENT_W = 65      # 同 潜熱 [W/人]


@dataclass
class LoadResult(ResultBase):
    """cooling_load / heating_load の結果。

    負荷計算は機器選定の入力(物理量の積み上げ)であり合否ではないため
    verdict は持たない。
    """

    mode: str                 # "冷房" / "暖房"
    breakdown: pd.DataFrame   # 内訳(顕熱・潜熱)
    floor_area: float

    @property
    def sensible_w(self) -> float:
        return float(self.breakdown["顕熱 [W]"].sum())

    @property
    def latent_w(self) -> float:
        return float(self.breakdown["潜熱 [W]"].sum())

    @property
    def total_w(self) -> float:
        return self.sensible_w + self.latent_w

    def summary(self) -> pd.DataFrame:
        """合計負荷と床面積あたりの負荷(W/m²)。"""
        a = self.floor_area
        total = self.total_w
        # 床面積0・総負荷0でのゼロ除算を回避(該当項目は None 表示)
        per_area = round(total / a, 1) if a else None
        shf = round(self.sensible_w / total, 3) if total else None
        return pd.DataFrame([
            {"項目": f"{self.mode} 顕熱負荷", "値": round(self.sensible_w, 0), "単位": "W"},
            {"項目": f"{self.mode} 潜熱負荷", "値": round(self.latent_w, 0), "単位": "W"},
            {"項目": f"{self.mode} 全熱負荷", "値": round(total, 0), "単位": "W"},
            {"項目": "全熱負荷", "値": round(total / 1000, 2), "単位": "kW"},
            {"項目": "単位床面積あたり", "値": per_area, "単位": "W/m²"},
            {"項目": "顕熱比 SHF", "値": shf, "単位": "-"},
        ])


def cooling_load(
    surfaces: list[dict],
    t_out: float = 33.0, t_in: float = 26.0,
    x_out_g: float = 17.5, x_in_g: float = 10.5,
    ventilation_m3h: float = 0.0, infiltration_m3h: float = 0.0,
    people: int = 0, lighting_w: float = 0.0, equipment_w: float = 0.0,
    floor_area: float = 1.0,
) -> LoadResult:
    """冷房ピーク負荷を積み上げで計算する。

    Parameters
    ----------
    surfaces : list of dict
        外皮の面。各 dict のキー:
        - ``type``: "wall"/"roof"/"glass"(必須)
        - ``area``: 面積 [m²](必須)
        - ``u``: U値 [W/(m²·K)](必須)
        - ``orientation``: 方位 "S"/"E"/... (wall/glass/roof で使用)
        - ``sc``: 遮蔽係数 [-](glass のみ。ブラインド等込みで 0.4〜0.7 目安)
    t_out, t_in : float
        設計外気・室内 乾球温度 [°C]。
    x_out_g, x_in_g : float
        設計外気・室内 絶対湿度 [g/kg]。
    ventilation_m3h, infiltration_m3h : float
        外気導入・隙間風の風量 [m³/h]。
    people : int
        在室人数 [人]。
    lighting_w, equipment_w : float
        照明・機器の発熱 [W]。
    floor_area : float
        床面積 [m²](W/m² 換算用)。

    Returns
    -------
    LoadResult
    """
    if not surfaces:
        raise ValueError("surfaces が空です。少なくとも1つの外皮面を指定してください。")
    rows = []

    def add(item, sensible=0.0, latent=0.0):
        rows.append({"要素": item, "顕熱 [W]": sensible, "潜熱 [W]": latent})

    # --- 外皮 ---
    for s in surfaces:
        typ = s["type"]
        area, u = s["area"], s["u"]
        ori = s.get("orientation", "N")
        require_in(typ, "type", ("wall", "roof", "glass"))
        if typ == "glass":
            require_in(ori, "方位", SOLAR_PEAK)
            cond = u * area * (t_out - t_in)
            solar = area * s.get("sc", 0.6) * SOLAR_PEAK[ori]
            add(f"ガラス貫流({ori})", cond)
            add(f"ガラス日射({ori})", solar)
        else:  # "wall" / "roof"(有効値は上の require_in で検証済み)
            key = "roof" if typ == "roof" else ori
            require_in(key, "方位", ETD_WALL)
            etd = ETD_WALL[key]
            add(f"{'屋根' if typ=='roof' else '外壁'}貫流({key})", u * area * etd)

    # --- 換気・隙間風 ---
    q_air = ventilation_m3h + infiltration_m3h
    if q_air > 0:
        add("換気・隙間風", sensible=0.34 * q_air * (t_out - t_in),
            latent=0.83 * q_air * (x_out_g - x_in_g))

    # --- 内部発熱 ---
    if people:
        add("人体", sensible=people * PERSON_SENSIBLE_W,
            latent=people * PERSON_LATENT_W)
    if lighting_w:
        add("照明", sensible=lighting_w)
    if equipment_w:
        add("機器", sensible=equipment_w)

    df = pd.DataFrame(rows)
    df["合計 [W]"] = df["顕熱 [W]"] + df["潜熱 [W]"]
    return LoadResult(mode="冷房", breakdown=df, floor_area=floor_area)


def heating_load(
    surfaces: list[dict],
    t_out: float = 0.0, t_in: float = 22.0,
    ventilation_m3h: float = 0.0, infiltration_m3h: float = 0.0,
    x_out_g: float = 2.0, x_in_g: float = 8.0,
    humidify: bool = False, floor_area: float = 1.0,
) -> LoadResult:
    """暖房ピーク負荷を計算する(安全側に日射・内部発熱は見込まない)。

    humidify=True のとき、外気導入分の加湿潜熱も負荷に含める。
    """
    if not surfaces:
        raise ValueError("surfaces が空です。少なくとも1つの外皮面を指定してください。")
    rows = []

    def add(item, sensible=0.0, latent=0.0):
        rows.append({"要素": item, "顕熱 [W]": sensible, "潜熱 [W]": latent})

    dt = t_in - t_out
    for s in surfaces:
        typ, area, u = s["type"], s["area"], s["u"]
        label = {"glass": "ガラス", "wall": "外壁", "roof": "屋根"}.get(typ, typ)
        add(f"{label}貫流", u * area * dt)

    q_air = ventilation_m3h + infiltration_m3h
    if q_air > 0:
        lat = 0.83 * ventilation_m3h * (x_in_g - x_out_g) if humidify else 0.0
        add("換気・隙間風", sensible=0.34 * q_air * dt, latent=lat)

    df = pd.DataFrame(rows)
    df["合計 [W]"] = df["顕熱 [W]"] + df["潜熱 [W]"]
    return LoadResult(mode="暖房", breakdown=df, floor_area=floor_area)


def plot_breakdown(result: LoadResult) -> go.Figure:
    """負荷内訳の積み上げ棒(顕熱・潜熱)を描く。"""
    df = result.breakdown
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["要素"], y=df["顕熱 [W]"], name="顕熱",
                         marker_color=COLORS["cycle"]))
    fig.add_trace(go.Bar(x=df["要素"], y=df["潜熱 [W]"], name="潜熱",
                         marker_color=COLORS["point"]))
    fig.update_layout(
        **PLOTLY_LAYOUT, barmode="stack",
        title=(f"{result.mode}負荷の内訳(合計 {result.total_w/1000:.1f} kW, "
               f"{result.total_w/result.floor_area:.0f} W/m²)"),
        yaxis_title="負荷 [W]",
        legend=LEGEND_TOP,
    )
    fig.update_xaxes(tickangle=-30)
    return fig
