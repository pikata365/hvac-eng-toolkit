"""
solar — 太陽位置と傾斜面日射・日除け効果
==========================================

太陽位置(高度・方位)を計算し、直達・天空(散乱)日射を任意の傾斜面
(壁・窓・屋根)に投影して面の受熱量を求めるモジュールです。庇(ひさし)
による日除け効果も評価でき、:mod:`hvactools.loads` のガラス日射項の根拠
づけに使えます。

計算の流れ(1年後の自分へ)
----------------------------
1. 太陽赤緯 δ と時角 h から太陽高度 α・方位 A を計算(天文の標準式)。
2. 大気圏外日射に晴天大気透過率を掛けて地表の直達・天空日射を推定
   (簡易な晴天モデル。実測 or 気象データがあればそちらを優先)。
3. 面法線と太陽光線の入射角 θ から傾斜面の直達成分を投影。
   天空成分は形態係数 (1+cosΣ)/2、反射成分は ρ(1−cosΣ)/2。
4. 庇: 窓上端からの張り出し d と太陽プロファイル角から日影高さを求め、
   日射が当たる窓面積の割合を出す。

角度の規約: 方位は南=0°、西=+90°、東=−90°。傾斜 Σ は水平=0°、鉛直=90°。

使い方
------
>>> from hvactools import solar
>>> pos = solar.sun_position(latitude=35.7, day_of_year=201, hour=14)
>>> irr = solar.surface_irradiance(pos, surface_azimuth=90, tilt=90)  # 西向き鉛直
>>> shade = solar.overhang_shading(pos, window_height=1.5, overhang_depth=0.9,
...                                surface_azimuth=0)

制約
----
晴天・簡易大気モデルによる概算です。設計用の厳密な日射量は気象データ
(標準年 EPW 等)を使ってください。

赤緯の精度について(答え合わせで判明した注意点)
------------------------------------------------
赤緯は Cooper の近似式で計算しています。至点(夏至・冬至)では南中高度が
解析式「90−緯度+赤緯」とほぼ厳密に一致しますが、**分点(春分・秋分)付近
では赤緯の変化が速く、約1°程度の誤差**が出ます(例: 東京の秋分で南中高度が
解析値より約1°低い)。日除け・概算検討には十分ですが、分点付近で高精度が
必要なら、より高次の赤緯式(例: Spencer のフーリエ級数)への差し替えを
検討してください。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .plot_style import COLORS, PLOTLY_LAYOUT, LEGEND_TOP

I_SC = 1367.0  # 太陽定数 [W/m²]


@dataclass
class SunPosition:
    """太陽位置。方位は南=0°・西正。"""

    altitude: float   # 太陽高度 [deg](地平線上が正)
    azimuth: float    # 太陽方位 [deg](南=0, 西=+, 東=−)
    declination: float
    hour_angle: float
    day_of_year: int
    hour: float


def sun_position(latitude: float, day_of_year: int, hour: float,
                 longitude: float = 135.0, standard_meridian: float = 135.0
                 ) -> SunPosition:
    """太陽高度・方位を計算する(簡易・晴天用)。

    Parameters
    ----------
    latitude : float
        緯度 [deg](北緯正)。
    day_of_year : int
        年通日 [1..365]。
    hour : float
        地方標準時 [h](0..24, 例: 14.5 = 14:30)。
    longitude, standard_meridian : float
        観測地の経度と標準時子午線 [deg](日本は 135°)。均時差の
        簡易補正に使う(既定は東経135°=補正なし相当)。

    Returns
    -------
    SunPosition
    """
    lat = math.radians(latitude)
    # 赤緯 δ(Cooper の式)
    decl = math.radians(23.45) * math.sin(math.radians(360 * (284 + day_of_year) / 365))
    # 均時差(分)の簡易式
    b = math.radians(360 * (day_of_year - 81) / 364)
    eot = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
    # 真太陽時
    solar_time = hour + (4 * (longitude - standard_meridian) + eot) / 60.0
    hour_angle = math.radians(15 * (solar_time - 12))

    sin_alt = (math.sin(lat) * math.sin(decl)
               + math.cos(lat) * math.cos(decl) * math.cos(hour_angle))
    sin_alt = max(-1.0, min(1.0, sin_alt))
    altitude = math.asin(sin_alt)

    # 方位(南基準・西正)
    cos_az = ((math.sin(altitude) * math.sin(lat) - math.sin(decl))
              / (math.cos(altitude) * math.cos(lat) + 1e-12))
    cos_az = max(-1.0, min(1.0, cos_az))
    azimuth = math.acos(cos_az)
    if hour_angle < 0:      # 午前は東(負)
        azimuth = -azimuth
    return SunPosition(
        altitude=math.degrees(altitude), azimuth=math.degrees(azimuth),
        declination=math.degrees(decl), hour_angle=math.degrees(hour_angle),
        day_of_year=day_of_year, hour=hour)


def clear_sky_irradiance(pos: SunPosition, transmittance: float = 0.7) -> dict:
    """晴天時の法線面直達・水平面天空日射を推定する [W/m²]。

    大気圏外の法線面日射に、大気を1エアマス通る際の透過率のべき乗を
    掛ける簡易モデル(I_dn = I0·τ^(1/sinα))。太陽が地平線下なら 0。
    """
    if pos.altitude <= 0:
        return {"直達(法線面)": 0.0, "天空(水平面)": 0.0, "全天(水平面)": 0.0}
    sin_alt = math.sin(math.radians(pos.altitude))
    air_mass = 1.0 / sin_alt
    i_dn = I_SC * transmittance ** air_mass          # 法線面直達
    i_dh = i_dn * sin_alt                             # 水平面直達成分
    # 天空(散乱)は水平面直達の概ね 1割強を目安(簡易)
    i_sky = 0.1 * i_dn * sin_alt + 0.05 * i_dn
    return {
        "直達(法線面)": round(i_dn, 1),
        "天空(水平面)": round(i_sky, 1),
        "全天(水平面)": round(i_dh + i_sky, 1),
    }


def incidence_cosine(pos: SunPosition, surface_azimuth: float, tilt: float
                     ) -> float:
    """面法線と太陽光線のなす角の余弦 cosθ を返す(負なら日陰=0扱い)。

    surface_azimuth: 面の向く方位 [deg](南=0・西正)。
    tilt: 面の傾斜 [deg](水平=0, 鉛直=90)。
    """
    alt = math.radians(pos.altitude)
    # 太陽と面法線の方位差
    gamma = math.radians(pos.azimuth - surface_azimuth)
    sigma = math.radians(tilt)
    cos_theta = (math.sin(alt) * math.cos(sigma)
                 + math.cos(alt) * math.sin(sigma) * math.cos(gamma))
    return max(0.0, cos_theta)


def surface_irradiance(pos: SunPosition, surface_azimuth: float, tilt: float,
                       transmittance: float = 0.7, ground_reflect: float = 0.2
                       ) -> dict:
    """傾斜面の日射(直達+天空+反射)を計算する [W/m²]。"""
    sky = clear_sky_irradiance(pos, transmittance)
    if pos.altitude <= 0:
        return {"直達": 0.0, "天空": 0.0, "反射": 0.0, "合計": 0.0}
    i_dn = sky["直達(法線面)"]
    i_glob_h = sky["全天(水平面)"]
    sigma = math.radians(tilt)

    beam = i_dn * incidence_cosine(pos, surface_azimuth, tilt)
    diffuse = sky["天空(水平面)"] * (1 + math.cos(sigma)) / 2
    reflect = i_glob_h * ground_reflect * (1 - math.cos(sigma)) / 2
    return {
        "直達": round(beam, 1), "天空": round(diffuse, 1),
        "反射": round(reflect, 1), "合計": round(beam + diffuse + reflect, 1),
    }


def overhang_shading(pos: SunPosition, window_height: float,
                     overhang_depth: float, surface_azimuth: float,
                     overhang_above: float = 0.0) -> dict:
    """庇による窓の日影割合を計算する。

    Parameters
    ----------
    window_height : float
        窓の高さ [m]。
    overhang_depth : float
        庇の張り出し [m]。
    surface_azimuth : float
        窓面の方位 [deg](南=0・西正)。
    overhang_above : float
        窓上端から庇までの高さ [m](庇が窓のすぐ上なら 0)。

    Returns
    -------
    dict : 日影の高さ・日射が当たる面積割合(sunlit_fraction)など。
    """
    alt = math.radians(max(pos.altitude, 0.01))
    gamma = math.radians(pos.azimuth - surface_azimuth)
    # 面に日が当たっていない(裏側 or 地平線下)なら全面日陰
    if pos.altitude <= 0 or math.cos(gamma) <= 0:
        return {"日影高さ [m]": window_height, "日射の当たる割合": 0.0,
                "プロファイル角 [deg]": None}
    # プロファイル角 Ω: tanΩ = tanα / cosγ
    tan_profile = math.tan(alt) / math.cos(gamma)
    shadow = overhang_depth * tan_profile - overhang_above
    shadow = max(0.0, shadow)
    shaded = min(shadow, window_height)
    sunlit = 1.0 - shaded / window_height
    return {
        "日影高さ [m]": round(shaded, 3),
        "日射の当たる割合": round(max(0.0, sunlit), 3),
        "プロファイル角 [deg]": round(math.degrees(math.atan(tan_profile)), 1),
    }


def daily_profile(latitude: float, day_of_year: int, surface_azimuth: float,
                  tilt: float, transmittance: float = 0.7) -> pd.DataFrame:
    """ある1日の傾斜面日射の時刻別プロファイルを返す(6〜18時)。"""
    rows = []
    for h in np.arange(6, 18.01, 0.5):
        pos = sun_position(latitude, day_of_year, float(h))
        irr = surface_irradiance(pos, surface_azimuth, tilt, transmittance)
        rows.append({"時刻 [h]": h, "太陽高度 [deg]": round(pos.altitude, 1),
                     "傾斜面日射 [W/m²]": irr["合計"]})
    return pd.DataFrame(rows)


def plot_daily_profile(latitude: float, day_of_year: int,
                       surfaces: dict, tilt: float = 90,
                       transmittance: float = 0.7) -> go.Figure:
    """複数方位の傾斜面日射の日変化を比較する。

    surfaces: {ラベル: 面方位[deg]} の dict(例 {"南":0, "西":90, "東":-90})。
    """
    fig = go.Figure()
    for i, (label, az) in enumerate(surfaces.items()):
        df = daily_profile(latitude, day_of_year, az, tilt, transmittance)
        fig.add_trace(go.Scatter(
            x=df["時刻 [h]"], y=df["傾斜面日射 [W/m²]"], mode="lines",
            name=label, line=dict(color=COLORS["series"][i % len(COLORS["series"])],
                                  width=2.5)))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"傾斜面日射の日変化(緯度{latitude}°, 通日{day_of_year}, 傾斜{tilt}°)",
        xaxis_title="時刻 [h]", yaxis_title="日射量 [W/m²]",
        legend=LEGEND_TOP,
    )
    return fig
