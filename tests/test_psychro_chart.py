"""psychro_chart のテスト(湿り空気線図の描画)。"""

import os

import pytest

from hvactools import MoistAirProcess, MoistAirState, psychro_chart, weather


@pytest.fixture(scope="module")
def states():
    oa = MoistAirState.from_rh(34, 60, name="外気")
    ra = MoistAirState.from_rh(26, 50, name="還気")
    mx = MoistAirProcess.mix(ra, oa, 0.7, name="混合")
    sa = MoistAirProcess.cooling_coil(mx, t_adp=9, name="給気")
    return oa, ra, mx, sa


def test_static_chart(states, out_dir):
    oa, ra, mx, sa = states
    ax = psychro_chart.plot_chart(states=[oa, ra, mx, sa],
                                  processes=[(ra, mx), (oa, mx), (mx, sa)])
    ax.figure.savefig(os.path.join(out_dir, "psychro_chart.png"), dpi=120,
                      bbox_inches="tight")


def test_plotly_chart(states, out_dir):
    oa, ra, mx, sa = states
    fig = psychro_chart.plot_chart_plotly(
        states=[oa, ra, mx, sa], processes=[(ra, mx), (oa, mx), (mx, sa)])
    fig.write_html(os.path.join(out_dir, "psychro_chart.html"),
                   include_plotlyjs="cdn")


def test_cloud_overlay(out_dir):
    wx = weather.classify_air_modes(weather.synthetic_year())
    # カテゴリ色分け(plotly)と単色(matplotlib)の両方が描けること
    psychro_chart.plot_chart_plotly(cloud=wx, cloud_color="モード").write_html(
        os.path.join(out_dir, "weather_cloud.html"), include_plotlyjs="cdn")
    ax = psychro_chart.plot_chart(cloud=wx)
    ax.figure.savefig(os.path.join(out_dir, "weather_cloud.png"), dpi=120,
                      bbox_inches="tight")
