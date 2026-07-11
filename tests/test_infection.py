"""ventilation の空気感染リスク(Wells-Riley)のテスト。"""

import os

from hvactools import ventilation as vent


def test_more_ventilation_lowers_risk():
    r_low = vent.wells_riley_risk(150, 20, 2.0, quanta_per_h=25)["感染確率 [%]"]
    r_high = vent.wells_riley_risk(600, 20, 2.0, quanta_per_h=25)["感染確率 [%]"]
    assert r_high < r_low


def test_required_ventilation_meets_target():
    """求めた換気量で目標感染確率に一致する。"""
    q = vent.required_ventilation_for_risk(0.02, 20, 2.0, quanta_per_h=25)
    r = vent.wells_riley_risk(q, 20, 2.0, quanta_per_h=25)
    assert abs(r["感染確率 [%]"] / 100 - 0.02) < 1e-3


def test_mask_reduces_risk():
    no_mask = vent.wells_riley_risk(300, 20, 2.0, mask_efficiency=0.0)["感染確率 [%]"]
    mask = vent.wells_riley_risk(300, 20, 2.0, mask_efficiency=0.5)["感染確率 [%]"]
    assert mask < no_mask


def test_zero_ventilation_raises():
    try:
        vent.wells_riley_risk(0, 20, 2.0)
        assert False
    except ValueError:
        pass


def test_plot(out_dir):
    fig = vent.plot_wells_riley([100, 200, 300, 500, 800, 1200], 20, 2.0,
                                quanta_per_h=25)
    fig.write_html(os.path.join(out_dir, "wells_riley.html"))
