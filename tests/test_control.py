"""control のテスト(FOPDT同定・PID整定・ハンチング)。"""

import os

import numpy as np

from hvactools import control


def _step_response(K, T, L, t):
    tp = t - L
    return 20 + np.where(tp > 0, K * (1 - np.exp(-tp / T)), 0.0)


def test_identify_recovers_known_model():
    """既知の FOPDT の応答から、パラメータを概ね復元できる。"""
    K, T, L = 2.0, 120.0, 20.0
    t = np.arange(0, 800, 2.0)
    y = _step_response(K, T, L, t)
    m = control.identify_fopdt(t, y, step_size=1.0)
    assert abs(m.K - K) < 0.05
    assert abs(m.T - T) / T < 0.1
    assert abs(m.L - L) < 5.0


def test_imc_pid_positive():
    m = control.FOPDTModel(K=2.0, T=120, L=20, t0=0, y0=20)
    pid = control.imc_pid(m)
    assert pid.Kp > 0 and pid.Ti > 0 and pid.Td >= 0


def test_imc_slower_reduces_gain():
    """τc を大きく(slow)すると比例ゲインは下がる(穏やかな整定)。"""
    m = control.FOPDTModel(K=2.0, T=120, L=20, t0=0, y0=20)
    fast = control.imc_pid(m, aggressiveness="fast")
    slow = control.imc_pid(m, aggressiveness="slow")
    assert slow.Kp < fast.Kp


def test_hunting_detects_oscillation():
    t = np.arange(300)
    osc = 25 + 2.0 * np.sin(t * 0.4)             # 明確な振動
    flat = 25 + np.random.default_rng(0).normal(0, 0.05, 300)
    assert control.hunting_index(osc)["ハンチング"] is True
    assert control.hunting_index(flat)["ハンチング"] is False


def test_hunting_detects_fast_oscillation():
    """周期8サンプルの純正弦(振幅2K)を「ノイズ」と誤判定しない。

    純正弦の滑らかさ指標は 2·sin(π/P) で、周期 P が短いと 0.7 を超える
    (P=8 で 0.765)。旧実装は smoothness<0.7 だけで判定したため、この
    高速振動を False にしていた。ゼロ交差間隔の規則性を併用して True にする。
    """
    n = np.arange(160)
    fast = 25 + 2.0 * np.sin(2 * np.pi * n / 8.0)   # 周期8サンプル・振幅2K
    res = control.hunting_index(fast)
    assert res["ハンチング"] is True
    # ランダムノイズは引き続き False(交差間隔が不規則)
    noise = 25 + np.random.default_rng(1).normal(0, 2.0, 160)
    assert control.hunting_index(noise)["ハンチング"] is False


def test_plot(out_dir):
    K, T, L = 2.0, 120.0, 20.0
    t = np.arange(0, 800, 2.0)
    y = _step_response(K, T, L, t)
    m = control.identify_fopdt(t, y)
    fig = control.plot_identification(m, t, y)
    fig.write_html(os.path.join(out_dir, "control_identify.html"))
