"""reconciliation のテスト(データ整合・粗大誤差検出)。"""

import os


from hvactools import reconciliation as rec


def test_energy_balance_flags_imbalance():
    ok = rec.energy_balance_check({"熱源": 1000}, {"A": 500, "B": 490}, loss=10)
    assert "整合" in ok["判定"]
    ng = rec.energy_balance_check({"熱源": 1000}, {"A": 420, "B": 410})
    assert "不整合" in ng["判定"]


def test_reconcile_satisfies_constraint():
    """補正後の値は拘束 A·x = b をちょうど満たす。"""
    meas = [1000, 420, 410]           # 熱源 = A + B のはずが合わない
    sig = [20, 15, 15]
    A = [[1, -1, -1]]                  # 熱源 − A − B = 0
    r = rec.reconcile(meas, sig, A, [0])
    residual = r.reconciled[0] - r.reconciled[1] - r.reconciled[2]
    assert abs(residual) < 1e-6


def test_reconcile_flags_largest_error():
    """最も不確かさに対して大きく動いた点が怪しい候補になる。"""
    meas = [1000, 420, 410]
    sig = [20, 15, 15]
    r = rec.reconcile(meas, sig, [[1, -1, -1]], [0], names=["熱源", "A", "B"])
    # 熱源(σ20だが誤差-80で標準化-4)が最も怪しい
    top = r.summary().iloc[0]
    assert abs(top["標準化補正量(怪しさ)"]) == r.summary()["標準化補正量(怪しさ)"].abs().max()


def test_standardized_correction_uses_correct_denominator():
    """標準化補正量は σ_i でなく「補正量自身の標準偏差」で割る。

    手計算アンカー: reconcile([100,45,45],[1,1,1],[[1,-1,-1]],[0])
    補正量 a = [-10/3, 10/3, 10/3]、cov(a)=diag(1/3) なので分母 √(1/3)=0.5774、
    標準化補正量 = (10/3)/0.5774 = 5.7735(旧実装の σ で割った 3.33 は誤り)。
    """
    r = rec.reconcile([100, 45, 45], [1, 1, 1], [[1, -1, -1]], [0])
    for cs in r.corr_std:
        assert abs(cs - (1 / 3) ** 0.5) < 1e-9
    # 生の標準化補正量(丸め前)が手計算アンカー 5.7735 と一致
    raw = (r.reconciled[0] - r.measured[0]) / r.corr_std[0]
    assert abs(abs(raw) - 5.7735) < 1e-3
    # summary は小数2桁に丸めた 5.77 を表示(σで割った旧値 3.33 ではない)
    df = r.summary()
    top = df.iloc[0]
    assert abs(abs(top["標準化補正量(怪しさ)"]) - 5.77) < 0.01
    # 偏り5.77 > 2 なので粗大誤差候補として拾える(旧3.33でも拾えるが、
    # σ が非対称なケースでは 5.77 側が正しく閾値を跨ぐ)
    assert r.suspect_index is not None


def test_known_quantity_zero_sigma_excluded():
    """σ=0(既知量)の成分は分母0で検定対象外(NaN)になり、疑い候補から除外。"""
    import numpy as np
    # y2 を既知量(σ=0)にする。拘束 y0 = y1 + y2。
    r = rec.reconcile([100, 45, 45], [1, 1, 0], [[1, -1, -1]], [0],
                      names=["熱源", "A", "既知B"])
    # 既知量の標準化補正量は NaN(検定対象外)
    df = r.summary()
    known_row = df[df["計測点"] == "既知B"].iloc[0]
    assert np.isnan(known_row["標準化補正量(怪しさ)"])
    # 疑い候補は既知量にはならない
    assert r.names[r.suspect_index] != "既知B" if r.suspect_index is not None else True


def test_verdict_flags_gross_error():
    """粗大誤差あり → ✗「粗大誤差の疑い(センサ名)」。根拠は 2σ(95%)基準。"""
    r = rec.reconcile([1000, 420, 410], [20, 15, 15], [[1, -1, -1]], [0],
                      names=["熱源", "A", "B"])
    v = r.verdict
    assert not v.ok
    assert "粗大誤差の疑い" in v.label
    # 疑い点の名前がラベルに載る(単一拘束では標準化補正量が全点同値に
    # なるため、どの点かは suspect_index との整合で確認する)
    assert r.names[r.suspect_index] in v.label
    assert "標準化補正量" in v.reasons[0]
    assert "2" in v.basis and "95%" in v.basis


def test_verdict_ok_when_consistent():
    """収支がほぼ閉じていれば ○ 整合(suspect なし)。"""
    r = rec.reconcile([1000, 500, 495], [20, 15, 15], [[1, -1, -1]], [0],
                      names=["熱源", "A", "B"])
    assert r.suspect_index is None
    assert r.verdict.ok and r.verdict.label == "整合"
    assert r.verdict.basis


def test_summary_includes_verdict_row():
    """summary() の末尾に判定行が付く(ResultBase.verdict_rows の組み込み)。"""
    from hvactools.results import ResultBase

    r = rec.reconcile([1000, 420, 410], [20, 15, 15], [[1, -1, -1]], [0],
                      names=["熱源", "A", "B"])
    assert isinstance(r, ResultBase)
    df = r.summary()
    last = df.iloc[-1]
    assert last["計測点"] == "判定"
    assert "粗大誤差の疑い" in last["計測値"]
    assert "判定" in str(r)                       # __str__ でも読める


def test_plot(out_dir):
    r = rec.reconcile([1000, 420, 410], [20, 15, 15], [[1, -1, -1]], [0],
                      names=["熱源", "A", "B"])
    fig = rec.plot_reconciliation(r)
    fig.write_html(os.path.join(out_dir, "reconciliation.html"))
